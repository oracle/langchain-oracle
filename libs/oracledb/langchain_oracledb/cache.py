# Copyright (c) 2025, 2026, Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Cache integrations backed by Oracle Database."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
from time import monotonic
from typing import Any, Optional, Union

from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.embeddings import Embeddings
from langchain_core.load.dump import dumps
from langchain_core.load.load import loads
from langchain_core.outputs import Generation

from langchain_oracledb._annotations import (
    TableType,
    backfill_table_annotation,
    create_table_with_annotations,
)
from langchain_oracledb.vectorstores._vecdb_adapter import (
    RestTransport,
    is_sdk_client,
    rows,
    storage_id,
)
from langchain_oracledb.vectorstores.oraclevs import OracleVS, create_index
from langchain_oracledb.vectorstores.utils import (
    DistanceStrategy,
    _get_connection,
    _quote_indentifier,
    _table_exists,
    _validate_indentifier,
    drop_table_purge,
)

logger = logging.getLogger(__name__)
_LOADS_SUPPORTS_ALLOWED_OBJECTS = (
    "allowed_objects" in inspect.signature(loads).parameters
)
_DISTANCE_EPSILON = 1e-12
_REST_CLEAR_BATCH_SIZE = 100
_REST_CLEAR_SCAN_ATTEMPTS = 3
_REST_CLEAR_SCAN_TIMEOUT_SECONDS = 300
DEFAULT_TABLE_NAME = "langchain_semantic_cache"


def _hash_value(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _cache_entry_id(prompt: str, llm_string: str) -> str:
    return _hash_value(f"{prompt}\x00{llm_string}")


def _matches_cache_filters(entry: dict[str, Any], filters: dict[str, str]) -> bool:
    metadata = entry.get("metadata") or {}
    return all(metadata.get(key) == value for key, value in filters.items())


def _dumps_generations(generations: RETURN_VAL_TYPE) -> str:
    """Serialize a sequence of `Generation` objects."""
    return json.dumps([dumps(item) for item in generations])


def _reset_generation_ids(generations: RETURN_VAL_TYPE) -> None:
    """Clear the ``.id`` on cached chat messages before returning them.

    Cached ``AIMessage``s keep whatever ``id`` they had at write time.
    When LangChain caching is wired into a LangGraph agent, the graph's
    ``add_messages`` reducer dedupes by ``id``: a cached message with an
    id already present in state replaces the existing one instead of
    being appended, and state stops progressing. Dropping the id on load
    matches how a fresh LLM call would behave (the runtime mints a new
    ``lc_run--<uuid>`` id when the message is emitted).
    """
    for gen in generations:
        message = getattr(gen, "message", None)
        if message is not None and getattr(message, "id", None) is not None:
            try:
                message.id = None
            except (AttributeError, TypeError):
                pass


def _has_tool_calls(generations: RETURN_VAL_TYPE) -> bool:
    """Return True if any generation carries a tool-call message."""
    for gen in generations:
        message = getattr(gen, "message", None)
        if message is None:
            continue
        if getattr(message, "tool_calls", None):
            return True
        if getattr(message, "invalid_tool_calls", None):
            return True
    return False


def _load_generation(item_str: str) -> Any:
    if _LOADS_SUPPORTS_ALLOWED_OBJECTS:
        loads_with_options: Any = loads
        return loads_with_options(item_str, allowed_objects="core")
    return loads(item_str)


def _loads_generations(generations_str: str) -> Union[RETURN_VAL_TYPE, None]:
    """Deserialize a sequence of `Generation` objects."""
    try:
        return [_load_generation(item_str) for item_str in json.loads(generations_str)]
    except (json.JSONDecodeError, TypeError):
        pass

    try:
        gen_dicts = json.loads(generations_str)
        generations = [Generation(**generation_dict) for generation_dict in gen_dicts]
        logger.warning(
            "Legacy 'Generation' cached blob encountered: '%s'", generations_str
        )
        return generations
    except (json.JSONDecodeError, TypeError):
        logger.warning(
            "Malformed/unparsable cached blob encountered: '%s'", generations_str
        )
        return None


class _SemanticCacheVectorStore(OracleVS):
    def _annotation_type(self) -> TableType:
        return "semantic_cache"


class OracleSemanticCache(BaseCache):
    """Semantic cache backed by Oracle AI Vector Search.

    The prompt text is stored as the searchable document text. Cache entries are
    separated by ``llm_string`` via metadata filtering, and updated entries reuse a
    stable hashed id so writes are idempotent.

    Native Oracle connections and pools use ordinary SQL tables. ORDS-configured
    oracle-vecdb clients use VecDB tables.
    """

    PROMPT_HASH = "prompt_hash"
    LLM_HASH = "llm_string_hash"
    RETURN_VAL = "return_val"

    def __init__(
        self,
        client: Any,
        embedding: Embeddings,
        table_name: str = DEFAULT_TABLE_NAME,
        *,
        distance_strategy: DistanceStrategy = DistanceStrategy.COSINE,
        index_name: Optional[str] = None,
        create_index_if_missing: bool = False,
        index_params: Optional[dict[str, Any]] = None,
        score_threshold: Optional[float] = None,
        rest_clear_scan_timeout: float = _REST_CLEAR_SCAN_TIMEOUT_SECONDS,
    ) -> None:
        """Initialize the Oracle semantic cache.

        Args:
            client: Native Oracle connection/pool or oracle-vecdb REST client.
            embedding: Embedding model used to vectorize prompts.
            table_name: Table used to store semantic cache entries. Defaults to
                ``langchain_semantic_cache``.
            distance_strategy: Oracle vector distance function to use for lookup.
            index_name: Optional name for a native SQL vector index. VecDB
                assigns its own index names.
            create_index_if_missing: Whether to create a vector index on init.
            index_params: Optional Oracle vector index parameters.
            score_threshold: Optional maximum distance allowed for a cache hit.
                Oracle returns distance scores, so lower values are better.
            rest_clear_scan_timeout: Positive, finite scan budget in seconds for
                REST clears that page through the cache. Defaults to 300 and
                covers all page reads and retries. The SDK controls the timeout
                for each individual request.
        """
        if client is None:
            raise ValueError("client must be provided")
        if score_threshold is not None and score_threshold < 0:
            raise ValueError("score_threshold must be non-negative")
        rest_clear_scan_timeout = float(rest_clear_scan_timeout)
        if not math.isfinite(rest_clear_scan_timeout) or rest_clear_scan_timeout <= 0:
            raise ValueError("rest_clear_scan_timeout must be positive and finite")

        _validate_indentifier(table_name)
        if index_name is not None:
            _validate_indentifier(index_name)

        self._client = client
        self._table_name = table_name
        self._score_threshold = score_threshold
        self._rest_clear_scan_timeout = rest_clear_scan_timeout
        self._distance_strategy = distance_strategy
        self._vector_store = _SemanticCacheVectorStore(
            client=client,
            embedding_function=embedding,
            table_name=table_name,
            distance_strategy=distance_strategy,
            mutate_on_duplicate=True,
            backend="vecdb" if is_sdk_client(client) else "sql",
        )

        if create_index_if_missing:
            params = dict(index_params or {})
            if index_name is not None:
                params["idx_name"] = index_name
            if "idx_type" not in params:
                params["idx_type"] = "HNSW"
            if self._vector_store._vecdb is not None:
                self._vector_store._vecdb.create_index(params, ensure=True)
            else:
                create_index(client, self._vector_store, params=params)

    def lookup(self, prompt: str, llm_string: str) -> Optional[RETURN_VAL_TYPE]:
        """Look up the nearest cached response for a prompt and llm configuration."""
        filter_ = {self.LLM_HASH: {"$eq": _hash_value(llm_string)}}
        search_response = self._vector_store.similarity_search_with_score(
            prompt, 1, filter=filter_
        )
        if not search_response:
            return None

        document, score = search_response[0]
        if (
            self._score_threshold is not None
            and score > self._score_threshold + _DISTANCE_EPSILON
        ):
            return None

        return_val = document.metadata.get(self.RETURN_VAL)
        if not isinstance(return_val, str):
            return None
        generations = _loads_generations(return_val)
        if generations is not None:
            _reset_generation_ids(generations)
        return generations

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        """Insert or update a semantic cache entry.

        Generations whose message carries ``tool_calls`` are intentionally
        **not** cached. Tool-call responses are procedural (one step inside
        an agent loop, not a final answer), and replaying them collapses
        agent state: a cached tool-call ``AIMessage`` keeps its original
        ``id``, LangGraph's ``add_messages`` reducer dedupes by ``id``, and
        the graph fails to advance past the tool node.
        """
        if _has_tool_calls(return_val):
            return

        metadata = {
            self.PROMPT_HASH: _hash_value(prompt),
            self.LLM_HASH: _hash_value(llm_string),
            self.RETURN_VAL: _dumps_generations(return_val),
        }
        entry_id = _cache_entry_id(prompt, llm_string)
        self._vector_store.add_texts(
            [prompt],
            [metadata],
            ids=[entry_id],
        )

    def clear(self, **kwargs: Any) -> None:
        """Clear cache entries.

        Supported filters:
            - ``prompt``: delete only entries written for the exact prompt
            - ``llm_string``: delete only entries written for the exact llm string

        REST clients look up a single ID when both filters are provided.
        Other clears page through entries and delete matching IDs in batches.
        The REST scan uses the instance's ``rest_clear_scan_timeout`` budget.
        """
        prompt = kwargs.pop("prompt", None)
        llm_string = kwargs.pop("llm_string", None)
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise ValueError(f"Unsupported clear filters: {unsupported}")

        vecdb = self._vector_store._vecdb
        if vecdb is not None and isinstance(vecdb.transport, RestTransport):
            self._clear_rest(vecdb.transport, vecdb.name, prompt, llm_string)
            return
        with _get_connection(self._client) as connection:
            self._clear(connection, prompt, llm_string)

    def _clear_rest(
        self, transport: RestTransport, name: str, prompt: Any, llm_string: Any
    ) -> None:
        filters = {}
        if prompt is not None:
            filters[self.PROMPT_HASH] = _hash_value(prompt)
        if llm_string is not None:
            filters[self.LLM_HASH] = _hash_value(llm_string)

        if prompt is not None and llm_string is not None:
            id_ = storage_id(_cache_entry_id(prompt, llm_string))
            entries = rows(
                transport.call(
                    "list_vectors",
                    table_name=name,
                    ids=[id_],
                    limit=1,
                    offset=0,
                ),
                "vectors",
            )
            ids = (
                [id_]
                if any(
                    entry.get("id") == id_ and _matches_cache_filters(entry, filters)
                    for entry in entries
                )
                else []
            )
        else:
            ids = self._scan_rest_cache_ids(transport, name, filters)

        for start in range(0, len(ids), _REST_CLEAR_BATCH_SIZE):
            transport.call(
                "delete_vectors",
                table_name=name,
                ids=ids[start : start + _REST_CLEAR_BATCH_SIZE],
            )

    def _scan_rest_cache_ids(
        self, transport: RestTransport, name: str, filters: dict[str, str]
    ) -> list[str]:
        # Keep one overlapping ID to detect offset shifts from concurrent
        # deletes. Finish the scan before issuing any deletes of our own.
        deadline = monotonic() + self._rest_clear_scan_timeout
        for _ in range(_REST_CLEAR_SCAN_ATTEMPTS):
            ids: list[str] = []
            scanned = 0
            previous_id = None
            while monotonic() < deadline:
                page = rows(
                    transport.call(
                        "list_vectors",
                        table_name=name,
                        limit=max(2, _REST_CLEAR_BATCH_SIZE),
                        offset=max(0, scanned - 1),
                    ),
                    "vectors",
                )
                if monotonic() >= deadline:
                    break
                if previous_id is not None:
                    if not page or page[0].get("id") != previous_id:
                        break
                    page = page[1:]
                if not page:
                    return ids
                for entry in page:
                    id_ = entry.get("id")
                    if not isinstance(id_, str) or not id_:
                        raise ValueError("VecDB cache entry is missing its ID")
                    if _matches_cache_filters(entry, filters):
                        ids.append(id_)
                    previous_id = id_
                scanned += len(page)
            if monotonic() >= deadline:
                raise RuntimeError("REST cache scan timed out; retry clear()")
        raise RuntimeError("REST cache entries changed during clearing; retry clear()")

    def _clear(self, connection: Any, prompt: Any, llm_string: Any) -> None:
        query = f"DELETE FROM {self._quoted_table_name}"
        metadata = '"METADATA"'
        bind_vars: dict[str, Any] = {}
        conditions = []

        if prompt is not None:
            conditions.append(
                f"JSON_VALUE({metadata}, '$.{self.PROMPT_HASH}') = :prompt_hash"
            )
            bind_vars["prompt_hash"] = _hash_value(prompt)

        if llm_string is not None:
            conditions.append(
                f"JSON_VALUE({metadata}, '$.{self.LLM_HASH}') = :llm_hash"
            )
            bind_vars["llm_hash"] = _hash_value(llm_string)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        with connection.cursor() as cursor:
            cursor.execute(query, bind_vars)
        connection.commit()

    @staticmethod
    def drop_table(client: Any, table_name: str = DEFAULT_TABLE_NAME) -> None:
        """Drop the semantic cache table.

        Args:
            client: ``oracledb.Connection`` or ``oracledb.ConnectionPool``.
            table_name: Table to drop. Defaults to ``langchain_semantic_cache``.
        """
        drop_table_purge(client, table_name)

    @property
    def _quoted_table_name(self) -> str:
        return _quote_indentifier(self._table_name)


DEFAULT_EXACT_TABLE_NAME = "langchain_exact_cache"


class OracleCache(BaseCache):
    """Exact-match LLM cache backed by a plain Oracle Database table.

    Entries are keyed by ``sha256(prompt + llm_string)``, so lookups are a
    single primary-key ``SELECT`` — no embedding call per lookup and no
    false-positive risk. Use it as the cheap deterministic first tier in
    front of (or instead of) :class:`OracleSemanticCache`.

    Example:
        .. code-block:: python

            import oracledb
            from langchain_core.globals import set_llm_cache
            from langchain_oracledb import OracleCache

            connection = oracledb.connect(user=..., password=..., dsn=...)
            set_llm_cache(OracleCache(connection))
    """

    def __init__(
        self,
        client: Any,
        table_name: str = DEFAULT_EXACT_TABLE_NAME,
    ) -> None:
        """Initialize the Oracle exact-match cache.

        Args:
            client: ``oracledb.Connection`` or ``oracledb.ConnectionPool``.
            table_name: Table used to store cache entries. Defaults to
                ``langchain_exact_cache``. Created on init if missing.
        """
        if client is None:
            raise ValueError("client must be provided")

        _validate_indentifier(table_name)
        self._client = client
        self._table_name = table_name
        self._ensure_table()

    def _ensure_table(self) -> None:
        ddl = f"""
            CREATE TABLE IF NOT EXISTS {self._quoted_table_name} (
                id VARCHAR2(64) PRIMARY KEY,
                prompt_hash VARCHAR2(64) NOT NULL,
                llm_string_hash VARCHAR2(64) NOT NULL,
                generations CLOB NOT NULL,
                created_at TIMESTAMP DEFAULT SYSTIMESTAMP
            )
        """
        with _get_connection(self._client) as connection:
            if _table_exists(connection, self._quoted_table_name):
                backfill_table_annotation(
                    connection, self._quoted_table_name, "exact_cache"
                )
                return
            with connection.cursor() as cursor:
                create_table_with_annotations(cursor, ddl, "exact_cache")
            connection.commit()

    def lookup(self, prompt: str, llm_string: str) -> Optional[RETURN_VAL_TYPE]:
        """Look up the cached response for an exact prompt and llm string."""
        query = f"SELECT generations FROM {self._quoted_table_name} WHERE id = :id"
        with _get_connection(self._client) as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, {"id": _cache_entry_id(prompt, llm_string)})
                row = cursor.fetchone()

        if row is None:
            return None

        blob = row[0]
        generations_str = blob.read() if hasattr(blob, "read") else blob
        generations = _loads_generations(generations_str)
        if generations is not None:
            _reset_generation_ids(generations)
        return generations

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        """Insert or update a cache entry (idempotent MERGE on the hashed id).

        Generations whose message carries ``tool_calls`` are intentionally
        **not** cached, for the same reason as :class:`OracleSemanticCache`:
        replaying procedural tool-call responses collapses agent state.
        """
        if _has_tool_calls(return_val):
            return

        merge = f"""
            MERGE INTO {self._quoted_table_name} t
            USING (SELECT :id AS id FROM dual) s
            ON (t.id = s.id)
            WHEN MATCHED THEN UPDATE SET
                t.generations = :generations,
                t.created_at = SYSTIMESTAMP
            WHEN NOT MATCHED THEN INSERT
                (id, prompt_hash, llm_string_hash, generations)
                VALUES (:id, :prompt_hash, :llm_string_hash, :generations)
        """
        bind_vars = {
            "id": _cache_entry_id(prompt, llm_string),
            "prompt_hash": _hash_value(prompt),
            "llm_string_hash": _hash_value(llm_string),
            "generations": _dumps_generations(return_val),
        }
        with _get_connection(self._client) as connection:
            with connection.cursor() as cursor:
                cursor.execute(merge, bind_vars)
            connection.commit()

    def clear(self, **kwargs: Any) -> None:
        """Clear cache entries.

        Supported filters:
            - ``prompt``: delete only entries written for the exact prompt
            - ``llm_string``: delete only entries written for the exact llm string
        """
        prompt = kwargs.pop("prompt", None)
        llm_string = kwargs.pop("llm_string", None)
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise ValueError(f"Unsupported clear filters: {unsupported}")

        query = f"DELETE FROM {self._quoted_table_name}"
        bind_vars: dict[str, Any] = {}
        conditions = []

        if prompt is not None:
            conditions.append("prompt_hash = :prompt_hash")
            bind_vars["prompt_hash"] = _hash_value(prompt)

        if llm_string is not None:
            conditions.append("llm_string_hash = :llm_hash")
            bind_vars["llm_hash"] = _hash_value(llm_string)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        with _get_connection(self._client) as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, bind_vars)
            connection.commit()

    @staticmethod
    def drop_table(client: Any, table_name: str = DEFAULT_EXACT_TABLE_NAME) -> None:
        """Drop the exact cache table.

        Args:
            client: ``oracledb.Connection`` or ``oracledb.ConnectionPool``.
            table_name: Table to drop. Defaults to ``langchain_exact_cache``.
        """
        drop_table_purge(client, table_name)

    @property
    def _quoted_table_name(self) -> str:
        return _quote_indentifier(self._table_name)


__all__ = ["OracleCache", "OracleSemanticCache"]
