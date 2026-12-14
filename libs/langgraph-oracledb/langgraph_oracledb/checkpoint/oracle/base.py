from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from decimal import Decimal
from typing import Any, Optional, cast

import oracledb
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    get_checkpoint_id,
)
from langgraph.checkpoint.serde.types import TASKS

MetadataInput = Optional[dict[str, Any]]
EMPTY_STRING_SENTINEL = " "

"""
To add a new migration, add a new string to the MIGRATIONS list.
The position of the migration in the list is the version number.
"""
MIGRATIONS = [
    """CREATE TABLE IF NOT EXISTS checkpoint_migrations (
    v NUMBER(10) PRIMARY KEY)
""",
    """
    CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id VARCHAR2(2000) NOT NULL,
    checkpoint_ns VARCHAR2(2000) NOT NULL,
    checkpoint_id VARCHAR2(2000) NOT NULL,
    parent_checkpoint_id VARCHAR2(2000),
    type VARCHAR2(2000),
    checkpoint JSON NOT NULL,
    metadata JSON DEFAULT '{}' NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id))
""",
    """CREATE TABLE IF NOT EXISTS checkpoint_blobs (
    thread_id VARCHAR2(2000) NOT NULL,
    checkpoint_ns VARCHAR2(2000) NOT NULL,
    channel VARCHAR2(2000) NOT NULL,
    version VARCHAR2(2000) NOT NULL,
    type VARCHAR2(2000) NOT NULL,
    blob BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version))
""",
    """
    CREATE TABLE IF NOT EXISTS checkpoint_writes (
    thread_id VARCHAR2(2000) NOT NULL,
    checkpoint_ns VARCHAR2(2000) NOT NULL,
    checkpoint_id VARCHAR2(2000) NOT NULL,
    task_id VARCHAR2(2000) NOT NULL,
    idx NUMBER(10) NOT NULL,
    channel VARCHAR2(2000) NOT NULL,
    type VARCHAR2(2000),
    blob BLOB NOT NULL,
    task_path VARCHAR2(2000) NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx))
""",
    """
    CREATE INDEX IF NOT EXISTS checkpoints_thread_id_idx ON checkpoints(thread_id) ONLINE
    """,
    """
    CREATE INDEX IF NOT EXISTS checkpoint_blobs_thread_id_idx ON checkpoint_blobs(thread_id) ONLINE
    """,
    """
    CREATE INDEX IF NOT EXISTS checkpoint_writes_thread_id_idx ON checkpoint_writes(thread_id) ONLINE
    """,
]

SELECT_SQL = """
    SELECT
        thread_id,
        checkpoint,
        checkpoint_ns,
        checkpoint_id,
        parent_checkpoint_id,
        metadata
    FROM checkpoints 
"""

SELECT_CHANNEL_VALUES_SQL = """
    SELECT thread_id, checkpoint_ns, channel, version, type, blob 
    FROM checkpoint_blobs
"""

SELECT_PENDING_WRITES_SQL = """
    SELECT thread_id, checkpoint_ns, checkpoint_id, task_id, channel, type, blob 
    FROM checkpoint_writes 
    {where_clause}
    ORDER BY task_id, idx
"""

SELECT_PENDING_SENDS_SQL = (
    """
    SELECT
        checkpoint_id,
        type,
        blob
    FROM checkpoint_writes
    WHERE thread_id = :thread_id
        AND checkpoint_id IN ({checkpoint_bind})
        AND channel = '"""
    + TASKS
    + """'
    ORDER BY task_path, task_id, idx
"""
)

UPSERT_CHECKPOINT_BLOBS_SQL = """
    MERGE INTO checkpoint_blobs dest
    USING (
        SELECT
        :thread_id AS thread_id,
        :checkpoint_ns AS checkpoint_ns,
        :channel AS channel,
        :version AS version
        FROM dual
    ) src 
    ON (
        dest.thread_id = src.thread_id AND
        dest.checkpoint_ns = src.checkpoint_ns AND
        dest.channel = src.channel AND
        dest.version = src.version
    )
    WHEN NOT MATCHED THEN
        INSERT (thread_id, checkpoint_ns, channel, version, type, blob)
        VALUES (src.thread_id, src.checkpoint_ns, src.channel, src.version, :type, :blob)
"""

UPSERT_CHECKPOINTS_SQL = """
MERGE INTO checkpoints dest
USING (
    SELECT
        :thread_id            AS thread_id,
        :checkpoint_ns        AS checkpoint_ns,
        :checkpoint_id        AS checkpoint_id,
        :parent_checkpoint_id AS parent_checkpoint_id,
        :checkpoint           AS checkpoint,
        :metadata             AS metadata
    FROM dual
) src 
ON (
    dest.thread_id = src.thread_id AND
    dest.checkpoint_ns = src.checkpoint_ns AND
    dest.checkpoint_id = src.checkpoint_id
)
WHEN MATCHED THEN
  UPDATE SET
    dest.checkpoint = src.checkpoint,
    dest.metadata = src.metadata
WHEN NOT MATCHED THEN
  INSERT (
    thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata
  ) VALUES (
    src.thread_id, src.checkpoint_ns, src.checkpoint_id,
    src.parent_checkpoint_id, src.checkpoint, src.metadata
  )
"""

UPSERT_CHECKPOINT_WRITES_SQL = """
MERGE INTO checkpoint_writes dest
USING (
    SELECT
        :thread_id      AS thread_id,
        :checkpoint_ns  AS checkpoint_ns,
        :checkpoint_id  AS checkpoint_id,
        :task_id        AS task_id,
        :task_path      AS task_path,
        :idx            AS idx,
        :channel        AS channel,
        :type           AS type,
        :blob           AS blob
    FROM dual
) src 
ON (
    dest.thread_id = src.thread_id AND
    dest.checkpoint_ns = src.checkpoint_ns AND
    dest.checkpoint_id = src.checkpoint_id AND
    dest.task_id = src.task_id AND
    dest.idx = src.idx
)
WHEN MATCHED THEN
  UPDATE SET
    dest.channel = src.channel,
    dest.type = src.type,
    dest.blob = src.blob
WHEN NOT MATCHED THEN
  INSERT (
    thread_id, checkpoint_ns, checkpoint_id,
    task_id, task_path, idx, channel, type, blob
  ) VALUES (
    src.thread_id, src.checkpoint_ns, src.checkpoint_id,
    src.task_id, src.task_path, src.idx,
    src.channel, src.type, src.blob
  )
"""

INSERT_CHECKPOINT_WRITES_SQL = """
MERGE INTO checkpoint_writes dest
USING (
    SELECT
 :thread_id AS thread_id,
 :checkpoint_ns AS checkpoint_ns,
 :checkpoint_id AS checkpoint_id,
 :task_id AS task_id,
 :task_path AS task_path,
 :idx AS idx,
 :channel AS channel,
 :type AS type,
 :blob AS blob
 FROM dual
) src 
ON (
    dest.thread_id = src.thread_id AND
    dest.checkpoint_ns = src.checkpoint_ns AND
    dest.checkpoint_id = src.checkpoint_id AND
    dest.task_id = src.task_id AND
    dest.idx = src.idx
)
WHEN NOT MATCHED THEN
  INSERT (
    thread_id, checkpoint_ns, checkpoint_id,
    task_id, task_path, idx, channel, type, blob
  ) VALUES (
    src.thread_id, src.checkpoint_ns, src.checkpoint_id,
    src.task_id, src.task_path, src.idx,
    src.channel, src.type, src.blob
  )
"""


class BaseOracleSaver(BaseCheckpointSaver[str]):
    SELECT_SQL = SELECT_SQL
    SELECT_PENDING_SENDS_SQL = SELECT_PENDING_SENDS_SQL
    SELECT_CHANNEL_VALUES_SQL = SELECT_CHANNEL_VALUES_SQL
    SELECT_PENDING_WRITES_SQL = SELECT_PENDING_WRITES_SQL
    MIGRATIONS = MIGRATIONS
    UPSERT_CHECKPOINT_BLOBS_SQL = UPSERT_CHECKPOINT_BLOBS_SQL
    UPSERT_CHECKPOINTS_SQL = UPSERT_CHECKPOINTS_SQL
    UPSERT_CHECKPOINT_WRITES_SQL = UPSERT_CHECKPOINT_WRITES_SQL
    INSERT_CHECKPOINT_WRITES_SQL = INSERT_CHECKPOINT_WRITES_SQL

    supports_pipeline: bool

    @staticmethod
    def _encode_not_null_text(value: str | None, *, field_name: str) -> str:
        """Encode empty public API strings for NOT NULL Oracle columns."""
        if value in (None, ""):
            return EMPTY_STRING_SENTINEL
        if value == EMPTY_STRING_SENTINEL:
            raise ValueError(
                f"{field_name} cannot be a single space because that value is "
                "reserved for Oracle empty-string storage."
            )
        return value

    @staticmethod
    def _decode_not_null_text(value: str) -> str:
        """Decode Oracle NOT NULL sentinel values back to the public API form."""
        return "" if value == EMPTY_STRING_SENTINEL else value

    def _encode_checkpoint_ns(self, value: str | None) -> str:
        return self._encode_not_null_text(value, field_name="checkpoint_ns")

    def _decode_checkpoint_ns(self, value: str) -> str:
        return self._decode_not_null_text(value)

    def _encode_task_path(self, value: str | None) -> str:
        return self._encode_not_null_text(value, field_name="task_path")

    @staticmethod
    def _validate_json_path_key(key: str) -> None:
        """Validate a key used in Oracle JSON path expressions."""
        import re

        if not re.match(r"^[a-zA-Z0-9_\.\[\],\s\*]+$", key):
            raise ValueError(
                f"Illegal metadata key: {key}. "
                f"Keys must contain only alphanumeric characters, underscores, and dots "
                f"to prevent JSON path injection vulnerabilities."
            )

    @staticmethod
    def _quote_json_path_member(name: Any) -> str:
        """Render a member name as a quoted step of an Oracle JSON path.

        Nested filter keys are literal JSON member names, so any string is
        allowed (``display-name``, ``a b``, ``it's``). The name is written as
        a quoted step with ``"`` and ``\\`` escaped and control characters as
        ``\\uXXXX``, which keeps it a single step whatever it contains, and
        the single quote is doubled because the path is itself embedded in a
        SQL string literal. The name therefore cannot end the step, the path
        or the literal.
        """
        if not isinstance(name, str):
            raise ValueError(
                f"Metadata filter keys must be strings, got {type(name).__name__}."
            )
        escaped = []
        for char in name:
            if char == '"':
                escaped.append('\\"')
            elif char == "\\":
                escaped.append("\\\\")
            elif ord(char) < 0x20:
                escaped.append(f"\\u{ord(char):04x}")
            elif char == "'":
                escaped.append("''")
            else:
                escaped.append(char)
        return '"' + "".join(escaped) + '"'

    def _migrate_pending_sends(
        self,
        pending_sends: list[tuple[str, bytes]],
        checkpoint: dict[str, Any],
        channel_values: list[tuple[str, str, bytes]],
    ) -> None:
        if not pending_sends:
            return
        # add to values
        enc, blob = self.serde.dumps_typed(
            [self.serde.loads_typed((c, b)) for c, b in pending_sends],
        )
        channel_values.append((TASKS, enc, blob))
        # add to versions
        checkpoint["channel_versions"][TASKS] = (
            max(checkpoint["channel_versions"].values())
            if checkpoint["channel_versions"]
            else self.get_next_version(None, None)
        )

    def _load_blobs(self, blob_values: list[tuple[str, str, bytes]]) -> dict[str, Any]:
        if not blob_values:
            return {}
        return {
            k: self._load_typed_blob(t, v) for k, t, v in blob_values if t != "empty"
        }

    def _load_typed_blob(self, type_: str, blob: bytes | None) -> Any:
        if blob is None:
            blob = b""
        return self.serde.loads_typed((type_, blob))

    def _dump_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        values: dict[str, Any],
        versions: ChannelVersions,
    ) -> list[dict[str, Any]]:
        """Prepare blob data for database storage."""

        if not versions:
            return []

        return [
            {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "channel": k,
                "version": cast(str, ver),
                "type": (
                    self.serde.dumps_typed(values[k])[0] if k in values else "empty"
                ),
                "blob": (self.serde.dumps_typed(values[k])[1] if k in values else None),
            }
            for k, ver in versions.items()
        ]

    def _load_writes(
        self, writes: list[tuple[str, str, str, bytes]]
    ) -> list[tuple[str, str, Any]]:
        return (
            [
                (
                    tid,
                    channel,
                    self._load_typed_blob(t, v),
                )
                for tid, channel, t, v in writes
            ]
            if writes
            else []
        )

    def _dump_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        task_id: str,
        task_path: str,
        writes: Sequence[tuple[str, Any]],
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for idx, (channel, value) in enumerate(writes):
            # Always serialize the value, even if it's None
            type_str, blob_data = self.serde.dumps_typed(value)

            # Ensure blob is never None
            if blob_data is None:
                blob_data = b""  # type: ignore[unreachable]  # defensive: serde may return None

            result.append(
                {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                    "task_id": task_id,
                    "task_path": task_path,
                    "idx": WRITES_IDX_MAP.get(channel, int(idx)),
                    "channel": channel,
                    "type": type_str,
                    "blob": blob_data,
                }
            )
        return result

    def get_next_version(self, current: str | int | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    def _search_where_channels_pending_writes(
        self, config: RunnableConfig | None, use_checkpoint_id: bool = False
    ) -> tuple[str, list[Any]]:
        """Return WHERE clause predicates for alist() given config, filter, before."""
        wheres = []
        param_values = {}

        # construct predicate for config filter
        if config:
            wheres.append("thread_id = :thread_id ")
            param_values["thread_id"] = config["configurable"]["thread_id"]
            if "checkpoint_ns" in config["configurable"]:
                checkpoint_ns = self._encode_checkpoint_ns(
                    config["configurable"]["checkpoint_ns"]
                )
                wheres.append("checkpoint_ns = :checkpoint_ns")
                param_values["checkpoint_ns"] = checkpoint_ns

            if use_checkpoint_id:
                if checkpoint_id := get_checkpoint_id(config):
                    wheres.append("checkpoint_id = :checkpoint_id")
                    param_values["checkpoint_id"] = checkpoint_id

        return (
            "WHERE " + " AND ".join(wheres) if wheres else "",
            param_values,
        )

    def _search_where(
        self,
        config: RunnableConfig | None,
        filter: MetadataInput,
        before: RunnableConfig | None = None,
    ) -> tuple[str, list[Any]]:
        """Return WHERE clause predicates for alist() given config, filter, before."""
        wheres = []
        param_values = {}

        # construct predicate for config filter
        if config:
            wheres.append("thread_id = :thread_id ")
            param_values["thread_id"] = config["configurable"]["thread_id"]
            if "checkpoint_ns" in config["configurable"]:
                checkpoint_ns = self._encode_checkpoint_ns(
                    config["configurable"]["checkpoint_ns"]
                )
                wheres.append("checkpoint_ns = :checkpoint_ns")
                param_values["checkpoint_ns"] = checkpoint_ns

            if checkpoint_id := get_checkpoint_id(config):
                wheres.append("checkpoint_id = :checkpoint_id")
                param_values["checkpoint_id"] = checkpoint_id

        # construct predicate for metadata filter
        if filter:
            # Oracle JSON filtering. Dict values use recursive CONTAINMENT
            # semantics: the filter {"nested": {"b": {"c": True}}} matches
            # metadata {"nested": {"a": 1, "b": {"c": True}}}. Each dict is
            # flattened into per-leaf JSON-path predicates, matching the
            # LangGraph.js Oracle saver and PostgresSaver (`metadata @> filter`).
            # Lists also use containment (issue #296): the stored value must be
            # an array containing every filter element, regardless of order or
            # duplicates, with dict/array elements matched recursively.
            # Every dict level requires an object at its path, and None
            # matches an explicit JSON null only, never a missing member.
            filter_conditions = []
            param_counter = 0

            def _next_param() -> str:
                nonlocal param_counter
                name = f"filter_key_{param_counter}"
                param_counter += 1
                return name

            def _bound_path_variable(value: Any, passing: list[str]) -> str:
                """Bind a value for use as a JSON path variable ($NAME)."""
                param_name = _next_param()
                variable = param_name.upper()
                passing.append(f':{param_name} AS "{variable}"')
                param_values[param_name] = value
                return f"${variable}"

            def _json_path(segments: tuple[str, ...]) -> str:
                """Render a JSON path whose member names are quoted literals.

                ``("user", "a.b")`` becomes ``$."user"."a.b"`` so a filter key
                containing a dot addresses a member literally named ``a.b``,
                matching the LangGraph.js Oracle saver and PostgresSaver rather
                than being reinterpreted as a nested ``a`` -> ``b`` path.
                """
                return "$" + "".join(
                    f".{self._quote_json_path_member(segment)}" for segment in segments
                )

            def _member_subject(segments: tuple[str, ...]) -> str:
                """Render ``segments`` as a member of the root filter item ``@``.

                ``("user", "a.b")`` becomes ``@."user"."a.b"``, the subject form
                the LangGraph.js Oracle saver uses inside ``$?(...)``.
                """
                return "@" + "".join(
                    f".{self._quote_json_path_member(segment)}" for segment in segments
                )

            def _add_root_predicate(
                predicate: str, passing: list[str] | None = None
            ) -> None:
                """Append a JSON-path filter evaluated against the whole document.

                Only our own literals and quoted member names reach the path
                text; string and numeric values arrive through ``passing``.
                """
                passing_sql = f" PASSING {', '.join(passing)}" if passing else ""
                filter_conditions.append(
                    f"JSON_EXISTS(metadata, '$?({predicate})'{passing_sql})"
                )

            def _is_object_predicate(subject: str) -> str:
                return " && ".join(
                    f'!({subject}.type() == "{scalar}")'
                    for scalar in ("array", "string", "number", "boolean", "null")
                )

            def _element_predicate(subject: str, value: Any, passing: list[str]) -> str:
                """JSON-path predicate matching one array element by containment.

                Mirrors the LangGraph.js Oracle saver's filter compiler so both
                languages match the same rows: scalars compare by type and
                value, dicts by recursive containment, arrays by nested
                containment. String and numeric values are bound through the
                PASSING clause; only our own literals reach the path text.
                """
                if value is None:
                    return f'{subject}.type() == "null" && {subject} == null'
                if isinstance(value, bool):
                    literal = "true" if value else "false"
                    return f'{subject}.type() == "boolean" && {subject} == {literal}'
                if isinstance(value, (int, float)):
                    if isinstance(value, float) and not math.isfinite(value):
                        raise ValueError(
                            "Metadata filter numbers inside lists must be finite."
                        )
                    variable = _bound_path_variable(value, passing)
                    return f'{subject}.type() == "number" && {subject} == {variable}'
                if isinstance(value, str):
                    if value == "":
                        return f'{subject}.type() == "string" && {subject} == ""'
                    variable = _bound_path_variable(value, passing)
                    return f'{subject}.type() == "string" && {subject} == {variable}'
                if isinstance(value, list):
                    predicates = [f'{subject}.type() == "array"']
                    predicates.extend(
                        f"exists({subject}[*]?"
                        f"({_element_predicate('@', item, passing)}))"
                        for item in value
                    )
                    return " && ".join(predicates)
                if isinstance(value, dict):
                    predicates = [] if subject == "@" else [f"exists({subject})"]
                    predicates.append(_is_object_predicate(subject))
                    for sub_key, sub_value in value.items():
                        # SECURITY: member names become part of the JSON path
                        # expression. They are literal names, so they are
                        # written as quoted, escaped steps rather than
                        # restricted to a character set.
                        member = self._quote_json_path_member(sub_key)
                        predicates.append(
                            _element_predicate(
                                f"{subject}.{member}", sub_value, passing
                            )
                        )
                    return " && ".join(predicates)
                raise ValueError(
                    "Metadata filter list elements must be JSON values, got "
                    f"{type(value).__name__}."
                )

            def _add_leaf_condition(segments: tuple[str, ...], value: Any) -> None:
                """Append a predicate comparing one JSON path to a leaf value."""
                path = _json_path(segments)
                if (
                    len(segments) > 1
                    and value is not None
                    and isinstance(value, (bool, int, float, str))
                ):
                    # A scalar inside a dict filter compares by JSON type and
                    # value, exactly like a scalar inside a list filter, so
                    # {"user": {"active": True}} does not match the string
                    # "true" and {"user": {"n": 1}} does not match "1".
                    # ``JSON_VALUE`` returns text and cannot tell them apart.
                    if isinstance(value, float) and not math.isfinite(value):
                        raise ValueError("Metadata filter numbers must be finite.")
                    scalar_passing: list[str] = []
                    _add_root_predicate(
                        _element_predicate(
                            _member_subject(segments), value, scalar_passing
                        ),
                        scalar_passing,
                    )
                    return
                if value is None:
                    # Match an explicit JSON null only. ``JSON_VALUE(...) IS
                    # NULL`` is also true for a missing member and for
                    # containers, so use the typed predicate of the
                    # LangGraph.js Oracle saver instead.
                    _add_root_predicate(
                        _element_predicate(_member_subject(segments), None, [])
                    )
                elif isinstance(value, bool):
                    # Oracle has issues with boolean parameter binding, so use
                    # literal comparison.
                    # NOTE: Must check bool BEFORE int/float since bool is a
                    # subclass of int
                    bool_str = "true" if value else "false"
                    filter_conditions.append(
                        f"JSON_VALUE(metadata, '{path}') = '{bool_str}'"
                    )
                elif isinstance(value, (int, float)):
                    if isinstance(value, float) and not math.isfinite(value):
                        raise ValueError("Metadata filter numbers must be finite.")
                    # For numeric values, use JSON_VALUE with RETURNING NUMBER
                    # for proper type comparison
                    param_name = _next_param()
                    filter_conditions.append(
                        f"JSON_VALUE(metadata, '{path}' RETURNING NUMBER) = :{param_name}"
                    )
                    param_values[param_name] = value
                elif isinstance(value, list):
                    # Containment: the stored value must be an array holding
                    # every filter element somewhere (order-insensitive),
                    # matching the LangGraph.js Oracle saver and PostgresSaver.
                    filter_conditions.append(
                        f"JSON_EXISTS(metadata, '{path}?(@.type() == \"array\")')"
                    )
                    for element in value:
                        passing: list[str] = []
                        predicate = _element_predicate("@", element, passing)
                        passing_sql = (
                            f" PASSING {', '.join(passing)}" if passing else ""
                        )
                        filter_conditions.append(
                            f"JSON_EXISTS(metadata, "
                            f"'{path}[*]?({predicate})'{passing_sql})"
                        )
                elif isinstance(value, str) and value == "":
                    # Oracle binds an empty string as SQL NULL, so
                    # ``JSON_VALUE(...) = :bind`` can never be true for "".
                    # Compare against the JSON string literal "" inside a path
                    # filter instead (as _element_predicate does for list
                    # elements), which also keeps "" distinct from JSON null
                    # and from an absent member.
                    filter_conditions.append(
                        f"JSON_EXISTS(metadata, "
                        f'\'{path}?(@.type() == "string" && @ == "")\')'
                    )
                else:
                    # For string values, use direct comparison
                    param_name = _next_param()
                    filter_conditions.append(
                        f"JSON_VALUE(metadata, '{path}') = :{param_name}"
                    )
                    param_values[param_name] = value

            def _expand_filter(segments: tuple[str, ...], value: Any) -> None:
                """Flatten dict filters into per-path containment predicates."""
                if isinstance(value, dict):
                    # Every dict level requires an object at its path: the
                    # member exists and is not an array, string, number,
                    # boolean or null. This is the guard the LangGraph.js
                    # Oracle saver emits for each object, and it stops Oracle's
                    # lax mode from unwrapping an array-valued parent so that
                    # {"user": {"x": 1}} cannot match {"user": [{"x": 1}]}.
                    # For {} the guard is the whole predicate.
                    _add_root_predicate(
                        _element_predicate(_member_subject(segments), {}, [])
                    )
                    for sub_key, sub_value in value.items():
                        # SECURITY: nested keys become part of the JSON path
                        # expression. They are literal member names, written
                        # as quoted, escaped steps by _json_path and
                        # _member_subject, so any string is safe here.
                        _expand_filter((*segments, sub_key), sub_value)
                    return
                _add_leaf_condition(segments, value)

            for key, value in filter.items():
                # SECURITY: Validate key to prevent JSON path injection attacks
                self._validate_json_path_key(key)
                _expand_filter((key,), value)

            if len(filter_conditions) > 0:
                wheres.append("(" + " AND ".join(filter_conditions) + ")")

        # construct predicate for `before`
        if before is not None:
            wheres.append("checkpoint_id < :before_checkpoint_id")
            param_values["before_checkpoint_id"] = get_checkpoint_id(before)

        return (
            "WHERE " + " AND ".join(wheres) if wheres else "",
            param_values,
        )

    def _get_channel_values(self, all_channel_values, all_values):
        channel_values_dict: dict[tuple[Any, Any], dict[tuple[Any, Any], Any]] = {}

        for (
            thread_id,
            checkpoint_ns,
            channel,
            version,
            type,
            blob,
        ) in all_channel_values:
            if (thread_id, checkpoint_ns) not in channel_values_dict:
                channel_values_dict[(thread_id, checkpoint_ns)] = {}
            channel_values_dict[(thread_id, checkpoint_ns)][(channel, version)] = (
                channel,
                type,
                blob,
            )

        channel_values: list[list[Any] | None] = []

        # For all checkpoints filtered
        for v in all_values:
            thread_id = v["thread_id"]
            checkpoint_ns = v["checkpoint_ns"]
            checkpoint = v.get("checkpoint", {})
            channel_versions = checkpoint.get("channel_versions", {})

            checkpoint_channel_values = []

            # Channel values from the blob table
            _values_dict = channel_values_dict.get((thread_id, checkpoint_ns), {})

            for channel, version in _values_dict:
                # Versions are stored as VARCHAR in checkpoint_blobs but kept in
                # their native JSON type in checkpoints.channel_versions. Savers
                # that assign numeric versions (LangGraph.js's default) would
                # otherwise never match their own blobs, so compare as text.
                if (channel in channel_versions) and (
                    str(channel_versions[channel]) == str(version)
                ):
                    checkpoint_channel_values.append(_values_dict[(channel, version)])

            if len(checkpoint_channel_values) == 0:
                channel_values.append(None)
            else:
                channel_values.append(checkpoint_channel_values)

        return channel_values

    def _get_pending_writes(self, res, values):
        pending_writes_dict: dict[Any, Any] = {}

        for (
            thread_id,
            checkpoint_ns,
            checkpoint_id,
            task_id,
            channel,
            type,
            blob,
        ) in res:
            if (thread_id, checkpoint_ns, checkpoint_id) not in pending_writes_dict:
                pending_writes_dict[(thread_id, checkpoint_ns, checkpoint_id)] = []

            pending_writes_dict[(thread_id, checkpoint_ns, checkpoint_id)].append(
                (task_id, channel, type, blob)
            )

        pending_writes = []

        for v in values:
            thread_id = v["thread_id"]
            checkpoint_ns = v["checkpoint_ns"]
            checkpoint_id = v["checkpoint_id"]

            checkpoint_pending_writes = pending_writes_dict.get(
                (thread_id, checkpoint_ns, checkpoint_id), None
            )

            pending_writes.append(checkpoint_pending_writes)

        return pending_writes

    def output_type_handler(self, cursor, metadata):
        if metadata.type_code is oracledb.DB_TYPE_CLOB:
            return cursor.var(oracledb.DB_TYPE_LONG, arraysize=cursor.arraysize)
        if metadata.type_code is oracledb.DB_TYPE_BLOB:
            return cursor.var(oracledb.DB_TYPE_LONG_RAW, arraysize=cursor.arraysize)
        if metadata.type_code is oracledb.DB_TYPE_NCLOB:
            return cursor.var(
                oracledb.DB_TYPE_LONG_NVARCHAR, arraysize=cursor.arraysize
            )

    @staticmethod
    def _coerce_decimals(obj: Any) -> Any:
        """Recursively convert ``decimal.Decimal`` values to ``int``/``float``.

        Oracle's native JSON type deserializes every number as ``Decimal`` to
        preserve precision, but LangGraph expects plain ``int`` in several
        places (notably ``metadata["step"]``, which flows into
        ``uuid6(clock_seq=step)`` — that function does a bitwise AND and
        blows up on a ``Decimal``). We apply this on every dict loaded from a
        JSON column so callers see normal Python numerics.
        """
        if isinstance(obj, Decimal):
            return int(obj) if obj == obj.to_integral_value() else float(obj)
        if isinstance(obj, dict):
            return {k: BaseOracleSaver._coerce_decimals(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [BaseOracleSaver._coerce_decimals(v) for v in obj]
        return obj

    def _should_use_blob(self, value: Any, size_threshold_mb: float = 5.0) -> bool:
        """
        Decide if a channel value should go to blob storage.
        """
        # Always keep primitives in JSON (current behavior)
        if value is None or isinstance(value, (str, int, float, bool)):
            return False

        # For complex objects, check serialized size
        try:
            # Serialize to JSON to estimate size
            serialized = json.dumps(value)
            size_bytes = len(serialized)
            size_mb = size_bytes / (1024 * 1024)

            # Use blob if larger than threshold
            return size_mb > size_threshold_mb

        except TypeError:
            # If can't serialize to JSON (custom objects, etc.), use blob
            return True
