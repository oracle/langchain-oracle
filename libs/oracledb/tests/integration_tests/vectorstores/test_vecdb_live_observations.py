# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Opt-in live contracts and diagnostic probes for disposable environments."""

import inspect
import json
import math
import os
import re
import time
from decimal import Decimal

import oracledb
import pytest
from langchain_core.outputs import Generation

from langchain_oracledb import OracleVS
from langchain_oracledb.cache import OracleSemanticCache, _cache_entry_id
from langchain_oracledb.document_compressors import OracleReranker
from langchain_oracledb.embeddings import OracleEmbeddings
from langchain_oracledb.vectorstores._vecdb_adapter import as_dict, rows, storage_id
from langchain_oracledb.vectorstores.oraclevs import create_index
from langchain_oracledb.vectorstores.utils import DistanceStrategy

from . import test_managed_embeddings as _managed_cases
from ._backend_fixtures import async_backend_store, backend_store
from ._observations import Observation
from .test_backend_contract import ContractEmbeddings
from .test_rest_cache_clear_contract import _seed

managed_model = _managed_cases.managed_model

pytestmark = pytest.mark.skipif(
    os.environ.get("ORACLE_VECDB_RUN_OBSERVATIONS") != "1",
    reason="Set ORACLE_VECDB_RUN_OBSERVATIONS=1 to run against disposable fixtures",
)


@pytest.fixture
def observation(request, record_property):
    directory = os.environ.get(
        "ORACLE_VECDB_OBSERVATION_DIR", ".pytest_cache/vecdb-observations"
    )
    journal = Observation(request.node.nodeid, directory, record_property)
    journal.strict = True
    journal.emit("case_purpose", request.function.__doc__ or "")
    yield journal
    journal.incomplete()


def finish(observation):
    observation.finish(checked=observation.strict)
    if observation.strict:
        return
    pytest.skip(
        "OBSERVED; functional assertions pending live review: " + str(observation.path)
    )


def capture_provider(observation, store):
    transport = getattr(getattr(store, "_vecdb", None), "transport", None)
    observation.emit(
        "provider_profile",
        {
            "backend": store.backend,
            "table": store.table_name,
            "database_version_from_transport": getattr(transport, "version", None),
            "database_version_from_connection": getattr(store.client, "version", None),
        },
    )


def rest_inventory(client, name):
    """Independent quiescent enumeration, not the cache's overlapping scanner."""
    result = []
    for offset in range(0, 100000, 100):
        page = rows(
            client.list_vectors(table_name=name, limit=100, offset=offset), "vectors"
        )
        result.extend(page)
        if len(page) < 100:
            return result
    raise RuntimeError("Observation inventory exceeded the 100000-row safety bound")


def cache_seed(cache, count):
    targets = [(f"oracle prompt {i}", "target") for i in range(count)]
    pairs = [*targets, ("oracle sentinel", "other")]
    _seed(cache, pairs)
    return pairs


def physical_ids(inventory):
    ids = {row["id"] for row in inventory}
    assert len(ids) == len(inventory)
    return ids


@pytest.mark.parametrize("count", [0, 1, 99, 100, 101, 199, 200, 201, 305])
@pytest.mark.parametrize("mode", ["all", "exact", "prompt", "model", "no-match"])
def test_rest_cache_clear_boundaries_observation(
    oracle_backend, observation, monkeypatch, count, mode
):
    """RC-01/02/03: compare physical IDs, not semantic lookup, after live clear."""
    if oracle_backend != "rest":
        pytest.skip("REST cache profile")
    with backend_store("rest", ContractEmbeddings()) as store:
        capture_provider(observation, store)
        cache = OracleSemanticCache(
            store.client, ContractEmbeddings(), store.table_name
        )
        pairs = cache_seed(cache, count)
        filters = {
            "all": {},
            "exact": {"prompt": "oracle prompt 0", "llm_string": "target"},
            "prompt": {"prompt": "oracle prompt 0"},
            "model": {"llm_string": "target"},
            "no-match": {"prompt": "absent"},
        }[mode]
        before = observation.step(
            "physical_inventory_before",
            lambda: rest_inventory(store.client, store._vecdb.name),
        )
        observation.emit(
            "inputs",
            {
                "target_count": count,
                "filters": filters,
                "exact_physical_id": storage_id(
                    _cache_entry_id("oracle prompt 0", "target")
                ),
            },
        )
        delete = store.client.delete_vectors
        batches = []

        def record_delete(**kwargs):
            batches.append(list(kwargs["ids"]))
            return delete(**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(store.client, "delete_vectors", record_delete)
            observation.step("clear_result", lambda: cache.clear(**filters))
        after = observation.step(
            "physical_inventory_after",
            lambda: rest_inventory(store.client, store._vecdb.name),
        )
        expected = {storage_id(_cache_entry_id(*pair)) for pair in pairs}
        survivors = {
            storage_id(_cache_entry_id(prompt, model))
            for prompt, model in pairs
            if prompt != filters.get("prompt", prompt)
            or model != filters.get("llm_string", model)
        }
        assert physical_ids(before) == expected
        assert physical_ids(after) == survivors
        assert all(0 < len(batch) <= 100 for batch in batches)
        deleted = [id_ for batch in batches for id_ in batch]
        assert len(deleted) == len(set(deleted))
        assert set(deleted) == expected - survivors
        cache.update("reused prompt", "target", [Generation(text="new answer")])
        assert physical_ids(rest_inventory(store.client, store._vecdb.name)) == (
            survivors | {storage_id(_cache_entry_id("reused prompt", "target"))}
        )
    finish(observation)


@pytest.mark.parametrize(
    "after_mutation", [False, True], ids=["before-server-delete", "lost-response"]
)
def test_rest_cache_partial_delete_and_retry_observation(
    oracle_backend, observation, monkeypatch, after_mutation
):
    """RC-05/06: deterministic client fault with actual live server mutations."""
    if oracle_backend != "rest":
        pytest.skip("REST cache profile")
    with backend_store("rest", ContractEmbeddings()) as store:
        capture_provider(observation, store)
        cache = OracleSemanticCache(
            store.client, ContractEmbeddings(), store.table_name
        )
        pairs = cache_seed(cache, 305)
        before = observation.step(
            "before", lambda: rest_inventory(store.client, store._vecdb.name)
        )
        delete = store.client.delete_vectors
        batches = []

        def faulty(**kwargs):
            batches.append(list(kwargs["ids"]))
            if len(batches) == 2:
                if after_mutation:
                    delete(**kwargs)
                raise TimeoutError("Injected observation-only lost acknowledgement")
            return delete(**kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(store.client, "delete_vectors", faulty)
            with pytest.raises(TimeoutError, match="lost acknowledgement"):
                cache.clear(llm_string="target")
        observation.emit("attempted_batches", batches)
        after_fault = observation.step(
            "after_fault", lambda: rest_inventory(store.client, store._vecdb.name)
        )
        observation.step("retry_clear", lambda: cache.clear(llm_string="target"))
        after_retry = observation.step(
            "after_retry", lambda: rest_inventory(store.client, store._vecdb.name)
        )
        sentinel = storage_id(_cache_entry_id("oracle sentinel", "other"))
        expected = {storage_id(_cache_entry_id(*pair)) for pair in pairs}
        assert physical_ids(before) == expected
        assert [len(batch) for batch in batches] == [100, 100]
        applied = set(batches[0]) | (set(batches[1]) if after_mutation else set())
        assert sentinel not in applied
        assert physical_ids(after_fault) == expected - applied
        assert physical_ids(after_retry) == {sentinel}
    finish(observation)


@pytest.mark.parametrize("interleaving", ["during_scan", "before_delete"])
def test_rest_cache_concurrent_update_diagnostic(
    oracle_backend, observation, monkeypatch, interleaving
):
    """RC-08/09: record coordinated writers during an offset scan or delete."""
    observation.strict = False
    if oracle_backend != "rest":
        pytest.skip("REST cache profile")
    with backend_store("rest", ContractEmbeddings()) as store:
        capture_provider(observation, store)
        cache = OracleSemanticCache(
            store.client, ContractEmbeddings(), store.table_name
        )
        cache_seed(cache, 201)
        method = "list_vectors" if interleaving == "during_scan" else "delete_vectors"
        original = getattr(store.client, method)
        injected = False

        def update_during_clear(**kwargs):
            nonlocal injected
            should_inject = method == "delete_vectors" or kwargs.get("offset", 0) > 0
            if should_inject and not injected:
                injected = True
                cache.update(
                    "oracle prompt 0", "target", [Generation(text="new generation")]
                )
                if method == "list_vectors":
                    cache.update(
                        "oracle inserted behind cursor",
                        "target",
                        [Generation(text="new entry")],
                    )
            return original(**kwargs)

        observation.step(
            "before", lambda: rest_inventory(store.client, store._vecdb.name)
        )
        with monkeypatch.context() as patch:
            patch.setattr(store.client, method, update_during_clear)
            observation.step(
                "clear_with_coordinated_writer",
                lambda: cache.clear(llm_string="target"),
            )
        observation.emit("writer_was_injected", injected)
        after = observation.step(
            "after", lambda: rest_inventory(store.client, store._vecdb.name)
        )
        assert injected
        assert storage_id(_cache_entry_id("oracle sentinel", "other")) in physical_ids(
            after
        )
    finish(observation)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "metric",
    [
        DistanceStrategy.EUCLIDEAN_DISTANCE,
        DistanceStrategy.COSINE,
        DistanceStrategy.DOT_PRODUCT,
    ],
)
@pytest.mark.asyncio
async def test_provider_crud_filter_scores_and_ids_observation(
    oracle_backend, observation, asynchronous, metric
):
    """NV-01/02/03/13: exact public IDs, duplicate updates, ranking and precision."""
    embeddings = ContractEmbeddings()
    ids = ["same-text-a", "same-text-b", "文档-" + "id" * 80]
    texts = ["oracle first", "oracle first", "garden third"]
    metadata = [
        {"tenant": "a", "nested": {"rank": 1}, "array": [1, None, True]},
        {"tenant": "b", "nested": {"rank": 2}, "nullable": None},
        {"tenant": "a", "nested": {"rank": 3}},
    ]

    async def run(store):
        observation.emit(
            "profile",
            {
                "backend": store.backend,
                "table": store.table_name,
                "metric": metric.value,
                "asynchronous": asynchronous,
            },
        )
        observation.emit(
            "independent_reference",
            {
                "query_vector": [1.0, 0.0, 0.0],
                "stored_vectors": embeddings.embed_documents(texts),
                "euclidean_distances": [
                    math.dist([1.0, 0.0, 0.0], v)
                    for v in embeddings.embed_documents(texts)
                ],
                "cosine_distances": [0.0, 0.0, 1.0],
                "dot_distances": [-1.0, -1.0, 0.0],
            },
        )

        def method(name):
            return getattr(store, ("a" if asynchronous else "") + name)

        async def call(name, *args, **kwargs):
            result = method(name)(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result

        def documents_by_id(docs):
            keyed = {doc.id: (doc.page_content, doc.metadata) for doc in docs}
            assert len(keyed) == len(docs)
            return keyed

        expected = dict(zip(ids, zip(texts, metadata)))
        assert (
            await observation.astep(
                "insert", lambda: call("add_texts", texts, metadata, ids=ids)
            )
            == ids
        )
        docs = await observation.astep(
            "get_ids", lambda: call("get_by_ids", [*ids, "absent"])
        )
        assert documents_by_id(docs) == expected
        hits = await observation.astep(
            "rank_with_vectors",
            lambda: call(
                "similarity_search_by_vector_returning_embeddings", [1.0, 0.0, 0.0], k=3
            ),
        )
        expected_scores = {
            DistanceStrategy.EUCLIDEAN_DISTANCE: [0.0, 0.0, math.sqrt(2)],
            DistanceStrategy.COSINE: [0.0, 0.0, 1.0],
            DistanceStrategy.DOT_PRODUCT: [-1.0, -1.0, 0.0],
        }[metric]
        scores = dict(zip(ids, expected_scores))
        vectors = dict(zip(ids, ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])))
        assert documents_by_id([doc for doc, _, _ in hits]) == expected
        assert [score for _, score, _ in hits] == pytest.approx(expected_scores)
        for doc, score, vector in hits:
            assert score == pytest.approx(scores[doc.id])
            assert list(vector) == pytest.approx(vectors[doc.id])

        for predicate, matching_ids in [
            ({"tenant": "b"}, [ids[1]]),
            ({"nested.rank": {"$gte": 2}}, [ids[1]]),
            ({"nullable": {"$exists": True}}, [ids[1]]),
            ({"array": {"$eq": [1, None, True]}}, [ids[0]]),
            ({"tenant": {"$instr": "a", "$hasSubstring": "b"}}, []),
        ]:
            if oracle_backend == "rest" and not matching_ids:
                with pytest.raises(ValueError, match="(?i)filter|substring"):
                    await call("similarity_search", "oracle", k=1, filter=predicate)
                continue
            result = await observation.astep(
                "filter:" + repr(predicate),
                lambda: call("similarity_search", "oracle", k=1, filter=predicate),
            )
            assert [doc.id for doc in result] == matching_ids
            assert documents_by_id(result) == {
                id_: expected[id_] for id_ in matching_ids
            }
        mmr = await observation.astep(
            "mmr",
            lambda: call("max_marginal_relevance_search", "oracle", k=2, fetch_k=3),
        )
        assert documents_by_id(mmr) == {id_: expected[id_] for id_ in ids[:2]}

        assert await observation.astep(
            "duplicate_upsert",
            lambda: call(
                "add_texts", ["garden replacement"], [{"version": 2}], ids=[ids[0]]
            ),
        ) == [ids[0]]
        expected[ids[0]] = ("garden replacement", {"version": 2})
        assert documents_by_id(await call("get_by_ids", ids)) == expected
        hits = await call(
            "similarity_search_by_vector_returning_embeddings", [0.0, 1.0, 0.0], k=3
        )
        assert len(hits) == 3
        assert list(next(vector for doc, _, vector in hits if doc.id == ids[0])) == [
            0.0,
            1.0,
            0.0,
        ]

        previous = None
        for value in [
            Decimal("0.25"),
            Decimal("0.123456789012345678901"),
            2**65,
            Decimal("NaN"),
        ]:

            async def write_number():
                return await call(
                    "add_texts",
                    ["oracle numeric"],
                    [{"nested": {"number": value}}],
                    ids=["numeric"],
                )

            if str(value) == "NaN" or (
                oracle_backend == "rest" and value == Decimal("0.123456789012345678901")
            ):
                error = RuntimeError if oracle_backend.startswith("sql") else ValueError
                if error is RuntimeError:
                    with pytest.raises(RuntimeError) as caught:
                        await write_number()
                    cause = caught.value.__cause__
                    assert isinstance(cause, oracledb.DatabaseError)
                    assert cause.args[0].full_code == "DPY-4004"
                else:
                    with pytest.raises(ValueError, match="(?i)decimal|json|precision"):
                        await write_number()
            else:
                assert await observation.astep(
                    "numeric_write:" + str(value), write_number
                ) == ["numeric"]
                previous = value
            docs = await observation.astep(
                "numeric_readback:" + str(value),
                lambda: call("get_by_ids", ["numeric"]),
            )
            assert documents_by_id(docs) == {
                "numeric": ("oracle numeric", {"nested": {"number": previous}})
            }

        reserved_keys = ["__orcl_internal_doc_id"]
        if not oracle_backend.startswith("sql"):
            reserved_keys.append("__orcl_internal_content")
        for key in reserved_keys:
            with pytest.raises(ValueError, match="(?i)reserved"):
                await call(
                    "add_texts",
                    ["oracle valid", "oracle invalid"],
                    [{}, {key: "reserved"}],
                    ids=["atomic-valid", "atomic-invalid"],
                )
            assert await call("get_by_ids", ["atomic-valid", "atomic-invalid"]) == []

        await observation.astep("delete", lambda: call("delete", [ids[1]]))
        del expected[ids[1]]
        assert documents_by_id(await call("get_by_ids", ids)) == expected

    if asynchronous:
        async with async_backend_store(
            oracle_backend, embeddings, distance_strategy=metric
        ) as store:
            capture_provider(observation, store)
            await run(store)
    else:
        with backend_store(
            oracle_backend, embeddings, distance_strategy=metric
        ) as store:
            capture_provider(observation, store)
            await run(store)
    finish(observation)


def test_managed_embeddings_reopen_observation(
    oracle_backend, managed_model, observation
):
    """NV-05/06: record independent reference embeddings, upsert and reopen."""
    texts = ["Oracle backup and recovery", "Growing a sunny garden"]
    reference = observation.step(
        "independent_embedding_reference", lambda: managed_model.embed_documents(texts)
    )
    with backend_store(oracle_backend, managed_model) as store:
        capture_provider(observation, store)
        assert observation.emit(
            "managed_ingestion_selected", store._vecdb.managed_embeddings
        )
        assert reference[0] != pytest.approx(reference[1])
        for text, vector in zip(texts, reference):
            assert observation.step(
                "upsert:" + text, lambda: store.add_texts([text], ids=["same"])
            ) == ["same"]
            hits = observation.step(
                "stored_vectors",
                lambda: store.similarity_search_by_vector_returning_embeddings(
                    vector, k=2
                ),
            )
            [(doc, score, stored)] = hits
            assert (doc.id, doc.page_content) == ("same", text)
            assert score == pytest.approx(0, abs=1e-5)
            assert list(stored) == pytest.approx(vector, rel=1e-5, abs=1e-6)
        reopened = OracleVS(
            store.client,
            managed_model,
            store.table_name,
            backend="vecdb",
            mutate_on_duplicate=True,
        )
        docs = observation.step(
            "reopened_documents", lambda: reopened.get_by_ids(["same"])
        )
        assert [(doc.id, doc.page_content) for doc in docs] == [("same", texts[-1])]
        wrong_model = OracleEmbeddings(
            conn=store.client,
            params={"provider": "database", "model": "LC_WRONG_MODEL"},
        )
        with pytest.raises(ValueError, match="embedding configuration does not match"):
            OracleVS(
                store.client,
                wrong_model,
                store.table_name,
                backend="vecdb",
                mutate_on_duplicate=True,
            )
        assert reopened.get_by_ids(["same"]) == docs
    finish(observation)


def test_managed_byov_reopen_diagnostic(oracle_backend, managed_model, observation):
    """Record BYOV reopen behavior without writing with a mismatched model."""
    observation.strict = False
    with backend_store(oracle_backend, managed_model) as store:
        capture_provider(observation, store)
        original = "Oracle backup and recovery"
        assert store.add_texts([original], ids=["same"]) == ["same"]
        observation.step(
            "reopen_with_byov",
            lambda: OracleVS(
                store.client,
                ContractEmbeddings(),
                store.table_name,
                backend="vecdb",
                mutate_on_duplicate=True,
            ),
        )
        docs = observation.step("after_reopen", lambda: store.get_by_ids(["same"]))
        assert [(doc.id, doc.page_content) for doc in docs] == [("same", original)]
    finish(observation)


@pytest.mark.parametrize("kind", ["HNSW", "IVF"])
def test_index_settings_and_readiness_observation(oracle_backend, observation, kind):
    """NV-07/08: distinguish submission from effective settings/readiness."""
    if oracle_backend.startswith("sql"):
        pytest.skip("VecDB index profile")
    with backend_store(oracle_backend, ContractEmbeddings()) as store:
        capture_provider(observation, store)
        observation.step("seed", lambda: store.add_texts(["oracle index"], ids=["one"]))
        params = {"idx_type": kind, "accuracy": 85}
        params.update(
            {"neighbors": 16, "efConstruction": 100}
            if kind == "HNSW"
            else {"neighbor_part": 8}
        )
        observation.emit("requested_settings", params)
        submission = observation.step(
            "create_index", lambda: create_index(store.client, store, params)
        )
        if oracle_backend == "rest":
            assert submission["job_name"]
            observation.emit("submitted_job", submission["job_name"])
        else:
            assert submission["message"]
        for _ in range(30):
            status = observation.step("readiness", store.describe_vecdb_index)
            if status["ready"] is True:
                break
            time.sleep(1)
        assert status["ready"] is True
        description = observation.step(
            "describe_table",
            lambda: as_dict(
                store._vecdb.transport.call(
                    "describe_vector_table", name=store._vecdb.name
                )
            ),
        )
        options = description["index_params"]
        if isinstance(options, str):
            options = json.loads(options)
        vector = options.get("vector_index_params", options)
        organization = "INMEMORY GRAPH" if kind == "HNSW" else "PARTITIONS"
        assert vector["organization"] == organization
        assert vector["distance_metric"] == "EUCLIDEAN"
        assert vector["accuracy"] == 85
        settings = (
            {"neighbors": 16, "efConstruction": 100}
            if kind == "HNSW"
            else {"partitions": 8}
        )
        for key, value in settings.items():
            assert vector["advanced_params"][key] == value
        assert (
            observation.step(
                "ensure_existing_index", lambda: create_index(store.client, store, {})
            )
            is None
        )
        assert (
            observation.step("readiness_after_ensure", store.describe_vecdb_index)
            == status
        )
        assert [doc.id for doc in store.get_by_ids(["one"])] == ["one"]
    finish(observation)


@pytest.mark.parametrize("byte_length", [32766, 32767, 32768, 65537])
def test_sql_utf8_boundary_and_repeated_upsert_observation(
    oracle_backend, observation, byte_length
):
    """RG-03: exact bytes, repeated MERGE and content after cursor release."""
    if not oracle_backend.startswith("sql"):
        pytest.skip("SQL compatibility profile")
    text = "界" * ((byte_length - 1) // 3) + "x" * ((byte_length - 1) % 3 + 1)
    with backend_store(oracle_backend, ContractEmbeddings()) as store:
        capture_provider(observation, store)
        observation.emit(
            "boundary",
            {
                "requested_utf8_bytes": byte_length,
                "actual_utf8_bytes": len(text.encode()),
                "text": text,
            },
        )
        assert len(text.encode("utf-8")) == byte_length
        for value in [text, text[:-1] + "z", text]:
            inserted = observation.step(
                "upsert", lambda value=value: store.add_texts([value], ids=["boundary"])
            )
            docs = observation.step("readback", lambda: store.get_by_ids(["boundary"]))
            assert inserted == ["boundary"]
            assert [(doc.id, doc.page_content) for doc in docs] == [("boundary", value)]
            assert len(docs[0].page_content.encode("utf-8")) == byte_length
    finish(observation)


def test_reranker_duplicate_text_and_ties_observation(oracle_backend, observation):
    """NV-15: retain public IDs/metadata when candidate text is duplicated."""
    from langchain_core.documents import Document

    model = os.environ.get(
        "ORACLE_REST_RERANK_MODEL"
        if oracle_backend == "rest"
        else "ORACLE_RERANK_MODEL"
    )
    if not model:
        pytest.skip("Configure an existing rerank model for this profile")
    docs = [
        Document(id="a", page_content="Oracle backup", metadata={"rank": 1}),
        Document(id="b", page_content="Oracle backup", metadata={"rank": 2}),
        Document(id="c", page_content="Garden flowers", metadata={"rank": 3}),
    ]
    with backend_store(oracle_backend, ContractEmbeddings()) as store:
        capture_provider(observation, store)
        reranker = OracleReranker(
            conn=store.client, params={"provider": "database", "model": model}, top_n=2
        )
        observation.emit("input_documents", docs)
        ranked = observation.step(
            "reranked", lambda: reranker.compress_documents(docs, "database recovery")
        )
        assert len(ranked) == 2
        assert len({doc.id for doc in ranked}) == 2
        originals = {doc.id: doc for doc in docs}
        assert all(doc == originals[doc.id] for doc in ranked)
        full = OracleReranker(conn=store.client, params=reranker.params, top_n=3)
        complete = full.compress_documents(docs, "database recovery")
        assert {doc.id for doc in complete} == set(originals)
        assert list(ranked) == list(complete[:2])
        order = [doc.id for doc in complete]
        assert order.index("a") < order.index("b")  # Identical candidate text ties.
    finish(observation)


def test_native_text_hybrid_conversion_and_rest_rejection_observation(
    oracle_backend, managed_model, observation
):
    """NV-14/RG-06: index conversion, physical name and SQL hit-score mapping."""
    from langchain_oracledb.retrievers.hybrid_search import (
        OracleHybridSearchRetriever,
        create_hybrid_index,
    )
    from langchain_oracledb.retrievers.text_search import (
        OracleTextSearchRetriever,
        create_text_index,
    )
    from langchain_oracledb.vectorstores.utils import _get_connection

    with backend_store(oracle_backend, managed_model) as store:
        capture_provider(observation, store)
        ids = ["duplicate-a", "duplicate-b", "other"]
        observation.step(
            "seed_duplicates",
            lambda: store.add_texts(
                ["Oracle backup", "Oracle backup", "Garden flowers"],
                [{"marker": 1}, {"marker": 2}, {"marker": 3}],
                ids=ids,
            ),
        )
        index = store.table_name.strip('"') + "_H"
        if oracle_backend == "rest":
            with pytest.raises(ValueError, match="metadata index status"):
                store.describe_vecdb_index(kind="metadata")
            with pytest.raises(ValueError, match="text index creation"):
                create_text_index(store.client, index, vector_store=store)
            with pytest.raises(ValueError, match="metadata text search"):
                OracleTextSearchRetriever(vector_store=store, k=3).invoke("Oracle")
            with pytest.raises(ValueError, match="REST SDK does not support"):
                create_hybrid_index(store.client, index, vector_store=store)
            with pytest.raises(ValueError, match="REST SDK does not support"):
                OracleHybridSearchRetriever(
                    vector_store=store, idx_name=index, search_mode="hybrid", k=3
                ).invoke("Oracle backup")
            with pytest.raises(RuntimeError, match="schema migration"):
                store._vecdb.transport.migrate(store._vecdb.name)
            assert {doc.id for doc in store.get_by_ids(ids)} == set(ids)
        else:
            observation.step(
                "metadata_index_before",
                lambda: store.describe_vecdb_index(kind="metadata"),
            )
            observation.step(
                "create_text_index",
                lambda: create_text_index(store.client, index, vector_store=store),
            )
            text_status = observation.step(
                "metadata_index_after_text",
                lambda: store.describe_vecdb_index(kind="metadata"),
            )

            def synchronize_owned_indexes():
                with (
                    _get_connection(store.client) as connection,
                    connection.cursor() as cursor,
                ):
                    cursor.execute(
                        "SELECT index_name, parameters FROM SYS.ALL_INDEXES "
                        "WHERE table_owner=SYS_CONTEXT('USERENV','CURRENT_SCHEMA') "
                        "AND table_name=:name AND ityp_owner='CTXSYS' "
                        "ORDER BY index_name",
                        name=store.table_name.strip('"'),
                    )
                    indexes = cursor.fetchall()
                    for name, _ in indexes:
                        cursor.execute(
                            "BEGIN CTXSYS.CTX_DDL.SYNC_INDEX(:name); END;", name=name
                        )
                    return indexes

            [(text_name, text_parameters)] = observation.step(
                "synchronize_text_indexes", synchronize_owned_indexes
            )
            text_hits = observation.step(
                "text_retrieval",
                lambda: OracleTextSearchRetriever(
                    vector_store=store, k=3, return_scores=True
                ).invoke("Oracle"),
            )
            assert len(text_hits) == 2
            assert all(
                math.isfinite(doc.metadata["score"]) and doc.metadata["score"] > 0
                for doc in text_hits
            )
            assert {
                (doc.id, doc.page_content, doc.metadata["marker"]) for doc in text_hits
            } == {
                (ids[0], "Oracle backup", 1),
                (ids[1], "Oracle backup", 2),
            }
            observation.step(
                "create_hybrid_index",
                lambda: create_hybrid_index(store.client, index, vector_store=store),
            )
            hybrid_status = observation.step(
                "metadata_index_after_hybrid",
                lambda: store.describe_vecdb_index(kind="metadata"),
            )
            [(hybrid_name, hybrid_parameters)] = observation.step(
                "synchronize_hybrid_indexes", synchronize_owned_indexes
            )
            assert hybrid_name == text_name
            maintenance = re.compile(
                r'dataguide on change\s+(\S+)\s+sync\s+\(every "([^"]+)"\)',
                re.IGNORECASE,
            )
            before = maintenance.search(text_parameters)
            after = maintenance.search(hybrid_parameters)
            assert before is not None and after is not None
            assert before.groups() == after.groups()
            assert text_status["ready"] is hybrid_status["ready"] is True
            assert {row["index_name"] for row in text_status["details"]["indexes"]} == {
                row["index_name"] for row in hybrid_status["details"]["indexes"]
            }
            expected = dict(
                zip(
                    ids,
                    [("Oracle backup", 1), ("Oracle backup", 2), ("Garden flowers", 3)],
                )
            )
            for mode in ["keyword", "semantic", "hybrid"]:
                hits = observation.step(
                    "hybrid_mode:" + mode,
                    lambda mode=mode: OracleHybridSearchRetriever(
                        vector_store=store,
                        idx_name=index,
                        search_mode=mode,
                        k=3,
                        return_scores=True,
                    ).invoke("Oracle backup"),
                )
                assert len({doc.id for doc in hits}) == len(hits)
                assert {ids[0], ids[1]} <= {doc.id for doc in hits}
                for doc in hits:
                    assert math.isfinite(doc.metadata["score"])
                    assert (doc.page_content, doc.metadata["marker"]) == expected[
                        doc.id
                    ]
            docs = observation.step(
                "documents_after_index_conversion", lambda: store.get_by_ids(ids)
            )
            assert {
                doc.id: (doc.page_content, doc.metadata["marker"]) for doc in docs
            } == expected
    finish(observation)


def test_sql_constructor_pending_work_observation(oracle_backend, observation):
    """RG-02: observe pending user work before/after constructor index request."""
    import uuid

    if oracle_backend != "sql":
        pytest.skip("Transaction probe requires one caller-owned SQL connection")
    marker = "LC_OBS_" + uuid.uuid4().hex[:16].upper()
    with backend_store("sql", ContractEmbeddings()) as store:
        capture_provider(observation, store)
        connection = store.client
        with connection.cursor() as cursor:
            cursor.execute(f"CREATE TABLE {marker} (marker_value NUMBER)")
        try:
            with connection.cursor() as cursor:
                cursor.execute(f"INSERT INTO {marker} VALUES (1)")
            connection.commit()
            with connection.cursor() as cursor:
                cursor.execute(f"UPDATE {marker} SET marker_value=2")
            assert (
                observation.emit("pending_before", connection.transaction_in_progress)
                is True
            )
            with pytest.raises(RuntimeError, match="connection has pending work"):
                OracleVS(
                    connection,
                    ContractEmbeddings(),
                    store.table_name,
                    backend="sql",
                    params={"vector_index_params": {"idx_type": "IVF", "parallel": 1}},
                )
            assert (
                observation.emit("pending_after", connection.transaction_in_progress)
                is True
            )
            connection.rollback()

            def marker_value():
                with connection.cursor() as cursor:
                    cursor.execute(f"SELECT marker_value FROM {marker}")
                    return cursor.fetchall()

            assert observation.step("marker_after_rollback", marker_value) == [(1,)]
        finally:
            connection.rollback()
            with connection.cursor() as cursor:
                cursor.execute(f"DROP TABLE {marker} PURGE")
    finish(observation)


def test_native_metadata_index_recovers_after_failed_replacement(
    oracle_backend, observation
):
    """Run real drop, failed replacement and recovery DDL on an owned table."""
    from langchain_oracledb.retrievers.text_search import (
        OracleTextSearchRetriever,
        create_text_index,
    )
    from langchain_oracledb.vectorstores.utils import _get_connection

    if not oracle_backend.startswith("vecdb"):
        pytest.skip("Native metadata index recovery profile")
    with backend_store(oracle_backend, ContractEmbeddings()) as store:
        capture_provider(observation, store)
        requested = store.table_name.strip('"') + "_TX"
        assert store.add_texts(["Oracle backup"], ids=["retained"]) == ["retained"]
        create_text_index(store.client, requested, vector_store=store)

        def inventory():
            with (
                _get_connection(store.client) as connection,
                connection.cursor() as cursor,
            ):
                cursor.execute(
                    "SELECT i.index_name, i.parameters, o.object_id "
                    "FROM user_indexes i JOIN user_objects o "
                    "ON o.object_name=i.index_name AND o.object_type='INDEX' "
                    "WHERE i.table_name=:name AND i.ityp_owner='CTXSYS'",
                    name=store.table_name.strip('"'),
                )
                return cursor.fetchall()

        [(name, parameters, original_object)] = observation.step("before", inventory)

        def invalid_replacement(physical, _parameters, _column):
            return (
                f"CREATE INDEX {physical} ON {store.table_name} "
                "(LC_TEST_MISSING_COLUMN)"
            )

        with pytest.raises(oracledb.DatabaseError) as caught:
            store._vecdb.native_transport().create_metadata_index(
                store._vecdb.name, requested, hybrid=True, build=invalid_replacement
            )
        assert caught.value.args[0].code == 904
        [(restored_name, restored_params, restored_object)] = observation.step(
            "after_recovery", inventory
        )
        assert (restored_name, restored_params) == (name, parameters)
        assert restored_object != original_object
        assert store.describe_vecdb_index(kind="metadata")["ready"] is True
        with (
            _get_connection(store.client) as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute("BEGIN CTXSYS.CTX_DDL.SYNC_INDEX(:name); END;", name=name)
        hits = OracleTextSearchRetriever(vector_store=store, k=1).invoke("Oracle")
        assert [(doc.id, doc.page_content) for doc in hits] == [
            ("retained", "Oracle backup")
        ]
    finish(observation)
