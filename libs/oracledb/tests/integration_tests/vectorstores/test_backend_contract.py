# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""One public behavior contract exercised against each real backend."""

import asyncio
import uuid

import oracledb
import pytest
from langchain_core.embeddings import Embeddings

from langchain_oracledb import OracleVS
from langchain_oracledb.vectorstores._vecdb_schema import (
    QUOTED_NAMES_VERSION,
    parse_version,
)
from langchain_oracledb.vectorstores.utils import adrop_table_purge, drop_table_purge

from ._backend_fixtures import async_backend_store, backend_store, native_config


class ContractEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [
            [1.0, 0.0, 0.0] if "oracle" in text else [0.0, 1.0, 0.0] for text in texts
        ]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("legacy", [True, False], ids=["pre-23.27.2", "23.27.2-plus"])
@pytest.mark.parametrize("reopen_backend", ["auto", "vecdb"])
@pytest.mark.asyncio
async def test_native_public_name_round_trip(
    oracle_backend, asynchronous, legacy, reopen_backend, record_property
):
    if not oracle_backend.startswith("vecdb"):
        pytest.skip("Native VecDB identifier boundary")
    config = native_config(oracle_backend)
    name = "LCRT_" + uuid.uuid4().hex[:16].upper()
    embeddings = ContractEmbeddings()

    def catalog():
        with oracledb.connect(**config) as conn, conn.cursor() as cursor:
            cursor.execute(
                "SELECT object_id FROM user_objects "
                "WHERE object_name=:name AND object_type='TABLE'",
                name=name,
            )
            table = cursor.fetchone()
            # Oracle Text can add MVIs in the background after the upsert.
            cursor.execute(
                "SELECT index_name FROM user_indexes WHERE table_name=:name "
                "AND index_type <> 'FUNCTION-BASED MVI' "
                "ORDER BY index_name",
                name=name,
            )
            return conn.version, table, cursor.fetchall()

    version, _, _ = await asyncio.to_thread(catalog)
    record_property("database_version", version)
    if (parse_version(version) < QUOTED_NAMES_VERSION) != legacy:
        pytest.skip(f"Database {version} is outside the requested naming boundary")

    async def check(store):
        if asynchronous:
            assert await store.aadd_texts(["oracle recovery"], ids=["doc-1"]) == [
                "doc-1"
            ]
        else:
            assert store.add_texts(["oracle recovery"], ids=["doc-1"]) == ["doc-1"]
        before = await asyncio.to_thread(catalog)
        assert before[1] is not None
        assert store.table_name == f'"{name}"'
        for input_name in (name, store.table_name):
            kwargs = {"backend": reopen_backend, "mutate_on_duplicate": True}
            if asynchronous:
                reopened = await OracleVS.acreate(
                    store.client, embeddings, input_name, **kwargs
                )
                docs = await reopened.aget_by_ids(["doc-1"])
                hits = await reopened.asimilarity_search("oracle recovery", k=1)
            else:
                reopened = OracleVS(store.client, embeddings, input_name, **kwargs)
                docs = reopened.get_by_ids(["doc-1"])
                hits = reopened.similarity_search("oracle recovery", k=1)
            assert reopened.backend == "vecdb"
            assert reopened.table_name == store.table_name
            assert [(doc.id, doc.page_content) for doc in docs] == [
                ("doc-1", "oracle recovery")
            ]
            assert [doc.id for doc in hits] == ["doc-1"]
            assert await asyncio.to_thread(catalog) == before
        if asynchronous:
            await reopened.adelete(["doc-1"])
            assert await store.aget_by_ids(["doc-1"]) == []
        else:
            reopened.delete(["doc-1"])
            assert store.get_by_ids(["doc-1"]) == []

    if asynchronous:
        async with async_backend_store(
            oracle_backend, embeddings, table_name=name
        ) as store:
            await check(store)
    else:
        with backend_store(oracle_backend, embeddings, table_name=name) as store:
            await check(store)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_eligible_native_new_store_defaults_to_vecdb(
    oracle_backend, asynchronous
):
    if not oracle_backend.startswith("vecdb"):
        pytest.skip("Native VecDB default selection")
    if asynchronous:
        async with async_backend_store(
            oracle_backend, ContractEmbeddings(), use_default_backend=True
        ) as store:
            assert await store.aadd_texts(["oracle"], ids=["seed"]) == ["seed"]
    else:
        with backend_store(
            oracle_backend, ContractEmbeddings(), use_default_backend=True
        ) as store:
            assert store.add_texts(["oracle"], ids=["seed"]) == ["seed"]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_reserved_content_key_batch_contract(oracle_backend, asynchronous):
    async def check(store):
        add = store.aadd_texts if asynchronous else store.add_texts
        get = store.aget_by_ids if asynchronous else store.get_by_ids
        seed = add(
            ["oracle seed"],
            [{"nested": {"__orcl_internal_content": "user value"}}],
            ids=["seed"],
        )
        if asynchronous:
            await seed
        ids = ["first", "collision"]
        metadata = [{"tenant": "a"}, {"__orcl_internal_content": "application value"}]
        if store.backend == "vecdb":
            with pytest.raises(ValueError, match="__orcl_internal_content.*reserved"):
                result = add(["oracle first", "oracle collision"], metadata, ids=ids)
                if asynchronous:
                    await result
        else:
            result = add(["oracle first", "oracle collision"], metadata, ids=ids)
            assert (await result if asynchronous else result) == ids
        docs = get(["seed", *ids])
        docs = await docs if asynchronous else docs
        by_id = {doc.id: doc for doc in docs}
        assert by_id["seed"].page_content == "oracle seed"
        assert by_id["seed"].metadata == {
            "nested": {"__orcl_internal_content": "user value"}
        }
        if store.backend == "vecdb":
            assert set(by_id) == {"seed"}
        else:
            assert set(by_id) == {"seed", *ids}
            assert [by_id[id_].metadata for id_ in ids] == metadata

    if asynchronous:
        async with async_backend_store(oracle_backend, ContractEmbeddings()) as store:
            await check(store)
    else:
        with backend_store(oracle_backend, ContractEmbeddings()) as store:
            await check(store)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_scores_vectors_filters_and_long_text(oracle_backend, asynchronous):
    long_text = "oracle " + "document payload " * 4000
    embeddings = ContractEmbeddings()

    async def check(store):
        query = [1.0, 0.0, 0.0]
        search_filter = {"tenant": {"$eq": "a"}}
        if asynchronous:
            ids = await store.aadd_texts(
                [long_text, "orchard"],
                [{"tenant": "a"}, {"tenant": "b"}],
                ids=["one", "two"],
            )
            scores = await store.asimilarity_search_by_vector_with_relevance_scores(
                query, k=2, filter=search_filter
            )
            hits = await store.asimilarity_search_by_vector_returning_embeddings(
                query, k=2, filter=search_filter
            )
        else:
            ids = store.add_texts(
                [long_text, "orchard"],
                [{"tenant": "a"}, {"tenant": "b"}],
                ids=["one", "two"],
            )
            scores = store.similarity_search_by_vector_with_relevance_scores(
                query, k=2, filter=search_filter
            )
            hits = store.similarity_search_by_vector_returning_embeddings(
                query, k=2, filter=search_filter
            )
        assert ids == ["one", "two"]
        assert len(hits) == 1
        doc, score, vector = hits[0]
        assert doc.id == "one" and doc.page_content == long_text
        assert doc.metadata == {"tenant": "a"}
        assert score == pytest.approx(0)
        assert list(vector) == query
        assert len(scores) == 1
        scored_doc, distance = scores[0]
        assert scored_doc == doc
        assert distance == pytest.approx(score)
        if asynchronous:
            mmr = await store.amax_marginal_relevance_search("oracle", k=1, fetch_k=2)
        else:
            mmr = store.max_marginal_relevance_search("oracle", k=1, fetch_k=2)
        assert [doc.id for doc in mmr] == ["one"]
        if asynchronous:
            reopened = await OracleVS.acreate(
                store.client,
                embeddings,
                store.table_name,
                backend="auto",
                mutate_on_duplicate=store.mutate_on_duplicate,
            )
            assert (await reopened.aget_by_ids(["one"]))[0].page_content == long_text
        else:
            reopened = OracleVS(
                store.client,
                embeddings,
                store.table_name,
                backend="auto",
                mutate_on_duplicate=store.mutate_on_duplicate,
            )
            assert reopened.get_by_ids(["one"])[0].page_content == long_text
        assert reopened.backend == store.backend

    if asynchronous:
        async with async_backend_store(oracle_backend, embeddings) as store:
            await check(store)
    else:
        with backend_store(oracle_backend, embeddings) as store:
            await check(store)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_sql_insert_only_reports_mixed_batch_successes(
    oracle_backend, asynchronous
):
    if oracle_backend not in ("sql", "sql-pool"):
        pytest.skip("SQL batch error contract")
    embeddings = ContractEmbeddings()
    ids = ["first", "existing", "last"]
    texts = ["oracle first", "attempted replacement", "oracle last"]
    metadata = [{"order": "first"}, {"order": "replacement"}, {"order": "last"}]
    original_metadata = {"order": "original"}

    if asynchronous:
        async with async_backend_store(oracle_backend, embeddings) as store:
            store.mutate_on_duplicate = False
            await store.aadd_texts(
                ["oracle original"], [original_metadata], ids=["existing"]
            )
            inserted = await store.aadd_texts(texts, metadata, ids=ids)
            docs = await store.aget_by_ids(ids)
    else:
        with backend_store(oracle_backend, embeddings) as store:
            store.mutate_on_duplicate = False
            store.add_texts(["oracle original"], [original_metadata], ids=["existing"])
            inserted = store.add_texts(texts, metadata, ids=ids)
            docs = store.get_by_ids(ids)

    assert inserted == ["first", "last"]
    assert metadata == [{"order": "first"}, {"order": "replacement"}, {"order": "last"}]
    assert {doc.id: (doc.page_content, doc.metadata) for doc in docs} == {
        "first": ("oracle first", {"order": "first"}),
        "existing": ("oracle original", {"order": "original"}),
        "last": ("oracle last", {"order": "last"}),
    }


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_sql_delete_removes_only_requested_ids(oracle_backend, asynchronous):
    if oracle_backend not in ("sql", "sql-pool"):
        pytest.skip("SQL delete contract")
    embeddings = ContractEmbeddings()
    ids = ["delete-first", "keep", "delete-last"]
    texts = ["oracle first", "oracle keep", "oracle last"]
    delete_ids = [ids[0], "absent", ids[2]]

    if asynchronous:
        async with async_backend_store(oracle_backend, embeddings) as store:
            assert await store.aadd_texts(texts, ids=ids) == ids
            await store.adelete(delete_ids)
            docs = await store.aget_by_ids(ids)
    else:
        with backend_store(oracle_backend, embeddings) as store:
            assert store.add_texts(texts, ids=ids) == ids
            store.delete(delete_ids)
            docs = store.get_by_ids(ids)

    assert [(doc.id, doc.page_content) for doc in docs] == [("keep", "oracle keep")]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_drop_api_is_repeatable(oracle_backend, asynchronous):
    embeddings = ContractEmbeddings()
    # Fixture teardown drops again. Repeating a drop of an absent table is safe.
    if asynchronous:
        async with async_backend_store(oracle_backend, embeddings) as store:
            await store.aadd_texts(["oracle"], ids=["one"])
            await adrop_table_purge(store.client, store.table_name)
            replacement = await OracleVS.acreate(
                store.client,
                embeddings,
                store.table_name,
                backend=store.backend,
                mutate_on_duplicate=store.mutate_on_duplicate,
            )
            assert await replacement.aget_by_ids(["one"]) == []
            await adrop_table_purge(store.client, store.table_name)
    else:
        with backend_store(oracle_backend, embeddings) as store:
            store.add_texts(["oracle"], ids=["one"])
            drop_table_purge(store.client, store.table_name)
            replacement = OracleVS(
                store.client,
                embeddings,
                store.table_name,
                backend=store.backend,
                mutate_on_duplicate=store.mutate_on_duplicate,
            )
            assert replacement.get_by_ids(["one"]) == []
            drop_table_purge(store.client, store.table_name)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_insert_only_preserves_existing_documents(oracle_backend, asynchronous):
    embeddings = ContractEmbeddings()
    original = "oracle " + "long text " * 4000

    async def check(store):
        store.mutate_on_duplicate = False
        if oracle_backend == "rest":
            with pytest.raises(ValueError, match="does not support insert-only"):
                if asynchronous:
                    await store.aadd_texts([original], ids=["one"])
                else:
                    store.add_texts([original], ids=["one"])
            return
        if asynchronous:
            assert await store.aadd_texts([original], ids=["one"]) == ["one"]
            assert await store.aadd_texts(["changed"], ids=["one"]) == []
            assert (await store.aget_by_ids(["one"]))[0].page_content == original
        else:
            assert store.add_texts([original], ids=["one"]) == ["one"]
            assert store.add_texts(["changed"], ids=["one"]) == []
            assert store.get_by_ids(["one"])[0].page_content == original

    if asynchronous:
        async with async_backend_store(oracle_backend, embeddings) as store:
            await check(store)
    else:
        with backend_store(oracle_backend, embeddings) as store:
            await check(store)
