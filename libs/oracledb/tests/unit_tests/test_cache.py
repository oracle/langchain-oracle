# Copyright (c) 2025, 2026, Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import oracledb
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.outputs import Generation

from langchain_oracledb.cache import (
    OracleSemanticCache,
    _cache_entry_id,
    _dumps_generations,
    _hash_value,
    _loads_generations,
)
from langchain_oracledb.vectorstores._vecdb import VecDBBackend
from langchain_oracledb.vectorstores._vecdb_adapter import RestTransport, storage_id


def test_cache_generation_serialization_round_trip() -> None:
    generations = [Generation(text="hello"), Generation(text="world")]

    serialized = _dumps_generations(generations)

    assert _loads_generations(serialized) == generations


def test_cache_loads_legacy_generation_format() -> None:
    legacy_payload = '[{"text": "legacy", "generation_info": {"kind": "old"}}]'

    assert _loads_generations(legacy_payload) == [
        Generation(text="legacy", generation_info={"kind": "old"})
    ]


def test_cache_loads_returns_none_for_malformed_payload() -> None:
    assert _loads_generations("not-json") is None


def test_cache_validates_constructor_arguments() -> None:
    embedding = DeterministicFakeEmbedding(size=6)

    with pytest.raises(ValueError, match="client must be provided"):
        OracleSemanticCache(client=None, embedding=embedding)

    with pytest.raises(ValueError, match="score_threshold must be non-negative"):
        OracleSemanticCache(
            client=object(),
            embedding=embedding,
            score_threshold=-0.1,
        )

    with pytest.raises(ValueError, match='Identifier name bad"name is not valid'):
        OracleSemanticCache(
            client=object(),
            embedding=embedding,
            table_name='bad"name',
        )

    with pytest.raises(ValueError, match='Identifier name bad"name is not valid'):
        OracleSemanticCache(
            client=object(),
            embedding=embedding,
            index_name='bad"name',
        )


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_cache_rejects_invalid_rest_clear_scan_timeout(timeout):
    with pytest.raises(
        ValueError, match="rest_clear_scan_timeout must be positive and finite"
    ):
        OracleSemanticCache(
            object(),
            DeterministicFakeEmbedding(size=6),
            rest_clear_scan_timeout=timeout,
        )


def _rest_cache(client, **kwargs):
    backend = VecDBBackend.__new__(VecDBBackend)
    backend.name = "CACHE"
    backend.transport = RestTransport(client)
    with patch(
        "langchain_oracledb.cache._SemanticCacheVectorStore",
        return_value=SimpleNamespace(_vecdb=backend),
    ):
        return OracleSemanticCache(client, DeterministicFakeEmbedding(size=6), **kwargs)


@pytest.mark.parametrize(
    "filters,expected",
    [
        ({}, ["id-a", "id-b", "id-c"]),
        ({"prompt": "one"}, ["id-a", "id-c"]),
        ({"llm_string": "model-b"}, ["id-b", "id-c"]),
        ({"prompt": "missing"}, []),
    ],
)
def test_rest_cache_clear_paginates_and_deletes_physical_ids(
    monkeypatch, filters, expected
):
    monkeypatch.setattr("langchain_oracledb.cache._REST_CLEAR_BATCH_SIZE", 2)
    client = MagicMock(config=SimpleNamespace(has_rest_connection=True))
    entries = [
        {
            "id": id_,
            "metadata": {
                "prompt_hash": _hash_value(prompt),
                "llm_string_hash": _hash_value(model),
            },
        }
        for id_, prompt, model in (
            ("id-a", "one", "model-a"),
            ("id-b", "two", "model-b"),
            ("id-c", "one", "model-b"),
        )
    ]
    client.list_vectors.side_effect = lambda table_name, limit, offset: {
        "items": entries[offset : offset + limit]
    }

    def delete_vectors(table_name, ids):
        entries[:] = [entry for entry in entries if entry["id"] not in ids]
        return {}

    client.delete_vectors.side_effect = delete_vectors
    _rest_cache(client).clear(**filters)

    assert client.delete_vectors.call_args_list == [
        call(table_name="CACHE", ids=expected[i : i + 2])
        for i in range(0, len(expected), 2)
    ]
    assert {entry["id"] for entry in entries} == {"id-a", "id-b", "id-c"} - set(
        expected
    )


@pytest.mark.parametrize("matching", [True, False])
def test_rest_exact_cache_clear_checks_only_the_physical_id(matching):
    client = MagicMock(config=SimpleNamespace(has_rest_connection=True))
    id_ = storage_id(_cache_entry_id("prompt", "model"))
    entry = {
        "id": id_,
        "metadata": {
            "prompt_hash": _hash_value("prompt"),
            "llm_string_hash": _hash_value("model" if matching else "other"),
        },
    }
    client.list_vectors.side_effect = lambda table_name, limit, offset, ids=None: {
        "items": [entry] if offset == 0 else []
    }
    client.delete_vectors.return_value = {}

    _rest_cache(client).clear(prompt="prompt", llm_string="model")

    client.list_vectors.assert_called_once_with(
        table_name="CACHE", ids=[id_], limit=1, offset=0
    )
    if matching:
        client.delete_vectors.assert_called_once_with(table_name="CACHE", ids=[id_])
    else:
        client.delete_vectors.assert_not_called()


def test_rest_filtered_clear_recovers_from_concurrent_delete_between_pages(monkeypatch):
    monkeypatch.setattr("langchain_oracledb.cache._REST_CLEAR_BATCH_SIZE", 2)
    client = MagicMock(config=SimpleNamespace(has_rest_connection=True))
    entries = [
        {"id": id_, "metadata": {"llm_string_hash": _hash_value(model)}}
        for id_, model in (
            ("a", "other"),
            ("b", "other"),
            ("c", "target"),
            ("d", "other"),
        )
    ]
    deleted = False

    def list_vectors(table_name, limit, offset):
        nonlocal deleted
        if offset and not deleted:
            entries.pop(0)
            deleted = True
        return {"items": entries[offset : offset + limit]}

    def delete_vectors(table_name, ids):
        entries[:] = [entry for entry in entries if entry["id"] not in ids]
        return {}

    client.list_vectors.side_effect = list_vectors
    client.delete_vectors.side_effect = delete_vectors

    _rest_cache(client).clear(llm_string="target")

    assert deleted
    assert [entry["id"] for entry in entries] == ["b", "d"]
    client.delete_vectors.assert_called_once_with(table_name="CACHE", ids=["c"])


def test_rest_clear_reports_repeated_page_shifts(monkeypatch):
    monkeypatch.setattr("langchain_oracledb.cache._REST_CLEAR_BATCH_SIZE", 2)
    client = MagicMock(config=SimpleNamespace(has_rest_connection=True))
    client.list_vectors.side_effect = lambda table_name, limit, offset: {
        "items": [{"id": "first"}, {"id": "second"}]
        if offset == 0
        else [{"id": "third"}]
    }

    with pytest.raises(RuntimeError, match=r"entries changed.*retry clear\(\)"):
        _rest_cache(client).clear()

    client.delete_vectors.assert_not_called()


def test_rest_clear_times_out_when_each_page_gains_an_entry(monkeypatch):
    monkeypatch.setattr("langchain_oracledb.cache._REST_CLEAR_BATCH_SIZE", 2)
    now = 0
    monkeypatch.setattr("langchain_oracledb.cache.monotonic", lambda: now)
    entries = [{"id": "0"}, {"id": "1"}]
    client = MagicMock(config=SimpleNamespace(has_rest_connection=True))

    def list_vectors(table_name, limit, offset):
        nonlocal now
        if now >= 3:
            pytest.fail("Scan requested another page after its deadline")
        now += 1
        entries.append({"id": str(len(entries))})
        return {"items": entries[offset : offset + limit]}

    client.list_vectors.side_effect = list_vectors

    with pytest.raises(RuntimeError, match=r"scan timed out.*retry clear\(\)"):
        _rest_cache(client, rest_clear_scan_timeout=3).clear()

    assert [item.kwargs["offset"] for item in client.list_vectors.call_args_list] == [
        0,
        1,
        2,
    ]
    client.delete_vectors.assert_not_called()


def test_rest_clear_does_not_delete_after_a_late_final_page(monkeypatch):
    now = 0
    monkeypatch.setattr("langchain_oracledb.cache.monotonic", lambda: now)
    client = MagicMock(config=SimpleNamespace(has_rest_connection=True))

    def list_vectors(table_name, limit, offset):
        nonlocal now
        now += 1
        return {"items": [{"id": "only-entry"}]}

    client.list_vectors.side_effect = list_vectors

    with pytest.raises(RuntimeError, match=r"scan timed out.*retry clear\(\)"):
        _rest_cache(client, rest_clear_scan_timeout=2).clear()

    assert client.list_vectors.call_count == 2
    client.delete_vectors.assert_not_called()


@pytest.mark.parametrize("options", [{}, {"rest_clear_scan_timeout": 900}])
def test_rest_clear_respects_instance_scan_timeout(monkeypatch, options):
    now = 0
    monkeypatch.setattr("langchain_oracledb.cache.monotonic", lambda: now)
    client = MagicMock(config=SimpleNamespace(has_rest_connection=True))

    def list_vectors(table_name, limit, offset):
        nonlocal now
        now += 200
        return {"items": [{"id": "only-entry"}]}

    client.list_vectors.side_effect = list_vectors
    client.delete_vectors.return_value = {}
    cache = _rest_cache(client, **options)

    if options:
        cache.clear()
        client.delete_vectors.assert_called_once_with(
            table_name="CACHE", ids=["only-entry"]
        )
    else:
        with pytest.raises(RuntimeError, match="scan timed out"):
            cache.clear()
        client.delete_vectors.assert_not_called()
    assert now == 400


@pytest.mark.parametrize("filtered", [False, True])
def test_native_cache_clear_only_executes_needed_statements(filtered):
    connection = MagicMock(spec=oracledb.Connection, version="26.1.0.24.0")
    cursor = connection.cursor.return_value.__enter__.return_value
    cache = OracleSemanticCache.__new__(OracleSemanticCache)
    cache._client = connection
    cache._table_name = "CACHE"
    cache._vector_store = SimpleNamespace(backend="sql", _vecdb=None)

    delete = 'DELETE FROM "CACHE"'
    binds = {}
    if filtered:
        delete += (
            " WHERE JSON_VALUE(\"METADATA\", '$.prompt_hash') = :prompt_hash"
            " AND JSON_VALUE(\"METADATA\", '$.llm_string_hash') = :llm_hash"
        )
        binds = {"prompt_hash": _hash_value(""), "llm_hash": _hash_value("model")}
        cache.clear(prompt="", llm_string="model")
    else:
        cache.clear()
    cursor.execute.assert_called_once_with(delete, binds)
    connection.commit.assert_called_once_with()
