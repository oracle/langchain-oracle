# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Check REST cache clears against the physical inventory of a disposable table."""

import uuid

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.outputs import Generation

from langchain_oracledb.cache import (
    OracleSemanticCache,
    _cache_entry_id,
    _dumps_generations,
    _hash_value,
)
from langchain_oracledb.vectorstores._vecdb_adapter import (
    RestTransport,
    rows,
    storage_id,
)

from ._backend_fixtures import rest_client


@pytest.fixture
def rest_cache():
    client = rest_client()
    table = f"LCRC_{uuid.uuid4().hex[:16].upper()}"
    try:
        yield OracleSemanticCache(client, DeterministicFakeEmbedding(size=6), table)
    finally:
        OracleSemanticCache.drop_table(client, table)


def _inventory(cache):
    transport = RestTransport(cache._client)
    ids = set()
    for offset in range(0, 1000, 100):
        page = rows(
            transport.call(
                "list_vectors", table_name=cache._table_name, limit=100, offset=offset
            ),
            "vectors",
        )
        for row in page:
            id_ = row["id"]
            assert id_ not in ids
            ids.add(id_)
        if len(page) < 100:
            return ids
    pytest.fail("Fixture inventory exceeded the expected test size")


def _seed(cache, pairs):
    # Store the same metadata and logical IDs as update(), in bounded bulk writes.
    answer = _dumps_generations([Generation(text="answer")])
    for start in range(0, len(pairs), 100):
        batch = pairs[start : start + 100]
        cache._vector_store.add_texts(
            [prompt for prompt, _ in batch],
            [
                {
                    cache.PROMPT_HASH: _hash_value(prompt),
                    cache.LLM_HASH: _hash_value(model),
                    cache.RETURN_VAL: answer,
                }
                for prompt, model in batch
            ],
            ids=[_cache_entry_id(prompt, model) for prompt, model in batch],
        )


@pytest.mark.parametrize("count", [0, 1, 99, 100, 101, 199, 200, 201, 305])
def test_rest_cache_clear_at_default_batch_boundaries(rest_cache, count):
    pairs = [(f"prompt-{i // 3}", f"model-{i % 3}") for i in range(count)]
    _seed(rest_cache, pairs)
    expected = {storage_id(_cache_entry_id(prompt, model)) for prompt, model in pairs}
    assert _inventory(rest_cache) == expected
    rest_cache.clear()
    assert _inventory(rest_cache) == set()

    rest_cache.update("new", "model", [Generation(text="answer")])
    assert _inventory(rest_cache) == {storage_id(_cache_entry_id("new", "model"))}


@pytest.mark.parametrize(
    "filters",
    [
        {"prompt": ""},
        {"llm_string": "model"},
        {"prompt": "你好", "llm_string": "model"},
        {"prompt": "missing"},
    ],
)
def test_rest_cache_clear_preserves_nonmatching_physical_ids(rest_cache, filters):
    pairs = [
        ("ordinary", "model"),
        ("你好", "model"),
        ("你好", "other"),
        *((f"prompt-{i}", "model") for i in range(100)),
    ]
    _seed(rest_cache, pairs)

    assert _inventory(rest_cache) == {
        storage_id(_cache_entry_id(prompt, model)) for prompt, model in pairs
    }
    expected_survivors = {
        storage_id(_cache_entry_id(prompt, model))
        for prompt, model in pairs
        if prompt != filters.get("prompt", prompt)
        or model != filters.get("llm_string", model)
    }
    rest_cache.clear(**filters)
    assert _inventory(rest_cache) == expected_survivors


@pytest.mark.parametrize("lost_response", [False, True])
def test_rest_cache_retry_reconciles_provider_state(
    rest_cache, monkeypatch, lost_response
):
    targets = [(f"prompt-{i}", "target") for i in range(201)]
    _seed(rest_cache, [*targets, ("sentinel", "other")])
    sentinel = storage_id(_cache_entry_id("sentinel", "other"))
    expected = {storage_id(_cache_entry_id(*pair)) for pair in targets} | {sentinel}
    assert _inventory(rest_cache) == expected
    transport = rest_cache._vector_store._vecdb.transport
    call_provider = transport.call
    applied_ids = set()
    delete_calls = 0

    def call_with_failure(method, **params):
        nonlocal delete_calls
        if method != "delete_vectors":
            return call_provider(method, **params)
        delete_calls += 1
        if delete_calls == 2 and not lost_response:
            raise TimeoutError("second batch")
        response = call_provider(method, **params)
        applied_ids.update(params["ids"])
        if delete_calls == 2:
            raise TimeoutError("second batch")
        return response

    with monkeypatch.context() as patch:
        patch.setattr(transport, "call", call_with_failure)
        with pytest.raises(TimeoutError, match="second batch"):
            rest_cache.clear(llm_string="target")
    assert len(applied_ids) == (200 if lost_response else 100)
    assert _inventory(rest_cache) == expected - applied_ids

    rest_cache.clear(llm_string="target")
    assert _inventory(rest_cache) == {sentinel}
