# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""RC-01/03/04/05/06/11/13/15: deterministic REST cache clear contracts."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from langchain_oracledb.cache import _cache_entry_id, _hash_value
from langchain_oracledb.vectorstores._vecdb_adapter import storage_id

from .test_cache import _rest_cache


def cache_client(count):
    entries = [
        {
            "id": f"physical-{i}",
            "metadata": {
                "llm_string_hash": _hash_value("target"),
                "prompt_hash": _hash_value(str(i)),
            },
        }
        for i in range(count)
    ]
    entries.append(
        {
            "id": "sentinel",
            "metadata": {
                "llm_string_hash": _hash_value("other"),
                "prompt_hash": _hash_value("unrelated"),
            },
        }
    )
    client = MagicMock(config=SimpleNamespace(has_rest_connection=True))

    def listing(table_name, limit, offset, ids=None):
        selected = entries if ids is None else [x for x in entries if x["id"] in ids]
        return {"items": selected[offset : offset + limit]}

    def deleting(table_name, ids):
        entries[:] = [x for x in entries if x["id"] not in ids]
        return {}

    client.list_vectors.side_effect = listing
    client.delete_vectors.side_effect = deleting
    return client, entries, deleting


@pytest.mark.parametrize("count", [0, 1, 99, 100, 101, 199, 200, 201, 305])
def test_default_size_clear_removes_exact_target_set_and_preserves_sentinel(count):
    client, entries, _ = cache_client(count)
    _rest_cache(client).clear(llm_string="target")
    assert [x["id"] for x in entries] == ["sentinel"]
    batches = [c.kwargs["ids"] for c in client.delete_vectors.call_args_list]
    assert [id_ for batch in batches for id_ in batch] == [
        f"physical-{i}" for i in range(count)
    ]
    assert all(0 < len(batch) <= 100 for batch in batches)
    assert len(batches) == (count + 99) // 100


@pytest.mark.parametrize(
    "after_mutation",
    [False, True],
    ids=["failed-before-delete", "lost-ack-after-delete"],
)
def test_second_batch_failure_preserves_actual_state_and_retry_reconciles(
    after_mutation,
):
    client, entries, delete = cache_client(305)
    calls = 0

    def faulty(table_name, ids):
        nonlocal calls
        calls += 1
        if calls == 2:
            if after_mutation:
                delete(table_name, ids)
            raise TimeoutError("injected second batch failure")
        return delete(table_name, ids)

    client.delete_vectors.side_effect = faulty
    cache = _rest_cache(client)
    with pytest.raises(TimeoutError):
        cache.clear(llm_string="target")
    acknowledged_or_actual = 200 if after_mutation else 100
    assert {x["id"] for x in entries} == {
        *[f"physical-{i}" for i in range(acknowledged_or_actual, 305)],
        "sentinel",
    }
    client.delete_vectors.side_effect = delete
    cache.clear(llm_string="target")
    assert [x["id"] for x in entries] == ["sentinel"]


@pytest.mark.parametrize(
    "malformed",
    [
        {},
        {"items": {}},
        {"items": [1]},
        {"items": [{"id": ""}]},
        {"items": [{"id": None}]},
        {"items": [{"id": 7}]},
        {"items": [{}]},
    ],
)
def test_malformed_later_page_never_starts_deletion(malformed):
    client, _, _ = cache_client(101)
    first = {"items": [{"id": f"physical-{i}"} for i in range(100)]}
    # Preserve the overlap row so invalid rows reach ID validation, rather than
    # being treated as a concurrent page shift and retried.
    if isinstance(malformed.get("items"), list):
        malformed = {"items": [{"id": "physical-99"}, *malformed["items"]]}
    client.list_vectors.side_effect = [first, malformed]
    with pytest.raises(ValueError):
        _rest_cache(client).clear()
    client.delete_vectors.assert_not_called()


@pytest.mark.parametrize("where", ["first-list", "later-list", "first-delete"])
def test_transport_authorization_errors_propagate_and_scan_failure_cannot_delete(where):
    client, entries, _ = cache_client(101)
    error = PermissionError("injected denied request")
    if where == "first-list":
        client.list_vectors.side_effect = error
    elif where == "later-list":
        listing = client.list_vectors.side_effect

        def denied_page(table_name, limit, offset):
            if offset:
                raise error
            return listing(table_name, limit, offset)

        client.list_vectors.side_effect = denied_page
    else:
        client.delete_vectors.side_effect = error
    with pytest.raises(PermissionError) as caught:
        _rest_cache(client).clear(llm_string="target")
    assert caught.value is error
    assert len(entries) == 102
    if where != "first-delete":
        client.delete_vectors.assert_not_called()


@pytest.mark.parametrize(
    "entry",
    [
        None,
        {},
        {"id": "wrong"},
        {
            "id": "wrong",
            "metadata": {
                "prompt_hash": _hash_value("p"),
                "llm_string_hash": _hash_value("m"),
            },
        },
        {"id": storage_id(_cache_entry_id("p", "m")), "metadata": {}},
    ],
)
def test_exact_clear_rejects_absent_forged_or_unmatched_identity(entry):
    client, _, _ = cache_client(0)
    client.list_vectors.side_effect = None
    client.list_vectors.return_value = {"items": [] if entry is None else [entry]}
    _rest_cache(client).clear(prompt="p", llm_string="m")
    client.delete_vectors.assert_not_called()
    assert client.list_vectors.call_count == 1
    assert client.list_vectors.call_args.kwargs == {
        "table_name": "CACHE",
        "ids": [storage_id(_cache_entry_id("p", "m"))],
        "limit": 1,
        "offset": 0,
    }


def test_unknown_filter_fails_before_network():
    client, _, _ = cache_client(1)
    with pytest.raises(ValueError, match="Unsupported clear filters"):
        _rest_cache(client).clear(unknown="x")
    client.list_vectors.assert_not_called()
    client.delete_vectors.assert_not_called()


@pytest.mark.parametrize(
    "filters,expected",
    [
        ({"prompt": ""}, {"empty"}),
        ({"llm_string": ""}, {"empty"}),
        ({"prompt": None}, {"empty", "normal"}),
        ({"llm_string": None}, {"empty", "normal"}),
    ],
)
def test_empty_string_is_filter_but_none_omits_filter(filters, expected):
    client, entries, _ = cache_client(0)
    entries[:] = [
        {
            "id": id_,
            "metadata": {
                "prompt_hash": _hash_value(value),
                "llm_string_hash": _hash_value(value),
            },
        }
        for id_, value in [("empty", ""), ("normal", "normal")]
    ]
    _rest_cache(client).clear(**filters)
    assert {x["id"] for x in entries} == {"empty", "normal"} - expected


def test_truly_empty_cache_does_not_send_empty_id_delete():
    client, entries, _ = cache_client(0)
    entries.clear()
    _rest_cache(client).clear()
    client.delete_vectors.assert_not_called()
    assert client.list_vectors.call_count == 1


@pytest.mark.parametrize("prompt", ["shared", "absent"])
def test_prompt_only_clear_spans_default_size_pages_and_preserves_other_prompts(prompt):
    client, entries, _ = cache_client(305)
    for i, entry in enumerate(entries[:-1]):
        entry["metadata"]["prompt_hash"] = _hash_value(
            "shared" if i % 3 == 0 else "other"
        )
    initial = {e["id"] for e in entries}
    expected = (
        {f"physical-{i}" for i in range(305) if i % 3 == 0}
        if prompt == "shared"
        else set()
    )
    _rest_cache(client).clear(prompt=prompt)
    assert {e["id"] for e in entries} == initial - expected
    actual = [
        id_ for c in client.delete_vectors.call_args_list for id_ in c.kwargs["ids"]
    ]
    assert set(actual) == expected and len(actual) == len(expected)


def test_exact_clear_preserves_same_prompt_in_another_model():
    client, entries, _ = cache_client(0)
    pairs = [("", ""), ("", "other"), ("different", "")]
    entries[:] = [
        {
            "id": storage_id(_cache_entry_id(prompt, model)),
            "metadata": {
                "prompt_hash": _hash_value(prompt),
                "llm_string_hash": _hash_value(model),
            },
        }
        for prompt, model in pairs
    ]
    _rest_cache(client).clear(prompt="", llm_string="")
    assert {e["id"] for e in entries} == {
        storage_id(_cache_entry_id(p, m)) for p, m in pairs[1:]
    }
    assert client.list_vectors.call_count == 1
    assert client.delete_vectors.call_count == 1
