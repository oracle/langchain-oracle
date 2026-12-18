"""Unit tests for the query that loads the blobs a checkpoint references."""

from __future__ import annotations

import json
from typing import Any

import oracledb
import pytest

from langgraph_oracledb.checkpoint.oracle import base as oracle_base
from langgraph_oracledb.checkpoint.oracle.base import BaseOracleSaver


def _saver() -> BaseOracleSaver:
    # Query building needs no connection.
    return BaseOracleSaver.__new__(BaseOracleSaver)


def _value(
    channel_versions: dict[str, Any], thread_id: str = "t1", checkpoint_ns: str = " "
) -> dict[str, Any]:
    return {
        "thread_id": thread_id,
        "checkpoint_ns": checkpoint_ns,
        "checkpoint": {"channel_versions": channel_versions},
    }


def _pairs(queries: list[tuple[str, dict[str, str], Any]]) -> list[dict[str, str]]:
    return [
        entry
        for _, params, _ in queries
        for entry in json.loads(params["channel_versions_json"])
    ]


def test_requests_only_the_versions_the_checkpoint_references() -> None:
    queries = _saver()._channel_values_queries([_value({"messages": "7.0.1", "n": 3})])

    assert len(queries) == 1
    sql, _, lob_types = queries[0]
    assert "JSON_TABLE" in sql
    assert lob_types == {}
    assert "bl.version = cv.version" in sql
    # Versions are sent as text: checkpoint_blobs.version is a VARCHAR2 and
    # numeric versions must keep matching their own blobs.
    assert _pairs(queries) == [
        {"t": "t1", "n": " ", "c": "messages", "v": "7.0.1"},
        {"t": "t1", "n": " ", "c": "n", "v": "3"},
    ]


def test_pairs_shared_by_several_checkpoints_are_requested_once() -> None:
    queries = _saver()._channel_values_queries(
        [
            _value({"messages": "2", "summary": "1"}),
            _value({"messages": "3", "summary": "1"}),
            _value({"messages": "3"}, thread_id="t2"),
        ]
    )

    assert [(p["t"], p["c"], p["v"]) for p in _pairs(queries)] == [
        ("t1", "messages", "2"),
        ("t1", "summary", "1"),
        ("t1", "messages", "3"),
        ("t2", "messages", "3"),
    ]


@pytest.mark.parametrize(
    "values",
    [
        [],
        [_value({})],
        [{"thread_id": "t1", "checkpoint_ns": " ", "checkpoint": {}}],
        [{"thread_id": "t1", "checkpoint_ns": " ", "checkpoint": None}],
    ],
)
def test_no_query_when_no_versions_are_referenced(values: list[dict]) -> None:
    assert _saver()._channel_values_queries(values) == []


def test_large_requests_are_split_below_the_bind_limit(monkeypatch) -> None:
    monkeypatch.setattr(oracle_base, "_CHANNEL_VERSIONS_BIND_MAX_BYTES", 200)
    versions = {f"channel_{i}": str(i) for i in range(25)}

    queries = _saver()._channel_values_queries([_value(versions)])

    assert len(queries) > 1
    for _, params, lob_types in queries:
        assert len(params["channel_versions_json"].encode("utf-8")) <= 200
        assert lob_types == {}
    assert {p["c"]: p["v"] for p in _pairs(queries)} == versions


def test_non_ascii_identifiers_are_sized_in_bytes(monkeypatch) -> None:
    monkeypatch.setattr(oracle_base, "_CHANNEL_VERSIONS_BIND_MAX_BYTES", 120)
    versions = {f"canal_ñ_{i}": "1" for i in range(6)}

    queries = _saver()._channel_values_queries([_value(versions, thread_id="hilo_é")])

    for _, params, _ in queries:
        assert len(params["channel_versions_json"].encode("utf-8")) <= 120
    assert {p["c"] for p in _pairs(queries)} == set(versions)
    assert {p["t"] for p in _pairs(queries)} == {"hilo_é"}


def test_an_entry_over_the_bind_limit_is_bound_as_a_clob() -> None:
    """JSON escaping can grow one 2000-byte identifier to 12000 bytes.

    Such an entry cannot share a VARCHAR2 bind with anything, nor fit one on
    its own, so it is sent alone and declared as a CLOB; the other entries
    keep the plain bind.
    """
    # 2000-byte identifiers (the column limit) made of control characters,
    # which json.dumps escapes to six bytes each.
    big_thread = "\x01" * 2000
    big_ns = "\x03" * 2000
    big_channel = "\x02" * 2000
    values = [
        _value({"small": "1", "other": "2"}),
        _value(
            {big_channel: "1", "tiny": "1"}, thread_id=big_thread, checkpoint_ns=big_ns
        ),
    ]

    queries = _saver()._channel_values_queries(values)

    plain = [q for q in queries if q[2] == {}]
    clob = [q for q in queries if q[2] != {}]
    assert len(clob) == 1
    assert clob[0][2] == {"channel_versions_json": oracledb.DB_TYPE_CLOB}
    assert len(clob[0][1]["channel_versions_json"]) > 32767
    assert _pairs(clob) == [
        {"t": big_thread, "n": big_ns, "c": big_channel, "v": "1"},
    ]
    # The rest travels in plain binds that stay under the limit ("tiny"
    # carries the 12000-byte thread id and namespace, so it gets a batch of
    # its own).
    assert len(plain) == 2
    assert {p["c"] for p in _pairs(plain)} == {"small", "other", "tiny"}
    for _, params, _ in plain:
        assert len(params["channel_versions_json"]) <= 32767


def test_a_subclass_select_channel_values_sql_override_is_used() -> None:
    """Subclasses reading blobs from their own table keep the previous path."""

    class ViewSaver(BaseOracleSaver):
        SELECT_CHANNEL_VALUES_SQL = """
    SELECT thread_id, checkpoint_ns, channel, version, type, blob
    FROM my_checkpoint_blobs
"""

    saver = ViewSaver.__new__(ViewSaver)
    queries = saver._channel_values_queries(
        [
            _value({"a": "1"}),
            _value({"a": "2"}),
            _value({"a": "1"}, thread_id="t2"),
            _value({"a": "1"}, thread_id="t2", checkpoint_ns="child"),
        ]
    )

    # One statement per (thread_id, checkpoint_ns), in first-seen order.
    assert [(args["thread_id"], args["checkpoint_ns"]) for _, args, _ in queries] == [
        ("t1", " "),
        ("t2", " "),
        ("t2", "child"),
    ]
    for sql, args, lob_types in queries:
        assert sql.startswith(ViewSaver.SELECT_CHANNEL_VALUES_SQL)
        assert "my_checkpoint_blobs" in sql
        assert "JSON_TABLE" not in sql
        assert sql.rstrip().endswith(
            "WHERE thread_id = :thread_id AND checkpoint_ns = :checkpoint_ns"
        )
        assert set(args) == {"thread_id", "checkpoint_ns"}
        assert lob_types == {}
    # A saver that does not override it still gets the targeted fetch.
    assert "JSON_TABLE" in _saver()._channel_values_queries([_value({"a": "1"})])[0][0]
