# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Native failure propagation, migration guards and async LOB lifetimes."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import oracledb
import pytest

from langchain_oracledb.vectorstores import _vecdb_native as native
from langchain_oracledb.vectorstores import _vecdb_schema as schema
from langchain_oracledb.vectorstores import utils


def db_error(code):
    return oracledb.DatabaseError(
        SimpleNamespace(code=code, message=f"ORA-{code:05d}: injected")
    )


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def connection(request, monkeypatch):
    asynchronous = request.param
    conn = MagicMock(version="23.26.3", transaction_in_progress=False)
    cursor = conn.cursor.return_value.__enter__.return_value
    if asynchronous:
        cursor.execute = AsyncMock()
        cursor.fetchall = AsyncMock()
        cursor.fetchone = AsyncMock()

    @contextmanager
    def get(_):
        yield conn

    @asynccontextmanager
    async def aget(_):
        yield conn

    monkeypatch.setattr(utils, "_get_connection", get)
    monkeypatch.setattr(utils, "_aget_connection", aget)
    transport = (
        native.AsyncNativeTransport if asynchronous else native.NativeTransport
    )(None, (23, 26, 3))
    return asynchronous, conn, cursor, transport


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [942, 1031, 904])
async def test_layout_probe_preserves_final_package_error(connection, code):
    asynchronous, _, cursor, _ = connection
    error = db_error(code)
    cursor.execute.side_effect = error
    with pytest.raises(oracledb.DatabaseError) as caught:
        if asynchronous:
            await schema._avecdb_layout(cursor, "DOCS")
        else:
            schema._vecdb_layout(cursor, "DOCS")
    assert caught.value is error
    assert cursor.execute.call_count == (2 if code == 904 else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("condition", ["old", "pending", "incomplete"])
async def test_migration_requires_supported_clean_session_and_complete_final_layout(
    connection, monkeypatch, condition
):
    asynchronous, conn, cursor, transport = connection
    conn.version = "23.26.2" if condition == "old" else "23.26.3"
    conn.transaction_in_progress = condition == "pending"
    inspect = (
        AsyncMock(return_value={"ID", "DENSE_VECTOR", "METADATA"})
        if asynchronous
        else MagicMock(return_value={"ID", "DENSE_VECTOR", "METADATA"})
    )
    monkeypatch.setattr(
        schema, "_ainspect_columns" if asynchronous else "_inspect_columns", inspect
    )
    expected = ValueError if condition == "old" else RuntimeError
    with pytest.raises(
        expected,
        match={
            "old": "23.26.3",
            "pending": "pending work",
            "incomplete": "required layout",
        }[condition],
    ):
        if asynchronous:
            await transport.amigrate("DOCS")
        else:
            transport.migrate("DOCS")
    if condition != "incomplete":
        cursor.execute.assert_not_called()
    else:
        assert cursor.execute.call_count > 0
    conn.commit.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [False, True])
async def test_metadata_index_multiple_indexes_and_pending_work_rejected(
    connection, pending
):
    asynchronous, conn, cursor, transport = connection
    conn.transaction_in_progress = pending
    columns = (
        AsyncMock(return_value=schema.CURRENT_COLUMNS)
        if asynchronous
        else MagicMock(return_value=schema.CURRENT_COLUMNS)
    )
    setattr(transport, "acolumns" if asynchronous else "columns", columns)
    guide = "SIMPLIFIED_JSON search_on none"
    cursor.fetchall.return_value = (
        [("IDX", guide)] if pending else [("A", guide), ("B", guide)]
    )
    with pytest.raises(
        RuntimeError if pending else ValueError,
        match="pending work" if pending else "Multiple metadata",
    ):
        if asynchronous:
            await transport.acreate_metadata_index("DOCS", "IDX")
        else:
            transport.create_metadata_index("DOCS", "IDX")
    assert not any(
        c.args[0].startswith(("DROP", "CREATE")) for c in cursor.execute.call_args_list
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("retryable", [False, True])
async def test_filter_fallback_propagates_unrelated_error_or_second_failure(
    connection, retryable
):
    asynchronous, _, cursor, transport = connection
    error = db_error(1418 if retryable else 1031)
    cursor.execute.side_effect = error
    info = schema._TableInfo(frozenset(schema.CURRENT_COLUMNS), None)
    transport._remember_table("DOCS", info)
    refresh = (
        AsyncMock(return_value=info) if asynchronous else MagicMock(return_value=info)
    )
    setattr(
        transport, "_arefresh_layout" if asynchronous else "_refresh_layout", refresh
    )
    request = {
        "advanced_options": {"distance_metric": "COSINE"},
        "query_by": {"vector": [1.0, 0.0]},
        "include_vectors": False,
        "top_k": 1,
    }
    with pytest.raises(oracledb.DatabaseError) as caught:
        if asynchronous:
            await transport.afilter_search("DOCS", {"x": {"$like": ""}}, request)
        else:
            transport.filter_search("DOCS", {"x": {"$like": ""}}, request)
    assert caught.value is error
    assert refresh.call_count == int(retryable)
    assert cursor.execute.call_count == (2 if retryable else 1)


def test_filter_fallback_validates_metric_and_metadata_projection():
    request = {
        "advanced_options": {"distance_metric": "UNTRUSTED"},
        "query_by": {"vector": [1.0, 0.0]},
        "include_vectors": True,
        "top_k": 1,
    }
    with pytest.raises(ValueError, match="distance metric"):
        native._filter_query("DOCS", "CONTENT_METADATA", request, {"x": 1})
    request.update(output_selector=["keep"], include_vectors=False)
    assert native._filter_response([("id", {"keep": 1, "drop": 2}, 0.5)], request) == {
        "results": [{"id": "id", "metadata": {"keep": 1}, "distance": 0.5}]
    }


@pytest.mark.asyncio
async def test_cleanup_that_is_itself_cancelled_propagates_cancellation():
    async def cancelled():
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await native._complete_cleanup(cancelled())


@pytest.mark.asyncio
async def test_async_result_lobs_read_before_cursor_release(connection):
    asynchronous, conn, cursor, transport = connection
    response = '{"index_status":"READY"}'
    active = {"cursor": False}
    manager = conn.cursor.return_value

    def enter_cursor():
        active["cursor"] = True
        return cursor

    def leave_cursor(*_):
        active["cursor"] = False

    def read_lob():
        assert active["cursor"], "LOB was consumed after cursor release"
        return response

    manager.__enter__.side_effect = enter_cursor
    manager.__exit__.side_effect = leave_cursor
    lob = SimpleNamespace(
        read=AsyncMock(side_effect=read_lob)
        if asynchronous
        else MagicMock(side_effect=read_lob)
    )
    cursor.var.return_value.getvalue.return_value = lob
    cursor.fetchone.return_value = (lob,)
    if asynchronous:
        assert await transport.acall("describe_vector_table", table_name="DOCS") == {
            "index_status": "READY"
        }
        assert await transport.avector_index_status("DOCS") == {"index_status": "READY"}
        assert lob.read.await_count == 2
    else:
        assert transport.call("describe_vector_table", table_name="DOCS") == {
            "index_status": "READY"
        }
        assert transport.vector_index_status("DOCS") == {"index_status": "READY"}
        assert lob.read.call_count == 2

    assert active["cursor"] is False


@pytest.mark.asyncio
async def test_async_index_recovery_reports_manual_repair_requirement():
    transport = native.AsyncNativeTransport(None, (23, 26, 3))
    cursor = MagicMock()
    error = db_error(1031)
    cursor.execute = AsyncMock(side_effect=error)
    with pytest.raises(RuntimeError, match="manual recovery") as caught:
        await transport._arestore_index(
            cursor, '"IDX"', "CREATE SEARCH INDEX ...", True
        )
    assert caught.value.__cause__ is error


@pytest.mark.asyncio
async def test_missing_mixed_case_object_does_not_fall_back_to_registry_scan(
    connection,
):
    asynchronous, _, cursor, _ = connection
    error = db_error(942)
    cursor.execute.side_effect = [error, None]
    cursor.fetchall.return_value = []
    with pytest.raises(oracledb.DatabaseError) as caught:
        if asynchronous:
            await schema._ais_vecdb_table(cursor, '"Mixed"')
        else:
            schema._is_vecdb_table(cursor, '"Mixed"')
    assert caught.value is error
    assert cursor.execute.call_count == 2


@pytest.mark.asyncio
async def test_explicit_layout_selection_does_not_probe_or_infer_columns(
    connection, monkeypatch
):
    asynchronous, conn, cursor, _ = connection
    recognition = (
        AsyncMock(return_value=True) if asynchronous else MagicMock(return_value=True)
    )
    monkeypatch.setattr(
        schema, "_ais_vecdb_table" if asynchronous else "_is_vecdb_table", recognition
    )
    observed = set()
    if asynchronous:
        result = await schema.anative_selection(
            conn, "DOCS", "auto", columns=set(schema.CURRENT_COLUMNS), layout=observed
        )
    else:
        result = schema.native_selection(
            conn, "DOCS", "auto", columns=set(schema.CURRENT_COLUMNS), layout=observed
        )
    assert result == ("vecdb", (23, 26, 3))
    assert observed == schema.CURRENT_COLUMNS
    cursor.execute.assert_not_called()


@pytest.mark.asyncio
async def test_failed_new_metadata_index_does_not_attempt_restore_or_drop(connection):
    asynchronous, _, cursor, transport = connection
    setattr(
        transport,
        "acolumns" if asynchronous else "columns",
        AsyncMock(return_value=schema.CURRENT_COLUMNS)
        if asynchronous
        else MagicMock(return_value=schema.CURRENT_COLUMNS),
    )
    cursor.fetchall.return_value = []
    cursor.fetchone.return_value = None
    error = db_error(1031)

    def execute(statement, **binds):
        if statement.startswith("CREATE SEARCH INDEX"):
            raise error

    cursor.execute.side_effect = execute
    with pytest.raises(oracledb.DatabaseError) as caught:
        if asynchronous:
            await transport.acreate_metadata_index("DOCS", "IDX")
        else:
            transport.create_metadata_index("DOCS", "IDX")
    assert caught.value is error
    statements = [c.args[0] for c in cursor.execute.call_args_list]
    assert sum(x.startswith("CREATE") for x in statements) == 1
    assert not any(x.startswith("DROP") for x in statements)


@pytest.mark.asyncio
async def test_migration_tolerates_peer_completing_the_exact_actions(
    connection, monkeypatch
):
    asynchronous, _, cursor, transport = connection
    original = {"ID", "DENSE_VECTOR", "METADATA"}
    inspect = (
        AsyncMock(side_effect=[original] + [schema.CURRENT_COLUMNS] * 5)
        if asynchronous
        else MagicMock(side_effect=[original] + [schema.CURRENT_COLUMNS] * 5)
    )
    monkeypatch.setattr(
        schema, "_ainspect_columns" if asynchronous else "_inspect_columns", inspect
    )
    cursor.execute.side_effect = db_error(1430)
    if asynchronous:
        await transport.amigrate("DOCS")
    else:
        transport.migrate("DOCS")
    assert transport._table_info_cache[
        transport._table_key("DOCS")
    ].columns == frozenset(schema.CURRENT_COLUMNS)
    assert cursor.execute.call_count == len(
        schema._migration_actions(original, '"DOCS"')
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "present,started", [(True, False), (False, False), (True, True)]
)
async def test_async_recovery_drops_only_a_partially_built_replacement(
    present, started
):
    transport = native.AsyncNativeTransport(None, (23, 26, 3))
    cursor = MagicMock()
    cursor.execute = AsyncMock()
    cursor.fetchone = AsyncMock(return_value=("IDX",) if present else None)
    await transport._arestore_index(cursor, '"IDX"', "RESTORE ORIGINAL", started)
    statements = [c.args[0] for c in cursor.execute.call_args_list]
    assert ('DROP INDEX "IDX" FORCE' in statements) is (present and started)
    assert ("RESTORE ORIGINAL" in statements) is (not present or started)
