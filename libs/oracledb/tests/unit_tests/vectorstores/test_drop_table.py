# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Table cleanup follows the backend and never falls back after a package error."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import oracledb
import pytest

from langchain_oracledb.vectorstores._vecdb_native import (
    AsyncNativeTransport,
    NativeTransport,
)
from langchain_oracledb.vectorstores._vecdb_schema import _identifier_parts
from langchain_oracledb.vectorstores.utils import (
    _quote_indentifier,
    adrop_table_purge,
    drop_table_purge,
)


def probe(asynchronous, columns):
    kind = (
        "sql"
        if {"ID", "TEXT", "METADATA", "EMBEDDING"} <= set(columns)
        else "other"
        if columns
        else "missing"
    )
    return patch(
        "langchain_oracledb.vectorstores._vecdb_schema."
        + ("_asql_layout" if asynchronous else "_sql_layout"),
        return_value=kind,
    )


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def native(request):
    asynchronous = request.param
    conn = MagicMock(
        spec=oracledb.AsyncConnection if asynchronous else oracledb.Connection,
        version="23.26.4",
        transaction_in_progress=False,
    )
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.vecdb_registered = True
    cursor.registration_name = "DOCS"
    cursor.registration_owner = "OWNER"
    statement, values = "", {}

    def execute(sql, **binds):
        nonlocal statement, values
        statement, values = sql, binds

    def fetchone():
        if "DESCRIBE_VECTOR_TABLE(" in statement:
            return (
                {
                    "owner": cursor.registration_owner,
                    "table_name": cursor.registration_name,
                }
                if cursor.vecdb_registered
                else None,
                "OWNER",
            )
        return (1,)

    cursor.execute.side_effect = execute
    cursor.fetchone.side_effect = fetchone
    if asynchronous:
        cursor.execute = AsyncMock(side_effect=execute)
        cursor.fetchone = AsyncMock(side_effect=fetchone)
    return asynchronous, conn, cursor


async def drop(native, name="DOCS", **kwargs):
    asynchronous, conn, _ = native
    if asynchronous:
        await adrop_table_purge(conn, name, **kwargs)
    else:
        drop_table_purge(conn, name, **kwargs)


@pytest.mark.parametrize("metadata", ["METADATA", "CONTENT_METADATA"])
@pytest.mark.parametrize("name", ["DOCS", '"Mixed"', '"literal.dot"'])
@pytest.mark.asyncio
async def test_vecdb_drop_uses_package_on_same_checkout(native, metadata, name):
    asynchronous, conn, cursor = native
    columns = {"ID", "DENSE_VECTOR", metadata}
    transport = AsyncNativeTransport if asynchronous else NativeTransport
    cursor.registration_name = name.strip('"')
    with (
        probe(asynchronous, columns),
        patch.object(
            transport,
            "acall" if asynchronous else "call",
            autospec=True,
            return_value={},
        ) as call,
    ):
        await drop(native, name)
    assert call.call_args.args[0].client is conn
    assert call.call_args.args[1] == "drop_vector_table"
    assert call.call_args.kwargs == {"name": _quote_indentifier(name)}
    assert not any(c.args[0].startswith("DROP") for c in cursor.execute.call_args_list)


@pytest.mark.parametrize(
    "columns,backend,expected",
    [
        ({"ID", "TEXT", "METADATA", "EMBEDDING"}, "auto", True),
        ({"PAYLOAD"}, "auto", True),
        ({"ID", "DENSE_VECTOR", "METADATA"}, "sql", True),
        (set(), "auto", False),
    ],
)
@pytest.mark.asyncio
async def test_sql_and_missing_tables(native, columns, backend, expected):
    asynchronous, _, cursor = native
    cursor.vecdb_registered = False
    with probe(asynchronous, columns):
        await drop(native, backend=backend)
    if expected:
        assert cursor.execute.call_args.args == ('DROP TABLE "DOCS" PURGE',)
    else:
        cursor.execute.assert_not_called()


@pytest.mark.asyncio
async def test_explicit_sql_drop_rejects_registered_vecdb_table(native):
    asynchronous, conn, cursor = native
    conn.transaction_in_progress = True
    transport = AsyncNativeTransport if asynchronous else NativeTransport
    with (
        probe(asynchronous, {"ID", "DENSE_VECTOR", "METADATA"}),
        patch.object(transport, "acall" if asynchronous else "call") as call,
        pytest.raises(ValueError, match="registered VecDB table.*backend='sql'"),
    ):
        await drop(native, backend="sql")
    assert "DESCRIBE_VECTOR_TABLE(" in cursor.execute.call_args.args[0]
    assert cursor.execute.call_count == 1
    call.assert_not_called()
    conn.commit.assert_not_called()


@pytest.mark.asyncio
async def test_package_error_never_becomes_raw_drop(native):
    asynchronous, _, cursor = native
    transport = AsyncNativeTransport if asynchronous else NativeTransport
    with (
        probe(asynchronous, {"ID", "DENSE_VECTOR", "METADATA"}),
        patch.object(
            transport,
            "acall" if asynchronous else "call",
            side_effect=RuntimeError("package failed"),
        ),
        pytest.raises(RuntimeError, match="package failed"),
    ):
        await drop(native)
    assert not any(c.args[0].startswith("DROP") for c in cursor.execute.call_args_list)


@pytest.mark.parametrize("name", ["SCHEMA.DOCS"])
@pytest.mark.asyncio
async def test_unsupported_package_name_never_becomes_raw_drop(native, name):
    asynchronous, _, cursor = native
    parts = _identifier_parts(name)
    cursor.registration_name = parts[-1]
    cursor.registration_owner = parts[0] if len(parts) == 2 else "OWNER"
    with (
        probe(asynchronous, {"ID", "DENSE_VECTOR", "METADATA"}),
        pytest.raises(ValueError, match="cannot preserve"),
    ):
        await drop(native, name)
    assert not any(c.args[0].startswith("DROP") for c in cursor.execute.call_args_list)


@pytest.mark.asyncio
async def test_pending_work_is_not_committed_by_vecdb_drop(native):
    asynchronous, conn, cursor = native
    conn.transaction_in_progress = True
    with (
        probe(asynchronous, {"ID", "DENSE_VECTOR", "METADATA"}),
        pytest.raises(RuntimeError, match="no pending work"),
    ):
        await drop(native)
    assert not any(c.args[0].startswith("DROP") for c in cursor.execute.call_args_list)
    conn.commit.assert_not_called()


@pytest.mark.parametrize("backend", ["vecdb", "invalid"])
@pytest.mark.asyncio
async def test_invalid_backend_or_layout_rejected(native, backend):
    asynchronous, _, cursor = native
    cursor.vecdb_registered = False
    with (
        probe(asynchronous, {"PAYLOAD"}),
        pytest.raises(ValueError),
    ):
        await drop(native, backend=backend)
    assert not any(c.args[0].startswith("DROP") for c in cursor.execute.call_args_list)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("status", [None, 404, 403])
@pytest.mark.asyncio
async def test_rest_uses_public_sdk_drop(asynchronous, status):
    cls = type("OracleVecDB", (), {"__module__": "oracle_vecdb.client"})
    client = cls()
    client.config = SimpleNamespace(has_rest_connection=True)
    client.drop_vector_table = MagicMock(return_value={})
    if status:
        error = RuntimeError("REST failed")
        error.status = status
        client.drop_vector_table.side_effect = error

    async def invoke():
        if asynchronous:
            await adrop_table_purge(client, "DOCS")
        else:
            drop_table_purge(client, "DOCS")

    if status == 403:
        with pytest.raises(RuntimeError, match="REST failed"):
            await invoke()
    else:
        await invoke()
    client.drop_vector_table.assert_called_once_with(name="DOCS")


@pytest.mark.asyncio
async def test_pool_drop_retains_one_checkout(native):
    asynchronous, conn, _ = native
    pool = MagicMock(
        spec=oracledb.AsyncConnectionPool if asynchronous else oracledb.ConnectionPool
    )
    pool.acquire.return_value.__enter__.return_value = conn
    pool.acquire.return_value.__aenter__.return_value = conn
    transport = AsyncNativeTransport if asynchronous else NativeTransport
    with (
        probe(asynchronous, {"ID", "DENSE_VECTOR", "METADATA"}),
        patch.object(
            transport,
            "acall" if asynchronous else "call",
            autospec=True,
            return_value={},
        ) as call,
    ):
        if asynchronous:
            await adrop_table_purge(pool, "DOCS")
        else:
            drop_table_purge(pool, "DOCS")
    pool.acquire.assert_called_once_with()
    assert call.call_args.args[0].client is conn


@pytest.mark.parametrize("backend", ["auto", "sql"])
@pytest.mark.asyncio
async def test_sql_layout_cleanup_does_not_depend_on_vecdb_in_cross_schema_session(
    native, backend
):
    asynchronous, _, cursor = native
    error = oracledb.DatabaseError(SimpleNamespace(code=57708))

    def execute(statement, **binds):
        if "DBMS_VECTOR_DATABASE" in statement:
            raise error

    cursor.execute.side_effect = execute
    with probe(asynchronous, {"ID", "TEXT", "METADATA", "EMBEDDING"}):
        await drop(native, backend=backend)
    cursor.execute.assert_called_once_with('DROP TABLE "DOCS" PURGE')
