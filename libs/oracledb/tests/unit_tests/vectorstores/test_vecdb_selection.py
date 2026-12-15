# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Missing-name fallback and SQL object resolution before backend selection."""

from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import oracledb
import pytest
from langchain_core.embeddings import Embeddings

import langchain_oracledb.vectorstores._vecdb_schema as _vecdb_schema
from langchain_oracledb import OracleVS
from langchain_oracledb._annotations import _BACKFILL_QUERY
from langchain_oracledb.vectorstores import oraclevs
from langchain_oracledb.vectorstores import utils as _db_utils
from langchain_oracledb.vectorstores._vecdb_schema import (
    CURRENT_COLUMNS,
    anative_selection,
    native_selection,
)

from .._sql_probe import sql_probe

SQL_COLUMNS = {"ID", "TEXT", "METADATA", "EMBEDDING"}


class Embedding(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def database_error(code):
    return oracledb.DatabaseError(SimpleNamespace(code=code, message=f"ORA-{code:05d}"))


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def database(request, monkeypatch):
    asynchronous = request.param
    conn = MagicMock(version="26.1.0.24.0", thin=True)
    cursor = conn.cursor.return_value.__enter__.return_value
    state = {
        "catalog": set(),
        "resolved": None,
        "synonym": False,
        "error": None,
        "last": None,
        "exists": False,
    }
    cursor.description = None
    cursor.var.side_effect = lambda *a, **kw: MagicMock(
        getvalue=MagicMock(return_value="23.6.0.0.0")
    )

    def execute(statement, **binds):
        state["last"] = statement
        if statement.startswith("SELECT id, text, metadata, embedding FROM "):
            state["name"] = _vecdb_schema._identifier_parts(
                statement.split(" FROM ", 1)[1].split(" WHERE ", 1)[0]
            )[-1]
        if sql_probe(statement, state["catalog"] or state["resolved"], state["error"]):
            return
        if "column_name FROM" in statement:
            state["name"] = binds["name"]
        if statement.startswith("SELECT *"):
            if state["error"]:
                raise state["error"]
            if state["resolved"] is None:
                raise database_error(942)
            cursor.description = [(c,) for c in sorted(state["resolved"])]
        elif statement.startswith("SELECT 1 FROM") and "ROWNUM" in statement:
            if not state["exists"]:
                raise database_error(942)
        elif statement.startswith("CREATE TABLE"):
            state["exists"] = True

    def fetchone():
        if state["last"] == _vecdb_schema.VECDB_CAPABILITY_SQL:
            return int(state.get("search_available", True)), "23.6.0.0.0"
        if state["last"] == _BACKFILL_QUERY:
            return None
        if state["last"] == oraclevs._SQL_VECTOR_INDEX_QUERY:
            return state.get("index")
        if "SYS.DBMS_VECTOR_DATABASE.DESCRIBE_VECTOR_TABLE" in state["last"]:
            return (
                {"owner": "OWNER", "table_name": state["name"]}
                if "DENSE_VECTOR" in state["catalog"]
                else None,
                "OWNER",
            )
        if "all_synonyms" in state["last"]:
            return (1,) if state["synonym"] else None
        if "all_procedures" in state["last"]:
            return (1,)
        raise AssertionError(f"Unexpected fetchone: {state['last']}")

    cursor.execute.side_effect = execute
    cursor.fetchall.side_effect = lambda: [
        (c,) for c in (state["catalog"] or state["resolved"] or set())
    ]
    cursor.fetchone.side_effect = fetchone
    cursor.getbatcherrors.return_value = []
    if asynchronous:
        cursor.execute = AsyncMock(side_effect=execute)
        cursor.fetchall = AsyncMock(
            side_effect=lambda: [
                (c,) for c in (state["catalog"] or state["resolved"] or set())
            ]
        )
        cursor.fetchone = AsyncMock(side_effect=fetchone)
        cursor.executemany = AsyncMock()
        conn.commit = AsyncMock()

    @contextmanager
    def acquire(_):
        yield conn

    @asynccontextmanager
    async def aacquire(_):
        yield conn

    for module in (_db_utils, oraclevs):
        monkeypatch.setattr(module, "_get_connection", acquire)
        monkeypatch.setattr(module, "_aget_connection", aacquire)
    return asynchronous, conn, cursor, state


async def select(database, name, backend="auto"):
    asynchronous, conn, _, _ = database
    return (
        await anative_selection(conn, name, backend)
        if asynchronous
        else native_selection(conn, name, backend)
    )[0]


@pytest.mark.parametrize("name", ['"OWNER"."DOCS"'])
@pytest.mark.asyncio
async def test_missing_unrepresentable_names_use_sql_only_in_auto(database, name):
    assert await select(database, name) == "sql"
    with pytest.raises(ValueError, match="Native VecDB package operations"):
        await select(database, name, "vecdb")
    assert not any(
        "all_procedures" in c.args[0] for c in database[2].execute.call_args_list
    )


@pytest.mark.parametrize(
    "name", ["DOCS", "docs", "langchain", '"literal.dot"', '"Mixed"']
)
@pytest.mark.asyncio
async def test_missing_representable_name_still_selects_vecdb(database, name):
    assert await select(database, name) == "vecdb"
    assert await select(database, name, "vecdb") == "vecdb"
    assert any(
        "all_procedures" in c.args[0] for c in database[2].execute.call_args_list
    )
    assert any(
        c.args[0] == _vecdb_schema.VECDB_CAPABILITY_SQL
        for c in database[2].execute.call_args_list
    )


def test_from_texts_preserves_legacy_subclass_calls():
    class LegacyStore(OracleVS):
        def __init__(
            self,
            client,
            embedding_function,
            table_name,
            distance_strategy,
            query,
            params,
            mutate_on_duplicate=True,
        ):
            self.client = client
            self.mutate_on_duplicate = mutate_on_duplicate
            self.write = MagicMock(return_value=["seed"])

        def add_texts(self, texts, metadatas=None):
            return self.write(texts=texts, metadatas=metadatas)

    client = object()
    store = LegacyStore.from_texts(["seed"], Embedding(), client=client)

    assert isinstance(store, LegacyStore)
    assert store.client is client
    assert store.mutate_on_duplicate is True
    store.write.assert_called_once_with(texts=["seed"], metadatas=None)


@pytest.mark.parametrize(
    "id_options",
    [{}, {"ids": None}, {"ids": ["custom"]}],
    ids=["omitted", "none", "ids"],
)
@pytest.mark.asyncio
async def test_afrom_texts_forwards_only_supplied_options(monkeypatch, id_options):
    store = MagicMock()
    store.aadd_texts = AsyncMock()
    create = AsyncMock(return_value=store)
    monkeypatch.setattr(OracleVS, "acreate", create)

    result = await OracleVS.afrom_texts(
        ["seed"], Embedding(), client=object(), **id_options
    )

    assert result is store
    assert "backend" not in create.call_args.kwargs
    assert "mutate_on_duplicate" not in create.call_args.kwargs
    store.aadd_texts.assert_awaited_once_with(
        texts=["seed"], metadatas=None, **id_options
    )


@pytest.mark.parametrize(
    "backend,version",
    [
        ("sql", "26.1.0.24.0"),
        ("auto", "23.26.3.0.0"),
        ("auto", "23.26.4.1.0"),
        ("auto", "23.27.1.0.0"),
    ],
)
@pytest.mark.asyncio
async def test_default_factory_preserves_lowercase_sql_table(
    database, backend, version
):
    asynchronous, conn, cursor, state = database
    conn.version = version
    if asynchronous:
        store = await OracleVS.afrom_texts(
            ["seed"], Embedding(), client=conn, ids=["seed"], backend=backend
        )
    else:
        store = OracleVS.from_texts(
            ["seed"], Embedding(), client=conn, ids=["seed"], backend=backend
        )
    assert store.backend == "sql" and store._vecdb is None
    assert store.table_name == '"langchain"'
    ddl = [
        c.args[0]
        for c in cursor.execute.call_args_list
        if c.args[0].startswith("CREATE")
    ]
    assert len(ddl) == 1 and ddl[0].startswith('CREATE TABLE "langchain"')
    assert cursor.executemany.call_args.args[0].startswith('INSERT INTO "langchain"')
    assert state["exists"]
    assert not any(
        "DBMS_VECTOR_DATABASE" in c.args[0] for c in cursor.execute.call_args_list
    )


@pytest.mark.parametrize("factory", [False, True])
@pytest.mark.parametrize(
    "backend_options, existing_sql, search_available, expected_backend",
    [
        pytest.param({}, False, True, "vecdb", id="eligible-new"),
        pytest.param({}, False, False, "sql", id="search-unavailable"),
        pytest.param({}, True, True, "sql", id="existing-sql"),
        pytest.param({"backend": "sql"}, False, True, "sql", id="explicit-sql"),
    ],
)
@pytest.mark.asyncio
async def test_public_native_backend_selection(
    database,
    factory,
    backend_options,
    existing_sql,
    search_available,
    expected_backend,
    monkeypatch,
):
    asynchronous, conn, cursor, state = database
    state["search_available"] = search_available
    if existing_sql:
        state.update(catalog=SQL_COLUMNS, exists=True)
    cursor.var.return_value.getvalue.return_value = "{}"
    cursor.var.side_effect = None
    monkeypatch.setattr(OracleVS, "add_texts", MagicMock())
    monkeypatch.setattr(OracleVS, "aadd_texts", AsyncMock())
    kwargs = {"client": conn, "table_name": "DOCS", **backend_options}
    if factory:
        create = OracleVS.afrom_texts if asynchronous else OracleVS.from_texts
        store = create(["seed"], Embedding(), **kwargs)
    else:
        create = OracleVS.acreate if asynchronous else OracleVS
        store = create(embedding_function=Embedding(), **kwargs)
    if asynchronous:
        store = await store

    assert store.backend == expected_backend
    statements = [call.args[0] for call in cursor.execute.call_args_list]
    assert (_vecdb_schema.VECDB_CAPABILITY_SQL in statements) == (
        not existing_sql and not backend_options
    )
    assert any("create_vector_table" in sql.lower() for sql in statements) == (
        expected_backend == "vecdb"
    )
    assert statements.count('SELECT 1 FROM "DOCS" WHERE ROWNUM < 1') == (
        expected_backend == "sql" and not existing_sql
    )
    sql_ddl = [sql for sql in statements if sql.startswith('CREATE TABLE "DOCS"')]
    if expected_backend == "sql" and not existing_sql:
        assert len(sql_ddl) == 1
        for column in SQL_COLUMNS:
            assert column in sql_ddl[0].upper()
    else:
        assert not sql_ddl


@pytest.mark.parametrize("name", ["DOCS", "DOCS_ALIAS"])
@pytest.mark.parametrize(
    "kwargs, existing_index, lookups, index_creates",
    [
        ({}, None, 0, 0),
        ({"params": {"vector_index_params": None}}, None, 0, 0),
        ({"params": {"vector_index_params": {}}}, None, 1, 1),
        ({"params": {"vector_index_params": {"idx_type": "IVF"}}}, None, 1, 1),
        ({"params": {"vector_index_params": {}}}, ("EXISTING",), 1, 0),
    ],
)
@pytest.mark.asyncio
async def test_sql_reopen_reuses_layout_probe(
    database, name, kwargs, existing_index, lookups, index_creates
):
    asynchronous, conn, cursor, state = database
    conn.transaction_in_progress = False
    state.update(exists=True, index=existing_index)
    if name == "DOCS_ALIAS":
        state.update(resolved=SQL_COLUMNS, synonym=True)
    else:
        state["catalog"] = SQL_COLUMNS

    if asynchronous:
        store = await OracleVS.acreate(conn, Embedding(), name, **kwargs)
    else:
        store = OracleVS(conn, Embedding(), name, **kwargs)

    assert store.backend == "sql"
    statements = [call.args[0] for call in cursor.execute.call_args_list]
    assert (
        statements.count(
            f'SELECT id, text, metadata, embedding FROM "{name}" WHERE ROWNUM < 1'
        )
        == 1
    )
    assert f'SELECT 1 FROM "{name}" WHERE ROWNUM < 1' not in statements
    assert statements.count(_BACKFILL_QUERY) == 1
    assert statements.count(oraclevs._SQL_VECTOR_INDEX_QUERY) == lookups
    assert (
        sum("CREATE VECTOR INDEX" in sql.upper() for sql in statements) == index_creates
    )
    assert not any(sql.startswith("CREATE TABLE") for sql in statements)


@pytest.mark.asyncio
async def test_sql_reopen_reports_embedding_provider_error(database, monkeypatch):
    asynchronous, conn, cursor, state = database
    conn.transaction_in_progress = False
    state.update(catalog=SQL_COLUMNS, exists=True)
    error = RuntimeError("Embedding provider unavailable")
    embeddings = Embedding()
    query = "dimension sample"
    if asynchronous:
        embed = AsyncMock(side_effect=error)
        monkeypatch.setattr(embeddings, "aembed_documents", embed)
        with pytest.raises(RuntimeError, match=str(error)) as caught:
            await OracleVS.acreate(conn, embeddings, "DOCS", query=query)
        embed.assert_awaited_once_with([query])
    else:
        embed = MagicMock(side_effect=error)
        monkeypatch.setattr(embeddings, "embed_documents", embed)
        with pytest.raises(RuntimeError, match=str(error)) as caught:
            OracleVS(conn, embeddings, "DOCS", query=query)
        embed.assert_called_once_with([query])

    assert caught.value.__cause__ is error
    assert [call.args[0] for call in cursor.execute.call_args_list] == [
        'SELECT id, text, metadata, embedding FROM "DOCS" WHERE ROWNUM < 1'
    ]


@pytest.mark.parametrize(
    "version,supports_quoted",
    [
        ("23.26.3.0.0", False),
        ("23.26.4.1.0", False),
        ("23.27.1.0.0", False),
        ("23.27.2.0.0", True),
        ("23.27.3.0.0", True),
        ("26.1.0.24.0", True),
    ],
)
@pytest.mark.parametrize(
    "name", ["docs", "langchain", "Mixed", '"Mixed"', '"literal.dot"', '"O\'Brien"']
)
@pytest.mark.asyncio
async def test_native_quoted_name_version_boundary(
    database, version, supports_quoted, name
):
    database[1].version = version
    assert await select(database, name) == ("vecdb" if supports_quoted else "sql")
    if supports_quoted:
        assert await select(database, name, "vecdb") == "vecdb"
    else:
        with pytest.raises(ValueError, match="uppercase table names.*23.27.2"):
            await select(database, name, "vecdb")
        assert not any(
            c.args[0] == _vecdb_schema.VECDB_CAPABILITY_SQL
            for c in database[2].execute.call_args_list
        )


@pytest.mark.parametrize("version", ["23.26.3.0.0", "23.26.4.1.0", "23.27.1.0.0"])
@pytest.mark.parametrize("name", ["DOCS", '"DOCS"'])
@pytest.mark.asyncio
async def test_older_native_vecdb_accepts_both_uppercase_spellings(
    database, version, name
):
    _, conn, cursor, _ = database
    conn.version = version
    for backend in ("auto", "vecdb"):
        cursor.execute.reset_mock()
        assert await select(database, name, backend) == "vecdb"
        assert [call.args[0] for call in cursor.execute.call_args_list] == [
            'SELECT id, text, metadata, embedding FROM "DOCS" WHERE ROWNUM < 1',
            _vecdb_schema.VECDB_CAPABILITY_SQL,
        ]


@pytest.mark.parametrize("factory", [False, True])
@pytest.mark.parametrize("name", ["langchain", "Mixed", '"Mixed"', '"Mixed.Dot"'])
@pytest.mark.asyncio
async def test_restricted_explicit_vecdb_names_never_create(database, factory, name):
    asynchronous, conn, cursor, state = database
    conn.version = "23.26.4.1.0"
    with pytest.raises(ValueError, match="uppercase table names.*23.27.2"):
        if factory:
            kwargs = dict(client=conn, table_name=name, backend="vecdb")
            if asynchronous:
                await OracleVS.afrom_texts(["seed"], Embedding(), **kwargs)
            else:
                OracleVS.from_texts(["seed"], Embedding(), **kwargs)
        elif asynchronous:
            await OracleVS.acreate(conn, Embedding(), name, backend="vecdb")
        else:
            OracleVS(conn, Embedding(), name, backend="vecdb")
    assert not state["exists"]
    assert not any("CREATE" in c.args[0].upper() for c in cursor.execute.call_args_list)
    cursor.executemany.assert_not_called()


@pytest.mark.parametrize(
    "backend_options", [{}, {"backend": "auto"}, {"backend": "vecdb"}]
)
@pytest.mark.asyncio
async def test_reopen_existing_vecdb_with_public_name_on_old_server(
    database, backend_options
):
    asynchronous, conn, cursor, state = database
    conn.version = "23.27.1.0.0"
    state["catalog"] = CURRENT_COLUMNS
    if asynchronous:
        store = await OracleVS.acreate(conn, Embedding(), "DOCS", backend="vecdb")
        reopened = await OracleVS.acreate(
            conn, Embedding(), store.table_name, **backend_options
        )
    else:
        store = OracleVS(conn, Embedding(), "DOCS", backend="vecdb")
        reopened = OracleVS(conn, Embedding(), store.table_name, **backend_options)

    assert reopened.backend == store.backend == "vecdb"
    assert reopened.table_name == store.table_name == '"DOCS"'
    assert not any("CREATE" in c.args[0].upper() for c in cursor.execute.call_args_list)


@pytest.mark.parametrize("name", ['"Mixed"', '"DOCS.EXTRA"'])
@pytest.mark.asyncio
async def test_existing_unsupported_vecdb_name_on_old_server_never_uses_sql(
    database, name
):
    database[1].version = "23.26.4.1.0"
    database[3]["catalog"] = CURRENT_COLUMNS
    for backend in ("auto", "vecdb"):
        with pytest.raises(ValueError, match="uppercase table names.*23.27.2"):
            await select(database, name, backend)


@pytest.mark.parametrize("name", ["ALIAS", '"alias.dot"', '"OWNER"."ALIAS"'])
@pytest.mark.asyncio
async def test_resolved_sql_layout_precedes_capability_and_name_checks(database, name):
    _, _, cursor, state = database
    state.update(resolved=SQL_COLUMNS, synonym=True, exists=True)
    assert await select(database, name) == "sql"
    assert await select(database, name, "sql") == "sql"
    with pytest.raises(ValueError, match="ordinary OracleVS"):
        await select(database, name, "vecdb")
    assert not cursor.callproc.called
    assert not any(
        c.args[0].startswith("SELECT *") for c in cursor.execute.call_args_list
    )
    assert not any(
        "procedure_name = 'SEARCH'" in c.args[0] for c in cursor.execute.call_args_list
    )


@pytest.mark.asyncio
async def test_factory_writes_through_sql_synonym_without_creation(database):
    asynchronous, conn, cursor, state = database
    state.update(resolved=SQL_COLUMNS, synonym=True, exists=True)
    kwargs = {"client": conn, "table_name": '"alias.dot"', "ids": ["seed"]}
    if asynchronous:
        store = await OracleVS.afrom_texts(["seed"], Embedding(), **kwargs)
    else:
        store = OracleVS.from_texts(["seed"], Embedding(), **kwargs)
    assert store.backend == "sql"
    assert cursor.executemany.call_args.args[0].startswith('INSERT INTO "alias.dot"')
    assert not any(
        c.args[0].startswith("CREATE") for c in cursor.execute.call_args_list
    )


@pytest.mark.parametrize("columns", [CURRENT_COLUMNS, {"ID", "PAYLOAD"}])
@pytest.mark.asyncio
async def test_resolved_incompatible_layout_is_not_an_ordinary_sql_table(
    database, columns
):
    database[3].update(resolved=columns, synonym=True)
    with pytest.raises(ValueError, match="SQL backend|Incompatible"):
        await select(database, "ALIAS", "sql")


@pytest.mark.asyncio
async def test_existing_case_sensitive_vecdb_table_never_falls_back(database):
    database[3]["catalog"] = CURRENT_COLUMNS
    assert await select(database, '"Mixed"') == "vecdb"


@pytest.mark.parametrize("code", [980, 1775, 1031, 2019, 12514])
@pytest.mark.asyncio
async def test_synonym_access_and_resolution_errors_never_become_missing(
    database, code
):
    asynchronous, conn, cursor, state = database
    error = database_error(code)
    state.update(error=error, synonym=True)
    with pytest.raises(oracledb.DatabaseError) as caught:
        await select(database, "ALIAS")
    assert caught.value is error
    with pytest.raises(RuntimeError) as constructor_error:
        if asynchronous:
            await OracleVS.acreate(conn, Embedding(), "ALIAS")
        else:
            OracleVS(conn, Embedding(), "ALIAS")
    assert constructor_error.value.__cause__ is error
    assert [call.args[0] for call in cursor.execute.call_args_list] == [
        'SELECT id, text, metadata, embedding FROM "ALIAS" WHERE ROWNUM < 1'
    ] * 2
