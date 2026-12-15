from __future__ import annotations

import asyncio
import functools
import logging
import re
import uuid
from contextlib import asynccontextmanager, contextmanager
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Callable,
    Iterator,
    Optional,
    TypeVar,
    cast,
)

import oracledb

if TYPE_CHECKING:
    from oracledb import AsyncConnection, Connection

logger = logging.getLogger(__name__)

INTERNAL_ID_KEY = "__orcl_internal_doc_id"


class DistanceStrategy(str, Enum):
    """Enumerator of the distance strategies for calculating distances
    between vectors.

    Vendored from ``langchain_community.vectorstores.utils`` so that this
    package does not depend on ``langchain-community``.
    """

    EUCLIDEAN_DISTANCE = "EUCLIDEAN_DISTANCE"
    MAX_INNER_PRODUCT = "MAX_INNER_PRODUCT"
    DOT_PRODUCT = "DOT_PRODUCT"
    JACCARD = "JACCARD"
    COSINE = "COSINE"


# define a type variable that can be any kind of function
T = TypeVar("T", bound=Callable[..., Any])


def _clear_session_proxy(cursor: Any) -> None:
    cursor.execute("begin sys.utl_http.set_proxy(:proxy); end;", proxy=None)


async def _aclear_session_proxy(cursor: Any) -> None:
    await cursor.execute("begin sys.utl_http.set_proxy(:proxy); end;", proxy=None)


@contextmanager
def _get_connection(client: Any) -> Iterator[Connection]:
    # check if ConnectionPool exists
    connection_pool_class = getattr(oracledb, "ConnectionPool", None)

    if isinstance(client, oracledb.Connection):
        yield client
    elif connection_pool_class and isinstance(client, connection_pool_class):
        with client.acquire() as connection:
            yield connection
    else:
        valid_types = "oracledb.Connection"
        if connection_pool_class:
            valid_types += " or oracledb.ConnectionPool"
        raise TypeError(
            f"Expected client of type {valid_types}, got {type(client).__name__}"
        )


@asynccontextmanager
async def _aget_connection(client: Any) -> AsyncIterator[AsyncConnection]:
    # check if ConnectionPool exists
    connection_pool_class = getattr(oracledb, "AsyncConnectionPool", None)

    if isinstance(client, oracledb.AsyncConnection):
        yield client
    elif connection_pool_class and isinstance(client, connection_pool_class):
        async with client.acquire() as connection:
            yield connection
    else:
        valid_types = "oracledb.AsyncConnection"
        if connection_pool_class:
            valid_types += " or oracledb.AsyncConnectionPool"
        raise TypeError(
            f"Expected client of type {valid_types}, got {type(client).__name__}"
        )


def _handle_exceptions(func: T) -> T:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except oracledb.Error as db_err:
            # Handle a known type of error (e.g., DB-related) specifically
            logger.exception("DB-related error occurred.")
            raise RuntimeError(
                "Failed due to a DB error: {}".format(db_err)
            ) from db_err
        except RuntimeError as runtime_err:
            # Handle a runtime error
            logger.exception("Runtime error occurred.")
            raise RuntimeError(
                "Failed due to a runtime error: {}".format(runtime_err)
            ) from runtime_err
        except ValueError as val_err:
            # Handle another known type of error specifically
            logger.exception("Validation error.")
            raise ValueError("Validation failed: {}".format(val_err)) from val_err
        except Exception as e:
            # Generic handler for all other exceptions
            logger.exception("An unexpected error occurred: {}".format(e))
            raise RuntimeError("Unexpected error: {}".format(e)) from e

    return cast(T, wrapper)


def _quote_indentifier(name: str) -> str:
    name = name.strip()
    reg = r'^(?:"[^"]+"|[^".]+)(?:\.(?:"[^"]+"|[^".]+))*$'
    pattern_validate = re.compile(reg)

    if not pattern_validate.match(name):
        raise ValueError(f"Identifier name {name} is not valid.")

    pattern_match = r'"([^"]+)"|([^".]+)'
    groups = re.findall(pattern_match, name)
    groups = [m[0] or m[1] for m in groups]
    groups = [f'"{g}"' for g in groups]

    return ".".join(groups)


def _validate_indentifier(name: str):
    name = name.strip()
    reg = r'^(?:"[^"]+"|[^".]+)(?:\.(?:"[^"]+"|[^".]+))*$'
    pattern_validate = re.compile(reg)

    if not pattern_validate.match(name):
        raise ValueError(f"Identifier name {name} is not valid.")


def _ahandle_exceptions(func: T) -> T:
    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return await func(*args, **kwargs)
        except oracledb.Error as db_err:
            # Handle a known type of error (e.g., DB-related) specifically
            logger.exception("DB-related error occurred.")
            raise RuntimeError(
                "Failed due to a DB error: {}".format(db_err)
            ) from db_err
        except RuntimeError as runtime_err:
            # Handle a runtime error
            logger.exception("Runtime error occurred.")
            raise RuntimeError(
                "Failed due to a runtime error: {}".format(runtime_err)
            ) from runtime_err
        except ValueError as val_err:
            # Handle another known type of error specifically
            logger.exception("Validation error.")
            raise ValueError("Validation failed: {}".format(val_err)) from val_err
        except Exception as e:
            # Generic handler for all other exceptions
            logger.exception("An unexpected error occurred: {}".format(e))
            raise RuntimeError("Unexpected error: {}".format(e)) from e

    return cast(T, wrapper)


def _table_exists(connection: Connection, table_name: str) -> bool:
    try:
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT 1 FROM {table_name} WHERE ROWNUM < 1")
            return True
    except oracledb.DatabaseError as ex:
        err_obj = ex.args
        if err_obj[0].code == 942:
            return False
        raise


async def _atable_exists(connection: AsyncConnection, table_name: str) -> bool:
    try:
        with connection.cursor() as cursor:
            await cursor.execute(f"SELECT 1 FROM {table_name} WHERE ROWNUM < 1")
            return True
    except oracledb.DatabaseError as ex:
        err_obj = ex.args
        if err_obj[0].code == 942:
            return False
        raise


@_handle_exceptions
def drop_table_purge(client: Any, table_name: str, *, backend: str = "auto") -> None:
    """Drop a table using its owning backend; missing tables are a no-op.

    Package-recognized VecDB tables use SYS.DBMS_VECTOR_DATABASE.DROP_VECTOR_TABLE;
    REST clients use the public SDK drop API. Ordinary tables use DROP TABLE PURGE.
    Column names alone never establish VecDB ownership.
    An explicit backend that conflicts with table ownership raises ValueError.
    Package failures propagate without falling back to SQL DDL.
    """
    from ._vecdb_adapter import (
        RestTransport,
        is_sdk_client,
    )
    from ._vecdb_native import NativeTransport
    from ._vecdb_schema import (
        _is_vecdb_table,
        _sql_layout,
        parse_version,
    )

    if backend not in {"auto", "sql", "vecdb"}:
        raise ValueError("backend must be 'auto', 'sql', or 'vecdb'")
    table_name = _quote_indentifier(table_name)
    if is_sdk_client(client):
        if backend == "sql":
            raise ValueError("REST VecDB clients cannot drop ordinary SQL tables")
        rest = RestTransport(client)
        try:
            rest.call("drop_vector_table", name=table_name.replace('"', ""))
        except Exception as exc:
            if getattr(exc, "status", None) != 404:
                raise
        return
    with _get_connection(client) as connection:
        transport = NativeTransport(connection, parse_version(connection.version))
        with connection.cursor() as cursor:
            kind = _sql_layout(cursor, table_name)
            if kind == "missing":
                return
            vecdb = kind != "sql" and _is_vecdb_table(cursor, table_name)
        if backend == "sql" and vecdb:
            raise ValueError("Cannot drop a registered VecDB table with backend='sql'")
        if backend == "vecdb" and not vecdb:
            raise ValueError("Cannot drop an ordinary SQL table through VecDB")
        if vecdb:
            transport.call("drop_vector_table", name=table_name)
        else:
            with connection.cursor() as cursor:
                cursor.execute(f"DROP TABLE {table_name} PURGE")
        logger.info("Table %s dropped successfully", table_name)


@_ahandle_exceptions
async def adrop_table_purge(
    client: Any, table_name: str, *, backend: str = "auto"
) -> None:
    """Async drop_table_purge with the same backend and failure contracts."""
    from ._vecdb_adapter import is_sdk_client
    from ._vecdb_native import AsyncNativeTransport
    from ._vecdb_schema import (
        _ais_vecdb_table,
        _asql_layout,
        parse_version,
    )

    if backend not in {"auto", "sql", "vecdb"}:
        raise ValueError("backend must be 'auto', 'sql', or 'vecdb'")
    if is_sdk_client(client):
        await asyncio.to_thread(drop_table_purge, client, table_name, backend=backend)
        return
    table_name = _quote_indentifier(table_name)
    async with _aget_connection(client) as connection:
        transport = AsyncNativeTransport(connection, parse_version(connection.version))
        with connection.cursor() as cursor:
            kind = await _asql_layout(cursor, table_name)
            if kind == "missing":
                return
            vecdb = kind != "sql" and await _ais_vecdb_table(cursor, table_name)
        if backend == "sql" and vecdb:
            raise ValueError("Cannot drop a registered VecDB table with backend='sql'")
        if backend == "vecdb" and not vecdb:
            raise ValueError("Cannot drop an ordinary SQL table through VecDB")
        if vecdb:
            await transport.acall("drop_vector_table", name=table_name)
        else:
            with connection.cursor() as cursor:
                await cursor.execute(f"DROP TABLE {table_name} PURGE")
        logger.info("Table %s dropped successfully", table_name)


@_handle_exceptions
def _index_exists(
    connection: Connection, index_name: str, table_name: Optional[str] = None
) -> bool:
    # check if the index exists
    query = f"""
        SELECT index_name 
        FROM all_indexes 
        WHERE index_name = :idx_name
        {"AND table_name = :table_name" if table_name else ""} 
        """

    # this is an internal method, index_name and table_name comes with double quotes
    index_name = index_name.replace('"', "")
    if table_name:
        table_name = table_name.replace('"', "")

    with connection.cursor() as cursor:
        # execute the query
        if table_name:
            cursor.execute(
                query,
                idx_name=index_name,
                table_name=table_name,
            )
        else:
            cursor.execute(query, idx_name=index_name)
        result = cursor.fetchone()

        # check if the index exists
    return result is not None


async def _aindex_exists(
    connection: AsyncConnection, index_name: str, table_name: Optional[str] = None
) -> bool:
    # check if the index exists
    query = f"""
        SELECT index_name,  table_name
        FROM all_indexes 
        WHERE index_name = :idx_name
        {"AND table_name = :table_name" if table_name else ""} 
        """

    # this is an internal method, index_name and table_name comes with double quotes
    index_name = index_name.replace('"', "")
    if table_name:
        table_name = table_name.replace('"', "")

    with connection.cursor() as cursor:
        # execute the query
        if table_name:
            await cursor.execute(
                query,
                idx_name=index_name,
                table_name=table_name,
            )
        else:
            await cursor.execute(query, idx_name=index_name)
        result = await cursor.fetchone()

        # check if the index exists
    return result is not None


def _get_index_name(base_name: str) -> str:
    unique_id = str(uuid.uuid4()).replace("-", "")
    return f'"{base_name}_{unique_id}"'


@_handle_exceptions
def drop_index(client: Any, idx_name: str) -> None:
    """Drop a index and purge it from the database.

    Args:
        client: oracledb connection object.
        idx_name: The name of the table to drop.

    Raises:
        RuntimeError: If an error occurs while dropping the index.
    """
    from ._vecdb_adapter import is_sdk_client

    if is_sdk_client(client):
        raise ValueError("oracle-vecdb REST SDK does not support SQL index dropping")
    idx_name = _quote_indentifier(idx_name)
    with _get_connection(client) as connection:
        if _index_exists(connection, idx_name):
            with connection.cursor() as cursor:
                ddl = f"DROP INDEX {idx_name}"
                cursor.execute(ddl)
            logger.info(f"Index {idx_name} dropped successfully...")
        else:
            logger.info(f"Index {idx_name} not found...")
    return


@_ahandle_exceptions
async def adrop_index(client: Any, idx_name: str) -> None:
    """Drop a index and purge it from the database.

    Args:
        client: oracledb async connection object.
        idx_name: The name of the table to drop.

    Raises:
        RuntimeError: If an error occurs while dropping the index.
    """
    from ._vecdb_adapter import is_sdk_client

    if is_sdk_client(client):
        raise ValueError("oracle-vecdb REST SDK does not support SQL index dropping")
    idx_name = _quote_indentifier(idx_name)

    async with _aget_connection(client) as connection:
        if await _aindex_exists(connection, idx_name):
            with connection.cursor() as cursor:
                ddl = f"DROP INDEX {idx_name}"
                await cursor.execute(ddl)
            logger.info(f"Index {idx_name} dropped successfully...")
        else:
            logger.info(f"Index {idx_name} not found...")


def output_type_string_handler(cursor: Any, metadata: Any) -> Any:
    if metadata.type_code is oracledb.DB_TYPE_CLOB:
        return cursor.var(oracledb.DB_TYPE_LONG, arraysize=cursor.arraysize)
    if metadata.type_code is oracledb.DB_TYPE_NCLOB:
        return cursor.var(oracledb.DB_TYPE_LONG_NVARCHAR, arraysize=cursor.arraysize)


def _get_distance_function(distance_strategy: DistanceStrategy) -> str:
    # dictionary to map distance strategies to their corresponding function
    # names
    distance_strategy2function = {
        DistanceStrategy.EUCLIDEAN_DISTANCE: "EUCLIDEAN",
        DistanceStrategy.DOT_PRODUCT: "DOT",
        DistanceStrategy.COSINE: "COSINE",
    }

    # attempt to return the corresponding distance function
    if distance_strategy in distance_strategy2function:
        return distance_strategy2function[distance_strategy]

    # if it's an unsupported distance strategy, raise an error
    raise ValueError(f"Unsupported distance strategy: {distance_strategy}")


def _generate_accum_query(query: str, fuzzy: Optional[bool] = False) -> str:
    """Tokenize query on non-word boundaries and join with Oracle Text ACCUM.

    Behavior:
    - Splits on non-word characters, discarding empty tokens.
    - When fuzzy is False: each token is quoted: "token".
    - When fuzzy is True: wraps each token as FUZZY("token").
    - Joins tokens with ' ACCUM '.

    Examples:
    'refund policy' -> '"refund" ACCUM "policy"'
    fuzzy=True -> 'fuzzy("refund") ACCUM fuzzy("policy")'
    """
    words = re.split(r"\W+", query)
    words = [f'"{word}"' if not fuzzy else f'fuzzy("{word}")' for word in words if word]
    return " ACCUM ".join(words)
