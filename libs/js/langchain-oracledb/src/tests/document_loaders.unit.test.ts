import oracledb from "oracledb";
import { afterEach, describe, expect, test, vi } from "vitest";
import { ErrorCode } from "../errors.js";
import {
  OracleQueryResultLoader,
  type OracleQueryResultLoaderParams,
} from "../document_loaders.js";

function mockConnection(rows: Record<string, unknown>[] = []) {
  let index = 0;
  const resultSet = {
    getRows: vi.fn(async (count: number) => {
      const batch = rows.slice(index, index + count);
      index += batch.length;
      return batch;
    }),
    close: vi.fn().mockResolvedValue(undefined),
  };
  const execute = vi.fn().mockResolvedValue({ resultSet });
  const close = vi.fn().mockResolvedValue(undefined);
  const getStatementInfo = vi.fn().mockResolvedValue({
    statementType: oracledb.STMT_TYPE_SELECT,
  });

  const connection = {
    getStatementInfo,
    execute,
    close,
  } as unknown as oracledb.Connection;

  return {
    getStatementInfo,
    resultSet,
    connection,
    execute,
    close,
  };
}

function makeLoader(
  dbSource: OracleQueryResultLoaderParams["dbSource"],
  overrides: Partial<OracleQueryResultLoaderParams> = {}
): OracleQueryResultLoader {
  return new OracleQueryResultLoader({
    dbSource,
    query: "SELECT * FROM T",
    ...overrides,
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("OracleQueryResultLoader", () => {
  describe("constructor", () => {
    test("stores the provided query", () => {
      const { connection } = mockConnection();

      const loader = makeLoader(connection, {
        query: "SELECT 1 FROM DUAL",
      });

      expect(loader.query).toBe("SELECT 1 FROM DUAL");
    });

    test("leaves optional settings undefined by default", () => {
      const { connection } = mockConnection();
      const loader = makeLoader(connection);

      expect(loader.metadata).toBeUndefined();
      expect(loader.binds).toBeUndefined();
    });

    test("stores optional metadata and binds", () => {
      const { connection } = mockConnection();
      const binds = { id: 42 };

      const loader = makeLoader(connection, {
        metadata: ["ID", "NAME"],
        binds,
      });

      expect(loader.metadata).toEqual(["ID", "NAME"]);
      expect(loader.binds).toBe(binds);
    });
  });

  describe("query execution", () => {
    test("rejects a DELETE statement before calling execute", async () => {
      const { connection, execute, getStatementInfo } = mockConnection();
      getStatementInfo.mockResolvedValue({
        statementType: oracledb.STMT_TYPE_DELETE,
      });
      const loader = makeLoader(connection, { query: "DELETE FROM T" });

      await expect(loader.load()).rejects.toMatchObject({
        code: ErrorCode.VALIDATION_INVALID_INPUT,
        message: "OracleQueryResultLoader only supports SELECT statements.",
      });
      expect(getStatementInfo).toHaveBeenCalledWith("DELETE FROM T");
      expect(execute).not.toHaveBeenCalled();
    });

    test("passes named binds to execute", async () => {
      const { connection, execute } = mockConnection();

      const loader = makeLoader(connection, {
        query: "SELECT * FROM T WHERE ID = :id",
        binds: { id: 1 },
      });

      await loader.load();

      expect(execute).toHaveBeenCalledWith(
        "SELECT * FROM T WHERE ID = :id",
        { id: 1 },
        {
          outFormat: oracledb.OUT_FORMAT_OBJECT,
          fetchTypeHandler: expect.any(Function),
          resultSet: true,
        }
      );
    });

    test("passes positional binds to execute", async () => {
      const { connection, execute } = mockConnection();

      const loader = makeLoader(connection, {
        query: "SELECT * FROM T WHERE ID = :1",
        binds: [42],
      });

      await loader.load();

      expect(execute).toHaveBeenCalledWith(
        "SELECT * FROM T WHERE ID = :1",
        [42],
        {
          outFormat: oracledb.OUT_FORMAT_OBJECT,
          fetchTypeHandler: expect.any(Function),
          resultSet: true,
        }
      );
    });

    test("ignores configured metadata columns absent from the result", async () => {
      const { connection } = mockConnection([{ ID: 1 }]);

      const loader = makeLoader(connection, {
        metadata: ["DOES_NOT_EXIST"],
      });

      const [document] = await loader.load();

      expect(document.metadata).toEqual({});
    });
  });

  test("configures LOB fetching and normalizes dates and vectors", async () => {
    const { connection, execute } = mockConnection();
    await makeLoader(connection).load();
    const handler = execute.mock.calls[0][2].fetchTypeHandler;
    for (const dbType of [oracledb.DB_TYPE_CLOB, oracledb.DB_TYPE_NCLOB]) {
      expect(handler({ dbType })).toEqual({ type: oracledb.STRING });
    }
    expect(handler({ dbType: oracledb.DB_TYPE_BLOB })).toEqual({
      type: oracledb.BUFFER,
    });
    for (const dbType of [
      oracledb.DB_TYPE_DATE,
      oracledb.DB_TYPE_TIMESTAMP,
      oracledb.DB_TYPE_TIMESTAMP_TZ,
      oracledb.DB_TYPE_TIMESTAMP_LTZ,
    ]) {
      const { converter } = handler({ dbType });
      expect(converter(new Date("2026-01-02T03:04:05Z"))).toBe(
        "2026-01-02T03:04:05.000Z"
      );
      expect(converter(null)).toBeNull();
    }
    const { converter } = handler({ dbType: oracledb.DB_TYPE_VECTOR });
    expect(converter(new Float32Array([1, 2]))).toEqual([1, 2]);
    expect(converter(new Float64Array([1, 2]))).toEqual([1, 2]);
    expect(converter(new Int8Array([1, 2]))).toEqual([1, 2]);
    expect(converter(null)).toBeNull();
    const view = new DataView(new ArrayBuffer(8));
    expect(converter(view)).toBe(view);
    expect(handler({ dbType: oracledb.DB_TYPE_NUMBER })).toBeUndefined();
  });

  describe("document creation", () => {
    test("closes the result set after consuming all rows", async () => {
      const { connection, resultSet } = mockConnection([{ ID: 1 }]);
      await makeLoader(connection).load();
      // First call returns the available row.
      // Second call confirms there are no more rows.
      expect(resultSet.getRows).toHaveBeenCalledTimes(2);
      expect(resultSet.close).toHaveBeenCalledOnce();
    });

    test("closes the result set when reading a LOB fails", async () => {
      const error = new Error("LOB read failed");
      const { connection, resultSet } = mockConnection();
      resultSet.getRows.mockRejectedValue(error);
      await expect(makeLoader(connection).load()).rejects.toMatchObject({
        cause: error,
      });
      expect(resultSet.close).toHaveBeenCalledOnce();
    });

    test("preserves both fetch and result set cleanup errors", async () => {
      const error = new Error("Fetch failed");
      const closeError = new Error("Close failed");
      const { connection, resultSet } = mockConnection();
      resultSet.getRows.mockRejectedValue(error);
      resultSet.close.mockRejectedValue(closeError);
      await expect(makeLoader(connection).load()).rejects.toMatchObject({
        cause: { errors: [error, closeError] },
      });
      expect(resultSet.close).toHaveBeenCalledOnce();
    });

    test("creates one document per row", async () => {
      const { connection } = mockConnection([{ ID: 1 }, { ID: 2 }, { ID: 3 }]);

      const documents = await makeLoader(connection).load();

      expect(documents).toHaveLength(3);
    });

    test("returns all rows across multiple batches in order without duplicates", async () => {
      const rows = Array.from({ length: 205 }, (_, index) => ({
        ID: index + 1,
      }));
      const { connection, resultSet } = mockConnection(rows);

      const documents = await makeLoader(connection).load();

      expect(documents).toHaveLength(205);
      expect(
        documents.map((document) => JSON.parse(document.pageContent))
      ).toEqual(rows);
      expect(resultSet.getRows).toHaveBeenCalledTimes(4);
      expect(resultSet.getRows).toHaveBeenCalledWith(100);
      expect(resultSet.close).toHaveBeenCalledOnce();
    });

    test("serializes the complete row and selects metadata", async () => {
      const { connection } = mockConnection([
        {
          ID: 7,
          TEXT: "hello",
          CATEGORY: "docs",
          IGNORED: true,
        },
      ]);

      const loader = makeLoader(connection, {
        metadata: ["ID", "CATEGORY"],
      });

      const documents = await loader.load();

      expect(documents[0].pageContent).toBe(
        '{"ID":7,"TEXT":"hello","CATEGORY":"docs","IGNORED":true}'
      );
      expect(documents[0].metadata).toEqual({
        ID: 7,
        CATEGORY: "docs",
      });
    });

    test("serializes LOB values materialized by the driver", async () => {
      const { connection } = mockConnection([
        {
          ID: 1,
          TEXT: "LOB content",
        },
      ]);

      const loader = makeLoader(connection);
      const documents = await loader.load();

      expect(JSON.parse(documents[0].pageContent)).toEqual({
        ID: 1,
        TEXT: "LOB content",
      });
    });

    test("returns an empty array when the query returns no rows", async () => {
      const { connection } = mockConnection();

      await expect(makeLoader(connection).load()).resolves.toEqual([]);
    });

    test("serializes bigint values as strings", async () => {
      const { connection } = mockConnection([
        {
          ID: 9223372036854775807n,
        },
      ]);

      const documents = await makeLoader(connection).load();

      expect(documents[0].pageContent).toBe('{"ID":"9223372036854775807"}');
    });
  });
});
