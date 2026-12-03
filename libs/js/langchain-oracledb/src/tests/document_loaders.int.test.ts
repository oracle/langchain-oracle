/* eslint-disable no-process-env */
import { describe, test, expect, beforeAll, afterAll } from "vitest";
import * as url from "node:url";
import * as path from "node:path";
import oracledb from "oracledb";
import { Document } from "@langchain/core/documents";
import {
  OracleDocLoader,
  OracleQueryResultLoader,
  ErrorCode,
} from "../index.js";

describe("OracleDocLoader", () => {
  test("Test loading PDF from file", async () => {
    const filePath = path.resolve(
      path.dirname(url.fileURLToPath(import.meta.url)),
      "./example_data/1706.03762.pdf"
    );
    const pref = { file: filePath };
    const connection = await oracledb.getConnection({
      user: process.env.ORACLE_USERNAME,
      password: process.env.ORACLE_PASSWORD,
      connectString: process.env.ORACLE_DSN,
    });
    const loader = new OracleDocLoader(connection, pref);
    const docs = await loader.load();
    await connection.close();

    expect(docs.length).toBe(1);
    expect(docs[0].pageContent).toContain("Transformer");
  });

  test("Test loading from directory", async () => {
    const filePath = path.resolve(
      path.dirname(url.fileURLToPath(import.meta.url)),
      "./example_data"
    );
    const connection = await oracledb.getConnection({
      user: process.env.ORACLE_USERNAME,
      password: process.env.ORACLE_PASSWORD,
      connectString: process.env.ORACLE_DSN,
    });
    const pref = {
      dir: filePath,
    };
    const loader = new OracleDocLoader(connection, pref);
    const docs = await loader.load();
    await connection.close();

    expect(docs.length).toBeGreaterThanOrEqual(1);
  });

  test("Test loading from table", async () => {
    const tableName = "LC_DOC_LOADER_TEST";
    const connection = await oracledb.getConnection({
      user: process.env.ORACLE_USERNAME,
      password: process.env.ORACLE_PASSWORD,
      connectString: process.env.ORACLE_DSN,
    });

    try {
      await connection.execute(`DROP TABLE IF EXISTS ${tableName} PURGE`);
      await connection.execute(`CREATE TABLE ${tableName} (text CLOB)`);
      await connection.execute(
        `INSERT INTO ${tableName} (text) VALUES (:content)`,
        {
          content: "Oracle document loader table integration test content.",
        },
        { autoCommit: true }
      );

      const pref = {
        owner: process.env.ORACLE_USERNAME,
        tablename: tableName,
        colname: "TEXT",
      };
      const loader = new OracleDocLoader(connection, pref);
      const docs = await loader.load();

      expect(docs.length).toBeGreaterThanOrEqual(1);
      expect(docs[0].pageContent).toContain("Oracle document loader");
    } finally {
      await connection.execute(`DROP TABLE IF EXISTS ${tableName} PURGE`);
      await connection.close();
    }
  });
});

describe("OracleQueryResultLoader", () => {
  let pool: oracledb.Pool;

  beforeAll(async () => {
    pool = await oracledb.createPool({
      user: process.env.ORACLE_USERNAME,
      password: process.env.ORACLE_PASSWORD,
      connectString: process.env.ORACLE_DSN,
    });
  });

  afterAll(async () => {
    await pool.close();
  });

  test("creates one document for each query row", async () => {
    const loader = new OracleQueryResultLoader({
      dbSource: pool,
      query: "SELECT level AS n FROM DUAL CONNECT BY level <= 5",
    });

    const docs = await loader.load();
    expect(docs).toHaveLength(5);
    // eslint-disable-next-line no-instanceof/no-instanceof
    expect(docs.every((doc) => doc instanceof Document)).toBe(true);
  });

  test("serializes all row columns into pageContent", async () => {
    const loader = new OracleQueryResultLoader({
      dbSource: pool,
      query: "SELECT 'hello' AS greeting, 'world' AS target FROM DUAL",
    });

    const docs = await loader.load();
    expect(docs[0].pageContent).toContain("hello");
    expect(docs[0].pageContent).toContain("world");
  });

  test("overrides the global fetch handler and preserves large IDs with TO_CHAR", async () => {
    const query = "SELECT id FROM (SELECT 9007199254740993 AS id FROM DUAL)";
    const connection = await pool.getConnection();
    const previousHandler = oracledb.fetchTypeHandler;
    try {
      oracledb.fetchTypeHandler = (column) =>
        column.dbType === oracledb.DB_TYPE_NUMBER
          ? { type: oracledb.STRING }
          : undefined;

      // The global handler fetches the ID as a string
      const direct = await connection.execute(query, [], {
        outFormat: oracledb.OUT_FORMAT_OBJECT,
      });
      expect(direct.rows).toEqual([{ ID: "9007199254740993" }]);

      // Even though the global handler requests a string, the loader uses its
      // own handler and fetches the ID as a rounded number
      const loader = new OracleQueryResultLoader({
        dbSource: connection,
        query,
        metadata: ["ID"],
      });
      const [document] = await loader.load();
      expect(JSON.parse(document.pageContent).ID).toBe(9007199254740992);
      expect(document.metadata.ID).toBe(9007199254740992);

      // TO_CHAR preserves the exact representation
      const textLoader = new OracleQueryResultLoader({
        dbSource: connection,
        query:
          "SELECT TO_CHAR(id) AS id FROM (SELECT 9007199254740993 AS id FROM DUAL)",
        metadata: ["ID"],
      });
      const [textDocument] = await textLoader.load();
      expect(JSON.parse(textDocument.pageContent).ID).toBe("9007199254740993");
      expect(textDocument.metadata.ID).toBe("9007199254740993");
    } finally {
      oracledb.fetchTypeHandler = previousHandler;
      await connection.close();
    }
  });

  test("materializes CLOB columns into pageContent", async () => {
    const loader = new OracleQueryResultLoader({
      dbSource: pool,
      query:
        "SELECT TO_CLOB('CLOB integration test content') AS content FROM DUAL",
    });

    const docs = await loader.load();

    expect(docs).toHaveLength(1);
    expect(JSON.parse(docs[0].pageContent)).toEqual({
      CONTENT: "CLOB integration test content",
    });
  });

  test("fetches NCLOB and BLOB values into content and metadata", async () => {
    const loader = new OracleQueryResultLoader({
      dbSource: pool,
      query: `SELECT TO_NCLOB('Unicode: café') AS text,
                     TO_BLOB(HEXTORAW('00017FFF')) AS binary FROM DUAL`,
      metadata: ["TEXT", "BINARY"],
    });

    const [document] = await loader.load();
    const binary = Buffer.from([0, 1, 127, 255]);

    expect(JSON.parse(document.pageContent)).toEqual({
      TEXT: "Unicode: café",
      BINARY: binary.toJSON(),
    });
    expect(document.metadata.TEXT).toBe("Unicode: café");
    expect(Buffer.isBuffer(document.metadata.BINARY)).toBe(true);
    expect(document.metadata.BINARY).toEqual(binary);
  });

  test("normalizes dates and timestamps in content and metadata", async () => {
    const connection = await pool.getConnection();
    try {
      const loader = new OracleQueryResultLoader({
        dbSource: connection,
        query: `SELECT DATE '2026-01-02' AS date_value,
                       TIMESTAMP '2026-01-02 03:04:05' AS timestamp_value,
                       TO_TIMESTAMP_TZ('2026-01-02 03:04:05 +02:00',
                         'YYYY-MM-DD HH24:MI:SS TZH:TZM') AS tz_value,
                       CAST(TO_TIMESTAMP_TZ('2026-01-02 03:04:05 +02:00',
                         'YYYY-MM-DD HH24:MI:SS TZH:TZM')
                         AS TIMESTAMP WITH LOCAL TIME ZONE) AS ltz_value
                FROM DUAL`,
        metadata: ["DATE_VALUE", "TIMESTAMP_VALUE", "TZ_VALUE", "LTZ_VALUE"],
      });
      const [document] = await loader.load();
      // DATE and TIMESTAMP use the application's local timezone.
      const expected = {
        DATE_VALUE: new Date(2026, 0, 2).toISOString(),
        TIMESTAMP_VALUE: new Date(2026, 0, 2, 3, 4, 5).toISOString(),
        TZ_VALUE: "2026-01-02T01:04:05.000Z",
        LTZ_VALUE: "2026-01-02T01:04:05.000Z",
      };
      expect(JSON.parse(document.pageContent)).toEqual(expected);
      expect(document.metadata).toEqual(expected);
    } finally {
      await connection.close();
    }
  });

  test.each(["FLOAT32", "FLOAT64", "INT8"])(
    "normalizes %s vectors in content and metadata",
    async (format) => {
      const loader = new OracleQueryResultLoader({
        dbSource: pool,
        query: `SELECT TO_VECTOR('[1, -2, 3]', 3, ${format}) AS embedding FROM DUAL`,
        metadata: ["EMBEDDING"],
      });
      const [document] = await loader.load();
      expect(JSON.parse(document.pageContent)).toEqual({
        EMBEDDING: [1, -2, 3],
      });
      expect(Array.isArray(document.metadata.EMBEDDING)).toBe(true);
      expect(document.metadata.EMBEDDING).toEqual([1, -2, 3]);
    }
  );

  test("includes only configured columns in document metadata", async () => {
    const loader = new OracleQueryResultLoader({
      dbSource: pool,
      query: "SELECT 1 AS id, 'Alice' AS name, 'ENG' AS dept FROM DUAL",
      metadata: ["ID", "DEPT"],
    });

    const docs = await loader.load();
    expect(docs[0].metadata).toEqual({ ID: 1, DEPT: "ENG" });
    expect("NAME" in docs[0].metadata).toBe(false);
  });

  test("returns no documents when the query returns no rows", async () => {
    const loader = new OracleQueryResultLoader({
      dbSource: pool,
      query: "SELECT 1 AS n FROM DUAL WHERE 1=0",
    });

    expect(await loader.load()).toEqual([]);
  });

  test("returns equivalent documents across repeated load calls", async () => {
    const loader = new OracleQueryResultLoader({
      dbSource: pool,
      query: "SELECT 42 AS val FROM DUAL",
    });

    const docs1 = await loader.load();
    const docs2 = await loader.load();

    expect(docs1.length).toEqual(docs2.length);
    expect(docs1).toEqual(docs2);
  });

  test("executes a SELECT query with named binds", async () => {
    const loader = new OracleQueryResultLoader({
      dbSource: pool,
      query: `
        SELECT 3 AS n
        FROM DUAL
        WHERE 3 = :target
      `,
      binds: { target: 3 },
    });

    const documents = await loader.load();

    expect(documents).toHaveLength(1);
    expect(JSON.parse(documents[0].pageContent)).toEqual({ N: 3 });
  });

  test("executes a SELECT query with positional binds", async () => {
    const loader = new OracleQueryResultLoader({
      dbSource: pool,
      query: "SELECT 3 AS n FROM DUAL WHERE 3 = :1",
      binds: [3],
    });

    const documents = await loader.load();

    expect(documents).toHaveLength(1);
    expect(JSON.parse(documents[0].pageContent)).toEqual({ N: 3 });
  });

  test("preserves quoted column names in metadata", async () => {
    const loader = new OracleQueryResultLoader({
      dbSource: pool,
      query: `SELECT 1 AS "documentId", 'text' AS "Content" FROM DUAL`,
      metadata: ["documentId"],
    });

    const [document] = await loader.load();

    expect(document.metadata).toEqual({ documentId: 1 });
    expect(document.metadata).not.toHaveProperty("DOCUMENTID");
  });

  test("rejects DML without executing it", async () => {
    const tableName = "LC_QUERY_LOADER_DML_TEST";
    const connection = await pool.getConnection();

    try {
      await connection.execute(`DROP TABLE IF EXISTS ${tableName} PURGE`);
      await connection.execute(`CREATE TABLE ${tableName} (id NUMBER)`);
      await connection.execute(`INSERT INTO ${tableName} (id) VALUES (1)`, [], {
        autoCommit: true,
      });

      const loader = new OracleQueryResultLoader({
        dbSource: pool,
        query: `DELETE FROM ${tableName}`,
      });

      await expect(loader.load()).rejects.toMatchObject({
        code: ErrorCode.VALIDATION_INVALID_INPUT,
      });

      const result = await connection.execute<[number]>(
        `SELECT COUNT(*) FROM ${tableName}`
      );

      expect(result.rows?.[0][0]).toBe(1);
    } finally {
      await connection.execute(`DROP TABLE IF EXISTS ${tableName} PURGE`);
      await connection.close();
    }
  });
});
