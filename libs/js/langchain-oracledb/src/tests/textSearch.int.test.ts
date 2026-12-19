import { env } from "node:process";
import { randomUUID } from "node:crypto";
import oracledb from "oracledb";
import { OracleEmbeddings } from "../embeddings.js";
import { OracleVS } from "../vectorstores.js";
import {
  afterAll,
  beforeAll,
  beforeEach,
  describe,
  expect,
  test,
} from "vitest";
import {
  addStopword,
  createStopList,
  createPreference,
  dropTextPreference,
  createTextIndex,
  OracleTextSearchRetriever,
} from "../textSearch.js";

const hasCredentials = Boolean(
  env.ORACLE_USERNAME && env.ORACLE_PASSWORD && env.ORACLE_DSN
);

describe.skipIf(!hasCredentials)("text search integration", () => {
  let pool: oracledb.Pool;
  let client: oracledb.Connection;
  let discardSession: boolean;

  beforeAll(async () => {
    pool = await oracledb.createPool({
      user: env.ORACLE_USERNAME,
      password: env.ORACLE_PASSWORD,
      connectString: env.ORACLE_DSN,
    });
  });

  beforeEach(async () => {
    client = await pool.getConnection();
    discardSession = false;
    return () => client.close({ drop: discardSession });
  });

  function uniqueName(prefix: string) {
    return prefix + randomUUID().replace(/-/g, "").slice(0, 18).toUpperCase();
  }

  async function dropPreferenceIfExists(name: string) {
    const existing = await client.execute(
      "SELECT 1 FROM ctx_user_preferences WHERE pre_name = :name",
      { name }
    );
    if (existing.rows?.length) await dropTextPreference(client, name);
  }

  async function withTestTable(
    columns: string,
    rows: (string | number | null)[][],
    run: (table: string) => Promise<void>
  ) {
    const table = uniqueName("TS_");
    await client.execute(`CREATE TABLE ${table} (${columns})`);
    try {
      const binds = rows[0].map((_, index) => `:${index + 1}`).join(", ");
      await client.executeMany(`INSERT INTO ${table} VALUES (${binds})`, rows);
      await run(table);
    } finally {
      await client.execute(`DROP TABLE ${table} PURGE`);
    }
  }

  afterAll(async () => {
    await pool?.close();
  });

  describe("raw table search", () => {
    test("creates a structured text index and applies grouped range and null filters", async () => {
      await withTestTable(
        "id NUMBER, body CLOB, category VARCHAR2(30), price NUMBER",
        [
          [1, "warranty", "books", 10],
          [2, "warranty", "books", 20],
          [3, "warranty", "books", null],
          [4, "warranty", "books", 9],
          [5, "warranty", "books", 21],
          [6, "warranty", "hardware", null],
          [7, "refund", "books", 15],
          [8, "warranty", "hardware", 15],
        ],
        async (table) => {
          await createTextIndex(client, table + "_IDX", {
            tableName: table,
            columnName: "body",
            filterBy: ["category"],
            orderBy: ["price", "id"],
            orderByAsc: false,
            parallel: 2,
          });
          const retriever = new OracleTextSearchRetriever({
            client,
            tableName: table,
            columnName: "body",
            returnedColumns: ["id", "category"],
            returnScores: true,
          });
          const docs = await retriever.invoke("warranty", {
            topK: 10,
            filter: {
              CATEGORY: "books",
              $or: [{ PRICE: { $gte: 10, $lte: 20 } }, { PRICE: null }],
            },
          });
          for (const doc of docs) {
            expect(doc.pageContent).toBe("warranty");
            expect(doc.metadata).toMatchObject({
              category: "books",
              score: expect.any(Number),
            });
          }
          expect(
            docs.map((doc) => doc.metadata.id).sort((a, b) => a - b)
          ).toEqual([1, 2, 3]);
        }
      );
    });

    test.each([
      {
        label: "apostrophe in a filter value",
        filter: { CATEGORY: "reader's guides" },
        expected: [1],
      },
      {
        label: "non-null inequality",
        filter: { PRICE: { $ne: null } },
        expected: [1, 3],
      },
    ])("handles $label", async ({ filter, expected }) => {
      await withTestTable(
        "id NUMBER, body CLOB, category VARCHAR2(30), price NUMBER",
        [
          [1, "warranty", "reader's guides", 10],
          [2, "warranty", "books", null],
          [3, "warranty", "books", 20],
        ],
        async (table) => {
          await createTextIndex(client, table + "_IDX", {
            tableName: table,
            columnName: "body",
          });
          const retriever = new OracleTextSearchRetriever({
            client,
            tableName: table,
            columnName: "body",
            returnedColumns: ["id"],
          });
          expect(
            (await retriever.invoke("warranty", { filter }))
              .map((doc) => doc.metadata.id)
              .sort((a, b) => a - b)
          ).toEqual(expected);
        }
      );
    });

    test("keeps concurrent search filters separate", async () => {
      await withTestTable(
        '"Body" CLOB, "Category" VARCHAR2(30)',
        [
          ["warranty guide", "books"],
          ["warranty manual", "hardware"],
        ],
        async (table) => {
          await createTextIndex(client, table + "_IDX", {
            tableName: table,
            columnName: '"Body"',
          });
          const retriever = new OracleTextSearchRetriever({
            client: pool,
            tableName: table,
            columnName: '"Body"',
            returnedColumns: ['"Category"'],
            filter: { '"Category"': "books" },
            topK: 1,
          });
          const [hardware, all] = await Promise.all([
            retriever.invoke("warranty", {
              filter: { '"Category"': "hardware" },
            }),
            retriever.invoke("warranty", { filter: {}, topK: 2 }),
          ]);
          expect(hardware.map((doc) => doc.metadata.category)).toEqual([
            "hardware",
          ]);
          expect(all.map((doc) => doc.metadata.category).sort()).toEqual([
            "books",
            "hardware",
          ]);
          // per call overrides leave the default filter unchanged
          expect(
            (await retriever.invoke("warranty")).map(
              (doc) => doc.metadata.category
            )
          ).toEqual(["books"]);
        }
      );
    });
  });

  const documents = {
    combined: {
      id: "both",
      pageContent: "refund policy for premium government plans",
    },
    refund: { id: "refund", pageContent: "refund request" },
    policy: { id: "policy", pageContent: "policy review" },
    punctuation: { id: "other", pageContent: "quick, brown fox!" },
  };

  describe("pooled raw table search behavior", () => {
    let tableName: string;
    let created = false;
    beforeAll(async () => {
      tableName = uniqueName("TS_");
      const connection = await pool.getConnection();
      try {
        await connection.execute(
          `CREATE TABLE ${tableName} (external_id VARCHAR2(30), text CLOB)`
        );
        created = true;
        await connection.executeMany(
          `INSERT INTO ${tableName} VALUES (:1, :2)`,
          Object.values(documents).map(({ id, pageContent }) => [
            id,
            pageContent,
          ])
        );
        await connection.commit();
        await createTextIndex(connection, tableName + "_IDX", { tableName });
      } finally {
        await connection.close();
      }
    });
    afterAll(async () => {
      if (!created) return;
      const connection = await pool.getConnection();
      try {
        await connection.execute(`DROP TABLE ${tableName} PURGE`);
      } finally {
        await connection.close();
      }
    });
    function createRetriever(
      options: {
        topK?: number;
        returnScores?: boolean;
        operatorSearch?: boolean;
        fuzzy?: boolean;
      } = {}
    ) {
      return new OracleTextSearchRetriever({
        client: pool,
        tableName,
        columnName: "text",
        returnedColumns: ["external_id"],
        ...options,
      });
    }
    test("returns matching documents with descending numeric scores", async () => {
      const retriever = createRetriever({ topK: 10, returnScores: true });
      const docs = await retriever.invoke("refund policy");
      expect(docs.map((doc) => doc.metadata.external_id).sort()).toEqual([
        "both",
        "policy",
        "refund",
      ]);
      const scores = docs.map((doc) => doc.metadata.score);
      for (const score of scores) {
        expect(Number.isFinite(score)).toBe(true);
        expect(score).toBeGreaterThan(0);
      }
      expect(scores).toEqual([...scores].sort((a, b) => b - a));
    });

    test("applies a per call topK override", async () => {
      const retriever = createRetriever({ topK: 10 });
      expect(await retriever.invoke("refund policy", { topK: 1 })).toHaveLength(
        1
      );
      expect(await retriever.invoke("refund policy")).toHaveLength(3);
    });

    test("filters before applying topK", async () => {
      const retriever = createRetriever({ topK: 1 });

      // Both "refund" and "both" match; discover which ranks first.
      const [first] = await retriever.invoke("refund");
      const firstId = first.metadata.external_id;
      expect(["refund", "both"]).toContain(firstId);

      // Exclude that first match, keeping topK at 1.
      const remaining = await retriever.invoke("refund", {
        filter: { EXTERNAL_ID: { $ne: firstId } },
      });

      // The other match must be returned. Applying topK before filtering
      // would select the excluded match and leave an empty result.
      expect(remaining.map((doc) => doc.metadata.external_id)).toEqual(
        ["refund", "both"].filter((id) => id !== firstId)
      );
    });

    test.each([
      {
        query: "refund AND policy",
        expected: [documents.combined.pageContent],
      },
      {
        query: "NEAR((refund, policy), 5, TRUE)",
        expected: [documents.combined.pageContent],
      },
      { query: "NEAR((policy, refund), 5, TRUE)", expected: [] },
    ])("evaluates operator expression $query", async ({ query, expected }) => {
      const retriever = createRetriever({ operatorSearch: true });
      expect(
        (await retriever.invoke(query)).map((doc) => doc.pageContent)
      ).toEqual(expected);
    });

    test("treats operators as literal text by default", async () => {
      const retriever = createRetriever();
      expect(
        (await retriever.invoke("refund AND policy"))
          .map((doc) => doc.metadata.external_id)
          .sort()
      ).toEqual(["both", "policy", "refund"]);
    });

    test("matches misspelled terms with fuzzy search", async () => {
      expect(await createRetriever().invoke("goverment")).toEqual([]);
      const retriever = createRetriever({ fuzzy: true });
      expect(
        (await retriever.invoke("goverment")).map((doc) => doc.pageContent)
      ).toEqual([documents.combined.pageContent]);
    });

    test.each([
      { fuzzy: false, query: "quick brown fox" },
      { fuzzy: false, query: "quick, brown fox!!!" },
      { fuzzy: true, query: "quick brown fox" },
      { fuzzy: true, query: "quick, brown fox!!!" },
    ])(
      "handles punctuation in $query with fuzzy=$fuzzy",
      async ({ fuzzy, query }) => {
        expect(
          (await createRetriever({ fuzzy }).invoke(query)).map(
            (doc) => doc.pageContent
          )
        ).toEqual([documents.punctuation.pageContent]);
      }
    );

    test("returns no matches for an absent term", async () => {
      expect(await createRetriever().invoke("astronomy")).toEqual([]);
    });

    test("omits scores by default", async () => {
      const docs = await createRetriever().invoke("government");
      expect(docs).toHaveLength(1);
      expect(docs[0].metadata).toEqual({ external_id: documents.combined.id });
    });
  });

  describe.skipIf(!env.DEMO_ONNX_MODEL)(
    "text search on an OracleVS table",
    () => {
      let tableName: string;
      let indexName: string;
      let vectorStore: OracleVS;
      let initialized = false;
      beforeAll(async () => {
        if (!env.DEMO_ONNX_MODEL)
          throw new Error(
            "DEMO_ONNX_MODEL is required for the OracleVS text search test"
          );
        tableName = uniqueName("TS_");
        indexName = tableName + "_IDX";
        const connection = await pool.getConnection();
        try {
          const embeddings = new OracleEmbeddings(connection, {
            provider: "database",
            model: env.DEMO_ONNX_MODEL,
          });
          vectorStore = new OracleVS(embeddings, {
            client: pool,
            tableName,
            query: "refund",
          });
          await vectorStore.initialize();
          initialized = true;
          await vectorStore.addDocuments(
            Object.values(documents).map(({ id, pageContent }) => ({
              pageContent,
              metadata: {
                id,
                source: { category: "support", tags: ["public"] },
              },
            }))
          );
          await createTextIndex(pool, indexName, { vectorStore });
        } finally {
          await connection.close();
        }
      });

      afterAll(async () => {
        if (!initialized) return;
        const connection = await pool.getConnection();
        try {
          await connection.execute(`DROP TABLE ${tableName} PURGE`);
        } finally {
          await connection.close();
        }
      });

      test("leaves an existing text index usable when creation is repeated", async () => {
        await createTextIndex(pool, indexName, { vectorStore });
        const retriever = new OracleTextSearchRetriever({ vectorStore });
        expect(
          (await retriever.invoke("government")).map((doc) => doc.id)
        ).toEqual(["both"]);
      });

      test.each([false, true])(
        "maps stored JSON metadata and scores with returnScores=%s",
        async (returnScores) => {
          const retriever = new OracleTextSearchRetriever({
            vectorStore,
            returnScores,
          });
          const docs = await retriever.invoke("government");
          expect(docs).toHaveLength(1);
          expect(docs[0]).toMatchObject({
            id: documents.combined.id,
            pageContent: documents.combined.pageContent,
            metadata: {
              id: documents.combined.id,
              source: { category: "support", tags: ["public"] },
            },
          });
          expect(docs[0].metadata).toEqual({
            id: documents.combined.id,
            source: { category: "support", tags: ["public"] },
            ...(returnScores ? { score: expect.any(Number) } : {}),
          });
        }
      );
    }
  );

  describe("text preferences", () => {
    test.each([true, false])(
      "successful preference creation preserves implicit commit=%s and its transaction behavior",
      async (implicitCommit) => {
        // This test changes package state on the underlying Oracle session.
        discardSession = true;
        const name = uniqueName("LX_");
        const table = uniqueName("TS_");
        await client.execute(`CREATE TABLE ${table} (id NUMBER)`);
        try {
          await client.execute(
            "BEGIN CTX_DDL.PREFERENCE_IMPLICIT_COMMIT := :setting; END;",
            { setting: { val: implicitCommit, type: oracledb.DB_TYPE_BOOLEAN } }
          );
          await client.execute(`INSERT INTO ${table} VALUES (1)`);
          await createPreference(client, name, "BASIC_LEXER", [
            { name: "PRINTJOINS", value: "-" },
          ]);
          const setting = await client.execute(
            "BEGIN :value := CTX_DDL.PREFERENCE_IMPLICIT_COMMIT; END;",
            {
              value: { dir: oracledb.BIND_OUT, type: oracledb.DB_TYPE_BOOLEAN },
            }
          );
          expect(setting.outBinds).toEqual({ value: implicitCommit });

          // Another session sees the insert only if preference creation committed it.
          const observer = await pool.getConnection();
          try {
            const result = await observer.execute(`SELECT id FROM ${table}`);
            expect(result.rows).toEqual(implicitCommit ? [[1]] : []);
          } finally {
            await observer.close();
          }
        } finally {
          await client.rollback();
          await dropPreferenceIfExists(name);
          await client.execute(`DROP TABLE ${table} PURGE`);
        }
      }
    );

    test("applies a custom lexer and stoplist to the text index", async () => {
      const lexer = uniqueName("LX_");
      const stoplist = uniqueName("SL_");
      await createPreference(client, lexer, "BASIC_LEXER", [
        { name: "PRINTJOINS", value: "-" },
      ]);
      try {
        await createStopList(client, stoplist, "BASIC_STOPLIST");
        try {
          await addStopword(client, stoplist, "archived");
          await withTestTable(
            "body CLOB",
            [["AB-123 archived"], ["AB 123 current"]],
            async (table) => {
              await createTextIndex(client, table + "_IDX", {
                tableName: table,
                columnName: "BODY",
                preference: { lexer, stoplist },
              });
              const retriever = new OracleTextSearchRetriever({
                client,
                tableName: table,
                columnName: "BODY",
              });
              expect(
                (await retriever.invoke("AB-123")).map((doc) => doc.pageContent)
              ).toEqual(["AB-123 archived"]);
              expect(await retriever.invoke("archived")).toEqual([]);
            }
          );
        } finally {
          await client.execute("BEGIN CTX_DDL.DROP_STOPLIST(:name); END;", {
            name: stoplist,
          });
        }
      } finally {
        await dropTextPreference(client, lexer);
      }
    });

    test.each([true, false])(
      "rolls back partial preference creation and preserves implicit commit=%s",
      async (implicitCommit) => {
        // This test changes package state on the underlying Oracle session.
        discardSession = true;
        const name = uniqueName("LX_");
        try {
          await client.execute(
            "BEGIN CTX_DDL.PREFERENCE_IMPLICIT_COMMIT := :setting; END;",
            { setting: { val: implicitCommit, type: oracledb.DB_TYPE_BOOLEAN } }
          );
          await expect(
            createPreference(client, name, "BASIC_LEXER", [
              { name: "PRINTJOINS", value: "-" },
              { name: "INVALID_ATTRIBUTE", value: "X" },
            ])
          ).rejects.toThrow();
          const setting = await client.execute(
            "BEGIN :value := CTX_DDL.PREFERENCE_IMPLICIT_COMMIT; END;",
            {
              value: { dir: oracledb.BIND_OUT, type: oracledb.DB_TYPE_BOOLEAN },
            }
          );
          expect(setting.outBinds).toEqual({ value: implicitCommit });
          await createPreference(client, name, "BASIC_LEXER", [
            { name: "PRINTJOINS", value: "-" },
          ]);
        } finally {
          await dropPreferenceIfExists(name);
          await client.commit();
        }
      }
    );
  });
});
