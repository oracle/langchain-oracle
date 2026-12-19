import { expect, test, vi } from "vitest";
import oracledb from "oracledb";
import { OracleTextSearchRetriever, createTextIndex } from "../textSearch.js";
import type { OracleVS } from "../vectorstores.js";

function setup() {
  const execute = vi.fn().mockResolvedValue({ rows: [] });
  const client = { execute } as unknown as oracledb.Connection;
  return { client, execute };
}

test("maps the default OracleVS projection to document identity and metadata", async () => {
  const { client, execute } = setup();
  execute.mockResolvedValue({
    metaData: ["SCORE(1)", "TEXT", "EXTERNAL_ID", "METADATA"].map((name) => ({
      name,
    })),
    rows: [[55, "body", "id-1", { category: "books" }]],
  });
  const store = { client, tableName: '"DOCS"' } as OracleVS;
  const [doc] = await new OracleTextSearchRetriever({
    vectorStore: store,
  }).invoke("books");
  expect(execute.mock.calls[0][0]).toContain('text, "EXTERNAL_ID", "METADATA"');
  expect(doc.metadata).not.toHaveProperty("score");
  expect(doc).toMatchObject({
    id: "id-1",
    pageContent: "body",
    metadata: { category: "books" },
  });
});

test("rejects invalid returned columns for raw tables", () => {
  expect(
    () =>
      new OracleTextSearchRetriever({
        client: setup().client,
        tableName: "DOCS",
        columnName: "BODY",
        topK: 4,
        fuzzy: false,
        returnScores: false,
        returnedColumns: ["upper(body)"],
      })
  ).toThrow(expect.objectContaining({ code: "VALIDATION_INVALID_IDENTIFIER" }));
});

test("returns no results for whitespace-only literal input without querying", async () => {
  const { client, execute } = setup();
  const retriever = new OracleTextSearchRetriever({
    client,
    tableName: "DOCS",
    columnName: "BODY",
  });
  expect(await retriever.invoke("")).toEqual([]);
  expect(await retriever.invoke(" \t\n ")).toEqual([]);
  expect(execute).not.toHaveBeenCalled();
});

test.each([
  ["hello", false, "{hello}"],
  ["refund policy", false, "{refund} ACCUM {policy}"],
  ["refund policy plan", false, "{refund} ACCUM {policy} ACCUM {plan}"],
  ["TableSpace   2\nupdate", false, "{TableSpace} ACCUM {2} ACCUM {update}"],
  ["quick, brown!", false, "{quick,} ACCUM {brown!}"],
  [
    "refund, policy for (premium) ???",
    false,
    "{refund,} ACCUM {policy} ACCUM {for} ACCUM {(premium)} ACCUM {???}",
  ],
  ["!hello!", false, "{!hello!}"],
  ["!!!", false, "{!!!}"],
  ["path\\file end}", false, "{path\\\\file} ACCUM {end}}}"],
  ["path\\file end}", true, "fuzzy({path\\\\file}) ACCUM fuzzy({end}}})"],
  ["hello", true, "fuzzy({hello})"],
  ["quick,\tbrown!", true, "fuzzy({quick,}) ACCUM fuzzy({brown!})"],
] as const)(
  "binds literal query %j with fuzzy=%s",
  async (query, fuzzy, expected) => {
    const { client, execute } = setup();
    const retriever = new OracleTextSearchRetriever({
      client,
      tableName: "DOCS",
      columnName: "BODY",
      fuzzy,
    });
    await retriever.invoke(query);
    expect(execute.mock.calls[0][1]).toEqual([expected]);
  }
);

test("rejects invalid index targets before executing SQL", async () => {
  const { client, execute } = setup();
  const vectorStore = { client, tableName: '"DOCS"' } as OracleVS;
  for (const [options, code] of [
    [{}, "TEXT_SEARCH_INVALID_CONFIGURATION"],
    [{ tableName: "DOCS", vectorStore }, "TEXT_SEARCH_INVALID_CONFIGURATION"],
    [
      { vectorStore, columnName: "metadata" },
      "TEXT_SEARCH_INVALID_CONFIGURATION",
    ],
    [{ vectorStore, columnName: "title" }, "TEXT_SEARCH_INVALID_CONFIGURATION"],
    [
      { tableName: "DOCS", columnName: "" },
      "VALIDATION_MISSING_REQUIRED_PARAMETER",
    ],
    [{ tableName: "invalid table" }, "VALIDATION_INVALID_IDENTIFIER"],
    [
      { tableName: "DOCS", columnName: "upper(body)" },
      "VALIDATION_INVALID_IDENTIFIER",
    ],
  ] as const) {
    await expect(createTextIndex(client, "IDX", options)).rejects.toMatchObject(
      { code }
    );
  }
  expect(execute).not.toHaveBeenCalled();
});

test("resolves index columns for quoted tables and explicit store text columns", async () => {
  const { client, execute } = setup();
  const vectorStore = { client, tableName: '"Docs"' } as OracleVS;
  await createTextIndex(client, "IDX", {
    tableName: '"Docs"',
    columnName: '"Body"',
  });
  expect(execute.mock.calls[1][0]).toContain('ON "Docs"("Body")');
  await createTextIndex(client, "IDX", { vectorStore, columnName: "TEXT" });
  expect(execute.mock.calls[3][0]).toContain('ON "Docs"(text)');
});

test.each([
  {},
  { tableName: "DOCS", vectorStore: {} as OracleVS },
  { vectorStore: {} as OracleVS, columnName: "title" },
])("rejects invalid retriever target %j", (config) => {
  expect(() => new OracleTextSearchRetriever(config)).toThrow(
    expect.objectContaining({
      code: "TEXT_SEARCH_INVALID_CONFIGURATION",
    })
  );
});

test("rejects invalid retriever table identifiers", () => {
  const { client } = setup();

  expect(
    () =>
      new OracleTextSearchRetriever({
        client,
        tableName: "invalid table",
        columnName: "body",
      })
  ).toThrow(
    expect.objectContaining({
      code: "VALIDATION_INVALID_IDENTIFIER",
    })
  );
});

test("deduplicates the store text column from returned columns", () => {
  const { client } = setup();
  const vectorStore = { client, tableName: '"DOCS"' } as OracleVS;

  const retriever = new OracleTextSearchRetriever({
    vectorStore,
    columnName: "TEXT",
    returnedColumns: ["text", "metadata"],
  });

  expect(retriever.returnedColumns).toEqual(['"EXTERNAL_ID"', '"METADATA"']);
});

test("applies retriever defaults", () => {
  const { client } = setup();

  const retriever = new OracleTextSearchRetriever({
    client,
    tableName: "DOCS",
    columnName: "body",
  });

  expect(retriever).toMatchObject({
    topK: 4,
    fuzzy: false,
    operatorSearch: false,
    returnScores: false,
    returnedColumns: [],
  });
});

test("requires a client and text column for a raw table", () => {
  const { client } = setup();
  for (const config of [
    { tableName: "DOCS", columnName: "body" },
    { client, tableName: "DOCS" },
  ]) {
    expect(() => new OracleTextSearchRetriever(config)).toThrow(
      expect.objectContaining({ code: "VALIDATION_MISSING_REQUIRED_PARAMETER" })
    );
  }
});

test("rejects a non-integer result limit before querying", async () => {
  const { client, execute } = setup();
  const retriever = new OracleTextSearchRetriever({
    client,
    tableName: "DOCS",
    columnName: "body",
  });
  await expect(retriever.invoke("refund", { topK: 1.5 })).rejects.toThrow(
    "positive integer"
  );
  expect(execute).not.toHaveBeenCalled();
});

test("handles conflicting fuzzy and operator modes", () => {
  const { client } = setup();
  expect(
    () =>
      new OracleTextSearchRetriever({
        client,
        tableName: "DOCS",
        columnName: "body",
        operatorSearch: true,
        fuzzy: true,
      })
  ).toThrow("cannot both be enabled");
});

test("preserves quoted identifiers and deduplicates the raw content column", () => {
  const { client } = setup();
  const retriever = new OracleTextSearchRetriever({
    client,
    tableName: '"Docs"',
    columnName: '"Body"',
    returnedColumns: ['"Body"', '"Title"'],
  });
  expect(retriever.tableName).toBe('"Docs"');
  expect(retriever.columnName).toBe('"Body"');
  expect(retriever.returnedColumns).toEqual(['"Title"']);
});

test("groups OR alternatives and binds range, date and null conditions", async () => {
  const { client, execute } = setup();
  const retriever = new OracleTextSearchRetriever({
    client,
    tableName: "DOCS",
    columnName: "body",
  });
  const since = new Date("2025-01-01T00:00:00Z");
  await retriever.invoke("refund", {
    filter: {
      $or: [{ PRICE: { $gt: 5, $lte: 10 } }, { PRICE: null }],
      PUBLISHED: { $gte: since },
      QUANTITY: { $lt: 20 },
      CATEGORY: { $eq: "books" },
      TITLE: { $ne: null },
    },
  });
  const [sql, binds] = execute.mock.calls[0];
  expect(sql).toContain(
    'AND (("PRICE" > :2 AND "PRICE" <= :3) OR ("PRICE" IS NULL)) AND "PUBLISHED" >= :4 AND "QUANTITY" < :5 AND "CATEGORY" = :6 AND "TITLE" IS NOT NULL'
  );
  expect(binds).toEqual(["{refund}", 5, 10, since, 20, "books"]);
});

test.each([
  { $or: [] },
  { $or: [{}] },
  { PRICE: { $gt: null } },
  { PRICE: { $unknown: 1 } },
])("rejects invalid column filter %j before querying", async (filter) => {
  const { client, execute } = setup();
  const retriever = new OracleTextSearchRetriever({
    client,
    tableName: "DOCS",
    columnName: "body",
  });
  await expect(retriever.invoke("refund", { filter })).rejects.toThrow();
  expect(execute).not.toHaveBeenCalled();
});

test.each([true, false])(
  "renders optional index settings with ascending=%s",
  async (ascending) => {
    const { client, execute } = setup();
    await createTextIndex(client, "IDX", {
      tableName: "DOCS",
      filterBy: ["category"],
      orderBy: ["price", "title"],
      orderByAsc: ascending,
      parallel: 2,
      preference: { lexer: "CATALOG.DOC_LEXER", stoplist: "DOC_STOP" },
    });
    const sql = execute.mock.calls[1][0];
    const direction = ascending ? "ASC" : "DESC";
    expect(sql).toContain('FILTER BY "CATEGORY"');
    expect(sql).toContain(
      `ORDER BY "PRICE" ${direction}, "TITLE" ${direction}`
    );
    expect(sql).toContain(
      "PARAMETERS('LEXER CATALOG.DOC_LEXER STOPLIST DOC_STOP')"
    );
    expect(sql).toContain("PARALLEL 2");
  }
);

test("maps the external ID and gives projected columns and the database score precedence over stored metadata", async () => {
  const { client, execute } = setup();
  const provider = vi.fn(async () => client);
  const vectorStore = {
    client: provider,
    tableName: '"DOCS"',
  } as unknown as OracleVS;
  execute.mockResolvedValue({
    rows: [
      [
        42,
        "refund",
        "external-id",
        { category: "old", score: 9, language: "en" },
        "books",
      ],
    ],
  });
  const retriever = new OracleTextSearchRetriever({
    vectorStore,
    returnScores: true,
    returnedColumns: ["metadata", "category"],
  });
  const [doc] = await retriever.invoke("refund");
  expect(provider).toHaveBeenCalledTimes(1);
  expect(doc.id).toBe("external-id");
  expect(doc.metadata).toEqual({
    category: "books",
    score: 42,
    language: "en",
  });
});

test("rejects distinct projected columns that map to the same metadata key", () => {
  const { client, execute } = setup();
  expect(
    () =>
      new OracleTextSearchRetriever({
        client,
        tableName: "DOCS",
        columnName: "BODY",
        returnedColumns: ['"Title"', '"TITLE"'],
      })
  ).toThrow(
    expect.objectContaining({
      code: "TEXT_SEARCH_INVALID_CONFIGURATION",
      message: expect.stringContaining('both map to metadata key "title"'),
    })
  );
  expect(execute).not.toHaveBeenCalled();
});

test.each([
  [{ parallel: 0 }, "VALIDATION_INVALID_INPUT"],
  [{ parallel: 1.5 }, "VALIDATION_INVALID_INPUT"],
  [{ parallel: -1 }, "VALIDATION_INVALID_INPUT"],
  [{ parallel: Infinity }, "VALIDATION_INVALID_INPUT"],
  [{ orderBy: ["upper(title)"] }, "VALIDATION_INVALID_IDENTIFIER"],
  [{ filterBy: ["invalid column"] }, "VALIDATION_INVALID_IDENTIFIER"],
] satisfies [import("../textSearch.js").TextIndexParams, string][])(
  "rejects index settings %j before executing SQL",
  async (settings, code) => {
    const { client, execute } = setup();
    await expect(
      createTextIndex(client, "IDX", { tableName: "DOCS", ...settings })
    ).rejects.toMatchObject({ code });
    expect(execute).not.toHaveBeenCalled();
  }
);

test.each([
  { unknown: "PREF" },
  { lexer: "PREF' OR 1=1 --" },
  { lexer: "schema." },
  { lexer: " PREF" },
])(
  "rejects invalid preferences %j before accessing the database",
  async (preference) => {
    const { client, execute } = setup();
    await expect(
      createTextIndex(client, "IDX", {
        tableName: "DOCS",
        preference:
          preference as import("../textSearch.js").TextIndexParameters,
      })
    ).rejects.toMatchObject({ code: "VALIDATION_INVALID_INPUT" });
    expect(execute).not.toHaveBeenCalled();
  }
);

test("does not create an index when it already exists", async () => {
  const { client, execute } = setup();
  execute.mockResolvedValueOnce({ rows: [[1]] });
  await createTextIndex(client, "IDX", { tableName: "DOCS" });
  expect(execute).toHaveBeenCalledTimes(1);
});
