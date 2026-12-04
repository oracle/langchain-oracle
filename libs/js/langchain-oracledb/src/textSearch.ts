import { BaseRetriever, BaseRetrieverInput } from "@langchain/core/retrievers";
import {
  Client,
  indexExist,
  quoteIdentifier,
  withConnection,
} from "./utils.js";
import { OracleVS } from "./vectorstores.js";
import { Document } from "@langchain/core/documents";
import oracledb from "oracledb";

interface PreferenceAttributes {
  name: string,
  value: string
}

interface prefereneValues {
  name: string,
  paramKeyword: string
}
export async function createPreference(
  client: Client,
  name: string,
  objectType: string,
  attributes: PreferenceAttributes[]
) {
  await withConnection(client, async (connection) => {
    await connection.execute(
      `BEGIN
        CTX_DDL.CREATE_PREFERENCE(:preferenceName, :objectName);
      END;`,
      {
        preferenceName: name,
        objectName: objectType,
      },
    );

    if (attributes.length > 0) {
      await connection.executeMany(
        `BEGIN
          CTX_DDL.SET_ATTRIBUTE(:preferenceName, :attributeName, :attributeValue);
        END;`,
        attributes.map((attribute) => ({ ...attribute, name}))
      )
    }
  })
}

export async function createTextIndex(
  client: Client,
  indexName: string,
  vectorStore?: OracleVS,
  tableName?: string,
  columnName: string = "text",
  preference?: prefereneValues[]
): Promise<void> {
  if (Boolean(vectorStore) === Boolean(tableName)) {
    throw new Error("Provide either vector_store or table_name.");
  }

  let resolvedTable: string;
  let resolvedColumn: string;
  if (vectorStore !== undefined) {
    if (columnName && columnName.toLowerCase() != "text") {
      throw new Error(
        "when vectorStore is provided, columnName must be 'text'."
      );
    }

    resolvedTable = vectorStore?.tableName;
    resolvedColumn = "text";
  } else {
    if (!tableName) {
      throw new Error("tableName must be provided when vectorStore is used");
    }

    if (!columnName) {
      throw new Error("columnName must be provided when tableName is used.");
    }

    resolvedTable = quoteIdentifier(tableName);
    resolvedColumn = quoteIdentifier(columnName);
  }

  indexName = quoteIdentifier(indexName);

  let parameters: string = "";
  if (preference?.length != 0) {
    parameters = `PARAMETERS('
      ${(preference ?? []).map(({ paramKeyword, name}) => `${paramKeyword} ${name}`).join("\n    ")}
    ')`;
  }
  const ddl = `
    CREATE SEARCH INDEX ${indexName} ON ${resolvedTable}(${resolvedColumn})
    ${parameters}
    `;

  return await withConnection(client, async (connection) => {
    if (!await indexExist(connection, indexName, resolvedTable)) {
      await connection.execute(ddl);
    } else {
      return;
    }
  });
}

function generateAccumQuery(query: string, fuzzy: boolean = false): string {
  let words = query.split(/\W+/);
  words = words
    .filter((word) => Boolean(word))
    .map((word) => (fuzzy ? `fuzzy("${word}")` : `"${word}"`));
  return words.join(" ACCUM ");
}

function resultKey(identifier: string): string {
  return (identifier.split(".").pop() ?? "")
    .replace(/^"+|"+$/g, "")
    .toLocaleLowerCase();
}

export class OracleTextSearchRetriever extends BaseRetriever {
  lc_namespace = ["langchain_oracledb"];

  constructor(
    readonly vectorStore?: OracleVS,
    readonly client?: Client,
    readonly tableName?: string,
    readonly columnName?: string,
    readonly topK: number = 4,
    readonly fuzzy: boolean = false,

    readonly returnScores: boolean = false,
    readonly returnedColumns?: string[],
    readonly operatorSearch: boolean = false,
    retrieverConfigs?: BaseRetrieverInput
  ) {
    // super should have some configs like hybridSearch.ts
    // we can use the interface BaseRetrieverInput
    super(retrieverConfigs);

    this.vectorStore = vectorStore;
    this.client = client;
    this.fuzzy = fuzzy;
    this.operatorSearch = operatorSearch;
    this.returnScores = returnScores;

    let resolvedTable: string;
    let resolvedColumn: string;
    if (Boolean(this.vectorStore) === Boolean(tableName))
      throw new Error("Provide either vectorStore or tableName.");

    if (!this.vectorStore && !this.client)
      throw new Error("client must be provided when vectorStore is not used.");

    if (typeof topK != "number" && topK < 1)
      throw new Error("topK must be a positive integer.");

    if (this.vectorStore) {
      if (columnName?.toLowerCase() != "text")
        throw new Error(
          "when vectorStore is provided, columnName must be 'text'."
        );

      resolvedTable = this.vectorStore.tableName;
      resolvedColumn = "text";
    } else {
      if (!tableName)
        throw new Error(
          "tableName must be provided when vectorStore is not used."
        );

      if (!columnName)
        throw new Error("columnName must be provided when tableName is used.");

      resolvedTable = quoteIdentifier(tableName);
      resolvedColumn = quoteIdentifier(columnName);
    }

    let rc = this.returnedColumns ?? [];
    if (this.returnedColumns && this.vectorStore) {
      rc = rc
        .filter((c) => c !== null)
        .map((c) => quoteIdentifier(c))
        .filter(
          (c) => Boolean(c) && resultKey(c) !== resultKey(resolvedColumn)
        );
    }

    this.tableName = resolvedTable;
    this.columnName = resolvedColumn;
    this.topK = topK;
    this.returnedColumns = rc;

    if (this.tableName && this.fuzzy)
      throw new Error(
        "fuzzy matching is ignored when operator search is enabled."
      );
  }

  async _getRelevantDocuments(query: string): Promise<Document[]> {
    if (!this.operatorSearch) query = generateAccumQuery(query, this.fuzzy);

    if (!query) return [];

    // for K if we needed to support per call topK, we might need to do like
    // we did in hybdridSearch

    const columnName = this.columnName;
    if (columnName === undefined) {
      throw new Error("columnName is required.");
    }

    let selectCols = [columnName];
    if (this.returnedColumns) {
      selectCols.push(
        ...this.returnedColumns.filter(
          (c) => resultKey(c) != resultKey(columnName)
        )
      );
    }

    const selectColsStr = selectCols.join(", ");
    // externla_id needs to be included when the user is using a vectorStore
    const searchQuery = `
      SELECT SCORE(1) score, ${selectColsStr} FROM ${this.tableName}
      WHERE CONTAINS(${this.columnName}, :query, 1) > 0
      ORDER BY score DESC FETCH FIRST ${this.topK} ROWS ONLY
    `;

    let connSrc = this.vectorStore?.client ?? this.client;
    if (!connSrc) {
      throw new Error("A client or vectorStore client is required");
    }

    return await withConnection(connSrc, async (connection) => {
      // here we need to configure the fetchTypeHandler as we did with ADBLoader
      // with the oracledb.Lob issue
      const result = await connection.execute<unknown[]>(
        searchQuery,
        { query: query },
        { outFormat: oracledb.OUT_FORMAT_ARRAY }
      );

      const rows = result.rows;
      const columns = result.metaData ?? [];
      let docs: Document[] = [];

      for (const row of rows ?? []) {
        const record = Object.fromEntries(
          columns.map((column, i) => [column.name.toLocaleLowerCase(), row[i]])
        );

        let content: string = "";
        let metadata: Record<string, unknown> = {};
        if (this.vectorStore) {
          let id: string = "";
          if ("external_id" in record && record.external_id != null) {
            id = record.external_id as string;
          }

          if ("metadata" in record && record.metadata != null) {
            metadata = record.metadata as Record<string, unknown>;
          }

          if ("text" in record) content = record.text as string;

          if (this.returnScores && record.score != null) {
            Object.assign(metadata, { score: record.score });
          }

          docs.push(
            new Document({
              id: id,
              pageContent: content,
              metadata: metadata,
            })
          );
        } else {
          if (!this.columnName) {
            throw new Error("columnName is required.");
          }

          const contentKey = this.columnName;
          content = record[contentKey] as string;

          for (const retCol of this.returnedColumns ?? []) {
            const key = resultKey(retCol);
            metadata[key] = record[key] ?? null;
          }

          if (this.returnScores && record.score != null) {
            Object.assign(metadata, { score: record.score });
          }

          docs.push(
            new Document({
              pageContent: content,
              metadata: metadata,
            })
          );
        }
      }

      return docs;
    });
  }
}
