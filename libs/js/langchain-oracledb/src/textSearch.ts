import { BaseRetriever, BaseRetrieverInput } from "@langchain/core/retrievers";
import {
  Client,
  indexExist,
  quoteIdentifier,
  withConnection,
} from "./utils.js";
import { OracleVS } from "./vectorstores.js";
import { CallbackManagerForRetrieverRun } from "@langchain/core/callbacks/manager";
import { DocumentInterface } from "@langchain/core/documents";
import oracledb from "oracledb";

// we do not need the getddl function, we can have evrything just inside
// the create index function.
export async function createTextIndex(
  client: Client,
  indexName: string,
  vectorStore?: OracleVS,
  tableName?: string,
  columnName: string = "text"
): Promise<void> {
  // validation

  indexName = quoteIdentifier(indexName);

  if (Boolean(vectorStore) === Boolean(tableName)) {
    throw new Error("Provide either vector_store or table_name.");
  }

  // quote Simple identifier

  let resolvedTable;
  let resolvedColumn;
  if (vectorStore !== undefined) {
    const col = (columnName ?? "text").toLowerCase();
    if (col != "text") {
      throw new Error(
        "when vectorStore is provided, columnName must be 'text'."
      );
    }

    resolvedTable = vectorStore?.tableName;
    resolvedColumn = col;
  } else {
    if (!tableName) {
      throw new Error("tableName must be provided when vectorStore is used");
    }

    if (!columnName) {
      throw new Error("columnName must be provided when tableName is used.");
    }

    resolvedTable = tableName;
    resolvedColumn = columnName;
  }

  const ddl = `CREATE SEARCH INDEX ${indexName} ON ${resolvedTable}(${resolvedColumn})`;

  return await withConnection(client, async (connection) => {
    if (!indexExist(connection, indexName, resolvedTable)) {
      connection.execute(ddl);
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
    return (identifier.split(".").pop() ?? "").replace(/^"+|"+$/g, "").toLocaleLowerCase();
}

export class OracleTextSearchRetriever extends BaseRetriever {
  lc_namespace = ["langchain_oracledb"];

  constructor (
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
    // super shoud have some configs like hybridSearch.ts
    // we can use the interface BaseRetrieverInput
    super(retrieverConfigs);

    this.vectorStore = vectorStore;
    this.client = client;
    this.tableName = tableName;
    this.columnName = columnName;

    this.validateValue();
  }

  private validateValue () {
    if (Boolean(this.vectorStore) === Boolean(this.tableName))
      throw new Error("Provide either vectorStore or tableName.");

    if (!this.vectorStore && !this.client)
      throw new Error("client must be provided when vectorStore is not used.");

    if (this.vectorStore) {
      if (this.columnName?.toLowerCase() != "text")
        throw new Error("when vectorStore is provided, columnName must be 'text'.");
    }
  }

  _getResultDocuments(rows: Record<string, unknown>[]): Document[] {
    let docs: Document[] = [];

    for (const row of rows) {
      let score = row.score;

      if (this.vectorStore) {
        let resultDic: Record<string, unknown> = {};
        if ("metadata" in row && row.metadata !== null) {
          
        }
      }
    }
  }

  async _getRelevantDocuments(query: string, _callbacks?: CallbackManagerForRetrieverRun): Promise<DocumentInterface<Record<string, any>>[]> {
    if (!this.operatorSearch)
      query = generateAccumQuery(query, this.fuzzy);

    if (!query)
      return [];

    // for K if we needed to support per call topK, we might need to do like 
    // we did in hybdridSearch

    let selectCols = [this.columnName];
    if (this.returnedColumns) {
      selectCols.push(
          ...this.returnedColumns.filter((c) => resultKey(c) != resultKey(this.columnName))
      )
    }

    const selectColsStr = selectCols.join(", ");
    const searchQuery = `
      SELECT SCORE(1) score, ${selectColsStr} FROM ${this.tableName}
      WHERE CONTAINS(${this.columnName}, :query, 1) > 0
      ORDER BY score DESC FETCH FIRST ${this.topK} ROWS ONLY
    `

    let connSrc = this.vectorStore?.client ?? this.client;
    return await withConnection(connSrc, async(connection) => {
      // here we need to configure the fetchTypeHandler as we did with ADBLoader
      // with the oracledb.Lob issue
      const result = await connection.execute(
          searchQuery, 
          {
            query: query
          },
          {
            outFormat: oracledb.OUT_FORMAT_ARRAY
          }
      );

      return (result.rows ?? []).map(
        ([
          id,
          text,
          metadata,
          score
        ]) => {
          if (this.returnScores && score !== null) {
            metadata.score = score
          }

          
        }
      )

    })
  }
}