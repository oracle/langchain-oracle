import { BaseRetriever, BaseRetrieverInput } from "@langchain/core/retrievers";
import {
  Client,
  indexExist,
  quoteIdentifier,
  quoteIdentifierList,
  withConnection,
} from "./utils.js";
import { OracleVS } from "./vectorstores.js";
import { Document } from "@langchain/core/documents";
import type { RunnableConfig } from "@langchain/core/runnables";
import oracledb from "oracledb";
import { ErrorCode, handleError, throwError } from "./errors.js";

const textIndexParameterKeywords = {
  lexer: "LEXER",
  wordlist: "WORDLIST",
  stoplist: "STOPLIST",
  datastore: "DATASTORE",
  filter: "FILTER",
  storage: "STORAGE",
  sectionGroup: "SECTION GROUP",
} as const;

type ColumnFilter = Record<string, unknown>;
interface PreferenceAttributes {
  name: string;
  value: string;
}

export interface TextSearchCallOptions {
  topK?: number,
  filter?: ColumnFilter
}

export interface TextIndexParams {
  filterBy?: string[];
  orderBy?: string[];
  orderByAsc?: boolean;
  parallel?: number;
}

export type TextIndexParameters = Partial<
  Record<keyof typeof textIndexParameterKeywords, string>
>;

function generateColumnWhereClause(
  filter: ColumnFilter,
  bindValues: unknown[]
): string {
  if (!filter || typeof filter !== "object" || Array.isArray(filter)) {
    throw new Error("A filter must be an object.");
  }
  const conditions: string[] = [];

  for (const [column, condition] of Object.entries(filter)) {
    if (column === "$or") {
      if (!Array.isArray(condition) || condition.length === 0) {
        throw new Error("$or requires a nonempty array of filters.");
      }
      const alternatives = condition.map((filter) => {
        const clause = generateColumnWhereClause(filter, bindValues);
        if (!clause) throw new Error("$or filters must not be empty.");
        return `(${clause})`;
      });
      conditions.push(`(${alternatives.join(" OR ")})`);
      continue;
    }

    const operators =
      condition !== null &&
      typeof condition === "object" &&
      !Array.isArray(condition)
        ? condition
        : { $eq: condition };

    const entries = Object.entries(operators);
    if (entries.length === 0) {
      throw new Error("A filter condition must not be empty.");
    }
    for (const [operator, value] of entries) {
      conditions.push(
        generateColumnCondition(column, operator, value, bindValues)
      );
    }
  }

  return conditions.join(" AND ");
}

function generateColumnCondition(
  column: string,
  operator: string,
  value: unknown,
  bindValues: unknown[]
): string {
  switch (operator) {
    case "$eq":
      return columnCompare(column, "=", value, bindValues);
    case "$ne":
      return columnCompare(column, "<>", value, bindValues);
    case "$gt":
      return columnCompare(column, ">", value, bindValues);
    case "$gte":
      return columnCompare(column, ">=", value, bindValues);
    case "$lt":
      return columnCompare(column, "<", value, bindValues);
    case "$lte":
      return columnCompare(column, "<=", value, bindValues);
    default:
      throw new Error(`Unsupported filter operator: ${operator}`);
  }
}

function columnCompare(
  column: string,
  operator: string,
  value: unknown,
  bindValues: unknown[]
): string {
  const columnName = validatedColumn(column);

  if (value === null) {
    if (operator === "=") return `${columnName} IS NULL`;
    if (operator === "<>") return `${columnName} IS NOT NULL`;
    throw new Error("Null supports only equality and inequality.");
  }

  const validValue =
    typeof value === "string" ||
    (typeof value === "number" && Number.isFinite(value)) ||
    (value instanceof Date && !Number.isNaN(value.getTime()));

  if (!validValue) {
    throw new Error("Unsupported filter value.");
  }

  bindValues.push(value);
  return `${columnName} ${operator} :${bindValues.length}`;
}

function preferenceClause(preferences: TextIndexParameters): string {
  if (
    !preferences ||
    typeof preferences !== "object" ||
    Array.isArray(preferences)
  )
    throw new Error("Expected an object of named Oracle Text preferences.");

  const clauses = Object.entries(preferences).map(([key, name]) => {
    if (!Object.hasOwn(textIndexParameterKeywords, key))
      throw new Error("Invalid Oracle Text preference keyword.");
    const keyword = textIndexParameterKeywords[key as keyof TextIndexParameters];
    if (
      typeof name !== "string" ||
      !/^[A-Za-z][A-Za-z0-9_$#]*(?:\.[A-Za-z][A-Za-z0-9_$#]*)?$/u.test(name) ||
      name.trim() !== name
    )
      throw new Error("Invalid Oracle Text preference name.");
    return keyword + " " + name;
  });
  return clauses.length ? `PARAMETERS('${clauses.join(" ")}')` : "";
}

// Need to think if it is better to provide functions to create stopList, stopWord ...
// or just support the existing created ones is enough.
export async function createStopList(
  client: Client,
  name: string,
  type: string,
): Promise<void> {
  try {
    await withConnection(client, async (connection) => {
      await connection.execute(
        `BEGIN 
          CTX_DDL.CREATE_STOPLIST(
            :stoplistName, :stoplistType
          ); 
        END;`,
        {
          stoplistName: name,
          stoplistType: type
        }
      );
    })
  } catch (error) {
    handleError(error);
  }
}

export async function addStopword(
  client: Client,
  stoplistName: string,
  stopword: string,
  language?: string,
  languageDependent: boolean = true
): Promise<void> {
  try {
    await withConnection(client, async (connection) => {
      await connection.execute(
        `BEGIN 
          CTX_DDL.ADD_STOPWORD(
            :stoplistName, :stopword, :language, :languageDependent
          ); 
        END;`,
        {
          stoplistName: stoplistName,
          stopword: stopword,
          language: language ?? null,
          languageDependent: {
            dir: oracledb.BIND_IN,
            type: oracledb.DB_TYPE_BOOLEAN,
            val: languageDependent ?? true
          }
        }
      );
    })
  } catch (error) {
    handleError(error);
  }
}

export async function createPreference(
  client: Client,
  name: string,
  objectType: string,
  attributes: PreferenceAttributes[] = []
): Promise<void> {
  const binds: Record<string, string> = {
    preferenceName: name,
    objectName: objectType,
  };
  const setters = attributes.map((attribute, i) => {
    binds[`name${i}`] = attribute.name;
    binds[`value${i}`] = attribute.value;
    return `CTX_DDL.SET_ATTRIBUTE(:preferenceName, :name${i}, :value${i});`;
  });
  await withConnection(client, async (connection) => {
    // A raised exception rolls back the entire PL/SQL call. Restore the
    // session setting on both paths because this connection may be pooled.
    await connection.execute(
      `
      DECLARE
        previous_setting BOOLEAN := CTX_DDL.PREFERENCE_IMPLICIT_COMMIT;
      BEGIN
        CTX_DDL.PREFERENCE_IMPLICIT_COMMIT := FALSE;
        CTX_DDL.CREATE_PREFERENCE(:preferenceName, :objectName);
        ${setters.join("\n")}
        CTX_DDL.PREFERENCE_IMPLICIT_COMMIT := previous_setting;
        IF previous_setting THEN COMMIT; END IF;
      EXCEPTION WHEN OTHERS THEN
        CTX_DDL.PREFERENCE_IMPLICIT_COMMIT := previous_setting;
        RAISE;
      END;`,
      binds
    );
  });
}

export async function dropPreference(client: Client, preferenceName: string): Promise<void> {
  await withConnection(client, async (connection) => {
    connection.execute(
      "BEGIN CTX_DDL.DROP_PREFERENCE(:prefName); END;",
      { prefName: preferenceName }
    );
  });
}

// see how can we support adding memory and maintenance to createIndex and 
// change preference to parameters and does it actually worth it or no.
// I do not think that those are important to support because most likely the user
// goes with the default, what matters is that lexer, soptword, wordlist ...etc
// what think we can think of also adding are filters
export async function createTextIndex(
  client: Client,
  indexName: string,
  params: TextIndexParams,
  vectorStore?: OracleVS,
  tableName?: string,
  columnName: string = "text",
  preference: TextIndexParameters = {},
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

    resolvedTable = vectorStore.tableName;
    resolvedColumn = "text";
  } else {
    if (!tableName) {
      throw new Error(
        "tableName must be provided when vectorStore is not used"
      );
    }

    if (!columnName) {
      throw new Error("columnName must be provided when tableName is used.");
    }

    resolvedTable = quoteIdentifier(tableName);
    resolvedColumn = quoteIdentifier(columnName);
  }

  indexName = quoteIdentifier(indexName);

  const clauses = [
    `CREATE SEARCH INDEX ${indexName} ON ${resolvedTable}(${resolvedColumn})`
  ]

  if (params.filterBy !== undefined) {
    const columns = quoteIdentifierList(params.filterBy, "filterBy");
    if (columns) clauses.push(`FILTER BY ${columns}`);
  }

  if (params.orderBy !== undefined) {
    const columns = quoteIdentifierList(params.orderBy, "orderBy");
    if (columns) 
      clauses.push(
        `ORDER BY ${columns} ${params.orderByAsc === false ? "DESC" : "ASC"};`
      );
  }

  const parameters = preferenceClause(preference);
  clauses.push(parameters);

  if (params.parallel !== undefined) {
    if (!Number.isInteger(params.parallel) || params.parallel <= 0) {
      throwError(
        ErrorCode.VALIDATION_INVALID_INPUT,
        "parallel must be a positive integer."
      );
    }

    clauses.push(`PARALLEL ${params.parallel}`);
  }

  return await withConnection(client, async (connection) => {
    const exists = await indexExist(connection, indexName, resolvedTable);
    if (!exists) {
      await connection.execute(clauses.join("\n"));
    } else {
      return;
    }
  });
}

function generateAccumQuery(query: string, fuzzy: boolean = false): string {
  let words = query.split(/[^\p{L}\p{M}\p{N}_]+/u);
  words = words
    .filter((word) => Boolean(word))
    .map((word) => (fuzzy ? `fuzzy("${word}")` : `"${word}"`));
  return words.join(" ACCUM ");
}

function validatedColumn(name: string): string {
  if (
    typeof name !== "string" ||
    !/^(?:[A-Za-z][A-Za-z0-9_$#]*|"[^"]+")$/u.test(name) ||
    name.trim() !== name
  )
    throw new Error("Invalid returned column name.");
  return quoteIdentifier(name.startsWith('"') ? name : name.toUpperCase());
}

function resultKey(identifier: string): string {
  return identifier.replace(/^"+|"+$/g, "").toLowerCase();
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
    readonly filter?: ColumnFilter,
    retrieverConfigs?: BaseRetrieverInput
  ) {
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

    if (!Number.isSafeInteger(topK) || topK < 1)
      throw new Error("topK must be a positive integer.");

    if (this.vectorStore) {
      if (columnName !== undefined && columnName.toLowerCase() !== "text")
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

    const columns = this.vectorStore
      ? ["EXTERNAL_ID", ...(this.returnedColumns ?? ["METADATA"])]
      : this.returnedColumns ?? [];
    const seen = new Set([resultKey(resolvedColumn)]);
    const rc: string[] = [];
    for (const column of columns) {
      const quoted = validatedColumn(column);
      const key = resultKey(quoted);
      if (!seen.has(key)) rc.push(quoted);
      seen.add(key);
    }

    this.tableName = resolvedTable;
    this.columnName = resolvedColumn;
    this.topK = topK;
    this.returnedColumns = rc;

    if (this.operatorSearch && this.fuzzy)
      throw new Error(
        "fuzzy matching is ignored when operator search is enabled."
      );
  }

  async invoke(
    query: string, 
    options?: RunnableConfig & TextSearchCallOptions
  ): Promise<Document[]> {
    if (options?.filter === undefined && options?.topK === undefined) {
      return await super.invoke(query, options);
    }

    const { filter, topK, ...runConfig } = options;

    const retriever = new OracleTextSearchRetriever(
      this.vectorStore,
      this.client,
      this.vectorStore ? undefined : this.tableName,
      this.columnName,
      topK ?? this.topK,
      this.fuzzy,
      this.returnScores,
      this.returnedColumns,
      this.operatorSearch,
      filter ?? this.filter,
      {
        callbacks: this.callbacks,
        tags: this.tags,
        metadata: this.metadata,
        verbose: this.verbose
      }
    );

    return retriever.invoke(query, runConfig);
  }

  async _getRelevantDocuments(query: string): Promise<Document[]> {
    if (!this.operatorSearch) query = generateAccumQuery(query, this.fuzzy);

    if (!query) return [];

    const bindValues: unknown[] = [query];
    const filterClause = generateColumnWhereClause(
      this.filter ?? {},
      bindValues
    );

    const columnName = this.columnName;
    if (columnName === undefined) {
      throw new Error("columnName is required.");
    }

    const projection = this.returnedColumns ?? [];
    const selectColsStr = [columnName, ...projection].join(", ");
    let searchQuery = `
      SELECT SCORE(1), ${selectColsStr} FROM ${this.tableName}
      WHERE CONTAINS(${this.columnName}, :1, 1) > 0
    `;

    if (filterClause) {
      searchQuery += ` AND ${filterClause}`
    }

    searchQuery += ` ORDER BY 1 DESC FETCH FIRST ${this.topK} ROWS ONLY`

    const connSrc = this.vectorStore?.client ?? this.client;
    if (!connSrc) {
      throw new Error("A client or vectorStore client is required");
    }

    return await withConnection(connSrc, async (connection) => {
      const result = await connection.execute<unknown[]>(
        searchQuery,
        bindValues,
        {
          outFormat: oracledb.OUT_FORMAT_ARRAY,
          fetchTypeHandler: (column) =>
            column.dbType === oracledb.DB_TYPE_CLOB ||
            column.dbType === oracledb.DB_TYPE_NCLOB
              ? { type: oracledb.STRING }
              : undefined,
        }
      );

      const docs: Document[] = [];
      const fieldNames = projection.map(resultKey);
      for (const [score, content, ...values] of result.rows ?? []) {
        const pageContent = (content ?? "") as string;
        const fields: Record<string, unknown> = {};
        for (const [index, name] of fieldNames.entries()) {
          fields[name] = values[index];
        }

        if (this.vectorStore) {
          const { external_id, metadata: storedMetadata, ...extra } = fields;
          const metadata = {
            ...(storedMetadata as Record<string, unknown>),
            ...extra,
          };

          if (this.returnScores && score != null) {
            metadata.score = score;
          }

          docs.push(
            new Document({
              id: external_id == null ? undefined : String(external_id),
              pageContent,
              metadata,
            })
          );
        } else {
          if (this.returnScores && score != null) {
            fields.score = score;
          }

          docs.push(new Document({ pageContent, metadata: fields }));
        }
      }
      return docs;
    });
  }
}
