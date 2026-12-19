import { BaseRetriever, BaseRetrieverInput } from "@langchain/core/retrievers";
import {
  Client,
  indexExist,
  quoteIdentifierList,
  quoteSqlIdentifier,
  withConnection,
} from "./utils.js";
import { OracleVS } from "./vectorstores.js";
import { Document } from "@langchain/core/documents";
import type { RunnableConfig } from "@langchain/core/runnables";
import oracledb from "oracledb";
import { types } from "node:util";
import { ErrorCode, handleError, throwError } from "./errors.js";

// Filters target table columns.
type ColumnFilter = Record<string, unknown>;

export type TextIndexParameters = Partial<
  Record<keyof typeof textIndexParameterKeywords, string>
>;

const textIndexParameterKeywords = {
  lexer: "LEXER",
  wordlist: "WORDLIST",
  stoplist: "STOPLIST",
  datastore: "DATASTORE",
  filter: "FILTER",
  storage: "STORAGE",
  sectionGroup: "SECTION GROUP",
} as const;

function generateColumnWhereClause(
  filter: ColumnFilter,
  bindValues: unknown[]
): string {
  if (!filter || typeof filter !== "object" || Array.isArray(filter)) {
    throwError(ErrorCode.FILTER_INVALID_VALUE, "A filter must be an object.");
  }
  const conditions: string[] = [];

  for (const [column, condition] of Object.entries(filter)) {
    if (column === "$or") {
      if (!Array.isArray(condition) || condition.length === 0) {
        throwError(
          ErrorCode.FILTER_INVALID_VALUE,
          "$or requires a nonempty array of filters."
        );
      }
      const alternatives = condition.map((filter) => {
        const clause = generateColumnWhereClause(filter, bindValues);
        if (!clause)
          throwError(
            ErrorCode.FILTER_INVALID_VALUE,
            "$or filters must not be empty."
          );
        return `(${clause})`;
      });
      conditions.push(`(${alternatives.join(" OR ")})`);
      continue;
    }

    const operators =
      condition !== null &&
      typeof condition === "object" &&
      !Array.isArray(condition) &&
      !types.isDate(condition)
        ? condition
        : { $eq: condition };

    const entries = Object.entries(operators);
    if (entries.length === 0) {
      throwError(
        ErrorCode.FILTER_INVALID_VALUE,
        "A filter condition must not be empty."
      );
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
      throwError(ErrorCode.FILTER_UNSUPPORTED_OPERATOR, operator);
  }
}

function columnCompare(
  column: string,
  operator: string,
  value: unknown,
  bindValues: unknown[]
): string {
  const columnName = quoteSqlIdentifier(column, "filter column");

  if (value === null) {
    if (operator === "=") return `${columnName} IS NULL`;
    if (operator === "<>") return `${columnName} IS NOT NULL`;
    throwError(
      ErrorCode.FILTER_INVALID_VALUE,
      "Null supports only equality and inequality."
    );
  }

  const validValue =
    typeof value === "string" ||
    (typeof value === "number" && Number.isFinite(value)) ||
    (types.isDate(value) && !Number.isNaN(value.getTime()));

  if (!validValue) {
    throwError(ErrorCode.FILTER_INVALID_VALUE, "Unsupported filter value.");
  }

  bindValues.push(value);
  return `${columnName} ${operator} :${bindValues.length}`;
}

// Builds the PARAMETERS clause from supported Oracle Text keywords and validated preference names.
function preferenceClause(preferences: TextIndexParameters): string {
  if (
    !preferences ||
    typeof preferences !== "object" ||
    Array.isArray(preferences)
  )
    throwError(
      ErrorCode.VALIDATION_INVALID_INPUT,
      "Expected an object of named Oracle Text preferences."
    );

  const clauses = Object.entries(preferences).map(([key, name]) => {
    if (!Object.hasOwn(textIndexParameterKeywords, key)) {
      throwError(
        ErrorCode.VALIDATION_INVALID_INPUT,
        "Invalid Oracle Text preference keyword."
      );
    }

    const keyword =
      textIndexParameterKeywords[key as keyof TextIndexParameters];
    if (
      typeof name !== "string" ||
      !/^[A-Za-z][A-Za-z0-9_$#]*(?:\.[A-Za-z][A-Za-z0-9_$#]*)?$/u.test(name) ||
      name.trim() !== name
    )
      throwError(
        ErrorCode.VALIDATION_INVALID_INPUT,
        "Invalid Oracle Text preference name."
      );
    return keyword + " " + name;
  });
  return clauses.length ? `PARAMETERS('${clauses.join(" ")}')` : "";
}

/**
 * Creates a named Oracle Text stoplist.
 * @param client
 * @param name Stoplist name.
 * @param type Oracle Text stoplist type, such as BASIC_STOPLIST.
 * @returns Promise that resolves when the stoplist has been created.
 * @example
 * ```typescript
 * await createStopList(client, "DOCS_STOPLIST", "BASIC_STOPLIST");
 * await addStopword(client, "DOCS_STOPLIST", "the");
 * ```
 */
export async function createStopList(
  client: Client,
  name: string,
  type: string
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
          stoplistType: type,
        }
      );
    });
  } catch (error) {
    handleError(error);
  }
}

/**
 * Adds a word to an existing Oracle Text stoplist.
 * @param client
 * @param stoplistName Stoplist to update.
 * @param stopword Word to exclude from indexing.
 * @param language Optional language passed to Oracle Text.
 * @param languageDependent Whether the word is language-dependent. Defaults to true.
 * @returns Promise that resolves when the word has been added.
 */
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
          languageDependent: { val: languageDependent },
        }
      );
    });
  } catch (error) {
    handleError(error);
  }
}

interface PreferenceAttribute {
  name: string;
  value: string;
}

/**
 * Creates an Oracle Text preference and sets its attributes.
 * When the session's PREFERENCE_IMPLICIT_COMMIT setting is true, a successful
 * call commits all pending work on the connection, including earlier changes
 * made by the caller.
 * @param client
 * @param name Preference name.
 * @param objectType Oracle Text object type, such as BASIC_LEXER.
 * @param attributes Attribute name/value pairs. Defaults to none.
 * @returns Promise that resolves when the preference and attributes have been created.
 * @example
 * ```typescript
 * await createPreference(client, "DOCS_LEXER", "BASIC_LEXER", [
 *   { name: "mixed_case", value: "NO" },
 * ]);
 * ```
 */
export async function createPreference(
  client: Client,
  name: string,
  objectType: string,
  attributes: PreferenceAttribute[] = []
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

  try {
    await withConnection(client, async (connection) => {
      // The original setting is restored on success and failure because
      // a pooled connection may be reused by another operation.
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
  } catch (error) {
    handleError(error);
  }
}

/**
 * Drops a named Oracle Text preference.
 * @param client
 * @param preferenceName Preference to drop.
 * @returns Promise that resolves when the preference has been dropped.
 */
export async function dropTextPreference(
  client: Client,
  preferenceName: string
): Promise<void> {
  try {
    await withConnection(client, async (connection) => {
      await connection.execute(
        "BEGIN CTX_DDL.DROP_PREFERENCE(:prefName); END;",
        { prefName: preferenceName }
      );
    });
  } catch (error) {
    handleError(error);
  }
}

export interface TextIndexParams {
  filterBy?: string[];
  orderBy?: string[];
  orderByAsc?: boolean;
  parallel?: number;
}

export interface CreateTextIndexOptions extends TextIndexParams {
  vectorStore?: OracleVS;
  tableName?: string;
  columnName?: string;
  preference?: TextIndexParameters;
}

/**
 * Creates an Oracle Text SEARCH INDEX if it does not already exist.
 * The target table must already exist.
 * @param client Connection, pool, or async provider used for index creation.
 * @param indexName Index name; may be schema-qualified.
 * @param options Target and optional index settings.
 * Supply exactly one of vectorStore or tableName. The columnName defaults to text.
 * Use preference to reference existing named Oracle Text preferences.
 * @returns Promise that resolves when the index has been created or already exists.
 * @throws If the target, identifiers, or index settings are invalid, or database creation fails.
 * @example
 * ```typescript
 * await createTextIndex(client, "IDX_DOCS_TEXT", {
 *   tableName: "DOCS",
 *   columnName: "BODY",
 *   preference: { lexer: "DOCS_LEXER" },
 * });
 * // Or index an initialized OracleVS:
 * await createTextIndex(vectorStore.client, "IDX_STORE_TEXT", { vectorStore });
 * ```
 */
export async function createTextIndex(
  client: Client,
  indexName: string,
  options: CreateTextIndexOptions
): Promise<void> {
  const {
    vectorStore,
    tableName,
    columnName = "text",
    preference = {},
  } = options;
  if (Boolean(vectorStore) === Boolean(tableName)) {
    throwError(
      ErrorCode.TEXT_SEARCH_INVALID_CONFIGURATION,
      "Provide exactly one of vectorStore or tableName."
    );
  }

  let resolvedTable: string;
  let resolvedColumn: string;
  if (vectorStore !== undefined) {
    if (columnName && columnName.toLowerCase() != "text") {
      throwError(
        ErrorCode.TEXT_SEARCH_INVALID_CONFIGURATION,
        "when vectorStore is provided, columnName must be 'text'."
      );
    }

    resolvedTable = vectorStore.tableName;
    resolvedColumn = "text";
  } else {
    if (!tableName) {
      throwError(ErrorCode.VALIDATION_MISSING_REQUIRED_PARAMETER, "tableName");
    }

    if (!columnName) {
      throwError(ErrorCode.VALIDATION_MISSING_REQUIRED_PARAMETER, "columnName");
    }

    resolvedTable = quoteSqlIdentifier(tableName, "tableName", true);
    resolvedColumn = quoteSqlIdentifier(columnName, "columnName");
  }

  indexName = quoteSqlIdentifier(indexName, "indexName", true);

  const clauses = [
    `CREATE SEARCH INDEX ${indexName} ON ${resolvedTable}(${resolvedColumn})`,
  ];

  if (options.filterBy !== undefined) {
    const columns = quoteIdentifierList(options.filterBy, "filterBy");
    if (columns) clauses.push(`FILTER BY ${columns}`);
  }

  if (options.orderBy !== undefined) {
    if (
      !Array.isArray(options.orderBy) ||
      options.orderBy.some((column) => typeof column !== "string")
    ) {
      throwError(
        ErrorCode.VALIDATION_INVALID_INPUT,
        "orderBy must contain only column names"
      );
    }

    if (options.orderBy.length > 0) {
      const direction = options.orderByAsc === false ? "DESC" : "ASC";
      const ordering = options.orderBy
        .map(
          (column) =>
            `${quoteSqlIdentifier(column, "orderBy", true)} ${direction}`
        )
        .join(", ");

      clauses.push(`ORDER BY ${ordering}`);
    }
  }

  const parameters = preferenceClause(preference);
  clauses.push(parameters);

  if (options.parallel !== undefined) {
    if (!Number.isInteger(options.parallel) || options.parallel <= 0) {
      throwError(
        ErrorCode.VALIDATION_INVALID_INPUT,
        "parallel must be a positive integer."
      );
    }

    clauses.push(`PARALLEL ${options.parallel}`);
  }

  return await withConnection(client, async (connection) => {
    if (await indexExist(connection, indexName, resolvedTable)) return;
    await connection.execute(clauses.join("\n"));
  });
}

function generateAccumQuery(query: string, fuzzy: boolean = false): string {
  // Split on whitespace and join terms with ACCUM. Escape Oracle Text syntax
  // so terms are treated as literal text, leaving punctuation for the index's lexer.
  const words = query.split(/\s+/u).filter((word) => word.length > 0);
  return words
    .map((word) => {
      const escaped = word.replace(/\\/g, "\\\\").replace(/}/g, "}}");
      const literal = `{${escaped}}`;
      return fuzzy ? `fuzzy(${literal})` : literal;
    })
    .join(" ACCUM ");
}

function resultKey(identifier: string): string {
  return identifier.replace(/^"+|"+$/g, "").toLowerCase();
}

export interface TextSearchCallOptions {
  topK?: number;
  filter?: ColumnFilter;
}

export interface OracleTextSearchRetrieverInput extends BaseRetrieverInput {
  vectorStore?: OracleVS;
  client?: Client;
  tableName?: string;
  columnName?: string;
  topK?: number;
  fuzzy?: boolean;
  returnScores?: boolean;
  returnedColumns?: string[];
  operatorSearch?: boolean;
  filter?: ColumnFilter;
}

/**
 * Retrieves documents with Oracle Text CONTAINS, ordered by descending SCORE(1).
 * Create a compatible text index before invoking the retriever.
 * Literal queries are split on whitespace and joined with ACCUM; operatorSearch
 * passes Oracle Text expressions through unchanged.
 *
 * OracleVS results use EXTERNAL_ID as the document ID and METADATA by default.
 * Additional columns become lowercase metadata keys and override stored values.
 * With returnScores enabled, the database score overwrites metadata.score.
 * @example
 * ```typescript
 * const retriever = new OracleTextSearchRetriever({
 *   client,
 *   tableName: "DOCS",
 *   columnName: "BODY",
 *   returnedColumns: ["CATEGORY"],
 *   returnScores: true,
 * });
 * const documents = await retriever.invoke("refund policy", {
 *   topK: 2,
 *   filter: { CATEGORY: "support" },
 * });
 * // An initialized OracleVS can be used instead of client/tableName/columnName.
 * const storeRetriever = new OracleTextSearchRetriever({ vectorStore });
 * ```
 */
export class OracleTextSearchRetriever extends BaseRetriever {
  lc_namespace = ["langchain_oracledb"];

  readonly vectorStore?: OracleVS;
  readonly client?: Client;
  readonly tableName?: string;
  readonly columnName?: string;
  readonly topK: number = 4;
  readonly fuzzy: boolean = false;

  readonly returnScores: boolean = false;
  readonly returnedColumns?: string[];
  readonly operatorSearch: boolean = false;
  readonly filter?: ColumnFilter;

  /**
   * @param config Retriever configuration.
   * @param config.vectorStore Store to search. Mutually exclusive with tableName.
   * @param config.client Connection source required when not using vectorStore.
   * @param config.tableName Target table.
   * @param config.columnName Required for a raw table.
   * @param config.topK Positive integer result limit. Defaults to 4.
   * @param config.fuzzy Apply FUZZY to each literal token. Defaults to false.
   * @param config.operatorSearch Accept Oracle Text syntax; cannot combine with fuzzy.
   * @param config.returnScores Include score in metadata. Defaults to false.
   * @param config.returnedColumns Columns to include in document metadata.
   * For OracleVS, this list replaces the default ["METADATA"]. Pass
   * ["METADATA", "CATEGORY"] to include both stored metadata and CATEGORY.
   * OracleVS always selects EXTERNAL_ID for the document ID. For a raw table,
   * the list defaults to [].
   * @param config.filter Default column filter used when a call does not supply one.
   */
  constructor(config: OracleTextSearchRetrieverInput) {
    super(config ?? {});
    if (config == null) {
      throwError(ErrorCode.VALIDATION_MISSING_REQUIRED_PARAMETER, "config");
    }

    this.topK = config.topK ?? 4;
    this.vectorStore = config.vectorStore;
    this.client = config.client;
    this.fuzzy = config.fuzzy ?? false;
    this.operatorSearch = config.operatorSearch ?? false;
    this.returnScores = config.returnScores ?? false;
    this.filter = config.filter;

    let resolvedTable: string;
    let resolvedColumn: string;
    if (Boolean(this.vectorStore) === Boolean(config.tableName))
      throwError(
        ErrorCode.TEXT_SEARCH_INVALID_CONFIGURATION,
        "Provide exactly one of vectorStore or tableName."
      );

    if (!this.vectorStore && !this.client)
      throwError(ErrorCode.VALIDATION_MISSING_REQUIRED_PARAMETER, "client");

    if (!Number.isSafeInteger(this.topK) || this.topK < 1)
      throwError(
        ErrorCode.VALIDATION_INVALID_INPUT,
        "topK must be a positive integer."
      );

    if (this.vectorStore) {
      if (
        config.columnName !== undefined &&
        config.columnName.toLowerCase() !== "text"
      )
        throwError(
          ErrorCode.TEXT_SEARCH_INVALID_CONFIGURATION,
          "when vectorStore is provided, columnName must be 'text'."
        );

      resolvedTable = this.vectorStore.tableName;
      resolvedColumn = "text";
    } else {
      if (!config.tableName)
        throwError(
          ErrorCode.VALIDATION_MISSING_REQUIRED_PARAMETER,
          "tableName"
        );

      if (!config.columnName)
        throwError(
          ErrorCode.VALIDATION_MISSING_REQUIRED_PARAMETER,
          "columnName"
        );

      resolvedTable = quoteSqlIdentifier(config.tableName, "tableName", true);
      resolvedColumn = quoteSqlIdentifier(config.columnName, "columnName");
    }

    const columns = this.vectorStore
      ? ["EXTERNAL_ID", ...(config.returnedColumns ?? ["METADATA"])]
      : config.returnedColumns ?? [];
    const seen = new Set([quoteSqlIdentifier(resolvedColumn, "columnName")]);
    const metaDataKeys = new Map<string, string>();
    const rc: string[] = [];
    for (const column of columns) {
      const quoted = quoteSqlIdentifier(column, "returned column");

      if (seen.has(quoted)) continue;

      const key = resultKey(quoted);
      // Distinct quoted identifiers can collapse to the same lowercase key.
      const existing = metaDataKeys.get(key);

      if (existing !== undefined) {
        throwError(
          ErrorCode.TEXT_SEARCH_INVALID_CONFIGURATION,
          `Columns ${existing} and ${quoted} both map to metadata key "${key}".`
        );
      }

      seen.add(quoted);
      metaDataKeys.set(key, quoted);
      rc.push(quoted);
    }

    this.tableName = resolvedTable;
    this.columnName = resolvedColumn;
    this.returnedColumns = rc;

    if (this.operatorSearch && this.fuzzy)
      throwError(
        ErrorCode.TEXT_SEARCH_INVALID_CONFIGURATION,
        "fuzzy and operatorSearch cannot both be enabled."
      );
  }

  /**
   * Searches with overrides for this call only; constructor defaults remain unchanged.
   * A supplied filter replaces the default filter.
   * @param query Literal search text or an Oracle Text expression with operatorSearch.
   * @param options Optional topK/filter overrides and LangChain callbacks, tags, or metadata.
   * @param options.filter Filter on table columns. A scalar value
   * uses equality. Supported comparisons are $eq, $ne, $gt, $gte, $lt, and $lte.
   * Conditions combine with AND. Use $or with a nonempty array of alternatives.
   * For example, { CATEGORY: "books", PRICE: { $lte: 20 } } requires both conditions.
   * @param options.topK Maximum number of documents to return.
   * @returns Documents ranked by descending Oracle Text score.
   */
  async invoke(
    query: string,
    options?: RunnableConfig & TextSearchCallOptions
  ): Promise<Document[]> {
    if (options?.filter === undefined && options?.topK === undefined) {
      return await super.invoke(query, options);
    }

    const { filter, topK, ...runConfig } = options;

    // A separate retriever keeps concurrent calls from changing shared defaults.
    const retriever = new OracleTextSearchRetriever({
      vectorStore: this.vectorStore,
      client: this.client,
      tableName: this.vectorStore ? undefined : this.tableName,
      columnName: this.columnName,
      topK: topK ?? this.topK,
      fuzzy: this.fuzzy,
      returnScores: this.returnScores,
      returnedColumns: this.returnedColumns,
      operatorSearch: this.operatorSearch,
      filter: filter ?? this.filter,
      callbacks: this.callbacks,
      tags: this.tags,
      metadata: this.metadata,
      verbose: this.verbose,
    });

    return retriever.invoke(query, runConfig);
  }

  /**
   * Execute a Text search via CONTAINS.
   * The searched column must already have a compatible Oracle Text index.
   * Used by BaseRetriever; use `invoke()` for callbacks and overrides for individual calls.
   * @param query Text to search for.
   * @returns Promise resolving to documents in database result order.
   */
  async _getRelevantDocuments(query: string): Promise<Document[]> {
    if (!this.operatorSearch) query = generateAccumQuery(query, this.fuzzy);

    if (!query) return [];

    // Reserve ":1" for CONTAINS; filter values append their own bind positions.
    const bindValues: unknown[] = [query];
    const filterClause = generateColumnWhereClause(
      this.filter ?? {},
      bindValues
    );

    const columnName = this.columnName;
    if (columnName === undefined) {
      throwError(ErrorCode.STATE_INVALID, "columnName is required.");
    }

    const projection = this.returnedColumns ?? [];
    const selectColsStr = [columnName, ...projection].join(", ");
    let searchQuery = `
      SELECT SCORE(1), ${selectColsStr} FROM ${this.tableName}
      WHERE CONTAINS(${this.columnName}, :1, 1) > 0
    `;

    if (filterClause) {
      searchQuery += ` AND ${filterClause}`;
    }

    searchQuery += ` ORDER BY 1 DESC FETCH FIRST ${this.topK} ROWS ONLY`;

    const connSrc = this.vectorStore?.client ?? this.client;
    if (!connSrc) {
      throwError(
        ErrorCode.STATE_INVALID,
        "A client or vectorStore client is required"
      );
    }

    try {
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
    } catch (error) {
      handleError(error);
    }
  }
}
