/* eslint-disable import/no-extraneous-dependencies */
/* eslint-disable @typescript-eslint/no-explicit-any */
import { Document } from "@langchain/core/documents";
import fs from "node:fs";
import path from "node:path";
import { types } from "node:util";
import oracledb from "oracledb";
import * as htmlparser2 from "htmlparser2";
import { BaseDocumentLoader } from "@langchain/core/document_loaders/base";
import { ErrorCode, handleError, throwError } from "./errors.js";
import type { BindParameters } from "oracledb";
import { type Client, withConnection } from "./utils.js";

function* listDir(dir: string): Generator<string> {
  const files = fs.readdirSync(dir, { withFileTypes: true });

  for (const file of files) {
    if (file.isDirectory()) {
      yield* listDir(path.join(dir, file.name));
    } else {
      yield path.join(dir, file.name);
    }
  }
}

/**
 * Load documents from a file, a directory, or a table
 * If the document isn't a plain text file such as a PDF,
 * a plain text version will be extracted using utl_to_text
 * @example
 * ```typescript
 * const loader = new OracleDocLoader(conn, params);
 * const docs = await loader.load();
 * ```
 */
export class OracleDocLoader extends BaseDocumentLoader {
  protected conn: oracledb.Connection;

  protected pref: Record<string, any>;

  constructor(conn: oracledb.Connection, pref: Record<string, any>) {
    super();
    this.conn = conn;
    this.pref = pref;
  }

  /**
   * A method that loads the text file or blob and returns a promise that
   * resolves to an array of `Document` instances. It reads the text from
   * the file or blob using the `readFile` function from the
   * `node:fs/promises` module or the `text()` method of the blob. It then
   * parses the text using the `parse()` method and creates a `Document`
   * instance for each parsed page. The metadata includes the source of the
   * text (file path or blob) and, if there are multiple pages, the line
   * number of each page.
   * @returns A promise that resolves to an array of `Document` instances.
   */
  async load(): Promise<Document[]> {
    const docs: Document[] = [];

    if ("file" in this.pref) {
      const doc = await this._loadFromFile(this.pref.file);
      if (doc != null) {
        docs.push(doc);
      }
    } else if ("dir" in this.pref) {
      for (const file of listDir(this.pref.dir)) {
        const doc = await this._loadFromFile(file);
        if (doc != null) {
          docs.push(doc);
        }
      }
    } else if ("tablename" in this.pref) {
      if (!("owner" in this.pref) || !("colname" in this.pref)) {
        throwError(
          ErrorCode.VALIDATION_INVALID_INPUT,
          "Invalid preferences: missing owner or colname"
        );
      }
      docs.push(
        ...(await this._loadFromTable(
          this.pref.owner,
          this.pref.tablename,
          this.pref.colname
        ))
      );
    } else {
      throwError(
        ErrorCode.VALIDATION_INVALID_INPUT,
        "Invalid preferences: missing file, dir, or tablename"
      );
    }

    return docs;
  }

  // load from file
  private async _loadFromFile(filename: string): Promise<Document | null> {
    let doc = null;

    // don't specify an encoding to use binary
    const data = fs.readFileSync(filename);

    const result = await this.conn.execute(
      <string>`select dbms_vector_chain.utl_to_text(:content, :pref) text,\
                        dbms_vector_chain.utl_to_text(:content, json('{"plaintext": "false"}')) metadata from dual`,
      <oracledb.BindParameters>{
        content: { val: data, dir: oracledb.BIND_IN, type: oracledb.BLOB },
        pref: { val: this.pref, type: oracledb.DB_TYPE_JSON },
      },
      <oracledb.ExecuteOptions>(<unknown>{
        resultSet: true, // return a ResultSet (default is false)
        fetchInfo: {
          TEXT: { type: oracledb.STRING },
          METADATA: { type: oracledb.STRING },
        },
      })
    );
    const resultSet = result.resultSet;
    try {
      if (resultSet) {
        for await (const row of resultSet as unknown as Array<any>) {
          const [plain_text, metadata] = await this._extract(row);
          doc = new Document({
            pageContent: <string>plain_text,
            metadata: <Record<string, any>>metadata,
          });
        }
      }
    } finally {
      if (resultSet) {
        await resultSet.close();
      }
    }

    return doc;
  }

  // load from table
  private async _loadFromTable(
    owner: string,
    table: string,
    col: string
  ): Promise<Document[]> {
    const docs = [];

    // Check if names are invalid
    const qn = `${owner}.${table}`;
    try {
      const sql = `select sys.dbms_assert.simple_sql_name(:col),\
                            sys.dbms_assert.qualified_sql_name(:qn) from dual`;
      const binds = [col, qn];
      await this.conn.execute(sql, binds);
    } catch {
      throwError(
        ErrorCode.VALIDATION_INVALID_IDENTIFIER,
        `${owner}.${table}.${col}`
      );
    }

    const result = await this.conn.execute(
      <string>(
        `select dbms_vector_chain.utl_to_text(t.${this.pref.colname}, :pref) text,\
                  dbms_vector_chain.utl_to_text(t.${this.pref.colname}, json('{"plaintext": "false"}')) metadata\
                  from ${owner}.${table} t`
      ),
      <oracledb.BindParameters>{
        pref: { val: this.pref, type: oracledb.DB_TYPE_JSON },
      },
      <oracledb.ExecuteOptions>(<unknown>{
        resultSet: true, // return a ResultSet (default is false)
        fetchInfo: {
          TEXT: { type: oracledb.STRING },
          METADATA: { type: oracledb.STRING },
        },
      })
    );

    const resultSet = result.resultSet;
    try {
      if (resultSet) {
        for await (const row of resultSet as unknown as Array<any>) {
          const [plain_text, metadata] = await this._extract(row);
          docs.push(
            new Document({
              pageContent: <string>plain_text,
              metadata: <Record<string, any>>metadata,
            })
          );
        }
      }
    } finally {
      if (resultSet) {
        await resultSet.close();
      }
    }

    return docs;
  }

  // extract plain text and metadata from a row
  private async _extract(row: any): Promise<[string, Record<string, string>]> {
    const [text, htmlMetadata] = row;
    const metadata: Record<string, string> = {};

    const parser = new htmlparser2.Parser({
      onopentag(name, attrs) {
        if (name === "meta" && attrs.name) {
          metadata[attrs.name] = attrs.content;
        }
      },
    });

    parser.write(htmlMetadata);
    parser.end();

    return [text, metadata];
  }
}

export interface OracleQueryResultLoaderParams {
  dbSource: Client;
  query: string;
  metadata?: string[];
  binds?: BindParameters;
}

const QUERY_RESULT_BATCH_SIZE = 100;

function queryResultFetchTypeHandler(metadata: oracledb.Metadata<unknown>) {
  switch (metadata.dbType) {
    case oracledb.DB_TYPE_CLOB:
    case oracledb.DB_TYPE_NCLOB:
      return { type: oracledb.STRING };
    case oracledb.DB_TYPE_BLOB:
      return { type: oracledb.BUFFER };
    case oracledb.DB_TYPE_DATE:
    case oracledb.DB_TYPE_TIMESTAMP:
    case oracledb.DB_TYPE_TIMESTAMP_TZ:
    case oracledb.DB_TYPE_TIMESTAMP_LTZ:
      return {
        converter: (value: unknown) =>
          types.isDate(value) ? value.toISOString() : value,
      };
    case oracledb.DB_TYPE_VECTOR:
      return {
        converter: (value: unknown) =>
          ArrayBuffer.isView(value) && !types.isDataView(value)
            ? Array.from(value as unknown as ArrayLike<number>)
            : value,
      };
    default:
      return undefined;
  }
}

/**
 * Loads Oracle Database SELECT query results as LangChain documents,
 * creating one document per row.
 * Each row is serialized as JSON into `pageContent`. Columns specified in
 * `metadata` are also copied into the document metadata and remain included
 * in `pageContent`.
 *
 * The loader uses its own fetch type handler for every column. To preserve
 * the exact value of a numeric column, select it as a string with `TO_CHAR`.
 *
 * @example
 * ```typescript
 * // `pool` is an initialized Oracle Database connection pool.
 * const loader = new OracleQueryResultLoader({
 *   dbSource: pool,
 *   query: `SELECT id, title, content
 *           FROM documents
 *           WHERE category = :category`,
 *   binds: { category: "guides" },
 *   metadata: ["ID", "TITLE"],
 * });
 *
 * const documents = await loader.load();
 * ```
 */
export class OracleQueryResultLoader extends BaseDocumentLoader {
  readonly dbSource: Client;
  readonly query: string;
  readonly metadata?: string[];
  readonly binds?: BindParameters;

  constructor(options: OracleQueryResultLoaderParams) {
    super();

    this.dbSource = options.dbSource;
    this.query = options.query;
    this.metadata = options.metadata;
    this.binds = options.binds;
  }

  async load(): Promise<Document[]> {
    const metadataColumnSet = new Set(this.metadata ?? []);
    try {
      return await withConnection(this.dbSource, async (connection) => {
        const statementInfo = await connection.getStatementInfo(this.query);

        if (statementInfo.statementType !== oracledb.STMT_TYPE_SELECT) {
          throwError(
            ErrorCode.VALIDATION_INVALID_INPUT,
            "OracleQueryResultLoader only supports SELECT statements."
          );
        }
        const result = await connection.execute<Record<string, unknown>>(
          this.query,
          this.binds ?? [],
          {
            outFormat: oracledb.OUT_FORMAT_OBJECT,
            fetchTypeHandler: queryResultFetchTypeHandler,
            resultSet: true,
          }
        );

        const resultSet = result.resultSet;
        const documents: Document[] = [];

        if (!resultSet) {
          throwError(
            ErrorCode.STATE_INVALID,
            "The query execution result is missing the expected result set."
          );
        }

        try {
          // Fetch until an empty batch is returned.
          // eslint-disable-next-line no-constant-condition
          while (true) {
            const rows = await resultSet.getRows(QUERY_RESULT_BATCH_SIZE);
            if (rows.length === 0) break;

            for (const row of rows) {
              documents.push(
                new Document({
                  pageContent: JSON.stringify(row, (_key, value) =>
                    typeof value === "bigint" ? value.toString() : value
                  ),
                  metadata: Object.fromEntries(
                    Object.entries(row).filter(([column]) =>
                      metadataColumnSet.has(column)
                    )
                  ),
                })
              );
            }
          }
        } catch (error) {
          try {
            await resultSet.close();
          } catch (closeError) {
            throw new AggregateError(
              [error, closeError],
              "Row processing and result set cleanup failed."
            );
          }
          throw error;
        }

        await resultSet.close();
        return documents;
      });
    } catch (error) {
      return handleError(error);
    }
  }
}
