# @oracle/langchain-oracledb

[![npm - Version](https://img.shields.io/npm/v/%40oracle%2Flangchain-oracledb?label=%20&logo=npm&logoColor=white&color=CB3837)](https://www.npmjs.com/package/@oracle/langchain-oracledb)
[![npm - Downloads](https://img.shields.io/npm/dt/%40oracle%2Flangchain-oracledb)](https://www.npmjs.com/package/@oracle/langchain-oracledb)
[![License](https://img.shields.io/npm/l/%40oracle%2Flangchain-oracledb)](https://github.com/oracle/langchain-oracle/blob/main/libs/js/langchain-oracledb/LICENSE)

This package contains the LangChain.js integrations for Oracle Database.

> ⭐ If this package is useful to you, consider [starring the repository](https://github.com/oracle/langchain-oracle) — it helps other developers discover these integrations.

## Installation

```bash npm2yarn
npm install @oracle/langchain-oracledb @langchain/core
```

This package, along with the main LangChain package, depends on [`@langchain/core`](https://npmjs.com/package/@langchain/core/).
If you are using this package with other LangChain packages, you should make sure that all of the packages depend on the same instance of @langchain/core.
You can do so by adding an appropriate field to your project's `package.json` like this:

```json
{
  "name": "your-project",
  "version": "0.1.0",
  "dependencies": {
    "@oracle/langchain-oracledb": "^1.0.0",
    "@langchain/core": "^1.0.0"
  },
  "resolutions": {
    "@langchain/core": "^1.0.0"
  },
  "overrides": {
    "@langchain/core": "^1.0.0"
  },
  "pnpm": {
    "overrides": {
      "@langchain/core": "^1.0.0"
    }
  }
}
```

The field you need depends on the package manager you're using, but we recommend adding a field for the common `yarn`, `npm`, and `pnpm` to maximize compatibility.

## Transaction management

Database operations may commit or roll back transactions depending on the operation.

When an existing `oracledb.Connection` is supplied, the integration uses that connection directly. Any `commit()` or `rollback()` performed by the integration affects all uncommitted work on that connection, including unrelated application statements. Database initialization and other DDL operations may also implicitly commit the current transaction.

When an `oracledb.Pool` is supplied, the integration acquires a connection for its operations. Commits and rollbacks on that connection do not affect transactions on other connections checked out from the same pool.

For operations that should be independent of application transactions, use an `oracledb.Pool` or a dedicated connection. If using a custom connection provider, ensure it does not return a connection participating in an unrelated transaction.

## Document Loaders

This package includes a document loader for loading documents from different sources and file formats.

### OracleDocLoader
Loads documents from files, directories, or database tables
```typescript
import {OracleDocLoader} from "@oracle/langchain-oracledb";

const loader = new OracleDocLoader(conn, loader_params);
const docs = await loader.load();
```

### OracleQueryResultLoader
Executes an SQL query against Oracle Database and creates one document for each returned row.

```typescript
import {OracleQueryResultLoader,} from "@oracle/langchain-oracledb";

const loader = new OracleQueryResultLoader({
  dbSource: pool,
  query: `SELECT id, title, content
          FROM documents
          WHERE category = :category`,
  binds: { category: "guides" },
  metadata: ["ID", "TITLE"],
});

const documents = await loader.load();
```

`OracleQueryResultLoader` uses its own fetch type handler for every column in the query. It takes precedence over any globally configured `oracledb.fetchTypeHandler`.

By default, the loader fetches Oracle `NUMBER` values as JavaScript numbers. Large integers and decimals with many significant digits can lose precision during the fetch. To preserve their values, use `TO_CHAR` in the `SELECT` list. For example, `SELECT TO_CHAR(id) AS id FROM documents` returns the ID as a string.

## Text Splitter

This package includes a text splitter for chunking documents using the database.

```typescript
import {OracleTextSplitter} from "@oracle/langchain-oracledb";

const splitter = new OracleTextSplitter(conn, splitter_params);
let chunks = await splitter.splitText(doc.pageContent);
```

## Embeddings

This package includes a class for generating embeddings either inside or outside of the database.

```typescript
import {OracleEmbeddings} from "@oracle/langchain-oracledb";

const embedder = new OracleEmbeddings(conn, embedder_params, proxy);
const embed = await embedder.embedQuery(chunk);
```

## Summary

This package includes a class for generating summaries either inside or outside of the database.

```typescript
import {OracleSummary} from "@oracle/langchain-oracledb";

const model = new OracleSummary(conn, summary_params, proxy);
const summary = await model.getSummary(doc.pageContent);
```

## Vector Store

This package includes a vector store for storing, indexing, and querying data in the database.

```typescript
import {OracleVS} from "@oracle/langchain-oracledb";

oraclevs = new OracleVS(embedder, dbConfig);
await oraclevs.initialize();

await oraclevs.addDocuments(docs);
const results = await oraclevs.similaritySearch("hello!", 3);
```
## Caches

Python and TypeScript exact and semantic cache tables are not currently interchangeable. Use separate table names for each implementation.

### Exact Cache

This package includes an exact cache for storing and retrieving model generations by prompt and model configuration key.

```typescript
import {OracleCache} from "@oracle/langchain-oracledb";

const cache = new OracleCache(conn);
await cache.initialize();

await cache.update(prompt, llmKey, generations);
const cachedGenerations = await cache.lookup(prompt, llmKey);
```

### Semantic Cache

This package includes a semantic cache for retrieving model generations using vector similarity between prompts.

```typescript
import {OracleSemanticCache} from "@oracle/langchain-oracledb";

const cache = new OracleSemanticCache(embedder, dbConfig, {scoreThreshold: 0.2});
await cache.initialize();

await cache.update(prompt, llmKey, generations);
const cachedGenerations = await cache.lookup(prompt, llmKey);
```

## Chat Message History

This package includes a chat message history for storing and retrieving conversation messages by session in the database.

```typescript
import {OracleChatMessageHistory} from "@oracle/langchain-oracledb";

await OracleChatMessageHistory.createTables({client: conn});
const history = new OracleChatMessageHistory({client: conn, sessionId: "session-1"});

await history.addMessages(messages);
const storedMessages = await history.getMessages();
```

## Text Search
Retriever that uses the Oracle Text `CONTAINS` operator for keyword retrieval. 

```typescript
import { createTextIndex, OracleTextSearchRetriever } from "@oracle/langchain-oracledb";

await createTextIndex(conn, "DOCS_TEXT_IDX", {
  tableName: "DOCS",
  columnName: "BODY",
})


const retriever = new OracleTextSearchRetriever({
  client: conn,
  tableName: "DOCS",
  columnName: "BODY",
  returnedColumns: ["CATEGORY"],
  topK: 3,
});

// Return up to 3 matching documents from the support category.
const docs = await retriever.invoke("database recovery", {
  filter: { CATEGORY: "support" },
});
```

## Hybrid Search
Retriever that combines keyword and semantic search using Oracle hybrid vector indexes through the LangChain retriever interface.
```typescript
import {
  createHybridIndex,
  OracleHybridSearchRetriever,
} from "@oracle/langchain-oracledb";

// Use an initialized OracleVS configured with OracleEmbeddings.
await createHybridIndex(oraclevs.client, "HYB_IDX", {
  vectorStore: oraclevs,
});

const retriever = new OracleHybridSearchRetriever({
  vectorStore: oraclevs,
  idxName: "HYB_IDX",
  searchMode: "hybrid",
  k: 4,
});

const docs = await retriever.invoke("database recovery");
```
In hybrid mode, `invoke(query)` uses the query for both keyword and semantic search by default. To provide an Oracle Text expression for keyword search while keeping the query as the semantic input:
```typescript
const results = await retriever.invoke(
  "How can I restore a database after a failure?",
  {
    params: {
      text: { contains: "RMAN AND recovery" },
    },
  }
);
```

You can customize the search inputs through `params`:
- `vector.search_text`: override the semantic query text.
- `vector.search_vector`: supply a precomputed query embedding as a numeric array or serialized vector string, instead of `vector.search_text`.
- `text.search_text`: override the keyword query text.
- `text.contains`: supply an Oracle Text query expression.
Each search uses the text passed to `invoke()` unless you provide its input explicitly through `params.vector` or `params.text`.

`params` passed to `invoke()` apply only to that call. If you provide `params.vector` or `params.text`, include all params you want for that section, because defaults are replaced for that call.
## Development

To develop the `@oracle/langchain-oracledb` package, you'll need to follow these instructions:

### Install dependencies

```bash
pnpm install
```

### Build the package

```bash
pnpm build
```

Or from the repo root:

```bash
pnpm build --filter @oracle/langchain-oracledb
```

### Run tests

Test files should live within a `tests/` file in the `src/` folder. Unit tests should end in `.test.ts` and integration tests should
end in `.int.test.ts`:

```bash
$ pnpm test
$ pnpm test:int
```

### Lint & Format

Run the linter & formatter to ensure your code is up to standard:

```bash
pnpm lint && pnpm format
```

### Adding new entrypoints

If you add a new file to be exported, either import & re-export from `src/index.ts`, or add it to the `exports` field in the `package.json` file and run `pnpm build` to generate the new entrypoint.
