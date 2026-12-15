# langchain-oracledb

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-oracledb?label=%20&logo=pypi&logoColor=white)](https://pypi.org/project/langchain-oracledb/)
[![PyPI - Downloads](https://img.shields.io/pepy/dt/langchain-oracledb)](https://pypistats.org/packages/langchain-oracledb)
[![License](https://img.shields.io/badge/license-UPL--1.0-blue)](https://oss.oracle.com/licenses/upl/)

This package contains the LangChain integrations with [Oracle AI Vector Search](https://www.oracle.com/database/ai-vector-search/).

Tables created by LangChain are annotated with `LANGCHAIN_ORACLE` when the database supports annotations.

> ⭐ If this package is useful to you, consider [starring the repository](https://github.com/oracle/langchain-oracle) — it helps other developers discover these integrations.

## Installation

```bash
python -m pip install -U langchain-oracledb
```

For REST access through Oracle VecDB, install the optional SDK extra (Python 3.10–3.15):

```bash
pip install -U "langchain-oracledb[vecdb]"
```

## Documentation

- [Oracle AI Vector Search: Vector Store](https://python.langchain.com/docs/integrations/vectorstores/oracle/)
- [Oracle AI Vector Search: Generate Summary](https://python.langchain.com/docs/integrations/tools/oracleai/)
- [Oracle AI Vector Search: Document Processing](https://python.langchain.com/docs/integrations/document_loaders/oracleai/)
- [Oracle AI Vector Search: Generate Embeddings](https://python.langchain.com/docs/integrations/text_embedding/oracleai/)

## Examples

The following examples showcase basic usage of the components provided by `langchain-oracledb`.

Please refer to our complete demo guide [Oracle AI Vector Search End-to-End Demo Guide](https://github.com/langchain-ai/langchain/blob/v0.3/cookbook/oracleai_demo.ipynb) to build an end to end RAG pipeline with the help of Oracle AI Vector Search.

### Connect to Oracle Database

Some examples below require a connection with Oracle Database through [`python-oracledb`](https://pypi.org/project/oracledb/). The following sample code will show how to connect to Oracle Database. By default, `python-oracledb` runs in a ‘Thin’ mode which connects directly to Oracle Database. This mode does not need Oracle Client libraries. However, some additional functionality is available when python-oracledb uses them. Python-oracledb is said to be in ‘Thick’ mode when Oracle Client libraries are used. Both modes have comprehensive functionality supporting the Python Database API v2.0 Specification. See the following [guide](https://python-oracledb.readthedocs.io/en/latest/user_guide/appendix_a.html#featuresummary) that talks about features supported in each mode. You might want to switch to Thick mode if you are unable to use Thin mode. For python-oracledb installation help, see [Installing python-oracledb](https://python-oracledb.readthedocs.io/en/latest/user_guide/installation.html).

Check your database connectivity:

```python
import os

import oracledb

# Please update with your username, password, hostname, port and service_name
username = os.environ["ORACLE_DB_USERNAME"]
password = os.environ["ORACLE_DB_PASSWORD"]
dsn = os.environ["ORACLE_DB_DSN"]

connection = oracledb.connect(user=username, password=password, dsn=dsn)
print("Connection successful!")
```

### Vector Stores

#### OracleVS

Use Oracle Vector Database with `OracleVS`. More information can be found in [Oracle AI Vector Search: Vector Store](https://python.langchain.com/docs/integrations/vectorstores/oracle/) documentation.


```python
from langchain_oracledb.vectorstores import OracleVS
from langchain_oracledb.vectorstores.oraclevs import create_index
from langchain_oracledb.document_loaders.oracleai import OracleTextSplitter
from langchain_core.documents import Document

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_oracledb.vectorstores import DistanceStrategy

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-mpnet-base-v2"
)
vector_store = OracleVS(conn, embedding_model, "TB10", DistanceStrategy.EUCLIDEAN_DISTANCE)

# add texts to the vector database
texts = ["A tablespace can be online (accessible) or offline (not accessible) whenever the database is open.\nA tablespace is usually online so that its data is available to users. The SYSTEM tablespace and temporary tablespaces cannot be taken offline.", "The database stores LOBs differently from other data types. Creating a LOB column implicitly creates a LOB segment and a LOB index. "]
metadata = [
    {"id": "100", "link": "Document Example Test 1"},
    {"id": "101", "link": "Document Example Test 2"},
]

vector_store.add_texts(texts, metadata)

# for large documents, chunk before ingesting so each chunk is stored in its own row
splitter = OracleTextSplitter(conn=conn, params={"split": "sentence", "max": 20})
documents = [
    Document(
        page_content=(
            "A tablespace can be online (accessible) or offline (not accessible). "
            "The SYSTEM tablespace cannot be taken offline."
        ),
        metadata={"id": "200", "link": "Large Document Example"},
    )
]
vector_store.add_documents(
    documents,
    text_splitter=splitter,
    ids=["200"],  # becomes 200#chunk-0, 200#chunk-1, ...
)

create_index(
    conn, vector_store, params={"idx_name": "hnsw_oravs", "idx_type": "HNSW"}
)

# perform siliarity search
vector_store.similarity_search("How does a database stores LOBs?", 1)

```

#### VecDB and REST access

`OracleVS` supports SQL and VecDB backends. With a native connection or pool,
the default `backend="auto"` reopens existing stores using their current backend,
prefers VecDB for eligible new stores, and uses SQL when VecDB is unavailable.
If your application queries the ordinary `ID`, `TEXT`, `METADATA`, and
`EMBEDDING` columns directly, set `backend="sql"` when creating new stores.
Use `backend="vecdb"` to require VecDB and check `vector_store.backend` for
the selected backend.

Native VecDB requires Oracle Database 23.26.1+ with a compatible database
configuration. Use uppercase, unqualified table names for the widest
compatibility. Both `DOCS` and `"DOCS"` name the same table and can be used to
create or reopen it. VecDB tables must be created and populated through `OracleVS`.

The database validates feature availability during creation and migration; the
connector does not infer it from `COMPATIBLE` or cloud deployment type. If a new
`backend="auto"` store fails VecDB creation because sparse vector storage is
unavailable, it uses SQL only after confirming the failed attempt left no table.
Explicit `backend="vecdb"` requests and existing VecDB stores propagate the
database error. Other creation errors do not trigger SQL fallback.

Connect through REST with the optional VecDB SDK:

```python
from oracle_vecdb import Configuration

rest_store = OracleVS.from_vecdb_config(
    config=Configuration(
        rest_url=os.environ["ORACLE_VECDB_REST_URL"],
        username=os.environ["ORACLE_VECDB_USERNAME"],
        password=os.environ["ORACLE_VECDB_PASSWORD"],
    ),
    table_name="REST_DOCUMENTS",
    embedding=embedding_model,
    mutate_on_duplicate=True,
)
rest_store.add_texts(["Oracle vector search"], ids=["doc-1"])
documents = rest_store.similarity_search("vector search", k=4)
```

You can also pass an existing REST-configured `OracleVecDB` client to `OracleVS`.
REST writes require `mutate_on_duplicate=True` and support a subset of metadata
filters. With `OracleEmbeddings` and a database model, new VecDB stores can use
managed embeddings when `mutate_on_duplicate=True`.

Native and REST VecDB stores reserve the top-level metadata key
`__orcl_internal_content` for document text. A write batch containing this key
in application metadata is rejected before any rows are written. The SQL
backend accepts this key in application metadata.

#### Vector index configuration

Request vector-index creation through the constructor's nested
`vector_index_params` option:

```python
indexed_store = OracleVS(
    conn,
    embedding_model,
    "INDEXED_DOCUMENTS",
    params={"vector_index_params": {"idx_type": "HNSW"}},
)
```

Constructors preserve existing indexes. Use `create_index()` or
`acreate_index()` to create a missing index or explicitly change its settings.
VecDB stores also provide `describe_vecdb_index()` to check readiness.

Only `params["vector_index_params"]` configures an index during construction.
Other keys in `params` and a top-level `vector_index_params` keyword passed to
a factory are ignored for index configuration.

Creating a missing index without options uses LangChain's HNSW defaults and the
store's distance strategy. An empty constructor `vector_index_params={}` uses
the same defaults; omitting that constructor option leaves vector indexing off.
For VecDB, `idx_name` is accepted with a warning and ignored because VecDB assigns
the physical name. Use `describe_vecdb_index()` to discover it. SQL continues to
honor `idx_name`.

### Hybrid retrieval

Combine keyword and semantic search using a database embedding model and a
hybrid index. The model must already be loaded into the database:

```python
from langchain_oracledb import OracleEmbeddings, OracleHybridSearchRetriever
from langchain_oracledb.retrievers.hybrid_search import create_hybrid_index

hybrid_store = OracleVS(
    conn,
    OracleEmbeddings(
        conn=conn,
        params={"provider": "database", "model": "MY_EMBEDDING_MODEL"},
    ),
    "HYBRID_DOCUMENTS",
    mutate_on_duplicate=True,
)
hybrid_store.add_texts(texts)
create_hybrid_index(conn, "DOCUMENTS_HYBRID", vector_store=hybrid_store)
retriever = OracleHybridSearchRetriever(
    vector_store=hybrid_store,
    idx_name="DOCUMENTS_HYBRID",
    search_mode="hybrid",
    k=4,
)
documents = retriever.invoke("database backups")
```

Choose `"keyword"`, `"semantic"`, or `"hybrid"` with `search_mode`, and set
`return_scores=True` to include scores in document metadata. VecDB discovers the
physical hybrid index on first use and caches it for subsequent searches.
SQL hybrid retrieval uses one search call and one batched document fetch,
preserving result order and scores.
Native vector queries and ordinary SQL operations do not discover metadata
indexes. Catalog checks are reserved for index discovery and maintenance, physical index
status, layout migration, and compatibility fallbacks; new-table backend
selection also checks package capabilities before choosing a creation path.

Hybrid and text search, metadata index creation and dropping, and vectorizer
preferences require a native connection or pool. These operations are rejected
for REST clients. REST vector index operations remain available through VecDB.

### Rerank retrieved documents

`OracleReranker` reranks documents from any retriever. This example uses a
reranking model already loaded into the database:

```python
from langchain_oracledb import OracleReranker

reranker = OracleReranker(
    conn=conn,
    params={"provider": "database", "model": "MY_RERANKING_MODEL"},
    top_n=3,
)
query = "How do I restore a database backup?"
reranked = reranker.compress_documents(retriever.invoke(query), query)
```

REST clients also support reranking with database models. Use
`OracleReranker.load_onnx_model()` to load a model from a URL, or from a database
directory with a native connection. For a retrieval pipeline, use the reranker as
the `base_compressor` in LangChain's `ContextualCompressionRetriever` (available
in `langchain-classic`).

### Document Loaders

#### OracleDocLoader

Load your documents using `OracleDocLoader`. More information can be found in [Oracle AI Vector Search: Document Processing](https://python.langchain.com/docs/integrations/document_loaders/oracleai/) documentation.

```python
from langchain_oracledb.document_loaders.oracleai import OracleDocLoader

"""
# loading a local file
loader_params = {}
loader_params["file"] = "<file>"

# loading from a local directory
loader_params = {}
loader_params["dir"] = "<directory>"
"""

# loading from Oracle Database table
loader_params = {
    "owner": "<owner>",
    "tablename": "demo_tab",
    "colname": "data",
}

# load the docs
loader = OracleDocLoader(conn=conn, params=loader_params)
docs = loader.load()

# verify
print(f"Number of docs loaded: {len(docs)}")
```

#### OracleTextSplitter

Chunk your documents using `OracleTextSplitter`. More information can be found in [Oracle AI Vector Search: Document Processing](https://python.langchain.com/docs/integrations/document_loaders/oracleai/) documentation.

```python
from langchain_oracledb.document_loaders.oracleai import OracleTextSplitter
from langchain_oracledb.document_loaders.oracleai import OracleDocLoader

# loading from Oracle Database table
loader_params = {
    "owner": "<owner>",
    "tablename": "demo_tab",
    "colname": "data",
}

# load the docs
loader = OracleDocLoader(conn=conn, params=loader_params)
docs = loader.load()

"""
# some examples
# split by chars, max 500 chars
splitter_params = {"split": "chars", "max": 500, "normalize": "all"}

# split by words, max 100 words
splitter_params = {"split": "words", "max": 100, "normalize": "all"}

# split by sentence, max 20 sentences
splitter_params = {"split": "sentence", "max": 20, "normalize": "all"}
"""

# split by default parameters
splitter_params = {"normalize": "all"}

# get the splitter instance
splitter = OracleTextSplitter(conn=conn, params=splitter_params)

list_chunks = []
for doc in docs:
    chunks = splitter.split_text(doc.page_content)
    list_chunks.extend(chunks)

# verify
print(f"Number of Chunks: {len(list_chunks)}")
# print(f"Chunk-0: {list_chunks[0]}") # content
```

#### OracleAutonomousDatabaseLoader

Load documents from Oracle Autonomous Database using `OracleAutonomousDatabaseLoader`. More information can be found in [Oracle Autonomous Database](https://python.langchain.com/docs/integrations/document_loaders/oracleadb_loader/) documentation.

```python
from langchain_oracledb.document_loaders import OracleAutonomousDatabaseLoader
from settings import s

SQL_QUERY = "select channel_id, channel_desc from sh.channels where channel_desc = :1 fetch first 5 rows only"

doc_loader = OracleAutonomousDatabaseLoader(
    query=SQL_QUERY,
    user=s.USERNAME,
    password=s.PASSWORD,
    schema=s.SCHEMA,
    dsn=s.DSN,
    parameters=["Direct Sales"],
)
doc = doc_loader.load()
```

With mutual TLS authentication (mTLS), wallet_location and wallet_password are required to create the connection, user can create connection by providing either connection string or tns configuration details. With TLS authentication, wallet_location and wallet_password are not required. Bind variable option is provided by argument "parameters".

### Embeddings

#### OracleEmbeddings

Generate embeddings for your documents using `OracleEmbeddings`. More information can be found in [Oracle AI Vector Search: Generate Embeddings](https://python.langchain.com/docs/integrations/text_embedding/oracleai/) documentation.

```python
from langchain_oracledb.embeddings.oracleai import OracleEmbeddings

"""
# using ocigenai
embedder_params = {
    "provider": "ocigenai",
    "credential_name": "OCI_CRED",
    "url": "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com/20231130/actions/embedText",
    "model": "cohere.embed-english-light-v3.0",
}

# using huggingface
embedder_params = {
    "provider": "huggingface",
    "credential_name": "HF_CRED",
    "url": "https://api-inference.huggingface.co/pipeline/feature-extraction/",
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "wait_for_model": "true"
}
"""

# using ONNX model loaded to Oracle Database
embedder_params = {"provider": "database", "model": "demo_model"}

# if a proxy is not required for your environment, you can omit the 'proxy' parameter below
embedder = OracleEmbeddings(conn=conn, params=embedder_params, proxy=proxy)
embed = embedder.embed_query("Hello World!")

# verify
print(f"Embedding generated by OracleEmbeddings: {embed}")
```

An existing REST-configured `OracleVecDB` client can also generate embeddings:

```python
rest_embedder = OracleEmbeddings(
    conn=rest_store.client,
    params={"provider": "database", "model": "MY_EMBEDDING_MODEL"},
)
vectors = rest_embedder.embed_documents(["Database backups", "Vector search"])
```

REST embeddings use database models; native connections also support the external
providers shown above.

### Utilities

#### OracleSummary

Generate summary for your documents using `OracleSummary`. More information can be found in [Oracle AI Vector Search: Generate Summary](https://python.langchain.com/docs/integrations/tools/oracleai/) documentation.

```python
from langchain_oracledb.utilities.oracleai import OracleSummary
from langchain_core.documents import Document

"""
# using 'ocigenai' provider
summary_params = {
    "provider": "ocigenai",
    "credential_name": "OCI_CRED",
    "url": "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com/20231130/actions/summarizeText",
    "model": "cohere.command",
}

# using 'huggingface' provider
summary_params = {
    "provider": "huggingface",
    "credential_name": "HF_CRED",
    "url": "https://api-inference.huggingface.co/models/",
    "model": "facebook/bart-large-cnn",
    "wait_for_model": "true"
}
"""

# using 'database' provider
summary_params = {
    "provider": "database",
    "glevel": "S",
    "numParagraphs": 1,
    "language": "english",
}

# get the summary instance
# remove proxy if not required
summ = OracleSummary(conn=conn, params=summary_params, proxy=proxy)
summary = summ.get_summary(
    "In the heart of the forest, "
    + "a lone fox ventured out at dusk, seeking a lost treasure. "
    + "With each step, memories flooded back, guiding its path. "
    + "As the moon rose high, illuminating the night, the fox unearthed "
    + "not gold, but a forgotten friendship, worth more than any riches."
)

print(f"Summary generated by OracleSummary: {summary}")
```

### Async support

Use methods such as `OracleVS.acreate()`, `aadd_texts()`, `asimilarity_search()`,
and retriever `ainvoke()` for async applications. Native vector stores support
`python-oracledb` async connections and pools; REST clients also support async
store and retriever methods.
