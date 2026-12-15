# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Compare a main-created SQL store using two independently installed packages."""

import hashlib
import inspect
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import oracledb
import pytest
from langchain_core.embeddings import Embeddings

from langchain_oracledb import OracleVS

BASELINE_COMMIT = "3a3550460a7bd6aae40a8e0af881a529949a0636"
# SHA-256 of oraclevs.py from the pinned commit.
BASELINE_SOURCE_SHA256 = (
    "5f63709af857938ce08c52a878139f23dcfc7d8a8624ca7ac45b85fc0d3b78ac"
)


class BaselineEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [
            [1.0, 0.0, 0.0] if "oracle" in text else [0.0, 1.0, 0.0] for text in texts
        ]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def index_snapshot(conn, table):
    with conn.cursor() as cursor:
        cursor.execute(
            "SELECT i.index_name, o.object_id, o.data_object_id, i.status "
            "FROM user_indexes i JOIN user_objects o "
            "ON o.object_name=i.index_name AND o.object_type='INDEX' "
            "WHERE i.table_name=:name AND i.index_type='VECTOR' ORDER BY i.index_name",
            name=table,
        )
        indexes = [list(row) for row in cursor]
        if not indexes:
            return {"indexes": [], "build_scns": None}
        cursor.execute(
            "SELECT 1 FROM all_tab_columns WHERE owner='SYS' "
            "AND table_name='ALL_VECTOR_INDEXES' AND column_name='BUILD_SCN'"
        )
        build_scns = None
        if cursor.fetchone():
            build_scns = {}
            for name, *_ in indexes:
                cursor.execute(
                    "SELECT build_scn FROM sys.all_vector_indexes "
                    "WHERE index_name=:name",
                    name=name,
                )
                row = cursor.fetchone()
                build_scns[name] = int(row[0]) if row and row[0] is not None else None
        return {"indexes": indexes, "build_scns": build_scns}


def snapshot(conn, store, table):
    def document(doc):
        return [doc.id, doc.page_content, doc.metadata]

    predicate = {"tenant": "a"}
    with conn.cursor() as cursor:
        cursor.execute(
            f'SELECT RAWTOHEX(id), text, metadata, embedding FROM "{table}" ORDER BY id'
        )
        rows = [
            [
                key,
                text.read() if hasattr(text, "read") else text,
                metadata,
                [float(value) for value in vector],
            ]
            for key, text, metadata, vector in cursor
        ]
    hits = store.similarity_search_by_vector_returning_embeddings([1.0, 0.0, 0.0], k=2)
    return {
        "rows": rows,
        "documents": sorted(document(doc) for doc in store.get_by_ids(["one", "two"])),
        "scores": [
            [document(doc), float(score), [float(value) for value in vector]]
            for doc, score, vector in hits
        ],
        "filtered": [
            doc.id for doc in store.similarity_search("oracle", k=1, filter=predicate)
        ],
        "mmr": [
            doc.id
            for doc in store.max_marginal_relevance_search("oracle", k=1, fetch_k=2)
        ],
        "index_state": index_snapshot(conn, table),
    }


def seed_on_main(table, output, existing_index):
    from langchain_oracledb.vectorstores.oraclevs import create_index

    source = Path(inspect.getfile(OracleVS)).resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != BASELINE_SOURCE_SHA256:
        raise ValueError(
            f"Baseline OracleVS source must match {BASELINE_COMMIT}. "
            f"Expected SHA-256 {BASELINE_SOURCE_SHA256}, got {digest} from {source}"
        )
    config = dict(
        zip(
            ("user", "password", "dsn"),
            (os.environ[key] for key in ("VECDB_USER", "VECDB_PASS", "VECDB_HOST")),
        )
    )
    if config["user"].upper() == "SYS":
        config["mode"] = oracledb.AUTH_MODE_SYSDBA
    with oracledb.connect(**config) as conn:
        store = OracleVS(conn, BaselineEmbeddings(), table)
        assert store.add_texts(
            ["oracle λ", "orchard"],
            [{"tenant": "a", "details": {"active": True}}, {"tenant": "b"}],
            ids=["one", "two"],
        ) == ["one", "two"]
        # Seed the large CLOB independently of either package's write bindings.
        with conn.cursor() as cursor:
            cursor.setinputsizes(text=oracledb.DB_TYPE_CLOB)
            cursor.execute(
                f"UPDATE \"{table}\" SET text=:text WHERE text LIKE 'oracle%'",
                text="oracle λ " * 6000,
            )
            assert cursor.rowcount == 1
        conn.commit()
        if existing_index:
            create_index(
                conn,
                store,
                params={
                    "idx_name": f"{table}_IX",
                    "idx_type": "IVF",
                    "neighbor_part": 1,
                    "parallel": 1,
                },
            )
        output.write_text(
            json.dumps(
                {
                    "source": str(source),
                    "source_sha256": digest,
                    "snapshot": snapshot(conn, store, table),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


@pytest.mark.parametrize("existing_index", [False, True], ids=["unindexed", "indexed"])
def test_reopen_a_main_created_sql_store(tmp_path, record_property, existing_index):
    from langchain_oracledb.vectorstores.utils import drop_table_purge

    from ._backend_fixtures import native_config

    config = native_config("sql")
    baseline_python = os.environ.get("ORACLE_SQL_BASELINE_PYTHON")
    if not baseline_python:
        pytest.skip(
            "Set ORACLE_SQL_BASELINE_PYTHON to an isolated installation of "
            f"{BASELINE_COMMIT}"
        )
    table = "LCBASE_" + uuid.uuid4().hex[:16].upper()
    output = tmp_path / "baseline.json"
    with oracledb.connect(**config) as conn:
        try:
            subprocess.run(
                [
                    baseline_python,
                    "-I",
                    str(Path(__file__).resolve()),
                    table,
                    str(output),
                    "indexed" if existing_index else "unindexed",
                ],
                check=True,
                timeout=120,
            )
            baseline = json.loads(output.read_text(encoding="utf-8"))
            assert (
                Path(baseline["source"]).resolve()
                != Path(inspect.getfile(OracleVS)).resolve()
            )
            assert baseline["source_sha256"] == BASELINE_SOURCE_SHA256
            record_property("baseline_source", baseline["source"])
            record_property("baseline_commit", BASELINE_COMMIT)
            record_property("baseline_source_sha256", baseline["source_sha256"])
            expected = baseline["snapshot"]
            index_state = expected["index_state"]
            record_property("baseline_index_state", json.dumps(index_state))
            assert [row[0] for row in index_state["indexes"]] == (
                [f"{table}_IX"] if existing_index else []
            )
            assert expected["filtered"] == expected["mmr"] == ["one"]
            assert {doc[0] for doc in expected["documents"]} == {"one", "two"}
            assert len(expected["documents"][0][1].encode("utf-8")) > 32767
            for options in ({}, {"backend": "sql"}):
                if existing_index:
                    options["params"] = {
                        "vector_index_params": {
                            "idx_name": f"{table}_NEW",
                            "idx_type": "HNSW",
                        }
                    }
                store = OracleVS(conn, BaselineEmbeddings(), table, **options)
                assert store.backend == "sql"
                result = snapshot(conn, store, table)
                scores = result.pop("scores")
                assert len(scores) == len(expected["scores"]) == 2
                for actual, reference in zip(scores, expected["scores"]):
                    assert actual[0] == reference[0]
                    assert actual[1] == pytest.approx(reference[1])
                    assert actual[2] == pytest.approx(reference[2])
                assert result == {
                    key: value for key, value in expected.items() if key != "scores"
                }
            with pytest.raises(ValueError, match="ordinary OracleVS table layout"):
                OracleVS(conn, BaselineEmbeddings(), table, backend="vecdb")
        finally:
            drop_table_purge(conn, table, backend="sql")


if __name__ == "__main__":
    seed_on_main(sys.argv[1], Path(sys.argv[2]), sys.argv[3] == "indexed")
