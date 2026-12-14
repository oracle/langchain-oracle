# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Negative contracts at the VecDB request/response boundary (no database)."""

from copy import deepcopy
from decimal import Decimal
from types import SimpleNamespace

import pytest

from langchain_oracledb._vecdb_sdk.parameter_validation import (
    validate_rebuild_index_params,
)
from langchain_oracledb.document_compressors.oracle_reranker import (
    OracleReranker,
    _ranked_indices,
)
from langchain_oracledb.vectorstores import _filters as sql
from langchain_oracledb.vectorstores import _vecdb_adapter as adapter
from langchain_oracledb.vectorstores import _vecdb_schema as schema
from langchain_oracledb.vectorstores._index_params import normalize_index_params
from langchain_oracledb.vectorstores._vecdb_filters import (
    SQLFilterRequired,
    _item_method,
    translate_filter,
)
from langchain_oracledb.vectorstores.utils import INTERNAL_ID_KEY


@pytest.mark.parametrize(
    "params,message",
    [
        ({"idx_type": 3}, "idx_type"),
        ({"idx_type": "OTHER"}, "idx_type"),
        ({"organization": 3}, "organization"),
        ({"organization": "OTHER"}, "organization"),
        ({"distance_metric": 3}, "distance_metric"),
    ],
)
def test_invalid_index_alias_types_rejected_without_mutating_input(params, message):
    original = deepcopy(params)
    with pytest.raises(ValueError, match=message):
        normalize_index_params(params)
    assert params == original


def test_rebuild_rejects_unknown_index_kind():
    with pytest.raises(ValueError, match="index_type"):
        validate_rebuild_index_params({"index_type": "arbitrary"})


@pytest.mark.parametrize(
    "predicate",
    [
        {"x": {"$eq": {"child": 1}}},
        {"x": {"$ne": [1]}},
        {"x": {"$in": []}},
        {"x": {"$in": [[1]]}},
        {"x": {"$instr": 12}},
        {"x": {"$gt": True}},
        {"x": {"$lt": None}},
        {"x": {"$between": [True, False]}},
        {"x": {"$gt": float("inf")}},
        {"x": {"$instr": ""}},
        {"x": {"$hasSubstring": ""}},
        {"x": {"$startsWith": ""}},
        {"x": {"$like": ""}},
    ],
)
def test_valid_sql_predicates_without_verified_qbe_mapping_require_fallback(predicate):
    # Validate SQL independently before checking the QBE fallback signal.
    assert sql._generate_where_clause(predicate, [])
    with pytest.raises(SQLFilterRequired):
        translate_filter(predicate)


def test_unrepresentable_scalar_type_requires_sql_filter():
    with pytest.raises(SQLFilterRequired, match="operand type"):
        _item_method(Decimal("1.25"))


@pytest.mark.parametrize("bounds", [[None, 4], [2, None]])
def test_one_sided_between_preserves_non_null_numeric_conversion(bounds):
    assert translate_filter({"x": {"$between": bounds}}) == {
        "x": {"$number": {"$between": bounds}}
    }


@pytest.mark.parametrize("bounds", [[True, 4], [2, False], [True, False]])
def test_sql_boolean_between_uses_literal_booleans_and_only_binds_numbers(bounds):
    binds = []
    text = sql._generate_where_clause({"x": {"$between": bounds}}, binds)
    assert "JSON_EXISTS" in text
    assert binds == [v for v in bounds if type(v) is not bool]
    assert ".boolean()" in text


@pytest.mark.parametrize("operator", ["$exists", "$not"])
def test_non_comparison_helpers_reject_unhandled_operator(operator):
    with pytest.raises(ValueError, match="Invalid operator"):
        sql._get_comparison_string(operator, True, [])


@pytest.mark.parametrize("exists", [True, False])
def test_sql_exists_generates_presence_test_without_bind(exists):
    binds = []
    text = sql._generate_where_clause({"x": {"$exists": exists}}, binds)
    assert ("NOT" in text) is (not exists)
    assert binds == []


def test_sql_exists_requires_boolean():
    with pytest.raises(ValueError, match="boolean"):
        sql._generate_where_clause({"x": {"$exists": "true"}}, [])


@pytest.mark.parametrize("nested", [{"child": 1}, {"child": 1, "other": 2}])
def test_negated_nested_metadata_preserves_field_bindings(nested):
    binds = []
    text = sql._generate_where_clause({"parent": {"$not": nested}}, binds)
    assert "NOT" in text and "$.parent.child" in text
    assert binds == list(nested.values())


@pytest.mark.parametrize("value", [[1], (1, 2)])
def test_sql_bare_array_or_tuple_predicate_rejected(value):
    with pytest.raises(ValueError, match="Filter format"):
        sql._generate_where_clause({"x": value}, [])


def test_adapter_rejects_non_string_logical_id():
    with pytest.raises(ValueError, match="logical ID"):
        adapter.document(
            {
                "id": "physical",
                "metadata": {
                    adapter.TEXT_KEY: "content",
                    INTERNAL_ID_KEY: 123,
                },
            }
        )


def test_invalid_internal_bind_name_cannot_reach_sql():
    with pytest.raises(ValueError, match="internal VecDB parameter"):
        adapter.SQLNetAdapter((23, 26, 3))._function_statement(
            "upsert_vectors", {"bad-name": "value"}
        )


def test_hybrid_validation_rejects_non_mapping_before_transport():
    with pytest.raises(TypeError, match="dictionary"):
        adapter.validate_hybrid_request([])


def test_hybrid_json_vector_is_parsed_and_empty_text_section_is_retained():
    result = adapter.hybrid_search_request(
        "DOCS",
        {
            "hybrid_index_name": "HVI",
            "vector": {"search_vector": "[1, 0]"},
            "text": {},
            "return": {"topN": 2},
        },
    )
    assert result["vector"]["search_vector"] == "[1, 0]"
    assert "text" in result


def test_langchain_hybrid_adapter_preserves_generic_identifier_validation():
    assert adapter._LangChainHybridSearch._identifier("DOCS", "table_name") == "DOCS"
    with pytest.raises(ValueError):
        adapter._LangChainHybridSearch._identifier("", "hybrid_index_name")
    params = {"model": "M", "embed_metadata_jsonpath": "$.body"}
    assert (
        adapter._LangChainHybridSearch._require_hybrid_embed_params(params, "creation")
        == params
    )


def test_rest_vector_payload_handles_missing_metadata_and_unusual_numeric_vectors():
    records = [{"id": "a"}, {"id": "b", "dense_vector": (Decimal("0.25"), 1)}]
    assert adapter._rest_vector_records(records) == [
        {"id": "a"},
        {"id": "b", "dense_vector": [0.25, 1]},
    ]
    assert isinstance(records[1]["dense_vector"], tuple)


def test_reranker_reads_lob_and_mapping_and_rejects_non_numeric_score():
    response = SimpleNamespace(
        read=lambda: SimpleNamespace(
            to_dict=lambda: {
                "items": [{"index": "1", "score": 0.8}, {"index": 0, "score": 0.8}]
            }
        )
    )
    assert _ranked_indices(response, 2) == [0, 1]
    with pytest.raises(ValueError, match="invalid score"):
        _ranked_indices([{"index": 0, "score": object()}], 1)
    with pytest.raises(ValueError, match="conn is required"):
        OracleReranker(conn=None, params={"provider": "database", "model": "M"})


@pytest.mark.parametrize("version", ["unknown", "23.26", ""])
def test_server_version_must_have_three_components(version):
    with pytest.raises(ValueError, match="version"):
        schema.parse_version(version)


def test_identifier_cannot_have_three_components():
    with pytest.raises(ValueError):
        schema._identifier_parts("A.B.C")


def test_metadata_index_plan_requires_vectorizer_for_hybrid():
    with pytest.raises(ValueError, match="vectorizer preference"):
        schema._metadata_index_plan(
            "DOCS", "IDX", schema.CURRENT_COLUMNS, None, True, None
        )


def test_metadata_parameters_supply_missing_callback_and_recognize_hybrid():
    result = schema._metadata_parameters("SIMPLIFIED_JSON SEARCH_ON NONE", False)
    assert schema.DATAGUIDE_CALLBACK in result
    assert "SEARCH_ON TEXT" in result and "SEARCH_ON NONE" not in result
    assert schema._text_enabled("SIMPLIFIED_JSON_HYBRID vectorizer P") is True


def test_table_identity_requires_recognized_layout():
    with pytest.raises(ValueError, match="Incompatible VecDB"):
        schema._table_kind(schema.SQL_COLUMNS, True)
    assert schema._table_kind(schema.SQL_COLUMNS, False) == "sql"
    with pytest.raises(ValueError, match="recognized VecDB"):
        schema._table_info(schema.SQL_COLUMNS, None)
    assert (
        schema._vecdb_selection("DOCS", "auto", (23, 26, 3), "sql", schema.SQL_COLUMNS)
        == "sql"
    )
    with pytest.raises(ValueError, match="23.26.1"):
        schema._vecdb_selection(
            "DOCS", "vecdb", (23, 26, 0), "vecdb", schema.CURRENT_COLUMNS
        )


def test_constructor_outer_options_must_be_mapping():
    from langchain_oracledb.vectorstores._index_params import constructor_index_params

    with pytest.raises(TypeError, match="dictionary"):
        constructor_index_params([])


def test_negation_combined_with_presence_retains_both_predicates():
    predicate = {"x": {"$nin": [1, 2], "$exists": True}}
    binds = []
    where = sql._generate_where_clause(predicate, binds)
    assert binds == [1, 2] and "NOT" in where and " AND " in where
    assert translate_filter(predicate) == {
        "$and": [
            {"$nor": [{"x": {"$number": {"$in": [1, 2]}}}]},
            {"x": {"$exists": True}},
        ]
    }


@pytest.mark.parametrize("section", ["text", "vector"])
def test_hybrid_inpath_is_validated_before_execution(section):
    adapter.validate_hybrid_request({section: {"inpath": ["$.body"]}})
    with pytest.raises(ValueError):
        adapter.validate_hybrid_request({section: {"inpath": ["body"]}})
