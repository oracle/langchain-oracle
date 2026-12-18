# type: ignore

"""Containment matching for checkpoint metadata filters (issues #290, #296).

Dict filter values match by recursive containment — the filter
{"nested": {"b": {"c": True}}} matches metadata
{"nested": {"a": 1, "b": {"c": True}}} — and list values match any stored
array containing every filter element regardless of order or duplicates,
aligning the Python saver with the LangGraph.js Oracle saver and
PostgresSaver (`metadata @> filter`).
"""

import pytest
from langgraph.checkpoint.base import (
    empty_checkpoint,
)

from langgraph_oracledb.checkpoint.oracle.sync import OracleSaver
from tests.conftest import skip_if_no_oracle
from tests.conftest_checkpointer import (
    _async_saver,
    _sync_saver,
)

# ---------------------------------------------------------------------------
# SQL generation (no database required)
# ---------------------------------------------------------------------------


def _where(filter_):
    saver = OracleSaver(conn=None)
    return saver._search_where(None, filter_)


def test_nested_dict_flattens_to_json_paths() -> None:
    where, params = _where({"nested": {"b": {"c": True}}})
    assert (
        'JSON_EXISTS(metadata, \'$?(@."nested"."b"."c".type() == "boolean" '
        '&& @."nested"."b"."c" == true)\')'
    ) in where
    assert "JSON_EQUAL" not in where
    assert "JSON_VALUE" not in where


def test_nested_leaf_types_use_typed_predicates() -> None:
    where, params = _where(
        {"level": {"depth": 3}, "meta": {"name": "run-1"}, "gone": {"x": None}}
    )
    assert (
        '\'$?(@."level"."depth".type() == "number" && @."level"."depth" == $FILTER_KEY_'
    ) in where
    assert (
        '\'$?(@."meta"."name".type() == "string" && @."meta"."name" == $FILTER_KEY_'
    ) in where
    assert "JSON_VALUE" not in where
    assert (
        'JSON_EXISTS(metadata, \'$?(@."gone"."x".type() == "null" '
        '&& @."gone"."x" == null)\')'
    ) in where
    assert 3 in params.values()
    assert "run-1" in params.values()


def test_lists_use_containment_semantics() -> None:
    where, params = _where({"tags": [1, 2], "nested": {"items": ["a"]}})
    assert "JSON_EQUAL" not in where
    assert 'JSON_EXISTS(metadata, \'$."tags"?(@.type() == "array")\')' in where
    assert '\'$."tags"[*]?(@.type() == "number" && @ == $FILTER_KEY_' in where
    assert (
        'JSON_EXISTS(metadata, \'$."nested"."items"?(@.type() == "array")\')' in where
    )
    assert '\'$."nested"."items"[*]?(@.type() == "string" && @ == $FILTER_KEY_' in where
    assert 1 in params.values()
    assert 2 in params.values()
    assert "a" in params.values()


def test_list_literal_elements_render_without_binds() -> None:
    where, params = _where({"flags": [True, None, ""]})
    assert '@.type() == "boolean" && @ == true' in where
    assert '@.type() == "null" && @ == null' in where
    assert '@.type() == "string" && @ == ""' in where
    assert params == {}


def test_list_dict_elements_compile_to_recursive_containment() -> None:
    where, params = _where({"events": [{"kind": "start", "attempt": 1}]})
    assert '@."kind"' in where
    assert '@."attempt"' in where
    assert "start" in params.values()
    assert 1 in params.values()


def test_list_dict_element_keys_are_quoted_literal_names() -> None:
    """A member name inside a list element cannot leave its quoted step."""
    where, params = _where({"events": [{"bad'key": 1, 'say "hi"': 2}]})
    assert "@.\"bad''key\".type()" in where
    assert '@."say \\"hi\\"".type()' in where
    assert list(params.values()) == [1, 2]


def test_list_non_finite_numbers_are_rejected() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        _where({"values": [float("inf")]})


def _object_guard(subject: str) -> str:
    not_types = " && ".join(
        f'!({subject}.type() == "{t}")'
        for t in ("array", "string", "number", "boolean", "null")
    )
    return f"JSON_EXISTS(metadata, '$?(exists({subject}) && {not_types})')"


def test_empty_dict_requires_an_object() -> None:
    """{} matches only an object, not a scalar, null or array (JS saver parity)."""
    where, params = _where({"empty": {}})
    assert where == "WHERE (" + _object_guard('@."empty"') + ")"
    assert params == {}


def test_every_dict_level_requires_an_object() -> None:
    """Each dict level gets an object guard, so lax mode cannot unwrap arrays."""
    where, params = _where({"a": {"b": {"c": 1}}, "d": {"e": {}}})
    for subject in ('@."a"', '@."a"."b"', '@."d"', '@."d"."e"'):
        assert _object_guard(subject) in where
    assert (
        '\'$?(@."a"."b"."c".type() == "number" && @."a"."b"."c" == $FILTER_KEY_'
    ) in where
    assert list(params.values()) == [1]


def test_null_leaves_match_explicit_json_null_only() -> None:
    """None compiles to the JS saver's typed null predicate, not IS NULL.

    ``JSON_VALUE(...) IS NULL`` is also true for a missing member and for
    containers. The typed predicate needs no bind.
    """
    where, params = _where({"top": None, "nested": {"x": None}})
    assert (
        'JSON_EXISTS(metadata, \'$?(@."top".type() == "null" && @."top" == null)\')'
    ) in where
    assert (
        'JSON_EXISTS(metadata, \'$?(@."nested"."x".type() == "null" '
        '&& @."nested"."x" == null)\')'
    ) in where
    assert "IS NULL" not in where
    assert params == {}


def test_nested_keys_are_quoted_literal_names() -> None:
    """Nested keys are literal member names, not a restricted character set.

    Before dict filters were flattened the whole object was bound as JSON, so
    a name such as ``display-name`` was valid. It still is: the name is
    written as a quoted step with ``"`` and ``\\`` escaped, control characters
    as ``\\uXXXX`` and ``'`` doubled for the enclosing SQL literal, so it can
    neither end the step nor the literal.
    """
    where, params = _where({"user": {"display-name": "Ada"}})
    assert (
        '\'$?(@."user"."display-name".type() == "string" '
        '&& @."user"."display-name" == $FILTER_KEY_'
    ) in where
    assert list(params.values()) == ["Ada"]

    where, _ = _where({"n": {"bad'key": 1}})
    assert '@."n"."bad\'\'key".type()' in where
    where, _ = _where({"n": {'q"x': 1}})
    assert '@."n"."q\\"x".type()' in where
    where, _ = _where({"n": {"b\\s": 1}})
    assert '@."n"."b\\\\s".type()' in where
    where, _ = _where({"n": {"tab\there": 1}})
    assert '@."n"."tab\\u0009here".type()' in where
    # Each of those is still one quoted step inside one SQL literal.
    where, _ = _where({"n": {'x") || exists(@."secret': 1}})
    assert '@."n"."x\\") || exists(@.\\"secret".type()' in where


def test_nested_keys_must_be_strings() -> None:
    with pytest.raises(ValueError, match="keys must be strings"):
        _where({"n": {1: "x"}})
    with pytest.raises(ValueError, match="keys must be strings"):
        _where({"events": [{1: "x"}]})


def test_top_level_keys_are_still_validated() -> None:
    with pytest.raises(ValueError, match="Illegal metadata key"):
        _where({"bad'key": 1})


def test_nested_scalar_leaves_compare_by_json_type() -> None:
    """A scalar inside a dict filter must not match another JSON type.

    ``JSON_VALUE`` returns text, so comparing it would let
    {"user": {"active": True}} match the string "true". Nested leaves use the
    typed predicates that list elements use.
    """
    where, params = _where({"user": {"active": True, "n": 1, "s": "1", "off": False}})
    assert (
        '\'$?(@."user"."active".type() == "boolean" && @."user"."active" == true)\''
    ) in where
    assert (
        '\'$?(@."user"."off".type() == "boolean" && @."user"."off" == false)\''
    ) in where
    assert '@."user"."n".type() == "number" && @."user"."n" == $FILTER_KEY_' in where
    assert '@."user"."s".type() == "string" && @."user"."s" == $FILTER_KEY_' in where
    assert "JSON_VALUE" not in where
    assert list(params.values()) == [1, "1"]


def test_dotted_keys_are_literal_member_names() -> None:
    """A key containing a dot addresses a member literally named ``a.b``.

    Every path segment is rendered as a quoted member name, so dotted keys are
    not reinterpreted as nested paths -- at the top level, inside nested dicts,
    and inside list elements alike. This matches the LangGraph.js Oracle saver
    and PostgresSaver.
    """
    where, params = _where({"a.b": 1, "user": {"x.y": "v", "tags": [{"k.k": 2}]}})
    assert '\'$?(@."a.b".type() == "number" && @."a.b" == $FILTER_KEY_' in where
    assert (
        '@."user"."x.y".type() == "string" && @."user"."x.y" == $FILTER_KEY_' in where
    )
    assert '@."k.k"' in where
    assert "'$.a.b'" not in where and "$.user.x.y" not in where
    assert 1 in params.values() and "v" in params.values() and 2 in params.values()


def test_top_level_non_finite_numbers_are_rejected() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="must be finite"):
            _where({"score": bad})
        with pytest.raises(ValueError, match="must be finite"):
            _where({"nested": {"score": bad}})


def test_scalar_leaves_are_type_strict() -> None:
    """Scalars use the same typed predicate at every depth.

    A boolean filter must not match the strings "true"/"false", a numeric
    filter must not match numeric strings, and a string filter must not match
    numbers -- matching PostgresSaver's ``@>`` and the LangGraph.js saver.
    Top-level leaves compile exactly like nested ones.
    """
    where, params = _where({"flag": True, "n": 5, "s": "5", "e": ""})
    assert (
        'JSON_EXISTS(metadata, \'$?(@."flag".type() == "boolean" && @."flag" == true)\')'
    ) in where
    assert '\'$?(@."n".type() == "number" && @."n" == $FILTER_KEY_' in where
    assert '\'$?(@."s".type() == "string" && @."s" == $FILTER_KEY_' in where
    assert (
        'JSON_EXISTS(metadata, \'$?(@."e".type() == "string" && @."e" == "")\')'
    ) in where
    assert "JSON_VALUE" not in where
    assert 5 in params.values() and "5" in params.values()


def test_empty_string_leaves_use_typed_json_exists() -> None:
    """Oracle binds "" as SQL NULL, so "" leaves compare against the JSON literal.

    ``JSON_VALUE(...) = :bind`` can never be true for an empty string; the
    nested case used to work through JSON_EQUAL before flattening, so it must
    keep working. Nested and top-level leaves take the same path.
    """
    where, params = _where({"nested": {"name": ""}, "top": ""})
    assert (
        'JSON_EXISTS(metadata, \'$?(@."nested"."name".type() == "string" '
        '&& @."nested"."name" == "")\')'
    ) in where
    assert (
        'JSON_EXISTS(metadata, \'$?(@."top".type() == "string" && @."top" == "")\')'
    ) in where
    assert "JSON_VALUE" not in where
    assert params == {}


def test_top_level_scalars_use_the_nested_predicate_form() -> None:
    """Top-level scalars compile like nested ones: one typed root predicate each."""
    where, params = _where({"source": "loop", "step": 2, "active": True})
    assert (
        '\'$?(@."source".type() == "string" && @."source" == $FILTER_KEY_' in where
    )
    assert '\'$?(@."step".type() == "number" && @."step" == $FILTER_KEY_' in where
    assert (
        'JSON_EXISTS(metadata, \'$?(@."active".type() == "boolean" '
        '&& @."active" == true)\')'
    ) in where
    assert sorted(params.values(), key=str) == [2, "loop"]


# ---------------------------------------------------------------------------
# End-to-end against Oracle
# ---------------------------------------------------------------------------


def _put_checkpoints(saver, thread_id, metadatas):
    """Store one checkpoint per metadata dict on the given thread."""
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    for metadata in metadatas:
        checkpoint = empty_checkpoint()
        cfg = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",
                "checkpoint_id": checkpoint["id"],
            }
        }
        saver.put(cfg, checkpoint, metadata, {})
    return config


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_partial_nested_filter_matches_containing_metadata(
    saver_name: str, test_data
) -> None:
    """The exact scenario from issue #290."""
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(
            saver,
            "thread-containment",
            [
                {"nested": {"a": 1, "b": {"c": True}}, "kind": "match"},
                {"nested": {"a": 1, "b": {"c": False}}, "kind": "no-match"},
                {"nested": {"a": 1}, "kind": "missing-path"},
            ],
        )

        results = list(saver.list(None, filter={"nested": {"b": {"c": True}}}))
        assert len(results) == 1
        assert results[0].metadata["kind"] == "match"


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_exact_dict_filter_still_matches_equal_metadata(
    saver_name: str, test_data
) -> None:
    """Exact filters are contained in equal metadata: old behavior preserved."""
    with _sync_saver(saver_name) as saver:
        complex_dict = {"nested": {"key": "value", "count": 5}}
        _put_checkpoints(
            saver,
            "thread-exact-still-works",
            [{"config": complex_dict}, {"config": {"other": True}}],
        )

        results = list(saver.list(None, filter={"config": complex_dict}))
        assert len(results) == 1
        assert results[0].metadata["config"] == complex_dict


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_nested_filter_combined_with_scalar(saver_name: str, test_data) -> None:
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(
            saver,
            "thread-combined",
            [
                {"source": "loop", "run": {"phase": "b", "attempt": 2}},
                {"source": "loop", "run": {"phase": "a", "attempt": 2}},
                {"source": "input", "run": {"phase": "b", "attempt": 2}},
            ],
        )

        results = list(
            saver.list(None, filter={"source": "loop", "run": {"phase": "b"}})
        )
        assert len(results) == 1
        assert results[0].metadata["run"]["phase"] == "b"
        assert results[0].metadata["source"] == "loop"


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_list_values_match_by_containment(saver_name: str, test_data) -> None:
    """Issue #296: align list filters with LangGraph.js and PostgresSaver."""
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(
            saver,
            "thread-list-containment",
            [{"tags": [1, 2, 3]}, {"tags": [1, 2]}, {"tags": "not-an-array"}],
        )

        # Subset and order-insensitive matches include both array rows.
        assert len(list(saver.list(None, filter={"tags": [1, 2]}))) == 2
        assert len(list(saver.list(None, filter={"tags": [2, 1]}))) == 2
        assert len(list(saver.list(None, filter={"tags": [1]}))) == 2
        # Elements absent from the stored arrays match nothing.
        assert len(list(saver.list(None, filter={"tags": [4]}))) == 0
        assert len(list(saver.list(None, filter={"tags": [1, 4]}))) == 0
        # An empty list matches any stored array, but never a scalar.
        assert len(list(saver.list(None, filter={"tags": []}))) == 2


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_list_containment_matches_typed_elements(saver_name: str, test_data) -> None:
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(
            saver,
            "thread-list-typed",
            [
                {"mixed": ["a", 2, True, None, {"kind": "start", "attempt": 1}]},
                {"mixed": ["b", 3, False]},
            ],
        )

        assert len(list(saver.list(None, filter={"mixed": ["a"]}))) == 1
        assert len(list(saver.list(None, filter={"mixed": [2]}))) == 1
        assert len(list(saver.list(None, filter={"mixed": [True]}))) == 1
        assert len(list(saver.list(None, filter={"mixed": [None]}))) == 1
        # Dict elements match by recursive containment, not exact equality.
        assert len(list(saver.list(None, filter={"mixed": [{"kind": "start"}]}))) == 1
        assert len(list(saver.list(None, filter={"mixed": [{"kind": "stop"}]}))) == 0
        # The boolean True must not match the number 2 or the string "a".
        assert len(list(saver.list(None, filter={"mixed": [False]}))) == 1


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
async def test_async_partial_nested_filter(saver_name: str, test_data) -> None:
    """AsyncOracleSaver shares _search_where: containment works there too."""
    async with _async_saver(saver_name) as saver:
        thread_id = "thread-containment-async"
        for metadata in [
            {"nested": {"a": 1, "b": {"c": True}}, "kind": "match"},
            {"nested": {"b": {"c": False}}, "kind": "no-match"},
        ]:
            checkpoint = empty_checkpoint()
            cfg = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": "",
                    "checkpoint_id": checkpoint["id"],
                }
            }
            await saver.aput(cfg, checkpoint, metadata, {})

        results = [
            c async for c in saver.alist(None, filter={"nested": {"b": {"c": True}}})
        ]
        assert len(results) == 1
        assert results[0].metadata["kind"] == "match"


# Stored metadata exercising every neighbour of an empty-string leaf. Only the
# first two rows contain {"nested": {"name": ""}}; only "top-identical"
# contains {"name": ""}.
_EMPTY_STRING_METADATAS = [
    {"nested": {"name": ""}, "kind": "identical"},
    {"nested": {"name": "", "extra": 1}, "kind": "superset"},
    {"nested": {"extra": 1}, "kind": "missing-member"},
    {"nested": {"name": None}, "kind": "json-null"},
    {"nested": {"name": "x"}, "kind": "non-empty"},
    {"nested": {"name": ["", "x"]}, "kind": "array"},
    {"name": "", "kind": "top-identical"},
    {"name": "x", "kind": "top-non-empty"},
]


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_nested_empty_string_matches_identical_metadata(
    saver_name: str, test_data
) -> None:
    """Regression: an empty-string leaf keeps matching identical metadata.

    Before this PR the nested object was compared with JSON_EQUAL; flattening
    it to ``JSON_VALUE(...) = :bind`` silently matched nothing because Oracle
    binds "" as SQL NULL. The typed JSON_EXISTS predicate restores the match
    while keeping "" distinct from JSON null, an absent member, a non-empty
    string, and an array.
    """
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(saver, "thread-empty-string", _EMPTY_STRING_METADATAS)

        results = list(saver.list(None, filter={"nested": {"name": ""}}))
        assert sorted(r.metadata["kind"] for r in results) == ["identical", "superset"]

        # Top-level "" went through the same NULL bind and never matched
        # before either; it now matches exactly the identical row.
        results = list(saver.list(None, filter={"name": ""}))
        assert [r.metadata["kind"] for r in results] == ["top-identical"]

        # Non-empty strings are unaffected.
        results = list(saver.list(None, filter={"nested": {"name": "x"}}))
        assert [r.metadata["kind"] for r in results] == ["non-empty"]


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
async def test_async_nested_empty_string_matches_identical_metadata(
    saver_name: str, test_data
) -> None:
    """alist() shares _search_where with list(): same empty-string semantics."""
    async with _async_saver(saver_name) as saver:
        thread_id = "thread-empty-string-async"
        for metadata in _EMPTY_STRING_METADATAS:
            checkpoint = empty_checkpoint()
            cfg = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": "",
                    "checkpoint_id": checkpoint["id"],
                }
            }
            await saver.aput(cfg, checkpoint, metadata, {})

        results = [c async for c in saver.alist(None, filter={"nested": {"name": ""}})]
        assert sorted(r.metadata["kind"] for r in results) == ["identical", "superset"]

        results = [c async for c in saver.alist(None, filter={"name": ""})]
        assert [r.metadata["kind"] for r in results] == ["top-identical"]


async def _aput_checkpoints(saver, thread_id, metadatas):
    for metadata in metadatas:
        checkpoint = empty_checkpoint()
        cfg = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",
                "checkpoint_id": checkpoint["id"],
            }
        }
        await saver.aput(cfg, checkpoint, metadata, {})


def _kinds(results):
    return sorted(r.metadata["kind"] for r in results)


# Stored metadata around a null leaf. Only "explicit-null" and "null-superset"
# contain {"nested": {"x": None}}; only "top-null" contains {"x": None}.
_NULL_METADATAS = [
    {"nested": {"x": None}, "kind": "explicit-null"},
    {"nested": {"x": None, "y": 1}, "kind": "null-superset"},
    {"nested": {}, "kind": "missing-member"},
    {"other": 1, "kind": "missing-parent"},
    {"nested": {"x": ""}, "kind": "empty-string"},
    {"nested": {"x": {}}, "kind": "object"},
    {"nested": {"x": []}, "kind": "array"},
    {"nested": {"x": [None]}, "kind": "array-of-null"},
    {"nested": [{"x": None}], "kind": "array-parent"},
    {"x": None, "kind": "top-null"},
    {"x": "", "kind": "top-empty-string"},
    {"x": {}, "kind": "top-object"},
    {"x": [], "kind": "top-array"},
]

_NULL_CASES = [
    ({"nested": {"x": None}}, ["explicit-null", "null-superset"]),
    ({"x": None}, ["top-null"]),
]


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_null_filter_matches_explicit_json_null_only(
    saver_name: str, test_data
) -> None:
    """None matches an explicit JSON null, not a missing member, "" or a container."""
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(saver, "thread-null", _NULL_METADATAS)
        for filter_, expected in _NULL_CASES:
            assert _kinds(saver.list(None, filter=filter_)) == expected, filter_


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
async def test_async_null_filter_matches_explicit_json_null_only(
    saver_name: str, test_data
) -> None:
    async with _async_saver(saver_name) as saver:
        await _aput_checkpoints(saver, "thread-null-async", _NULL_METADATAS)
        for filter_, expected in _NULL_CASES:
            results = [c async for c in saver.alist(None, filter=filter_)]
            assert _kinds(results) == expected, filter_


# Stored metadata around dict filters at one and two levels. Objects match;
# scalar, null, array and missing parents do not.
_OBJECT_METADATAS = [
    {"user": {"name": "a"}, "kind": "object"},
    {"user": {}, "kind": "empty-object"},
    {"user": 5, "kind": "number"},
    {"user": "a", "kind": "string"},
    {"user": True, "kind": "boolean"},
    {"user": None, "kind": "null"},
    {"user": [{"name": "a"}], "kind": "array"},
    {"other": 1, "kind": "missing"},
    {"user": {"profile": {"tz": "utc"}}, "kind": "deep-object"},
    {"user": {"profile": [{"tz": "utc"}]}, "kind": "deep-array"},
    {"user": {"profile": "utc"}, "kind": "deep-scalar"},
    {"user": {"profile": None}, "kind": "deep-null"},
]

_OBJECT_CASES = [
    (
        {"user": {}},
        [
            "deep-array",
            "deep-null",
            "deep-object",
            "deep-scalar",
            "empty-object",
            "object",
        ],
    ),
    ({"user": {"name": "a"}}, ["object"]),
    ({"user": {"profile": {}}}, ["deep-object"]),
    ({"user": {"profile": {"tz": "utc"}}}, ["deep-object"]),
]


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_dict_filters_require_an_object_at_every_level(
    saver_name: str, test_data
) -> None:
    """Empty and nonempty dict filters reject scalar, null, array and missing parents."""
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(saver, "thread-object-guard", _OBJECT_METADATAS)
        for filter_, expected in _OBJECT_CASES:
            assert _kinds(saver.list(None, filter=filter_)) == expected, filter_


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
async def test_async_dict_filters_require_an_object_at_every_level(
    saver_name: str, test_data
) -> None:
    async with _async_saver(saver_name) as saver:
        await _aput_checkpoints(saver, "thread-object-guard-async", _OBJECT_METADATAS)
        for filter_, expected in _OBJECT_CASES:
            results = [c async for c in saver.alist(None, filter=filter_)]
            assert _kinds(results) == expected, filter_


# Stored metadata around nested scalar leaves of different JSON types.
_TYPED_METADATAS = [
    {"user": {"active": True}, "kind": "bool-true"},
    {"user": {"active": True, "extra": 1}, "kind": "bool-true-superset"},
    {"user": {"active": "true"}, "kind": "string-true"},
    {"user": {"active": False}, "kind": "bool-false"},
    {"user": {"active": "false"}, "kind": "string-false"},
    {"user": {"active": [True]}, "kind": "array-of-true"},
    {"user": {"n": 1}, "kind": "number-1"},
    {"user": {"n": "1"}, "kind": "string-1"},
    {"user": {"n": True}, "kind": "bool-for-number"},
    {"user": {"s": "1"}, "kind": "s-string-1"},
    {"user": {"s": 1}, "kind": "s-number-1"},
]

_TYPED_CASES = [
    ({"user": {"active": True}}, ["bool-true", "bool-true-superset"]),
    ({"user": {"active": "true"}}, ["string-true"]),
    ({"user": {"active": False}}, ["bool-false"]),
    ({"user": {"active": "false"}}, ["string-false"]),
    ({"user": {"n": 1}}, ["number-1"]),
    ({"user": {"n": "1"}}, ["string-1"]),
    ({"user": {"s": "1"}}, ["s-string-1"]),
    ({"user": {"s": 1}}, ["s-number-1"]),
]


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_nested_scalar_filters_match_the_same_json_type_only(
    saver_name: str, test_data
) -> None:
    """{"user": {"active": True}} must not match the string "true"."""
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(saver, "thread-typed", _TYPED_METADATAS)
        for filter_, expected in _TYPED_CASES:
            assert _kinds(saver.list(None, filter=filter_)) == expected, filter_


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
async def test_async_nested_scalar_filters_match_the_same_json_type_only(
    saver_name: str, test_data
) -> None:
    async with _async_saver(saver_name) as saver:
        await _aput_checkpoints(saver, "thread-typed-async", _TYPED_METADATAS)
        for filter_, expected in _TYPED_CASES:
            results = [c async for c in saver.alist(None, filter=filter_)]
            assert _kinds(results) == expected, filter_


# Stored metadata around top-level scalar leaves of different JSON types.
_TOP_LEVEL_TYPED_METADATAS = [
    {"active": True, "kind": "bool-true"},
    {"active": True, "extra": 1, "kind": "bool-true-superset"},
    {"active": "true", "kind": "string-true"},
    {"active": False, "kind": "bool-false"},
    {"active": "false", "kind": "string-false"},
    {"n": 1, "kind": "number-1"},
    {"n": "1", "kind": "string-1"},
    {"n": True, "kind": "bool-for-number"},
    {"s": "1", "kind": "s-string-1"},
    {"s": 1, "kind": "s-number-1"},
    {"gone": None, "kind": "null"},
    {"kind": "absent"},
]

_TOP_LEVEL_TYPED_CASES = [
    ({"active": True}, ["bool-true", "bool-true-superset"]),
    ({"active": "true"}, ["string-true"]),
    ({"active": False}, ["bool-false"]),
    ({"active": "false"}, ["string-false"]),
    ({"n": 1}, ["number-1"]),
    ({"n": "1"}, ["string-1"]),
    ({"s": "1"}, ["s-string-1"]),
    ({"s": 1}, ["s-number-1"]),
    ({"gone": None}, ["null"]),
]


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_top_level_scalar_filters_match_the_same_json_type_only(
    saver_name: str, test_data
) -> None:
    """{"active": True} must not match the string "true"; None needs a JSON null."""
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(saver, "thread-top-typed", _TOP_LEVEL_TYPED_METADATAS)
        for filter_, expected in _TOP_LEVEL_TYPED_CASES:
            assert _kinds(saver.list(None, filter=filter_)) == expected, filter_


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
async def test_async_top_level_scalar_filters_match_the_same_json_type_only(
    saver_name: str, test_data
) -> None:
    async with _async_saver(saver_name) as saver:
        await _aput_checkpoints(
            saver, "thread-top-typed-async", _TOP_LEVEL_TYPED_METADATAS
        )
        for filter_, expected in _TOP_LEVEL_TYPED_CASES:
            results = [c async for c in saver.alist(None, filter=filter_)]
            assert _kinds(results) == expected, filter_


# Nested member names that are not plain identifiers. Each row holds exactly
# one of them, so a filter on a name must return that row alone.
_LITERAL_NAMES = [
    "display-name",
    "first name",
    "it's",
    'say "hi"',
    "back\\slash",
    "a.b",
    "naïve-键",
    "$x",
    "?(@",
    "*",
    "[0]",
    "",
    "tab\there",
    'x") || exists(@."kind',
]
_LITERAL_NAME_METADATAS = [
    {"user": {name: "Ada"}, "kind": f"name-{index}"}
    for index, name in enumerate(_LITERAL_NAMES)
] + [{"user": {"display": {"name": "Ada"}, "a": {"b": "Ada"}}, "kind": "nested-path"}]


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_nested_filter_keys_are_literal_member_names(
    saver_name: str, test_data
) -> None:
    """A nested key such as ``display-name`` matches the identical object.

    This worked before dict filters were flattened, when the whole object was
    bound as JSON; it must not raise or match anything else now.
    """
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(saver, "thread-literal-names", _LITERAL_NAME_METADATAS)
        for index, name in enumerate(_LITERAL_NAMES):
            results = saver.list(None, filter={"user": {name: "Ada"}})
            assert _kinds(results) == [f"name-{index}"], name


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
async def test_async_nested_filter_keys_are_literal_member_names(
    saver_name: str, test_data
) -> None:
    async with _async_saver(saver_name) as saver:
        await _aput_checkpoints(
            saver, "thread-literal-names-async", _LITERAL_NAME_METADATAS
        )
        for index, name in enumerate(_LITERAL_NAMES):
            filter_ = {"user": {name: "Ada"}}
            results = [c async for c in saver.alist(None, filter=filter_)]
            assert _kinds(results) == [f"name-{index}"], name


@pytest.mark.parametrize("saver_name", ["base", "pool"])
@skip_if_no_oracle()
def test_list_element_keys_are_literal_member_names(saver_name: str, test_data) -> None:
    with _sync_saver(saver_name) as saver:
        _put_checkpoints(
            saver,
            "thread-literal-list-names",
            [
                {"events": [{"event-type": "start"}], "kind": "hyphen"},
                {"events": [{"event": {"type": "start"}}], "kind": "nested"},
                {"events": [{"it's": "start"}], "kind": "quote"},
            ],
        )
        results = saver.list(None, filter={"events": [{"event-type": "start"}]})
        assert _kinds(results) == ["hyphen"]
        results = saver.list(None, filter={"events": [{"it's": "start"}]})
        assert _kinds(results) == ["quote"]
