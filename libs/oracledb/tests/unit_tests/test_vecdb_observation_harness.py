# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Check journal handling for diagnostics and strict live cases."""

import hashlib
import json
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.integration_tests.vectorstores._observations import Observation, json_value


def test_numeric_types_long_lobs_and_documents_have_reviewable_evidence():
    from langchain_core.documents import Document

    text = "界" * 600
    result = json_value(
        {
            "number": Decimal("0.1234567890123456789"),
            "nan": float("nan"),
            "text": text,
            "doc": Document(id="a", page_content="oracle"),
            "opaque": object(),
        }
    )
    assert result["number"] == {"decimal": "0.1234567890123456789"}
    assert result["nan"] == {"nonfinite": "nan"}
    assert result["text"]["utf8_bytes"] == 1800
    assert result["text"]["sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert result["doc"]["id"] == "a"
    assert result["opaque"] == {"type": "object"}
    json.dumps(result, allow_nan=False)


def test_optional_sdk_array_and_model_shapes_are_serialized():
    assert json_value(SimpleNamespace(to_dict=lambda: {"id": "one"})) == {"id": "one"}
    assert json_value(SimpleNamespace(tolist=lambda: [1, 2])) == [1, 2]
    assert json_value((True, None, 2)) == [True, None, 2]


def test_completed_journal_preserves_errors_and_pending_assertions(tmp_path, capsys):
    properties = []
    journal = Observation("synthetic::case", tmp_path, lambda *p: properties.append(p))
    assert journal.step("success", lambda: {"id": "one"}) == {"id": "one"}

    def failure():
        raise RuntimeError("secret-canary-not-for-journal")

    assert journal.step("failure", failure) is None
    journal.finish()
    data = json.loads(journal.path.read_text())
    assert data["status"] == "observed_with_errors"
    assert data["assertions"] == "pending live review"
    assert data["steps"][-1]["result"]["exception_type"] == "RuntimeError"
    assert "secret-canary" not in journal.path.read_text()
    assert "secret-canary" not in capsys.readouterr().out
    assert any(k == "assertion_status" and "PENDING" in v for k, v in properties)


def test_incomplete_journal_is_not_presented_as_completed(tmp_path):
    journal = Observation("synthetic::setup_failure", tmp_path, MagicMock())
    journal.incomplete()
    assert (
        json.loads(journal.path.read_text())["status"] == "incomplete_setup_or_cleanup"
    )


@pytest.mark.asyncio
async def test_async_journal_records_awaited_results_and_errors(tmp_path):
    journal = Observation("synthetic::async", tmp_path, MagicMock())
    result = AsyncMock(return_value=["one"])
    assert await journal.astep("awaited", result) == ["one"]
    assert await journal.astep("synchronous", lambda: 1) == 1
    error = AsyncMock(side_effect=ValueError("injected"))
    assert await journal.astep("error", error) is None
    assert journal.data["steps"][-1]["status"] == "error"
    result.assert_awaited_once()
    journal.finish()
    journal.incomplete()
    assert journal.data["status"] == "observed_with_errors"


def test_completed_live_probe_is_not_counted_as_functional_pass(tmp_path):
    from tests.integration_tests.vectorstores.test_vecdb_live_observations import finish

    journal = Observation("synthetic::completed", tmp_path, MagicMock())
    journal.emit("actual_output", ["one"])
    with pytest.raises(pytest.skip.Exception, match="assertions pending"):
        finish(journal)
    assert journal.data["status"] == "observed_assertions_pending"


def test_strict_journal_propagates_step_errors_and_cannot_finish(tmp_path):
    journal = Observation("synthetic::strict_failure", tmp_path, MagicMock())
    journal.strict = True
    with pytest.raises(ValueError, match="operation failed"):
        journal.step("failure", MagicMock(side_effect=ValueError("operation failed")))
    assert journal.data["steps"][-1]["status"] == "error"
    with pytest.raises(AssertionError):
        journal.finish(checked=True)


def test_strict_journal_reports_checked_assertions(tmp_path):
    journal = Observation("synthetic::strict_success", tmp_path, MagicMock())
    journal.strict = True
    assert journal.step("readback", lambda: ["one"]) == ["one"]
    journal.finish(checked=True)
    assert journal.data["status"] == "passed"
    assert json.loads(journal.path.read_text())["assertions"] == "passed"
