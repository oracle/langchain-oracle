# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Record live test results and diagnostic observations."""

import hashlib
import importlib.metadata
import inspect
import json
import math
import platform
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4


def json_value(value):
    """Retain numeric types and useful evidence without printing giant LOBs."""
    if isinstance(value, Decimal):
        return {"decimal": str(value)}
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    if isinstance(value, str) and len(value) > 512:
        encoded = value.encode("utf-8")
        return {
            "characters": len(value),
            "utf8_bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "preview": value[:80],
        }
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [json_value(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        return json_value(value.model_dump())
    if hasattr(value, "to_dict"):
        return json_value(value.to_dict())
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    return {"type": type(value).__name__}


class Observation:
    def __init__(self, nodeid, directory, record_property):
        self.record_property = record_property
        self.strict = False
        self.path = Path(directory) / (
            hashlib.sha256(nodeid.encode()).hexdigest()[:16]
            + "-"
            + uuid4().hex[:8]
            + ".json"
        )
        self.data = {
            "nodeid": nodeid,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "status": "started",
            "assertions": "pending live review",
            "steps": [],
        }
        versions = {}
        for package in ("pytest", "oracledb", "oracle-vecdb", "langchain-core"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = "not installed"
        self.data["runtime"] = {
            "python": platform.python_version(),
            "packages": versions,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.save()

    def save(self):
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.data, indent=2, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(self.path)

    def emit(self, name, result, *, error=False):
        entry = {
            "step": name,
            "status": "error" if error else "observed",
            "result": json_value(result),
        }
        self.data["steps"].append(entry)
        self.save()
        print("VECDB_OBSERVATION " + json.dumps(entry, allow_nan=False), flush=True)  # noqa: T201 -- requested live output
        return result

    def error(self, name, error):
        # Do not serialize SDK client configuration or exception strings that
        # may contain authentication URLs. Pytest setup/cleanup errors still fail.
        detail = error.args[0] if error.args else None
        self.emit(
            name,
            {
                "exception_type": type(error).__name__,
                "database_code": getattr(detail, "code", None),
            },
            error=True,
        )

    def step(self, name, operation):
        try:
            return self.emit(name, operation())
        except Exception as error:
            self.error(name, error)
            if self.strict:
                raise
            return None

    async def astep(self, name, operation):
        try:
            result = operation()
            if inspect.isawaitable(result):
                result = await result
            return self.emit(name, result)
        except Exception as error:
            self.error(name, error)
            if self.strict:
                raise
            return None

    def finish(self, *, checked=False):
        if checked:
            assert not any(step["status"] == "error" for step in self.data["steps"])
            self.data["assertions"] = "passed"
            self.data["status"] = "passed"
            self.save()
            self.record_property("observation_file", str(self.path.resolve()))
            self.record_property("assertion_status", "passed")
            return

        self.data["status"] = (
            "observed_with_errors"
            if any(s["status"] == "error" for s in self.data["steps"])
            else "observed_assertions_pending"
        )
        self.save()
        self.record_property("observation_file", str(self.path.resolve()))
        self.record_property(
            "assertion_status", "PENDING: exploratory, not functional validation"
        )
        self.record_property("observation", json.dumps(self.data, allow_nan=False))
        print("VECDB_OBSERVATION_FILE " + str(self.path.resolve()), flush=True)  # noqa: T201 -- requested live output

    def incomplete(self):
        if self.data["status"] == "started":
            self.data["status"] = (
                "incomplete" if self.strict else "incomplete_setup_or_cleanup"
            )
            self.save()
