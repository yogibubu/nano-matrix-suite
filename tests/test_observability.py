"""Tests for opt-in operational observability, independent of scientific runs."""

from __future__ import annotations

import io
import json


def test_observability_is_silent_by_default(monkeypatch) -> None:
    from matrix_core.observability import observe_operation

    monkeypatch.delenv("MATRIX_OBSERVABILITY_LOG", raising=False)
    sink = io.StringIO()
    with observe_operation("silent", sink=sink):
        pass
    assert sink.getvalue() == ""


def test_observability_records_success_and_error(monkeypatch) -> None:
    from matrix_core.observability import observe_operation

    monkeypatch.setenv("MATRIX_OBSERVABILITY_LOG", "1")
    success = io.StringIO()
    with observe_operation("success", sink=success):
        pass
    assert json.loads(success.getvalue())["status"] == "ok"

    failure = io.StringIO()
    try:
        with observe_operation("failure", sink=failure):
            raise RuntimeError("expected")
    except RuntimeError:
        pass
    assert json.loads(failure.getvalue())["status"] == "error"
