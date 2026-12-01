"""Synthetic retry orchestration tests; no electronic backend is launched."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.campaigns import run_model_retries as runner


@pytest.mark.parametrize("name", ("corrected-lite", "fundamental"))
def test_saved_presets_preserve_frozen_selectors_and_status(tmp_path, monkeypatch, name):
    preset = runner.load_presets()[name]
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    calls = []

    def production(*args, **kwargs):
        assert kwargs == {"backend_workers": 4}
        calls.append(args[1:])
        return dict(status="COMPLETED", molecule=args[1])

    assert runner.execute_preset(tmp_path, preset, production=production) == 0
    assert calls == [tuple(row) for row in preset["retries"]]
    status = json.loads((tmp_path / preset["status_file"]).read_text())
    assert status["schema"] == preset["schema"]
    assert status["status"] == "COMPLETED"
    assert len(status["records"]) == len(preset["retries"])
    assert not list(tmp_path.glob("*.tmp"))


def test_retry_records_failure_and_continues(tmp_path, monkeypatch):
    preset = runner.load_presets()["fundamental"]
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    calls = []

    def production(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise RuntimeError("synthetic failure")
        return dict(status="COMPLETED")

    assert runner.execute_preset(tmp_path, preset, production=production) == 1
    status = json.loads((tmp_path / preset["status_file"]).read_text())
    assert status["status"] == "COMPLETED_WITH_FAILURES"
    assert status["records"][0]["error"] == "synthetic failure"
    assert len(calls) == len(preset["retries"])


def test_existing_lock_prevents_retry_launch(tmp_path):
    import fcntl

    preset = runner.load_presets()["fundamental"]
    with (tmp_path / preset["lock_file"]).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit, match="already queued"):
            runner.execute_preset(
                tmp_path, preset,
                production=lambda *_, **kw: pytest.fail("must not launch under an existing lock"),
            )


def test_planning_creates_no_campaign_files(tmp_path, capsys):
    destination = tmp_path / "absent"
    assert runner.main(["--preset", "fundamental", "--campaign-root", str(destination)]) == 0
    assert json.loads(capsys.readouterr().out)["apply"] is False
    assert not destination.exists()


def test_campaign_sibling_imports_work_as_modules():
    root = Path(__file__).resolve().parents[1]
    modules = [
        "resume_missing_original_five", "run_l2fpa_lite_addition",
        "run_l2_lite_db_addition", "run_lcb25_l0_population",
        "run_lcb26_xtb_harmonic", "run_ch3cl_pl2f12_v3_after_queue",
        "run_ch3cl_pl2f12_v3_rehessian", "run_pl2f12_deterministic_retries",
        "run_canonical_f12_after_internal_recovery", "retry_h2o2_l2_lite_db_after_l2fpa",
    ]
    code = "import importlib; " + "; ".join(
        f"importlib.import_module('tools.campaigns.{module}')" for module in modules
    )
    result = subprocess.run(
        [str(root / "scripts/reference-python"), "-c", code],
        cwd=root, capture_output=True, text=True, timeout=45,
        env={**os.environ, "MATRIX_REFERENCE_PYTHON": sys.executable},
    )
    assert result.returncode == 0, result.stdout + result.stderr
