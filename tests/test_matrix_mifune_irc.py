import json

import pytest

from matrix_mifune import run_validated_irc


def test_irc_rejects_non_ts(tmp_path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"converged": True, "final_frequencies_cm-1": [-300.0, -20.0], "final_convergence": {}}))
    xyz = tmp_path / "guess.xyz"; xyz.write_text("1\nH\nH 0 0 0\n")
    with pytest.raises(ValueError, match="first-order TS"):
        run_validated_irc(summary, xyz, tmp_path / "irc")


def test_irc_launch_guard(monkeypatch, tmp_path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"converged": True, "final_frequencies_cm-1": [-300.0, 20.0], "final_convergence": {"irc": False}}))
    xyz = tmp_path / "guess.xyz"; xyz.write_text("1\nH\nH 0 0 0\n")
    class Completed:
        returncode = 0; stdout = "IRC completed"; stderr = ""
    seen = {}
    def fake_run(command, **kwargs):
        seen["command"] = command
        return Completed()
    monkeypatch.setattr("subprocess.run", fake_run)
    result = run_validated_irc(summary, xyz, tmp_path / "irc")
    assert result.return_code == 0 and "--irc-max-steps" in seen["command"]
