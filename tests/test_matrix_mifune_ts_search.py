
from matrix_mifune import run_link_transition_state_search


def test_ts_search_launches_resident_link(monkeypatch, tmp_path):
    xyz = tmp_path / "guess.xyz"; xyz.write_text("1\nH\nH 0 0 0\n")
    seen = {}
    class Completed:
        returncode = 0; stdout = "converged: 1"; stderr = ""
    def fake_run(command, **kwargs):
        seen["command"] = command; return Completed()
    monkeypatch.setattr("subprocess.run", fake_run)
    result = run_link_transition_state_search(xyz, tmp_path / "run")
    assert result.converged
    assert "matrix-gfn2" in seen["command"]
    assert "transition-state" in seen["command"]
