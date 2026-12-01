"""Public BANE routing and tool discovery without executing production work."""
import json
from pathlib import Path
import pytest

from matrix_kinetics.bane import main, run


@pytest.mark.parametrize("branch", ["A", "a"])
def test_activated_request_uses_existing_tunneling_owner(tmp_path, monkeypatch, branch):
    from matrix_kinetics import tunneling_workflow
    source, target = tmp_path / "input.json", tmp_path / "nested/result.json"
    source.write_text("{}")
    seen = []
    def owner(path):
        seen.append(Path(path))
        return {"method": "owner-result", "rates": [1., 2.]}
    monkeypatch.setattr(tunneling_workflow, "run_advanced_tunneling_request", owner)
    assert main([branch, str(source), str(target)]) == 0
    assert seen == [source]
    assert json.loads(target.read_text())["method"] == "owner-result"
    assert source.read_text() == "{}"


def test_capture_request_uses_vrc_owner(tmp_path, monkeypatch):
    from matrix_kinetics import vrc_cli
    source, target = tmp_path / "request.json", tmp_path / "capture.json"
    source.write_text("{}")
    seen = []
    monkeypatch.setattr(vrc_cli, "main", lambda argv: seen.append(argv) or 7)
    assert run("B", source, target) == 7
    assert seen == [[str(source), str(target)]]


def test_network_preserves_shared_file_owner(tmp_path, monkeypatch):
    from matrix_kinetics import master_equation
    source, target = tmp_path / "molecule.xyzin", tmp_path / "network.xyzin"
    seen = []
    monkeypatch.setattr(master_equation, "run_file", lambda *args: seen.append(args))
    assert run("N", source, target) == 0
    assert seen == [(source, target)]


def test_invalid_branch_and_same_output_are_rejected_before_execution(tmp_path):
    source = tmp_path / "source.json"
    with pytest.raises(ValueError, match="branch"):
        run("X", source, tmp_path / "out.json")
    with pytest.raises(ValueError, match="separate output"):
        run("N", source, source)


def test_bane_is_discoverable_in_core_and_desktop():
    from matrix_core import tool_contract
    from matrix_core.operation_registry import operation_contract
    from matrix_gui.registry import matrix_tool_window, workflow_tool_window_key
    assert tool_contract("bane").operation_key == "bane"
    assert operation_contract("bane").owner_api == "matrix_kinetics.bane.run"
    assert matrix_tool_window("bane").primary_command == ("bane",)
    assert workflow_tool_window_key("master_equation") == "bane"
    assert matrix_tool_window("kinetics").key == "bane"


def test_suite_parser_and_dispatch_use_same_owner(tmp_path, monkeypatch):
    from matrix_cli.cli import main as matrix_main
    import matrix_kinetics.bane as bane
    seen = []
    monkeypatch.setattr(bane, "run", lambda *args: seen.append(args) or 0)
    assert matrix_main(["bane", "B", "input.json", "output.json"]) == 0
    assert seen == [("B", Path("input.json"), Path("output.json"))]


def test_desktop_action_uses_public_bane_command(tmp_path):
    from matrix_gui.actions import bane_action
    from matrix_gui.project import open_matrix_project
    project = open_matrix_project(None, workdir=tmp_path / "project")
    source, target = tmp_path / "request.json", tmp_path / "result.json"
    source.write_text("{}")
    action = bane_action(project, branch="B", request=source, output=target)
    assert action.request.tool == "bane"
    assert action.request.command[-4:] == ("bane", "B", str(source), str(target))
