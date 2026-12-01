"""The suite alias delegates parsing and execution to ARCHITECT's owner CLI."""

from pathlib import Path
import sys
from types import ModuleType

import pytest

from matrix_cli.cli import main
from matrix_cli.parser import build_parser


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--help"],
        ["build", "molecule.xyzin", "--output", "molecule.zaff.json"],
        ["library", "list", "--library", "library with spaces.json"],
        ["unknown-command", "--owner-option"],
    ],
)
def test_architect_alias_forwards_arguments_and_return_code(monkeypatch, arguments):
    owner = ModuleType("matrix_architect.cli")
    received = []

    def owner_main(argv):
        received.append(argv)
        return 17

    owner.main = owner_main
    monkeypatch.setitem(sys.modules, "matrix_architect.cli", owner)

    assert main(["architect", *arguments]) == 17
    assert received == [arguments]


def test_architect_alias_preserves_owner_parser_errors(monkeypatch):
    owner = ModuleType("matrix_architect.cli")

    def owner_main(argv):
        raise SystemExit(2)

    owner.main = owner_main
    monkeypatch.setitem(sys.modules, "matrix_architect.cli", owner)
    with pytest.raises(SystemExit) as error:
        main(["architect", "unknown-command"])
    assert error.value.code == 2


def test_architect_is_discoverable_in_suite_help():
    parser = build_parser(repo_root=Path(__file__).resolve().parents[1])
    assert "architect" in parser.format_help()


def test_architect_alias_uses_real_owner_help(capsys):
    with pytest.raises(SystemExit) as result:
        main(["architect", "build", "--help"])
    assert result.value.code == 0
    output = capsys.readouterr().out
    assert "architect build" in output
    assert "--output" in output
