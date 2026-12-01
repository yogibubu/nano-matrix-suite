"""Small, fast contract guards for cross-tool compatibility boundaries."""

from __future__ import annotations

from pathlib import Path


def test_keymaker_owner_command_contract_is_stable(tmp_path: Path) -> None:
    from matrix_gui.keymaker_runtime.owners import owner_command

    command = owner_command(" sentinel ", tmp_path / "request.json")

    assert command.owner == "SENTINEL"
    assert command.argv[:3] == (command.argv[0], "-m", "matrix_gui.simulation_owner_dispatch")
    assert command.argv[3] == "sentinel"
    assert command.argv[4] == str((tmp_path / "request.json").resolve())
    assert command.source == "matrix-gui owner runtime"


def test_scientific_owner_contract_versions_are_frozen() -> None:
    from matrix_gui.keymaker_runtime.scientific_contracts import owner_contract

    assert owner_contract("link") == "matrix.link.qm-scan.v1"
    assert owner_contract(" ZAFF ") == "matrix.zaff.energy-gradient.v1"


def test_keymaker_owner_engines_are_canonical_modules() -> None:
    import matrix_gui.owner_engines.link_engine as owner_link
    import matrix_gui.owner_engines.validation_engine as owner_zaff

    assert owner_link.build_engine
    assert owner_zaff.build_engine


def test_cli_dispatch_registry_preserves_order_and_cardinality() -> None:
    from matrix_cli.commands import COMMAND_DISPATCHERS, command_dispatchers

    assert len(COMMAND_DISPATCHERS) == 12
    assert [dispatcher.__name__ for dispatcher in COMMAND_DISPATCHERS] == [
        "dispatch_core",
        "dispatch_acquisition",
        "dispatch_backends",
        "dispatch_fragments",
        "dispatch_spectroscopy",
        "dispatch_morpheus",
        "dispatch_link",
        "dispatch_trinity",
        "dispatch_references",
        "dispatch_smith",
        "dispatch_dynamics",
        "dispatch_rama",
    ]
    assert [dispatcher.__name__ for dispatcher in command_dispatchers("link")] == [
        "dispatch_acquisition",
        "dispatch_link",
    ]
    assert [dispatcher.__name__ for dispatcher in command_dispatchers("gaussian")] == [
        "dispatch_backends"
    ]
