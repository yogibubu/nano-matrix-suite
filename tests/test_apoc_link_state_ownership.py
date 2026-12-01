"""Ownership and invariant gates for the APOC/LINK electronic-state boundary."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import warnings

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_link_state_modules_are_deprecated_import_only_facades() -> None:
    for relative in ("scf_state.py", "scf_adapters.py"):
        path = ROOT / "packages/matrix-link/src/matrix_link" / relative
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        definitions = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        assert definitions == []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import matrix_link.scf_state as legacy

        importlib.reload(legacy)
    from matrix_apoc import SCFState
    assert legacy.SCFState is SCFState
    assert any("matrix_apoc.state_reuse" in str(item.message) for item in caught)


def test_apoc_scf_state_checks_overlap_electron_count() -> None:
    from matrix_apoc import SCFState, SCFStateContractError

    valid = dict(
        backend="pyscf",
        method="HF",
        basis="sto-3g",
        charge=0,
        multiplicity=1,
        electronic_state=0,
        coordinates=np.zeros((1, 3)),
        density_alpha=np.diag([1.2, 0.8]),
        overlap=np.eye(2),
        electron_count=2.0,
    )
    SCFState(**valid)
    with pytest.raises(SCFStateContractError, match="electron count"):
        SCFState(**dict(valid, electron_count=1.0))


def test_apoc_scf_state_rejects_inconsistent_spin_channels() -> None:
    from matrix_apoc import SCFState, SCFStateContractError

    with pytest.raises(SCFStateContractError, match="spin channels"):
        SCFState(
            backend="pyscf",
            method="UHF",
            basis="sto-3g",
            charge=0,
            multiplicity=3,
            electronic_state=0,
            coordinates=np.zeros((1, 3)),
            density_alpha=np.diag([1.0, 0.0]),
            density_beta=np.diag([0.0, 1.0]),
            occupations=np.array([1.0, 1.0]),
        )
