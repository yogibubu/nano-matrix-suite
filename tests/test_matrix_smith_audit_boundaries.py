"""Architectural guards between sparse production and dense audit code."""

from pathlib import Path


_ROOT = Path(__file__).resolve().parents[1]
_PRODUCTION_MODULES = (
    "packages/matrix-smith/src/matrix_smith/evaluation.py",
    "packages/matrix-smith/src/matrix_smith/primitive_hessian.py",
    "packages/matrix-smith/src/matrix_smith/oracle_contract_consumer.py",
    "packages/matrix-link/src/matrix_link/onic_contract_gate.py",
)


def test_matrix_free_production_modules_do_not_import_dense_audits():
    for relative in _PRODUCTION_MODULES:
        source = (_ROOT / relative).read_text(encoding="utf-8")
        assert ".audits" not in source
        assert "dense_audits" not in source


def test_dense_audits_are_owned_by_the_explicit_namespace():
    root = _ROOT / "packages/matrix-smith/src/matrix_smith/audits"
    assert (root / "dense.py").is_file()
    assert (root / "transition_state.py").is_file()
    assert (root / "reactive.py").is_file()
    assert (root / "inverse_distance.py").is_file()
    assert (root / "symmetry.py").is_file()
