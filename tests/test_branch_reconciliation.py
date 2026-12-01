"""Regression checks for reconciled imports, dispatch and archived helpers."""
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_wilson_gf_scaling_keeps_the_qm_conversion_owner():
    from matrix_gf.harmonic import solve_wilson_gf
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    result = solve_wilson_gf(np.diag([1., 4.]), np.eye(2), scale_to_cm=True)
    np.testing.assert_allclose(result.frequencies_cm, np.array([1., 2.])*HESSIAN_EIGENVALUE_TO_CM, rtol=1e-12)


def test_oracle_dispatches_the_kinetics_reader_at_first_use(monkeypatch):
    import matrix_kinetics
    from matrix_oracle import thermo_kinetics as module
    monkeypatch.setattr(module, "has_section", lambda *args: True)
    def reader(path):
        assert path == Path("not-opened.xyzin")
        raise LookupError("reconciled-owner-reader")
    monkeypatch.setattr(matrix_kinetics, "read_kinetics_section", reader)
    if "read_kinetics_section" in module.__dict__:
        monkeypatch.setattr(module, "read_kinetics_section", reader)
    with pytest.raises(LookupError, match="reconciled-owner-reader"):
        module._kinetics_rows(Path("not-opened.xyzin"))
