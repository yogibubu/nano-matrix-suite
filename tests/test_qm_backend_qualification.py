from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "audit" / "qualify_qm_backends.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("qualify_qm_backends", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_numerical_stretch_hessian_recovers_positive_symmetric_curvature():
    module = _load_module()
    step = 0.005
    curvature = 0.72
    delta = curvature * step * module.ANGSTROM_TO_BOHR
    minus = -delta * module.STRETCH_DIRECTION / np.dot(
        module.STRETCH_DIRECTION, module.STRETCH_DIRECTION
    )
    plus = -minus

    hessian = module.numerical_stretch_hessian(minus, plus, step_angstrom=step)

    assert hessian.shape == (1, 1)
    assert np.allclose(hessian, hessian.T)
    assert hessian[0, 0] == pytest.approx(curvature)


@pytest.mark.parametrize(
    ("minus", "plus", "step"),
    (
        (np.zeros(5), np.zeros(6), 0.005),
        (np.zeros(6), np.zeros(6), 0.0),
        (np.full(6, np.nan), np.zeros(6), 0.005),
    ),
)
def test_numerical_stretch_hessian_rejects_invalid_inputs(minus, plus, step):
    module = _load_module()

    with pytest.raises(ValueError):
        module.numerical_stretch_hessian(minus, plus, step_angstrom=step)


def test_backend_parser_requires_an_explicit_supported_mapping():
    module = _load_module()

    assert module._parse_backend("orca=/opt/orca") == ("orca", "/opt/orca")
    with pytest.raises(Exception):
        module._parse_backend("unknown=/tmp/unknown")
