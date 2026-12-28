"""Native TDA block sizing preserves input, negative roots and global settings."""
from types import ModuleType, SimpleNamespace
import sys

import numpy as np
import pytest

from matrix_pyscf.tda_operator import native_tda_roots


@pytest.mark.parametrize('fail', [False, True])
def test_native_root_block_and_settings_are_restored(monkeypatch, fail):
    solver = ModuleType('pyscf.tdscf._lr_eig')
    solver.MAX_SPACE_INC = 20
    parent = ModuleType('pyscf.tdscf')
    parent._lr_eig = solver
    monkeypatch.setitem(sys.modules, 'pyscf.tdscf', parent)
    seed = np.eye(4)[:3]
    td = SimpleNamespace(_scf=SimpleNamespace(converged=True), nstates=3,
                         positive_eig_threshold=1e-3, conv_tol=1e-7)

    def kernel(x0):
        assert solver.MAX_SPACE_INC is None
        assert td.positive_eig_threshold == -np.inf
        assert td.conv_tol == 1e-7
        assert x0 is seed
        if fail:
            raise RuntimeError('native failure')
        return np.array([-.02, .1, .2]), seed

    td.kernel = kernel
    if fail:
        with pytest.raises(RuntimeError, match='native failure'):
            native_tda_roots(td, initial_vectors=seed)
    else:
        values, _ = native_tda_roots(td, initial_vectors=seed)
        assert values[0] == -.02
    assert solver.MAX_SPACE_INC == 20
    assert td.positive_eig_threshold == 1e-3


def test_native_root_helper_does_not_run_an_unconverged_scf(monkeypatch):
    parent = ModuleType('pyscf.tdscf')
    parent._lr_eig = SimpleNamespace(MAX_SPACE_INC=20)
    monkeypatch.setitem(sys.modules, 'pyscf.tdscf', parent)
    with pytest.raises(ValueError, match='already converged'):
        native_tda_roots(SimpleNamespace(_scf=SimpleNamespace(converged=False)))


def test_auxiliary_root_signs_are_separate_from_response_accuracy():
    from matrix_pyscf.tda_operator import tda_stability_check
    check = tda_stability_check([.07, .072, .073], [.00048, .0005, .0006])
    assert check['passed']
    assert check['tolerance_hartree'] == .001
    # A small residual alone cannot qualify an unresolved or negative root.
    assert not tda_stability_check([.0002], [.0001])['passed']
    assert not tda_stability_check([-.07], [.0001])['passed']
    assert not tda_stability_check([.07], [.002])['passed']


def test_stricter_cached_roots_still_qualify_the_auxiliary_check():
    from matrix_pyscf.tda_operator import tda_stability_check
    assert tda_stability_check([.07, .09], [1e-7, 1e-7])['passed']
    with pytest.raises(ValueError):
        tda_stability_check([.07], [-1e-7])
