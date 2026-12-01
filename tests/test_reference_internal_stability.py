"""Reference qualification blocks orbital saddles before endpoint derivatives."""
from types import SimpleNamespace
import numpy as np
import pytest

from matrix_pyscf.reference_stability import qualify_internal_reference


def test_native_closed_shell_reference():
    from pyscf import gto, scf, lib
    lib.num_threads(1)
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g',
                symmetry=True, verbose=0)
    reference = scf.RHF(mol).run()
    qualified, record = qualify_internal_reference(reference)
    assert qualified is reference
    assert record['internally_stable']
    assert record['symmetry_preserved']
    assert record['scf_refinements'] == 0


def test_open_shell_refinement_keeps_symmetry_and_occupations(monkeypatch):
    from pyscf.scf import stability
    import matrix_pyscf.reference_stability as owner
    monkeypatch.setattr(owner, '_internal_rotation_count', lambda mf: 1)
    direction = np.array([[0., -1.], [1., 0.]])
    calls = []
    def check(mf, **kwargs):
        calls.append(kwargs)
        return (direction, False) if len(calls) == 1 else (mf.mo_coeff, True)
    monkeypatch.setattr(stability, 'rohf_internal', check)
    mf = SimpleNamespace(converged=True, mol=SimpleNamespace(spin=1, groupname='Cs'),
        mo_coeff=np.eye(2), mo_occ=np.array([2., 1.]), e_tot=-10.,
        irrep_nelec={'A\'': (1, 1), 'A"': (1, 0)})
    occupations = mf.mo_occ.copy()
    def density(orbitals, occ):
        np.testing.assert_array_equal(orbitals, direction)
        np.testing.assert_array_equal(occ, occupations)
        return orbitals @ np.diag(occ) @ orbitals.T
    def kernel(*, dm0):
        assert dm0.shape == (2, 2)
        mf.mo_coeff = direction.copy()
        mf.e_tot -= .01
    mf.make_rdm1 = density
    mf.kernel = kernel
    _, record = qualify_internal_reference(mf)
    assert record['scf_refinements'] == 1
    assert all(v['with_symmetry'] and v['return_status'] for v in calls)
    assert mf.irrep_nelec == {'A\'': (1, 1), 'A"': (1, 0)}


def test_unstable_reference_is_blocked_without_refinement_budget(monkeypatch):
    from pyscf.scf import stability
    import matrix_pyscf.reference_stability as owner
    monkeypatch.setattr(owner, '_internal_rotation_count', lambda mf: 1)
    monkeypatch.setattr(stability, 'rohf_internal',
                        lambda mf, **kwargs: (mf.mo_coeff, False))
    mf = SimpleNamespace(converged=True, mol=SimpleNamespace(spin=1, groupname='C1'),
                         mo_coeff=np.eye(2), e_tot=-10.)
    with pytest.raises(RuntimeError, match='internally unstable'):
        qualify_internal_reference(mf, maximum_refinements=0)


def test_native_closed_shell_with_allowed_orbital_rotations():
    from pyscf import gto, scf, lib
    lib.num_threads(1)
    mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587',
                basis='sto-3g', symmetry=True, verbose=0)
    _, record = qualify_internal_reference(scf.RHF(mol).run())
    assert record['internally_stable']
    assert record['history'][0]['allowed_orbital_rotations'] > 0
