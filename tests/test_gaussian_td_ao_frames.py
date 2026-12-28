"""AO transition-density tracking must survive a general rigid rotation."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest

from matrix_gaussian import td_tracking as tracking


@pytest.mark.parametrize('near_axis',[False,True])
def test_nontrivial_pd_rotation_preserves_manifold_and_scalar_matches(monkeypatch,near_axis):
    from pyscf import gto
    from scipy.spatial.transform import Rotation
    from matrix_apoc import ElectronicState, StateFingerprint, gaussian_basis_from_pyscf
    mol = gto.M(atom='O 0 0 .2; H 0 1.4 -.8; H 0 -1.4 -.8',
                unit='Bohr', basis='cc-pvdz', verbose=0)
    overlap = mol.intor_symmetric('int1e_ovlp')
    val, vec = np.linalg.eigh(overlap)
    coef = (vec / np.sqrt(val)) @ vec.T
    occ = np.zeros(len(val)); occ[:5] = 2.
    state = ElectronicState(mol.atom_charges(), mol.atom_coords(), overlap,
        (coef,), (occ,), basis=gaussian_basis_from_pyscf(mol))
    rotation = Rotation.from_rotvec([.31, -.43, .28]).as_matrix()
    if near_axis:
        rotation=Rotation.from_matrix([[-2.10144274e-9,-4.26680182e-7,-1.],
            [.00357046462,.999993626,-4.26684966e-7],
            [.999993626,-.00357046462,-5.77983003e-10]]).as_matrix()
    target=state.coordinates_bohr @ rotation + [.4, -.3, .2]
    moved_mol = mol.copy(); moved_mol.set_geom_(target, unit='Bohr')
    rng = np.random.default_rng(180)
    xyz = rng.normal(size=(200, 3))
    a = mol.eval_gto('GTOval_sph', xyz)
    b = moved_mol.eval_gto('GTOval_sph', xyz @ rotation + [.4, -.3, .2])
    transform = np.linalg.lstsq(b, a, rcond=None)[0]
    moved=replace(state,coordinates_bohr=target,overlap_ao=moved_mol.intor_symmetric('int1e_ovlp'),
        mo_coefficients=(transform@coef,))
    states = {'left': (state, mol), 'right': (moved, moved_mol)}
    def wavefunction(source):
        item, molecule = states[source]
        return SimpleNamespace(atnums=item.atomic_numbers, atcoords=item.coordinates_bohr,
            molecule=molecule, electronic_state=item), item.overlap_ao
    monkeypatch.setattr(tracking, '_wavefunction', wavefunction)
    # Construct the rotated densities independently from real-space AO samples.
    left = []; right = []
    for k in range(2):
        density = np.outer(coef[:, k], coef[:, 8+k])
        left.append(StateFingerprint(k+1, density.ravel(), tracking.REPRESENTATION, source='left'))
        rotated = transform @ density @ transform.T
        right.append(StateFingerprint(9-k, (-1)**k*rotated.ravel(), tracking.REPRESENTATION, source='right'))
    selected, matches = tracking.follow_td_ao_manifold(left, right[::-1])
    assert [s.state_id for s in selected] == [9, 8]
    for reference, match in zip(left, matches):
        scalar, single = tracking.follow_td_ao_fingerprint(reference, right[::-1])
        assert single.overlap == pytest.approx(1., abs=1e-10)
        assert scalar.state_id == match.candidate_state_id
        assert match.overlap == pytest.approx(single.overlap, abs=1e-12)
    assert [m.phase for m in matches] == [1., -1.]


def test_saved_manifold_requires_explicit_unambiguous_source_relocation(tmp_path):
    path = tmp_path/'fingerprints.npz'
    np.savez(path, state_ids=[1, 2], excitation_energies_hartree=[.1, .2],
        vectors=np.eye(2), representation=[tracking.REPRESENTATION],
        state_source_file=['/old/run/point/state.fchk'])
    states = tracking.read_td_ao_fingerprints(path, ground_energy_hartree=-2.,
        source_root_map={'/old/run': '/archive'})
    assert states[0].source == '/archive/point/state.fchk'
    assert states[1].energy_hartree == pytest.approx(-1.8)
    with pytest.raises(ValueError, match='ambiguous'):
        tracking.read_td_ao_fingerprints(path, source_root_map={'/old': '/a', '/old/run': '/b'})
