"""Electronic seeds explore distinct determinants at one fixed geometry."""
import numpy as np
import pytest
from matrix_pyscf.single_hole_multistart import (
    determinant_pair_seed, select_single_hole_seed, verify_single_hole_root_selection,
    require_single_hole_search)


def test_pair_seed_preserves_metric_occupations_and_total_electron_count():
    mo = np.linalg.qr(np.random.default_rng(37).normal(size=(8, 8)))[0]
    for angle in (0., np.pi/4, np.pi/2, 3*np.pi/4):
        seed, occupation = determinant_pair_seed(mo, 3, np.diag([2., 1.]), angle)
        np.testing.assert_allclose(seed.T@seed, np.eye(8), atol=1.e-14)
        np.testing.assert_allclose(seed[:, :3], mo[:, :3], atol=1.e-14)
        np.testing.assert_allclose(seed[:, 5:], mo[:, 5:], atol=1.e-14)
        assert occupation.sum() == 9
        assert np.count_nonzero(occupation == 1) == 1
    first, occupation = determinant_pair_seed(mo, 3, np.diag([2., 1.]), 0.)
    other, _ = determinant_pair_seed(mo, 3, np.diag([2., 1.]), np.pi/2)
    spin = np.flatnonzero(occupation == 1)[0]
    assert abs(first[:, spin]@other[:, spin]) < 1.e-14


def test_non_determinant_seed_is_rejected():
    with pytest.raises(ValueError, match='one determinant'):
        determinant_pair_seed(np.eye(4), 1, np.diag([1.5, 1.5]), .3)


def test_native_finite_search_and_exact_checkpoint_reuse(tmp_path):
    from scipy.linalg import eigh
    from pyscf import gto, scf, mcpdft
    mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='sto-3g', charge=-1, spin=1, verbose=0)
    mf = scf.ROHF(mol)
    _, mo = eigh(mf.get_hcore(), mf.get_ovlp())
    pair = mcpdft.CASSCF(mf, 'tLDA', 2, (2, 1), grids_level=0)
    pair.mo_coeff = mo
    pair.e_mcscf, pair.e_cas, pair.ci = pair.casci(mo)
    geometry = mol.atom_coords().copy()
    angles = [np.pi/4, np.pi/2, 3*np.pi/4]
    selected, proof = select_single_hole_seed(pair, tmp_path, angles=angles)
    assert selected is None  # The complete two-orbital CAS already contains the lowest root.
    assert len(proof['candidates']) == 3
    assert proof['new_nuclear_geometries'] == 0
    assert proof['endpoint_force_qualified'] is False
    before = {p.name:p.read_bytes() for p in tmp_path.glob('seed-*')}
    _, replay = select_single_hole_seed(pair, tmp_path, angles=angles)
    assert replay == proof
    assert before == {p.name:p.read_bytes() for p in tmp_path.glob('seed-*')}
    np.testing.assert_array_equal(mol.atom_coords(), geometry)
    with pytest.raises(ValueError, match='different electronic root search'):
        select_single_hole_seed(pair, tmp_path, angles=angles, maximum_cycles=81)
    request = dict(angles=angles, maximum_cycles=80)
    verify_single_hole_root_selection(proof, request,
        endpoint_energy=pair.e_mcscf, source_energy=pair.e_mcscf)
    from copy import deepcopy
    bad = deepcopy(proof)
    bad['candidates'].pop()
    with pytest.raises(ValueError, match='omitted'):
        verify_single_hole_root_selection(bad, request,
            endpoint_energy=pair.e_mcscf, source_energy=pair.e_mcscf)
    bad = deepcopy(proof)
    bad['candidates'][0]['energy_hartree'] -= .01
    with pytest.raises(ValueError, match='lower electronic'):
        verify_single_hole_root_selection(bad, request,
            endpoint_energy=pair.e_mcscf, source_energy=pair.e_mcscf)


@pytest.mark.parametrize('policy', [None, {}, dict(angles=[0.]), dict(angles=[np.pi/2])])
def test_incomplete_electronic_search_is_not_an_opt_out(policy):
    with pytest.raises(ValueError, match='electronic root search'):
        require_single_hole_search(policy)


def test_replay_blocks_degenerate_reference_without_multistart_before_any_evaluation(tmp_path):
    import socket
    from matrix_pyscf.reference_replay import replay_reference
    with pytest.raises(ValueError, match='electronic root search'):
        replay_reference(dict(degenerate_fragment_reference=dict(checkpoint='unused')),
                         tmp_path/'output', compute_host=socket.getfqdn())
    assert not (tmp_path/'output').exists()


def test_source_copy_cannot_bypass_declared_single_hole_search(tmp_path):
    import socket
    from matrix_pyscf.reference_replay import replay_reference
    policy = dict(angles=[np.pi/4, np.pi/2, 3*np.pi/4], maximum_cycles=80)
    with pytest.raises(ValueError, match='cannot bypass'):
        replay_reference(dict(degenerate_fragment_reference=dict(checkpoint='unused'),
                              single_hole_multistart=policy, reuse_qualified_source=True),
                         tmp_path/'output', compute_host=socket.getfqdn())
    assert not (tmp_path/'output').exists()


def test_electronic_replay_cannot_relabel_an_excluded_configuration(tmp_path):
    import socket, json, hashlib
    from matrix_pyscf.reference_replay import replay_reference
    source = tmp_path/'source.json'
    source.write_text(json.dumps(dict(replay_job=dict(id='fixed', role='validation'))))
    checkpoint = tmp_path/'source.chk'
    checkpoint.write_bytes(b'immutable checkpoint')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    job = dict(id='fixed', role='retained', source_result=str(source),
               source_checkpoint=str(checkpoint), result_sha256=sha(source),
               checkpoint_sha256=sha(checkpoint))
    with pytest.raises(ValueError, match='retained/validation role'):
        replay_reference(job, tmp_path/'output', compute_host=socket.getfqdn())
    assert not (tmp_path/'output').exists()
