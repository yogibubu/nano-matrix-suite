"""Independent checks of the APOC electronic PMM owner and LINK native import."""
import numpy as np
import pytest
from matrix_apoc.pmm import (
    ElectronicPMMReference, tda_atomic_potential_operators,
    evaluate_electronic_pmm, evaluate_pmm_ensemble,
    save_pmm_reference, load_pmm_reference,
    _atomic_point_charge_potential,
)
from matrix_link.electronic_pmm import _native_checkpoint_record


def reference():
    xyz = np.array([[0., 0., 0.], [2., .1, 0.]])
    points = np.array([[0., 2., 0.], [3., 1., 0.]])
    q = np.array([.4, -.4])
    potential, _ = _atomic_point_charge_potential(xyz, points, q, derivatives=False)
    op = np.array([[[.2, .07], [.07, -.15]], [[-.2, -.07], [-.07, .15]]])
    return ElectronicPMMReference(xyz, q, points, potential, np.array([.15, .2]), op)


def test_full_tda_projection_matches_independent_configuration_matrix():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(6, 6)); s = a.T @ a+np.eye(6)
    v, u = np.linalg.eigh(s); c = (u/np.sqrt(v)) @ u.T
    x = np.linalg.qr(rng.normal(size=(6, 3)))[0].T
    occupied = np.repeat([0, 1], 3); virtual = np.tile([2, 3, 4], 2)
    atom = np.array([0, 0, 1, 1, 2, 2])
    result = tda_atomic_potential_operators(c, s, x, occupied, virtual, atom)
    expected = []
    for site in range(3):
        mask = (atom == site).astype(float)
        ao = -.5*s*(mask[:, None]+mask[None, :])
        mo = c.T @ ao @ c
        cfg = np.zeros((6, 6))
        for p, (i, av) in enumerate(zip(occupied, virtual)):
            for q, (j, bv) in enumerate(zip(occupied, virtual)):
                cfg[p, q] = (mo[av, bv] if i == j else 0)-(mo[j, i] if av == bv else 0)
        expected.append(x @ cfg @ x.T)
    np.testing.assert_allclose(result, expected, atol=2e-15, rtol=0)
    np.testing.assert_allclose(result.sum(axis=0), 0, atol=2e-15, rtol=0)
    permutation = np.array([4, 2, 0, 5, 1, 3])
    np.testing.assert_allclose(tda_atomic_potential_operators(
        c[permutation], s[np.ix_(permutation, permutation)], x, occupied, virtual,
        atom[permutation]), result, atol=2e-15, rtol=0)
    with pytest.raises(ValueError, match='normalized'):
        tda_atomic_potential_operators(c, s, x*.99, occupied, virtual, atom)


def test_zero_origin_batched_response_phase_covariance_and_gradient():
    ref = reference()
    same = evaluate_electronic_pmm(ref, ref.reference_point_coordinates_bohr)
    np.testing.assert_array_equal(same.atomic_potential_change_hartree_per_electron, 0)
    np.testing.assert_allclose(same.excitation_energies_hartree, ref.excitation_energies_hartree, atol=0, rtol=0)
    points = ref.reference_point_coordinates_bohr.copy(); points[0, 0] += .2
    actual = evaluate_electronic_pmm(ref, points)
    batch = evaluate_pmm_ensemble(ref, np.array([ref.reference_point_coordinates_bohr, points]), ref.point_charges_electron)
    np.testing.assert_allclose(batch['excitation_energies_hartree'][1], actual.excitation_energies_hartree, atol=1e-15)
    phase = np.diag([-1., 1.])
    phased = ElectronicPMMReference(ref.coordinates_bohr, ref.point_charges_electron,
        ref.reference_point_coordinates_bohr, ref.reference_atomic_potential_hartree_per_electron,
        ref.excitation_energies_hartree, np.einsum('ir,aij,js->ars', phase, ref.atomic_root_operators, phase))
    np.testing.assert_allclose(evaluate_electronic_pmm(phased, points).excitation_energies_hartree,
                               actual.excitation_energies_hartree, atol=1e-15)
    h = 1e-5; plus = points.copy(); minus = points.copy(); plus[0, 1] += h; minus[0, 1] -= h
    fd = (evaluate_electronic_pmm(ref, plus).excitation_energies_hartree-
          evaluate_electronic_pmm(ref, minus).excitation_energies_hartree)/(2*h)
    np.testing.assert_allclose(actual.point_charge_gradients_hartree_per_bohr[:, 0, 1], fd, atol=2e-12, rtol=0)


def test_external_count_is_explicit_and_neutral_and_artifact_immutable(tmp_path):
    ref = reference(); save_pmm_reference(tmp_path/'ref.npz', ref)
    loaded = load_pmm_reference(tmp_path/'ref.npz')
    with pytest.raises(ValueError):
        loaded.atomic_root_operators.setflags(write=True)
    with pytest.raises(ValueError, match='differs'):
        evaluate_electronic_pmm(ref, np.ones((3, 3)))
    points = np.vstack([ref.reference_point_coordinates_bohr, [[10., 10., 10.]]])
    np.testing.assert_allclose(evaluate_electronic_pmm(ref, points,
        point_charges_electron=np.r_[ref.point_charges_electron, 0.],
        allow_variable_external_count=True).excitation_energies_hartree,
        ref.excitation_energies_hartree, atol=0, rtol=0)
    with pytest.raises(ValueError, match='total charge'):
        evaluate_electronic_pmm(ref, points, point_charges_electron=[.4, -.4, .1],
                                allow_variable_external_count=True)


def test_native_directory_uses_binary_precision_and_rejects_fragmentation(tmp_path):
    path = tmp_path/'native.chk'
    expected = np.array([1.123456789012345, -2.987654321098765])
    path.write_bytes(b'\0'*16+expected.astype('<f8').tobytes())
    directory = ' Number 635\n Base 2\n End 4\n End1 4\n Length 2\n Dump of file 635\n 1.12345679 -2.98765432\n'
    np.testing.assert_array_equal(_native_checkpoint_record(path, directory, 635), expected)
    with pytest.raises(ValueError, match='fragmented'):
        _native_checkpoint_record(path, directory.replace('End1 4', 'End1 8'), 635)
    with pytest.raises(ValueError, match='outside'):
        _native_checkpoint_record(path, directory.replace('End 4', 'End 5').replace('End1 4', 'End1 5').replace('Length 2', 'Length 3'), 635)


def test_public_apoc_cli_and_legacy_gfn2_owner(tmp_path, capsys):
    from matrix_apoc.cli import main
    from matrix_gfn2.beyond_pmm import ProjectedChargeTDAReference
    assert ProjectedChargeTDAReference is ElectronicPMMReference
    ref = reference(); save_pmm_reference(tmp_path/'ref.npz', ref)
    np.savez(tmp_path/'frames.npz', point_charge_frames_bohr=ref.reference_point_coordinates_bohr[None],
              point_charges_electron=ref.point_charges_electron)
    assert main(['pmm', '--reference', str(tmp_path/'ref.npz'), '--frames', str(tmp_path/'frames.npz'),
                 '--output', str(tmp_path/'out.npz')]) == 0
    assert 'APOC' in capsys.readouterr().out
    with np.load(tmp_path/'out.npz') as data:
        np.testing.assert_array_equal(data['excitation_energies_hartree'][0], ref.excitation_energies_hartree)


@pytest.mark.parametrize('duplicate_order', [(0, 1), (1, 0)])
def test_link_native_import_uses_full_binary_states_and_geometry(tmp_path, monkeypatch, duplicate_order):
    """Exercise the complete adapter independently of native GDV availability."""
    from types import SimpleNamespace
    from matrix_link.electronic_pmm import read_gdv_tda_checkpoint
    from matrix_gaussian import scf_checkpoint, fchk
    import matrix_link.electronic_pmm as adapter
    header = np.array([2, 4, 0, 2, 0, 2, 2, 0, 0, 1, 0, 0], dtype='<i8')
    alpha = np.eye(2)/np.sqrt(2.)
    plus = np.concatenate([alpha, alpha], axis=1).ravel()
    duplicate = plus.reshape(2, 4)[list(duplicate_order)].ravel()
    record = np.r_[header.view('<f8'), plus, duplicate, [.15, .20]]
    mo = np.eye(3).ravel()
    checkpoint = tmp_path/'native.chk'
    checkpoint.write_bytes(mo.astype('<f8').tobytes()+record.astype('<f8').tobytes())
    directory = (f' Number 524 635\n Base 0 9\n End 9 {9+len(record)}\n'
                 f' End1 9 {9+len(record)}\n Length 9 {len(record)}\n Dump of file 635\n')
    coordinates = np.array([[0., 0., 0.], [2.123456789012345, 0., 0.], [4., 0., 0.]])
    blocks = {'Number of basis functions': 3, 'Number of independent functions': 3,
              'Number of alpha electrons': 1, 'Number of beta electrons': 1,
              'SCF Energy': -1., 'Shell types': [0, 0, 0], 'Shell to atom map': [1, 2, 3],
              'ETran scalars': [2, 16, 1, 10, 1], 'Atomic numbers': [1, 1, 1],
              'Current cartesian coordinates': np.round(coordinates, 8).ravel()}
    binary = {name: SimpleNamespace(values=np.array(value)) for name, value in {
        'ETRAN EXCITED STATE ENERGIES': [-.85, -.8], 'ALPHA MO COEFFICIENTS': mo,
        'ALPHA SCF DENSITY MATRIX': [1., 0., 0., 0., 0., 0.],
        'ALPHA CI RHO(1) DENSITY MATRIX': [.5, 0., .5, 0., 0., 0.],
        'COORDINATES OF EACH SHELL': coordinates.ravel()}.items()}
    def run(command, **_):
        if command[0] == 'formchk':
            target = Path(command[-1]); target.write_text('fixture\nSP RTDA-FC\n')
        else:
            Path(command[2]).write_text(directory)
        return SimpleNamespace(returncode=0)
    from pathlib import Path
    monkeypatch.setattr(adapter.subprocess, 'run', run)
    monkeypatch.setattr(scf_checkpoint, 'gaussian_checkpoint_tool', lambda name, **_: name)
    monkeypatch.setattr(scf_checkpoint, 'read_gaussian_binary_arrays', lambda *_, **__: binary)
    monkeypatch.setattr(fchk, '_read_fchk_blocks', lambda _: blocks)
    result = read_gdv_tda_checkpoint(checkpoint, tmp_path/'export', gdv_executable='gdv')
    np.testing.assert_array_equal(result['coordinates_bohr'], coordinates)
    np.testing.assert_allclose(result['amplitudes'], np.eye(2), atol=1e-15, rtol=0)
    assert result['report']['one_body_density_max_residual'] < 1e-15
    assert result['report']['duplicate_vector_root_order'] == [i+1 for i in duplicate_order]
    stored_scf = binary.pop('ALPHA SCF DENSITY MATRIX')
    result_no_scf_array = read_gdv_tda_checkpoint(checkpoint, tmp_path/'density-current', gdv_executable='gdv')
    assert result_no_scf_array['report']['ground_density_source'] == 'native occupied SCF orbitals'
    assert result_no_scf_array['report']['one_body_density_max_residual'] < 1e-15
    binary['ALPHA SCF DENSITY MATRIX'] = stored_scf
    binary['ETRAN EXCITED STATE ENERGIES'].values[0] += .001
    with pytest.raises(ValueError, match='energies differ'):
        read_gdv_tda_checkpoint(checkpoint, tmp_path/'bad', gdv_executable='gdv')
    binary['ETRAN EXCITED STATE ENERGIES'].values[0] -= .001
    broken = record.copy()
    broken[12+len(plus)] += .01
    checkpoint.write_bytes(mo.astype('<f8').tobytes()+broken.astype('<f8').tobytes())
    with pytest.raises(ValueError, match='beyond a root permutation'):
        read_gdv_tda_checkpoint(checkpoint, tmp_path/'bad-vectors', gdv_executable='gdv')


def test_fast_assignment_matches_existing_apoc_exact_assignment():
    from matrix_apoc.pmm import assign_pmm_roots
    from matrix_apoc.state import _maximum_overlap_assignment
    rng = np.random.default_rng(92)
    for score in [np.eye(8), np.ones((3, 3)), np.array([[.8, .7], [.9, .1]])]+[rng.random((8, 8)) for _ in range(20)]:
        expected = np.array([j for _, j in sorted(_maximum_overlap_assignment(score))])
        np.testing.assert_array_equal(assign_pmm_roots(score), expected)


def test_block_tda_fingerprints_match_existing_apoc_full_mo_contraction():
    from matrix_apoc.pmm import tda_transition_overlaps
    from matrix_apoc.transition_tracking import configuration_transition_overlaps
    rng = np.random.default_rng(128)
    o = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    v = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    left = rng.normal(size=(3, 2, 3)); left /= np.linalg.norm(left, axis=(1, 2))[:, None, None]
    right = np.einsum('ij,ria,ab->rjb', o, left, v)[[1, 2, 0]]
    a = np.zeros((3, 5, 5)); b = a.copy(); a[:, :2, 2:] = left; b[:, :2, 2:] = right
    cross = np.zeros((5, 5)); cross[:2, :2] = o; cross[2:, 2:] = v
    expected = configuration_transition_overlaps(a, b, cross)
    np.testing.assert_allclose(tda_transition_overlaps(left, right, o, v), expected, atol=1e-14, rtol=0)


def test_isolated_reference_centroid_is_evaluated_independently_and_reclustering_reuses_values():
    from matrix_cypher import anchor_cached_electronic_values
    ref = reference()
    bare = ElectronicPMMReference(ref.coordinates_bohr, np.empty(0), np.empty((0, 3)),
        np.zeros(2), ref.excitation_energies_hartree, ref.atomic_root_operators)
    points = np.broadcast_to(ref.reference_point_coordinates_bohr, (6, 2, 3)).copy()
    points[:, 0, 0] += np.linspace(-.2, .4, 6)
    evaluated = evaluate_pmm_ensemble(bare, points, ref.point_charges_electron)
    energies = evaluated['excitation_energies_hartree']
    old_local = evaluate_pmm_ensemble(ref, points, ref.point_charges_electron)['excitation_energies_hartree']
    assert np.max(abs((energies-energies[1])-(old_local-old_local[1]))) > 1e-8
    lab2 = np.array([0, 0, 0, 1, 1, 1]); rep2 = np.array([1, 4])
    anchors = energies[rep2]+[.01, -.02]
    out = anchor_cached_electronic_values(energies, lab2, rep2, anchors)
    assert np.max(abs(out['centroid_pmm_values']-anchors)) > .005
    np.testing.assert_array_equal(out['fluctuations'][rep2], 0)
    np.testing.assert_array_equal(out['values'][rep2], anchors)
    np.testing.assert_allclose(out['corrected_mean'], energies.mean(axis=0)+[.01, -.02])
    # Three clusters consume exactly the same absolute values; no PMM call.
    lab3 = np.array([0, 0, 1, 1, 2, 2]); rep3 = np.array([0, 2, 5])
    regrouped = anchor_cached_electronic_values(energies, lab3, rep3, energies[rep3])
    np.testing.assert_allclose(regrouped['corrected_mean'], energies.mean(axis=0))
    np.testing.assert_allclose(out['cluster_standard_deviations'][0], energies[:3].std(axis=0))
    with pytest.raises(ValueError, match='normalized'):
        anchor_cached_electronic_values(energies, lab2, rep2, anchors, weights=np.ones(6))
