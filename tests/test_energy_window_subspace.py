"""Energy-space checks must detect omitted mixing and insufficient root rank."""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

spec = importlib.util.spec_from_file_location('energy_space_audit',
    Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks/audit_energy_window_subspace.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_window_matching_uses_eigenvectors_and_reports_remote_mixing():
    h = np.array([[1., .5, .2], [.5, 100., .3], [.2, .3, 2.]])
    energies, vectors = eigh(h)
    targets = energies < 3.
    reduced = audit.compare_block(h, vectors, energies, np.array([True, False, True]), targets)
    assert reduced['complete']
    assert reduced['maximum_energy_error_cm'] > 1e-4
    assert reduced['maximum_omitted_full_root_weight'] > 1e-6
    full = audit.compare_block(h, vectors, energies, np.ones(3, bool), targets)
    assert full['maximum_energy_error_cm'] < 1e-12
    assert full['minimum_matched_overlap'] > 1-1e-12
    assert full['maximum_omitted_full_root_weight'] < 1e-12


def test_insufficient_space_is_not_reported_as_converged():
    result = audit.compare_block(np.diag([1., 2.]), np.eye(2), np.array([1., 2.]),
                                 np.array([True, False]), np.array([True, True]))
    assert not result['complete']


def test_residual_enlargement_admits_a_far_strong_partner():
    h = np.array([[1., 5., .2], [5., 100., .3], [.2, .3, 2.]])
    exact, _ = eigh(h)
    result = audit.residual_selected_roots(h, np.array([True, False, True]), 2,
                                         tolerance_cm=1e-10, batch_size=1)
    assert result['converged']
    assert len(result['indices']) == 3
    assert result['history'][0]['maximum_residual_cm'] > 1.
    np.testing.assert_allclose(result['energies'], exact[:2], atol=1e-12)


def test_reference_inventory_includes_implicit_ground_and_unmixed_states():
    reference=dict(states=np.arange(4)[:,None],block_count=1,
        indices_0=np.array([1,2]),h_0=np.diag([1.,2.]),c_0=np.eye(2),
        deperturbed_cm=np.arange(4.),energies_cm=np.arange(4.))
    blocks=list(audit.reference_blocks(reference,0.))
    np.testing.assert_array_equal(np.sort(np.concatenate([b[1] for b in blocks])),np.arange(4))
    assert sorted(len(b[1]) for b in blocks)==[1,1,2]



def test_anharmonic_roots_outside_harmonic_padding_get_nonempty_seeds():
    h=np.diag([100.,10.,20.])
    np.testing.assert_array_equal(audit.seed_target_roots(h,np.zeros(3,bool),2),[False,True,True])
    # Keep the user-provided harmonic seed, including when it is insufficient.
    np.testing.assert_array_equal(audit.seed_target_roots(h,np.array([True,False,False]),2),[True,True,True])
    singleton=audit.seed_target_roots(np.array([[12000.]]),np.array([False]),1)
    np.testing.assert_array_equal(singleton,[True])


def test_saved_reference_support_recovers_a_disconnected_low_target():
    h=np.array([[10.,0.,0.],[0.,20.,19.],[0.,19.,20.]])
    values,vectors=eigh(h)
    initial=audit.seed_target_roots(h,np.zeros(3,bool),1)
    missed=audit.residual_selected_roots(h,initial,1,tolerance_cm=1e-10)
    assert missed['converged'] and missed['energies'][0]==10.
    seeded=audit.seed_reference_support(initial,vectors,np.array([True,False,False]))
    result=audit.residual_selected_roots(h,seeded,1,tolerance_cm=1e-10)
    assert result['converged']
    np.testing.assert_allclose(result['energies'],values[:1],atol=1e-12)
