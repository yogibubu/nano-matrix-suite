"""Phase-coherent projection and preservation of the archived kinetic metric."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.sparse import csc_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from run_sparse_cascade import projected_rates
from prepare_cascade_case import load_field
from replay_verified_cascade import propagate
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM


def test_sparse_projection_keeps_complex_hermitian_phase():
    rng=np.random.default_rng(17)
    raw=rng.normal(size=(6,4,4))+1j*rng.normal(size=(6,4,4))
    mu=(raw+raw.conj().transpose(0,2,1))/2
    columns,_=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
    energies=np.array([0.,100.,210.,330.])
    # Stored native moment(i,j) is <j|mu|i>.
    cache={(i,j):np.stack((mu[:,j,i],np.zeros(6),np.zeros(6))) for i in range(4) for j in range(i,4)}
    lower,rates=projected_rates(3,csc_matrix(columns),energies,cache,np.ones((4,4),bool))
    exact=np.stack([columns.conj().T@m@columns for m in mu])[:,lower,3].T
    expected=EINSTEIN_PER_CM3_AU2*(energies[3]-energies[lower])[None,:]**3*np.sum(abs(exact.reshape(-1,2,3))**2,axis=2).T
    np.testing.assert_allclose(rates,expected,rtol=1e-12,atol=1e-14)


def test_unknown_allowed_pair_prevents_complete_column():
    finite=np.ones((3,3),bool);finite[0,2]=False
    with pytest.raises(ValueError,match='Incomplete downward'):
        projected_rates(2,csc_matrix(np.eye(3)),np.array([0.,1.,2.]),{},finite)


def test_field_loader_keeps_both_metric_derivatives(tmp_path):
    n=2;g1=np.full((n,)*3,.3);g2=np.full((n,)*4,.7)
    np.savez(tmp_path/'field.npz',frequencies_cm=np.array([100.,200.]),
        cubic_cm=np.zeros((n,)*3),semidiagonal_quartic_cm=np.zeros((n,)*4),
        metric_first_cm=g1,metric_second_cm=g2)
    field=load_field(tmp_path);scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    np.testing.assert_array_equal(field.metric_first_sonic,g1/scale)
    np.testing.assert_array_equal(field.metric_second_sonic,g2/scale)


def test_known_zero_orders_can_be_omitted_only_with_coverage():
    lower,rates=projected_rates(2,csc_matrix(np.eye(3)),np.array([0.,1.,2.]),{},np.ones((3,3),bool))
    np.testing.assert_array_equal(lower,[0,1]);np.testing.assert_array_equal(rates,np.zeros((2,2)))


def test_dark_terminal_energy_is_distinct_from_unacquired_frontier():
    energies=np.array([0.,1.,2.]);initial=np.array([0.,0.,1.]);edges=np.arange(4.)
    known={2:(np.array([1]),np.array([[1.],[2.]])),1:(np.array([0]),np.zeros((2,1)))}
    dark=propagate(energies,initial,known,edges)
    unknown=propagate(energies,initial,{2:known[2]},edges)
    np.testing.assert_array_equal(dark['frontier'],np.zeros((2,3)))
    np.testing.assert_array_equal(unknown['frontier'][:,1],np.ones(2))
    assert all(r['known_terminal_energy_cm']==1. for r in dark['summary'])
    assert all(r['energy_conservation_error_cm']==0. for r in dark['summary'])


def test_stage_pair_cap_does_not_starve_high_priority_large_column():
    from cascade_acquisition_budget import select_source, budgeted_pairs
    # The costly source has the larger frontier-per-pair priority, but does
    # not fit in one stage. Former all-or-nothing eligibility skipped it.
    frontier = np.array([.15, 1e-8, .001])
    counts = np.array([971509, 1, 0])
    assert select_source(frontier, {2: None}, counts, 600000) == (0, 971509)
    first = budgeted_pairs(list(range(971509)), 600000)
    assert len(first) == 600000
    counts[0] -= len(first)
    assert select_source(frontier, {2: None}, counts, 600000) == (0, 371509)
    assert select_source(frontier, {}, counts, 0) == (2, 0)
    assert select_source(frontier, {2: None}, counts, 0) is None


def test_scheduling_frontier_matches_full_replay_with_dark_and_unknown_rows():
    from cascade_frontier_only import FrontierOnlyPropagation
    energies = np.array([0., 1., 2., 2., 4.])
    initial = np.array([0., 0., 0., .1, .9])
    edges = np.arange(6.)
    known = {4: (np.array([0, 1, 2, 3]),
                 np.array([[1., 2., 3., 4.], [4., 3., 2., 1.]])),
             1: (np.array([0]), np.zeros((2, 1)))}
    engine = FrontierOnlyPropagation(energies, initial, known)
    for source in [None, 2, 3]:
        if source is not None:
            row = (np.array([0, 1]), np.array([[3., 1.], [1., 3.]]))
            known[source] = row
            engine.add(source, *row)
        frontier, visits = engine.propagate()
        full = propagate(energies, initial, known, edges)
        np.testing.assert_array_equal(frontier, full['frontier'])
        np.testing.assert_array_equal(visits, full['visits'])
