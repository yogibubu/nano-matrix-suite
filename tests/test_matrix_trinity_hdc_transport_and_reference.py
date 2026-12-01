from itertools import permutations

import numpy as np
import pytest
from scipy.linalg import eigh

from matrix_trinity import (
    SAMVPT2Field, sam_hdc_polynomial_energy, initialize_hdc_branches,
    transport_hdc_branches, transport_hdc_operator,
    audit_hdc_wavefunctions, refine_hdc_wavefunctions,
)


def test_compiled_anchor_sums_match_ordered_python_operators_with_interference():
    from matrix_trinity.curvilinear_vpt2 import (_canonical_cubic_terms,_canonical_quartic_terms,
                                               _compiled_operator_couplings)
    from matrix_vpt2_vci.hdcpt2 import _hybrid_cubic_term
    rng = np.random.default_rng(87)
    w = np.array([400.,713.,1070.])
    c = rng.normal(size=(3,)*3)
    c = sum(c.transpose(p) for p in permutations(range(3)))/6
    q = rng.normal(size=(3,)*4)
    q = sum(q.transpose(p) for p in permutations(range(4)))/24
    g1 = rng.normal(size=(3,)*3)*.2
    g1 = (g1+g1.swapaxes(0,1))/2
    g2 = rng.normal(size=(3,)*4)*.1
    g2 = (g2+g2.swapaxes(0,1))/2
    g2 = (g2+g2.swapaxes(2,3))/2
    f = SAMVPT2Field(w,c,q,g1,g2,constant_shift_cm=.37)
    m = sam_hdc_polynomial_energy(f)
    tc = _canonical_cubic_terms(c,g1,0.)
    tq = _canonical_quartic_terms(q,g2)
    anchors = [(0,0,0),(1,0,0),(0,1,0),(0,0,1),(2,0,0),(0,2,0),(0,0,2),(1,1,0),(1,0,1),(0,1,1)]
    values = []
    for state in anchors:
        value = (np.array(state)+.5)@w+.37+_compiled_operator_couplings(state,tq).get(state,0.).real
        for other,coupling in _compiled_operator_couplings(state,tc).items():
            if other != state:
                value += _hybrid_cubic_term(abs(coupling),float((np.array(state)-other)@w),1.,5e5)
        values.append(value)
    np.testing.assert_allclose(m.energies(np.array(anchors)),values,atol=2e-10,rtol=0.)


def test_branch_transport_crossing_random_phases_and_permutations():
    rng = np.random.default_rng(40)
    operator = np.array([[1.,.4j],[-.4j,2.]])
    e,u = eigh([[-3.,.4],[.4,3.]])
    previous = initialize_hdc_branches(e,u)
    for d in np.linspace(-3,3,31)[1:]:
        h = np.array([[d,.4],[.4,-d]])
        e,u = eigh(h)
        order = rng.permutation(2)
        e = e[order]
        u = u[:,order]*np.exp(1j*rng.uniform(-np.pi,np.pi,2))
        current = transport_hdc_branches(previous,e,u)
        np.testing.assert_allclose(current.vectors@current.energy_matrix_cm@current.vectors.conj().T,h,atol=2e-14)
        bare = u.conj().T@operator@u
        transported = transport_hdc_operator(np.stack([bare,2j*bare],axis=-1),current)
        np.testing.assert_allclose(transported[:,:,0],current.vectors.conj().T@operator@current.vectors,atol=2e-14)
        np.testing.assert_allclose(transported[:,:,1],2j*transported[:,:,0],atol=2e-14)
        assert current.diagnostics['energy_coefficients_modified'] is False
        previous = current


def test_collective_transport_retains_offdiagonal_energy_and_rejects_missing_space():
    previous = initialize_hdc_branches([0.,1.],np.eye(2))
    angle = np.pi/4
    u = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    current = transport_hdc_branches(previous,[0.,1.],u)
    assert len(current.blocks) == 1
    assert abs(current.energy_matrix_cm[0,1]) > .49
    np.testing.assert_allclose(np.linalg.eigvalsh(current.energy_matrix_cm),[0.,1.],atol=1e-15)
    with pytest.raises(ValueError,match='unresolved'):
        transport_hdc_branches(initialize_hdc_branches([0.,1.],np.eye(3)[:,:2]),
                               [0.,1.],np.eye(3)[:,1:])
    with pytest.raises(ValueError,match='overlap'):
        transport_hdc_branches(previous,[0.,1.],u,basis_overlap=2*np.eye(2))


def test_ritz_residual_control_preserves_energy_prescription_and_improves_moments():
    h = np.array([[0.,.7,.1],[.7,1.,.2],[.1,.2,5.]])
    _,ref = eigh(h)
    initial = np.eye(3)[:,:2]
    op = np.diag([0.,1.,2.])
    before = audit_hdc_wavefunctions(h,initial,ref,operators=(op,))
    r = refine_hdc_wavefunctions(h,initial,np.array([.1,1.2]),maximum_subspace=3)
    after = audit_hdc_wavefunctions(h,r['vectors'],ref,operators=(op,))
    assert r['converged']
    np.testing.assert_array_equal(r['energies_cm'],[.1,1.2])
    assert min(after['squared_overlaps']) > 1-1e-12
    assert after['property_comparisons'][0]['maximum_amplitude_error'] < 1e-12
    assert max(before['physical_residual_norms_cm']) > .5
    stopped = refine_hdc_wavefunctions(h,initial,np.array([.1,1.2]),maximum_iterations=1)
    assert not stopped['converged']
