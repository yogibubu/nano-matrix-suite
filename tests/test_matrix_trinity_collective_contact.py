"""Numerical identities of the proposed closure; not a physical accuracy claim."""
import numpy as np
import pytest
from scipy.linalg import block_diag, solve_sylvester

from matrix_trinity.collective_contact import collective_contact_graph
from matrix_trinity.collective_subspaces import CollectiveSubspaceFrame


def unitary(rng, n):
    q, r = np.linalg.qr(rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n)))
    return q @ np.diag(np.diag(r).conj()/np.abs(np.diag(r)))


def data():
    a = np.diag([-1., 2.])
    d = np.array([[-2., .1j, .2], [-.1j, .3, .1], [.2, .1, 3.]])
    b = np.array([[.12+.03j, .04], [.03j, -.15], [.09, .08j]])
    return a, d, b


@pytest.mark.parametrize("gap", [-8., -1., 0., 1., 8.])
def test_independent_scalar_formula(gap):
    b = .7+.2j
    result = collective_contact_graph([[0]], [[gap]], [[b]])
    k = gap**2 + 4*abs(b)**2
    expected = -b * (gap/k + 8*abs(b)**2/k**1.5)
    np.testing.assert_allclose(result.graph, [[expected]], atol=2e-14)
    np.testing.assert_allclose(result.unitary.conj().T@result.unitary, np.eye(2), atol=2e-14)


def test_complex_covariance_and_property_closure():
    a,d,b=data(); rng=np.random.default_rng(20261021)
    p,q=unitary(rng,2),unitary(rng,3); rotation=block_diag(p,q)
    first=collective_contact_graph(a,d,b)
    second=collective_contact_graph(p.conj().T@a@p,q.conj().T@d@q,q.conj().T@b@p)
    np.testing.assert_allclose(second.graph,q.conj().T@first.graph@p,atol=2e-12)
    np.testing.assert_allclose(second.unitary,rotation.conj().T@first.unitary@rotation,atol=2e-12)
    op=rng.normal(size=(5,5))+1j*rng.normal(size=(5,5)); op=op+op.conj().T
    transformed=first.transform_property(op)
    np.testing.assert_allclose(transformed,transformed.conj().T,atol=2e-13)
    np.testing.assert_allclose(np.sum(abs(transformed[:,0])**2),
        (first.unitary[:,0].conj()@op@op@first.unitary[:,0]).real,atol=2e-12)


def test_second_order_on_interleaved_spectrum():
    a,d,b=data()
    a1=np.array([[.1,.02j],[-.02j,-.05]])
    d1=np.diag([.05,-.04,.03]); b2=.07*b
    x1=solve_sylvester(d,-a,-b)
    x2=solve_sylvester(d,-a,-(b2+d1@x1-x1@a1))
    errors=[]
    for lam in [.04,.02,.01]:
        x=collective_contact_graph(a+lam*a1,d+lam*d1,lam*b+lam**2*b2).graph
        errors.append(np.linalg.norm(x-lam*x1-lam**2*x2))
    assert min(np.array(errors[:-1])/errors[1:]) > 7.5


def test_collective_exact_resonance_matches_negative_singular_subspace():
    a,d,b=data(); result=collective_contact_graph(np.zeros_like(a),np.zeros_like(d),b)
    left,_,right=np.linalg.svd(b,full_matrices=False)
    np.testing.assert_allclose(result.graph,-left@right,atol=2e-13)
    h=np.block([[np.zeros_like(a),b.conj().T],[b,np.zeros_like(d)]])
    levels,vectors=np.linalg.eigh(h)
    exact=vectors[:,:2]@vectors[:,:2].conj().T
    columns=result.unitary[:,:2]
    np.testing.assert_allclose(columns@columns.conj().T,exact,atol=2e-12)


def test_nondegenerate_endpoint_is_approach_independent():
    projectors=[]
    for direction in [np.array([[1.],[0.]]), np.array([[0.],[1.]]),np.array([[1j],[2.]])]:
        r=collective_contact_graph([[0]],np.diag([-1.,-2.]),1e-8*direction)
        c=r.unitary[:,:1]; projectors.append(c@c.conj().T)
        assert np.linalg.norm(r.graph) < 3e-8
    exact=np.diag([1.,0.,0.])
    for p in projectors:
        np.testing.assert_allclose(p,exact,atol=3e-8)
    zero=collective_contact_graph([[0]],np.diag([-1.,-2.]),np.zeros((2,1)))
    np.testing.assert_allclose(zero.unitary,np.eye(3),atol=1e-15)


def test_simultaneous_gap_crossings_have_second_difference_scaling():
    b=np.array([[.8,.3j],[.2,1.1]])
    def value(t):
        r=collective_contact_graph(np.diag([t,-t]),np.diag([-t,t]),b)
        return r.unitary
    center=value(0.)
    errors=[np.linalg.norm(value(h)+value(-h)-2*center) for h in [.002,.001]]
    assert 3.9 < errors[0]/errors[1] < 4.1


def test_residual_identity_and_energy_unit_invariance():
    a,d,b=data(); result=collective_contact_graph(a,d,b)
    h=np.block([[a,b.conj().T],[b,d]])
    rotated=result.unitary.conj().T@h@result.unitary
    np.testing.assert_allclose(np.linalg.norm(rotated[2:,:2],2),
        result.diagnostics['hamiltonian_defect_spectral'],rtol=3e-13)
    for scale in [1e-9,1e9]:
        shifted=collective_contact_graph(scale*(a+7*np.eye(2)),
            scale*(d+7*np.eye(3)),scale*b)
        np.testing.assert_allclose(shifted.unitary,result.unitary,atol=3e-12)


def test_true_dark_degeneracy_and_budget_are_explicit_errors():
    with pytest.raises(FloatingPointError):
        collective_contact_graph([[0]],[[0]],[[0]])
    with pytest.raises(FloatingPointError):
        collective_contact_graph(np.zeros((2,2)),np.zeros((2,2)),np.diag([1.,0.]))
    with pytest.raises(MemoryError):
        collective_contact_graph([[0]],[[1]],[[.1]],maximum_workspace_bytes=1)


def test_atlas_reconstructs_same_frame_after_old_chart_singular():
    frame=CollectiveSubspaceFrame(np.array([[0.],[1.],[0.]]),'common')
    chart=frame.chart(preferred_rows=(0,))
    assert chart.changed_from_preferred
    np.testing.assert_allclose(chart.to_frame().columns,frame.columns,atol=1e-15)


def test_transport_density_and_cluster_strength_invariance():
    rng=np.random.default_rng(8); q=unitary(rng,4)
    initial=CollectiveSubspaceFrame(q[:,:2],'common')
    final=CollectiveSubspaceFrame(q[:,2:],'common')
    rotated=CollectiveSubspaceFrame(initial.columns@unitary(rng,2),'common')
    transport=rotated.align_to(initial)
    np.testing.assert_allclose(transport.frame.columns,initial.columns,atol=1e-13)
    rho=np.array([[.7,.1j],[-.1j,.3]])
    op=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
    rho_new=transport.transform_reduced_operator(rho)
    np.testing.assert_allclose(rotated.transition_strength(final,op,initial_density=rho),
        transport.frame.transition_strength(final,op,initial_density=rho_new),atol=2e-13)
