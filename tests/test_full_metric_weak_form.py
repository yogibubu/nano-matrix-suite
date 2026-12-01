"""Independent quadrature/coordinate/density and coupled-rotor checks."""
from itertools import product
import numpy as np
import pytest
from scipy.special import roots_legendre
from matrix_trinity.full_metric_weak_form import (ContractedQuadratureBlock,
    RovibPointField, ContractedProductRule, FullMetricWeakForm, ContractedRovibStates,
    sample_contracted_product_indices)
from matrix_rovib import coupled_contracted_rovibrational_lines


def block(n=28, levels=3):
    x, w = roots_legendre(n); x = 2*x; w = 2*w
    k = np.arange(1,levels+1)*np.pi/4
    b = np.sqrt(w[:,None]/2)*np.sin((x[:,None]+2)*k)
    d = np.sqrt(w[:,None]/2)*np.cos((x[:,None]+2)*k)*k
    return ContractedQuadratureBlock(x[:,None],b,d[:,None,:])


def field(q, *, dipole=True):
    n = q.shape[1]; l = np.broadcast_to(np.eye(n+3),(len(q),n+3,n+3)).copy()
    l[:,n:,n:] = np.diag([.7,.9,1.2])
    for i in range(n):
        l[:,i,i] = np.sqrt(1+.1*q[:,i]**2)
        l[:,n,i] = .08*np.sin(q[:,i])
    g = l@l.swapaxes(1,2)
    ell = -.1*q/(1+.1*q*q)
    return RovibPointField(g,ell,np.sum(q*q,axis=1),
        np.column_stack((q[:,0],q[:,-1]**2,np.ones(len(q)))) if dipole else None,
        'test-frame','independent nonpolynomial synthetic metric')


def model():
    blocks = (block(),block(levels=2)); rows = np.array(list(product(range(3),range(2))))
    rule = ContractedProductRule(blocks,rows,field,coordinate_id='test-frame',batch_size=103)
    return rule,FullMetricWeakForm(rule)


def test_weak_form_against_independent_full_kronecker_quadrature():
    rule, operator = model(); a,b = rule.blocks
    coords = np.array(list(product(a.coordinates[:,0],b.coordinates[:,0])))
    values = np.kron(a.values,b.values)
    derivatives = np.stack((np.kron(a.derivatives[:,0],b.values),np.kron(a.values,b.derivatives[:,0])),axis=1)
    f = field(coords); p = -1j*(derivatives-.5*f.log_density_gradient[:,:,None]*values[:,None,:])
    h = values.T@(f.potential_cm[:,None]*values)
    for i in range(2):
        for j in range(2): h = h+.5*p[:,i].conj().T@(f.metric_cm[:,i,j,None]*p[:,j])
    actual = operator.project()
    np.testing.assert_allclose(actual['hamiltonian_cm'],h,atol=2e-13)
    np.testing.assert_allclose(actual['overlap'],np.eye(6),atol=3e-14)
    for axis in range(3):
        c = np.zeros((6,6),complex)
        for i in range(2):
            term = values.T@(f.metric_cm[:,2+axis,i,None]*p[:,i])
            c += (term+term.conj().T)/2
        np.testing.assert_allclose(actual['coriolis_cm'][axis],c,atol=1e-14)
    x = np.random.default_rng(1).normal(size=(6,3))+1j*np.random.default_rng(2).normal(size=(6,3))
    np.testing.assert_allclose(operator.hamiltonian_operator()@x,h@x,atol=2e-13)
    assert np.linalg.eigvalsh(h).min()>0


def test_common_complex_contraction_and_matrix_free_roots():
    _,o = model(); m = o.project(); rng=np.random.default_rng(3)
    u,_ = np.linalg.qr(rng.normal(size=(6,3))+1j*rng.normal(size=(6,3)))
    contracted = o.project(transform=u)
    for key in ('hamiltonian_cm','overlap','coriolis_cm','rotational_cm','dipole_debye'):
        np.testing.assert_allclose(contracted[key],u.conj().T@m[key]@u,atol=2e-13)
    a=o.solve(3); b=o.solve(3,iterative=True)
    np.testing.assert_allclose(a.energies_cm,b.energies_cm,atol=1e-10)
    assert max(a.diagnostics['eigen_residuals_cm'])<1e-10


def test_density_term_is_not_silently_discarded():
    rule,o=model()
    def wrong(q):
        f=field(q)
        return RovibPointField(f.metric_cm,np.zeros_like(q),f.potential_cm,f.dipole_debye,f.coordinate_id,f.provenance)
    other=FullMetricWeakForm(ContractedProductRule(rule.blocks,rule.configurations,wrong,coordinate_id='test-frame'))
    assert np.max(abs(o.project()['hamiltonian_cm']-other.project()['hamiltonian_cm']))>.01


def test_nonlinear_coordinate_covariance_against_analytic_box_energies():
    # x=q+.08q^3. The flat-q wavefunction is sqrt(dx/dq)*phi(x).
    q,w=roots_legendre(64);x=q+.08*q**3;j=1+.24*q*q;jp=.48*q
    half=1.08;k=np.arange(1,5)*np.pi/(2*half)
    phi=np.sin((x[:,None]+half)*k)/np.sqrt(half)
    dphi=np.cos((x[:,None]+half)*k)*k/np.sqrt(half)
    b=np.sqrt(w*j)[:,None]*phi
    db=np.sqrt(w)[:,None]*(.5*jp[:,None]/np.sqrt(j)[:,None]*phi+j[:,None]**1.5*dphi)
    block_=ContractedQuadratureBlock(q[:,None],b,db[:,None,:])
    def curved(points):
        jac=1+.24*points[:,0]**2;g=np.broadcast_to(np.eye(4),(len(points),4,4)).copy()
        g[:,0,0]=1/jac**2
        return RovibPointField(g,(.48*points[:,0]/jac)[:,None],np.zeros(len(points)),None,'box','exact nonlinear pullback')
    o=FullMetricWeakForm(ContractedProductRule((block_,),np.arange(4)[:,None],curved,coordinate_id='box'))
    np.testing.assert_allclose(o.project()['hamiltonian_cm'],np.diag(k*k/2),atol=2e-12)


def test_nonzero_reference_residual_preserves_all_projected_operators():
    rule,plain=model();h0=np.eye(rule.size)
    def ref(q):
        f=field(q)
        g=np.broadcast_to(np.eye(q.shape[1]+3),f.metric_cm.shape).copy()
        return RovibPointField(g,np.zeros_like(q),np.zeros(len(q)),np.ones((len(q),3)),f.coordinate_id,'reference')
    # Supply the independently integrated reference matrix in the same rule.
    ref_rule=ContractedProductRule(rule.blocks,rule.configurations,ref,coordinate_id='test-frame')
    h0=FullMetricWeakForm(ref_rule).project()['hamiltonian_cm']
    cv=FullMetricWeakForm(ContractedProductRule(rule.blocks,rule.configurations,field,coordinate_id='test-frame'),
        reference_hamiltonian=h0,reference_field=ref)
    for name,value in plain.project().items():
        np.testing.assert_allclose(cv.project()[name],value,atol=3e-13)


def test_product_derivatives_are_valid_at_function_nodes():
    # Cardinal table contains exact zeros; a derivative/value ratio is invalid.
    b=ContractedQuadratureBlock(np.array([[0.],[1.]]),np.eye(2),np.array([[[-1.,1.]],[[-1.,1.]]]))
    rows=np.array(list(product(range(2),repeat=2)))
    rule=ContractedProductRule((b,b),rows,field,coordinate_id='test-frame')
    values,derivatives,_,_=next(rule.batches())
    assert np.all(np.isfinite(derivatives))
    np.testing.assert_array_equal(values,np.eye(4))
    np.testing.assert_array_equal(derivatives[:,0],np.kron(b.derivatives[:,0],np.eye(2)))


def test_joint_sampler_includes_derivative_support_at_nodal_zeros():
    b=ContractedQuadratureBlock(np.array([[0.],[1.]]),np.eye(2),np.array([[[-1.,1.]],[[-1.,1.]]]))
    ids,p=sample_contracted_product_indices((b,b),np.array([[0,0]]),sample_power=10,seed=7,uniform_fraction=.2)
    assert len(np.unique(ids,axis=0))==4
    np.testing.assert_allclose(p,np.where(np.all(ids==0,axis=1),.85,.05),rtol=0,atol=2e-16)
    # Nesting permits repeated work to be resumed on the same field samples.
    small,sp=sample_contracted_product_indices((b,b),np.array([[0,0]]),sample_power=8,seed=7,uniform_fraction=.2)
    np.testing.assert_array_equal(small,ids[:len(small)])
    np.testing.assert_array_equal(sp,p[:len(small)])


def test_exact_control_variate_and_known_overlap():
    b=block(); rows=np.arange(3)[:,None]
    def reference(q):
        g=np.broadcast_to(np.eye(4),(len(q),4,4)).copy()
        return RovibPointField(g,np.zeros_like(q),np.zeros(len(q)),None,'test-frame','constant metric')
    h=np.diag(.5*(np.arange(1,4)*np.pi/4)**2)
    # Subsample an uneven rule: residual is exactly zero, so H and overlap
    # must still equal the known analytic reference, without stochastic noise.
    ids=np.array([[1],[5],[12],[19]])
    rule=ContractedProductRule((b,),rows,reference,coordinate_id='test-frame',indices=ids,probabilities=np.full(4,1/28))
    o=FullMetricWeakForm(rule,reference_hamiltonian=h,reference_field=reference)
    m=o.project()
    np.testing.assert_allclose(m['hamiltonian_cm'],h,atol=1e-14)
    np.testing.assert_array_equal(o.overlap(),np.eye(3))
    np.testing.assert_allclose(o.hamiltonian_operator()@np.eye(3),h,atol=1e-14)
    assert o.diagnostics['sampled_overlap_max_error']>.01


def test_six_mode_sampled_operator_does_not_enumerate_the_product_grid():
    blocks=(block(levels=2),)*6
    rows=np.array([(0,)*6]+[tuple(int(i==k) for i in range(6)) for k in range(6)])
    ids,p=sample_contracted_product_indices(blocks,rows,sample_power=10,seed=9)
    def constant(q):
        return RovibPointField(np.broadcast_to(np.eye(9),(len(q),9,9)),np.zeros_like(q),
            np.zeros(len(q)),None,'six','six-dimensional exact separable box')
    energy=.5*(np.arange(1,3)*np.pi/4)**2
    h=np.diag(np.sum(energy[rows],axis=1))
    rule=ContractedProductRule(blocks,rows,constant,coordinate_id='six',indices=ids,probabilities=p)
    op=FullMetricWeakForm(rule,reference_hamiltonian=h,reference_field=constant)
    result=op.solve(7)
    assert rule.diagnostics['full_tensor_points']==28**6
    assert rule.points==1024
    np.testing.assert_allclose(result.energies_cm,[0]+[energy[1]-energy[0]]*6,atol=2e-13)


def test_generalized_overlap_is_used_without_control_variate():
    rule,_=model(); ids=np.column_stack(np.unravel_index(np.arange(0,28**2,3),(28,28)))
    sampled=ContractedProductRule(rule.blocks,rule.configurations,field,coordinate_id='test-frame',
        indices=ids,probabilities=np.full(len(ids),1/28**2))
    o=FullMetricWeakForm(sampled); states=o.solve(3)
    np.testing.assert_allclose(states.coefficients.conj().T@o.overlap()@states.coefficients,np.eye(3),atol=1e-12)


@pytest.mark.parametrize('failure',['negative','frame','electronic','missing_reference','memory','points'])
def test_qualification_and_resource_gates(failure):
    b=block(); rows=np.arange(3)[:,None]
    def bad(q):
        f=field(q); g=f.metric_cm.copy()
        if failure=='negative': g[:,0,0]=-1
        return RovibPointField(g,f.log_density_gradient,f.potential_cm,f.dipole_debye,
            'wrong' if failure=='frame' else f.coordinate_id,f.provenance,1 if failure=='electronic' else 0)
    with pytest.raises((ValueError,MemoryError)):
        rule=ContractedProductRule((b,),rows,bad,coordinate_id='test-frame',
            maximum_workspace_bytes=1 if failure=='memory' else 1024**3,
            maximum_points=1 if failure=='points' else 100)
        FullMetricWeakForm(rule,reference_hamiltonian=np.eye(3) if failure=='missing_reference' else None)


def test_coupled_lines_are_invariant_under_vibrational_phases():
    _,o=model(); states=o.solve(5)
    a=coupled_contracted_rovibrational_lines(states,0,1)
    phase=np.exp(1j*np.arange(5)*.37)
    def rotate(m):return phase.conj()[:,None]*m*phase[None,:]
    other=ContractedRovibStates(states.energies_cm,states.coefficients*phase,
        rotate(states.coriolis_cm),rotate(states.rotational_cm),rotate(states.dipole_debye),
        states.coordinate_id,states.provenance,states.diagnostics)
    b=coupled_contracted_rovibrational_lines(other,0,1)
    np.testing.assert_allclose(abs(a.amplitudes_debye)**2,abs(b.amplitudes_debye)**2,atol=2e-13)
    np.testing.assert_allclose(a.upper_energies_cm,b.upper_energies_cm,atol=1e-12)


def test_absent_dipole_is_not_fabricated():
    b=block(); rows=np.arange(3)[:,None]
    o=FullMetricWeakForm(ContractedProductRule((b,),rows,lambda q:field(q,dipole=False),coordinate_id='test-frame'))
    states=o.solve(3)
    assert states.dipole_debye is None
    with pytest.raises(ValueError,match='dipole'):coupled_contracted_rovibrational_lines(states,0,1)


def test_signed_coupled_amplitude_has_the_uncoupled_parent_phase():
    e=np.array([0.,800.]);c=np.zeros((3,2,2));r=np.einsum('ab,ij->abij',np.diag([.4,.6,.9]),np.eye(2))
    dip=np.array([[[.2,.3],[.3,.1]],[[.1,-.4],[-.4,.2]],[[.0,.5],[.5,.0]]])
    states=ContractedRovibStates(e,np.eye(2),c,r,dip,'uncoupled','analytic parent limit',{})
    result=coupled_contracted_rovibrational_lines(states,0,1)
    np.testing.assert_allclose(result.amplitudes_debye[0,3:6],result.reference_amplitudes_debye[0,3:6],atol=2e-15)
