import numpy as np
from matrix_pdvci.targeted_orders import target_problem_orders
from matrix_pdvci.targeted import target_problem
from matrix_pdvci.selection import DressedSelectionSettings
from matrix_pdvci.effective import canonical_wavefunction_orders


def test_second_order_matches_existing_targeted_canonical_wave():
    rng=np.random.default_rng(42);h=np.diag([0.,2.,12.,18.,26.]).astype(complex)
    v=rng.normal(size=(5,5))+1j*rng.normal(size=(5,5));h+=(v+v.conj().T)*.08
    P=np.array([0,1,2]);Q=np.array([3,4]);s=DressedSelectionSettings(roots=1,workers=1)
    old,_=target_problem(h,(),P,Q,[(1,)]*5,s)
    new,_=target_problem_orders(h,P,Q,[(1,)]*5,s,maximum_order=2)
    np.testing.assert_allclose(new['energies_cm'],old[0],atol=1e-12)
    reference=canonical_wavefunction_orders(old[2],5,old[1])
    phase=np.vdot(reference[0][:,0],new['wavefunction_orders'][0][:,0]);phase/=abs(phase)
    for a,b in zip(reference,new['wavefunction_orders']):np.testing.assert_allclose(b,a*phase,atol=1e-12)


def test_finite_order_converges_source_residual_without_external_diagonalization(monkeypatch):
    rng=np.random.default_rng(7);h=np.diag([0.,8.,15.,24.,33.,49.]).astype(complex)
    v=rng.normal(size=(6,6))+1j*rng.normal(size=(6,6));h+=(v+v.conj().T)*.2
    exact=np.linalg.eigvalsh(h)[0];P=np.array([0,1]);Q=np.arange(2,6);settings=DressedSelectionSettings(roots=1,workers=1)
    original=np.linalg.eigh
    def checked(a,*args,**kwargs):
        assert len(a)<=len(P),'An external eigensystem was constructed'
        return original(a,*args,**kwargs)
    monkeypatch.setattr(np.linalg,'eigh',checked)
    a,_=target_problem_orders(h,P,Q,[(1,)]*6,settings,maximum_order=2)
    b,_=target_problem_orders(h,P,Q,[(1,)]*6,settings,maximum_order=6)
    assert b['source_eigen_residual_cm'].max()<a['source_eigen_residual_cm'].max()*1e-3
    assert abs(b['energies_cm'][0]-exact)<1e-9


def test_higher_order_rectangular_properties_converge_with_the_same_waves():
    from matrix_pdvci.effective import _graded_transition_contraction
    rng=np.random.default_rng(31);v=rng.normal(size=(5,5))+1j*rng.normal(size=(5,5))
    h=np.diag([0.,3.,16.,28.,41.])+.08*(v+v.conj().T)
    z=rng.normal(size=(5,5))+1j*rng.normal(size=(5,5));mu=z+z.conj().T
    exact,c=np.linalg.eigh(h);result,_=target_problem_orders(h,np.array([0,1]),np.array([2,3,4]),[(1,)]*5,DressedSelectionSettings(roots=2),maximum_order=6)
    orders=result['wavefunction_orders'];operator_orders=(mu,)+(np.zeros_like(mu),)*6
    moment=sum(_graded_transition_contraction(operator_orders,orders,orders))
    np.testing.assert_allclose(abs(moment[0,1]),abs(c[:,0].conj()@mu@c[:,1]),atol=1e-9)
    assert result['normalization_defect']<1e-10
