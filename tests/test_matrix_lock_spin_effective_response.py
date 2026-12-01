import numpy as np
import pytest

from matrix_rovib.spin_effective_response import (
    canonical_spin_response,effective_spin_dipole_response,SpinReductionGapError,
)
from matrix_rovib.spin_reduced_fit import (
    native_spin_parameter_matrices,NativeSpinReducedEvaluator,fit_native_spin_reduced,
)
from matrix_rovib.native_spin_effective import build_native_lam_spin_operator,reduce_native_spin_operator
from matrix_rovib.spin_effective_observables import native_spin_dipole_operators
from tests.test_matrix_lock_effective_spin_observables import setup


def algebra():
    h=np.diag([1.,1.,30.,30.]).astype(complex)
    c=np.array([[.2,.1j],[.03+.02j,.3]])
    h[2:,:2]=c;h[:2,2:]=c.conj().T
    rng=np.random.default_rng(54)
    raw=rng.normal(size=(3,4,4))+1j*rng.normal(size=(3,4,4))
    directions=.1*(raw+raw.conj().swapaxes(-1,-2))
    return h,directions


def test_sylvester_and_frechet_derivatives_at_internal_degeneracy():
    h,dh=algebra()
    response=canonical_spin_response(h,dh,retained_dimension=2,order=4)
    for k,direction in enumerate(dh):
        for step in (1e-4,5e-5):
            plus=canonical_spin_response(h+step*direction,np.zeros_like(dh),retained_dimension=2,order=4)
            minus=canonical_spin_response(h-step*direction,np.zeros_like(dh),retained_dimension=2,order=4)
            np.testing.assert_allclose(response.hamiltonian_derivatives[k],
                (plus.hamiltonian_MHz-minus.hamiltonian_MHz)/(2*step),atol=2e-9,rtol=1e-7)
            np.testing.assert_allclose(response.embedding_derivatives[k],
                (plus.embedding-minus.embedding)/(2*step),atol=2e-9,rtol=1e-6)
    w,dw=response.embedding,response.embedding_derivatives
    np.testing.assert_allclose(w.conj().T@w,np.eye(2),atol=1e-12)
    np.testing.assert_allclose(dw.conj().swapaxes(-1,-2)@w+w.conj().T@dw,0.,atol=1e-12)


def test_effective_dipole_derivative_contains_both_wave_responses_and_physical_tensor():
    h,dh=algebra();other=h+np.diag([.2,.4,5.,7.]);dother=dh[::-1]
    left=canonical_spin_response(h,dh,retained_dimension=2,order=4)
    right=canonical_spin_response(other,dother,retained_dimension=2,order=4)
    rng=np.random.default_rng(23);mu=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
    dmu=rng.normal(size=(3,4,4))*.1
    value,derivative=effective_spin_dipole_response(left,right,mu,dmu)
    assert value.shape==(2,2)
    step=1e-4
    for k in range(3):
        def evaluate(sign):
            l=canonical_spin_response(h+sign*step*dh[k],np.zeros_like(dh),retained_dimension=2,order=4)
            r=canonical_spin_response(other+sign*step*dother[k],np.zeros_like(dh),retained_dimension=2,order=4)
            return l.embedding.conj().T@(mu+sign*step*dmu[k])@r.embedding
        np.testing.assert_allclose(derivative[k],(evaluate(1)-evaluate(-1))/(2*step),atol=1e-8,rtol=1e-6)


def test_response_gap_memory_and_unitary_frame_guards():
    h,dh=algebra()
    with pytest.raises(SpinReductionGapError):canonical_spin_response(np.eye(4),dh,retained_dimension=2)
    with pytest.raises(MemoryError):canonical_spin_response(h,dh,retained_dimension=2,memory_budget_bytes=1)
    with pytest.raises(ValueError):canonical_spin_response(h,dh,frame=2*np.eye(4),retained_dimension=2)
    unitary=np.linalg.qr(np.random.default_rng(56).normal(size=(4,4))+1j*np.eye(4))[0]
    a=canonical_spin_response(h,dh,retained_dimension=2)
    b=canonical_spin_response(unitary@h@unitary.conj().T,unitary@dh@unitary.conj().T,
        frame=unitary,retained_dimension=2)
    np.testing.assert_allclose(a.hamiltonian_derivatives,b.hamiltonian_derivatives,atol=1e-12)
    np.testing.assert_allclose(unitary@a.embedding_derivatives,b.embedding_derivatives,atol=1e-12)


def native_fit_problem():
    surface,lam,model=setup()
    fs=(0,2)
    blocks={f:build_native_lam_spin_operator(surface,lam,model,two_F=f) for f in fs}
    models={f:reduce_native_spin_operator(block,[i for i,b in enumerate(block.basis)
        if lam.blocks[b.N].levels[b.k_index].torsional_state==0],maximum_order=4) for f,block in blocks.items()}
    spin=native_spin_parameter_matrices(surface,lam,model,two_f_values=fs,
                                       parameters=['nucleus:H.fermi_contact_MHz'])
    raw=native_spin_dipole_operators(surface,lam,blocks.values())
    base=np.array([.03,1.])
    def producer(x):
        h={f:b.hamiltonian_MHz+(x[0]-base[0])*spin[f][0] for f,b in blocks.items()}
        dh={f:np.stack([spin[f][0],np.zeros_like(spin[f][0])]) for f in fs}
        mu={pair:x[1]*value for pair,value in raw.items()}
        dmu={pair:np.stack([np.zeros_like(value),value]) for pair,value in raw.items()}
        return h,dh,mu,dmu
    evaluator=NativeSpinReducedEvaluator(models,producer,order=4,initial_values=base,residual_budget_MHz=1e-6)
    # Select allowed transitions from the physical dipole, without prescribing
    # a molecule-specific angular or parameter correction.
    probes=[dict(kind='strength',lower=(0,i),upper=(2,j))
        for i in range(len(models[0].reduction.active_states)) for j in range(len(models[2].reduction.active_states))]
    values=evaluator.evaluate(base,probes)['values']
    chosen=np.argsort(values)[-6:]
    rows=[]
    for i in chosen:
        rows.extend([dict(probes[i],kind='frequency',uncertainty=1e-5),dict(probes[i],uncertainty=1e-6)])
    return surface,lam,model,models,producer,evaluator,rows


def test_native_parameter_operators_respect_surface_override_and_all_spin_families():
    surface,lam,model=setup()
    paths=['nucleus:N.fermi_contact_MHz','nucleus:H.fermi_contact_MHz',
           'electron.anisotropic_spin_rotation_tensor_MHz.ab','electron.spin_lam_momentum_vectors_MHz.0.b']
    directions=native_spin_parameter_matrices(surface,lam,model,two_f_values=[2],parameters=paths)[2]
    assert np.max(abs(directions[0]))==0 # coordinate surface overrides constant
    assert all(np.max(abs(m))>0 for m in directions[1:])
    from matrix_rovib.spectral_fit import _set_parameter
    step=1e-3
    _,plus=_set_parameter(None,model,paths[1],model.nuclei[1].fermi_contact_MHz+step)
    _,minus=_set_parameter(None,model,paths[1],model.nuclei[1].fermi_contact_MHz-step)
    a=build_native_lam_spin_operator(surface,lam,plus,two_F=2).hamiltonian_MHz
    b=build_native_lam_spin_operator(surface,lam,minus,two_F=2).hamiltonian_MHz
    np.testing.assert_allclose((a-b)/(2*step),directions[1],atol=1e-9)


def test_native_frequency_and_strength_jacobians_match_two_step_differences():
    *_,evaluator,rows=native_fit_problem()
    x=np.array([.035,1.1]);result=evaluator.evaluate(x,rows)
    assert result['mode']=='reduced'
    for k in range(2):
        for step in (1e-4,5e-5):
            d=np.eye(2)[k]*step
            numeric=(evaluator.evaluate(x+d,rows)['values']-evaluator.evaluate(x-d,rows)['values'])/(2*step)
            np.testing.assert_allclose(result['jacobian'][:,k],numeric,atol=2e-7,rtol=2e-5)


def test_joint_nonlinear_fit_uses_shared_statistical_optimizer_and_QM_rows():
    *_,evaluator,rows=native_fit_problem()
    truth=np.array([.045,1.13])
    observed=evaluator.evaluate(truth,rows)['values']
    rows=[dict(row,value=float(value)) for row,value in zip(rows,observed,strict=True)]
    result=fit_native_spin_reduced(evaluator,rows,[.02,1.],lower=[-.2,.5],upper=[.2,2.],
        scales=[.1,1.],maximum_evaluations=40,priors=[dict(index=0,mean=.03,sigma=1.)])
    assert result['success'] and result['statistical_convergence']['converged']
    np.testing.assert_allclose(result['parameters'],truth,atol=2e-6)
    assert result['chi2_qm']>0 and result['chi2_experiment']<.01
    assert result['residual_evaluations']<=40


def test_gap_failure_switches_to_full_solver_instead_of_an_empirical_repair():
    h,dh=algebra()
    from matrix_rovib.native_spin_effective import NativeSpinOperatorBlock
    from matrix_rovib import SpinHyperfineModel
    block=NativeSpinOperatorBlock(2,tuple(range(4)),h,SpinHyperfineModel())
    model=reduce_native_spin_operator(block,[0,1],maximum_order=2)
    def producer(x):
        current=h.copy();current[2:,2:]-=x[0]*29*np.eye(2)
        direction=np.diag([0.,0.,-29.,-29.])[None]
        return {2:current},{2:direction},{},{}
    evaluator=NativeSpinReducedEvaluator({2:model},producer,order=2,initial_values=[0.],residual_budget_MHz=.01)
    assert not evaluator.full_mode
    result=evaluator.evaluate([1.],[dict(lower=(2,0),upper=(2,1))])
    assert result['mode']=='full_fallback' and evaluator.fallback_reason
    assert np.all(np.isfinite(result['jacobian']))
