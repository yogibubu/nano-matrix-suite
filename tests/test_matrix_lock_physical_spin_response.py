from dataclasses import replace
import numpy as np
import pytest
from matrix_rovib import solve_lam_basis
from matrix_rovib.physical_spin_response import physical_spin_matrices,align_lam_span,PhysicalSpinLAMProducer
from matrix_rovib.physical_producer import PhysicalSurfaceEvaluation
from matrix_rovib.native_spin_effective import build_native_lam_spin_operator
from tests.test_matrix_lock_effective_spin_observables import setup


def physical_problem():
    surface,lam,model=setup()
    q=surface.coordinates[0]
    direction=dict(potential_MHz=20*np.sin(q),F_MHz=.1*surface.F_MHz,
        rho=.2*surface.rho,R_MHz=.05*surface.R_MHz,dipole_au=.1*surface.dipole_au,
        spin_tensor_surfaces_MHz={key:.2*value for key,value in surface.spin_tensor_surfaces_MHz.items()})
    return surface,lam,model,direction


def displaced(surface,direction,x):
    fields={key:getattr(surface,key)+x*value for key,value in direction.items() if key!='spin_tensor_surfaces_MHz'}
    fields['spin_tensor_surfaces_MHz']={key:value+x*direction['spin_tensor_surfaces_MHz'].get(key,0.) for key,value in surface.spin_tensor_surfaces_MHz.items()}
    return replace(surface,**fields)


def test_automatic_geometry_pes_metric_and_spin_response_matches_transport_differences():
    surface,lam,model,direction=physical_problem()
    result,blocks,report=physical_spin_matrices(surface,lam.basis,[direction],model,two_f_values=(0,2),response_states=5)
    h,dh,mu,dmu=result
    assert report['minimum_lam_overlap']>1-1e-12
    from matrix_rovib import solve_lam_rotation
    from matrix_rovib.native_spin_effective import native_spin_n_values
    ns=sorted(set(n for f in h for n in native_spin_n_values(model,f)))
    lam=solve_lam_rotation(surface,j_values=ns,lam_state_count=2,lam_basis=lam.basis)
    # Native eigenvalues are unchanged by using product rotational coefficients.
    for f in h:
        native=build_native_lam_spin_operator(surface,lam,model,two_F=f)
        np.testing.assert_allclose(np.linalg.eigvalsh(h[f]),np.linalg.eigvalsh(native.hamiltonian_MHz),atol=1e-9)
    for step in (1e-3,5e-4):
        values=[]
        for sign in (1,-1):
            changed=displaced(surface,direction,sign*step)
            basis=solve_lam_basis(changed,state_count=2)
            values.append(physical_spin_matrices(changed,basis,[direction],model,two_f_values=(0,2),
                reference_span=lam.basis.vectors,response_states=5)[0])
        for f in h:np.testing.assert_allclose(dh[f][0],(values[0][0][f]-values[1][0][f])/(2*step),atol=2e-7,rtol=2e-5)
        for pair in mu:np.testing.assert_allclose(dmu[pair][0],(values[0][2][pair]-values[1][2][pair])/(2*step),atol=1e-8,rtol=2e-5)


def test_polar_transport_is_invariant_to_internal_gauge_and_rejects_chart_rank_loss():
    rng=np.random.default_rng(8)
    u=np.linalg.qr(rng.normal(size=(6,2))+1j*rng.normal(size=(6,2)))[0]
    tangent=rng.normal(size=u.shape);tangent=tangent-u@(u.conj().T@tangent)
    v=np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)))[0]
    a,da,_=align_lam_span(u,u,tangent)
    b,db,_=align_lam_span(u,u@v,tangent@v)
    np.testing.assert_allclose(a,b,atol=1e-12);np.testing.assert_allclose(da,db,atol=1e-12)
    with pytest.raises(ValueError,match='rank'):
        align_lam_span(np.eye(6)[:,:2],np.eye(6)[:,2:4],np.zeros((6,2)))


def test_physical_producer_reuses_surface_evaluation_and_rejects_changed_grid():
    surface,lam,model,direction=physical_problem()
    class Source:
        def __init__(self):self.count=0
        def evaluate(self,p,derivatives=False):
            self.count+=1
            return PhysicalSurfaceEvaluation({'system':displaced(surface,direction,p['p'])},
                {'system':{'p':direction}}, {})
    source=Source()
    producer=PhysicalSpinLAMProducer(source,system='system',parameter_names=['p'],model=model,
        two_f_values=(0,2),lam_states=2,response_states=5)
    a=producer([0.]);b=producer([0.])
    assert a is b and source.count==1
    producer([.001]);assert source.count==2
    from matrix_rovib.spin_reduced_fit import NativeSpinReducedEvaluator,fit_native_spin_reduced
    models=producer.initial_models([0.],active_lam_states=(0,1),maximum_order=2)
    evaluator=NativeSpinReducedEvaluator(models,producer,order=2,initial_values=[0.],residual_budget_MHz=1e-6)
    rows=[dict(lower=(0,0),upper=(2,i),uncertainty=1e-4) for i in (0,2,5)]
    target=evaluator.evaluate([.004],rows)['values']
    observations=[dict(row,value=float(value)) for row,value in zip(rows,target,strict=True)]
    fit=fit_native_spin_reduced(evaluator,observations,[0.],lower=[-.1],upper=[.1],scales=[.01],maximum_evaluations=20)
    assert fit['success']
    np.testing.assert_allclose(fit['parameters'],[.004],atol=1e-7)
    with pytest.raises(MemoryError):
        physical_spin_matrices(surface,lam.basis,[direction],model,two_f_values=(0,2),memory_budget_bytes=1)


def test_cartesian_geometry_chain_reaches_native_spin_matrices():
    from matrix_rovib.physical_producer import cartesian_lam_surface_response
    from matrix_rovib.structure_spectrum import cartesian_lam_surface
    from matrix_rovib import SpinHyperfineModel
    q=np.arange(7)*2*np.pi/7
    xyz=np.broadcast_to(np.array([[0.,0.,0.],[1.2,0.,0.],[0.,1.1,.2],[.5,.5,1.]]),(7,4,3)).copy()
    xyz[:,3,0]+=.25*np.cos(q);xyz[:,3,2]+=.25*np.sin(q)
    tangent=np.zeros((7,4,3,1));tangent[:,3,0,0]=-.25*np.sin(q);tangent[:,3,2,0]=.25*np.cos(q)
    masses=[12.,16.,14.,1.];potential=3e4*(1-np.cos(q));dipole=np.broadcast_to([.4,.3,.1],(7,3))
    surface,directions=cartesian_lam_surface_response((q,),xyz,tangent,masses,potential,
        xyz[None],tangent[None],np.zeros((1,7)),periodic=(True,),dipole_au=dipole)
    basis=solve_lam_basis(surface,state_count=2);model=SpinHyperfineModel()
    data,_,_=physical_spin_matrices(surface,basis,directions,model,two_f_values=(0,2),response_states=7)
    step=2e-5;other=[]
    for sign in (1,-1):
        scaled=1+sign*step
        changed=cartesian_lam_surface((q,),scaled*xyz,scaled*tangent,masses,potential,periodic=(True,),dipole_au=dipole)
        b=solve_lam_basis(changed,state_count=2)
        other.append(physical_spin_matrices(changed,b,directions,model,two_f_values=(0,2),reference_span=basis.vectors,response_states=7)[0])
    for f in data[0]:
        np.testing.assert_allclose(data[1][f][0],(other[0][0][f]-other[1][0][f])/(2*step),rtol=2e-6,atol=.01)
