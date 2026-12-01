"""Sparse polyad adapter against isolated and independent matrix limits."""
import numpy as np
import pytest
from matrix_pdvci.effective import (CanonicalWaveOperator,
    second_order_transition_property,second_order_transition_property_orders)
from matrix_trinity.normal_polyad_hw import polyad_taylor_dipole_orders
from matrix_trinity.normal_hw import fundamental_taylor_dipole_orders
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.herman_wallis import body_fixed_direction_cosines
from tests.test_normal_hw_h31 import operators


def test_graded_rectangular_property_matches_polynomial_expansion():
    rng=np.random.default_rng(105)
    wf=CanonicalWaveOperator((0,2),(1,3),rng.normal(size=(2,2))*.01,rng.normal(size=(2,2))*.001)
    wi=CanonicalWaveOperator((1,),(0,2),rng.normal(size=(2,1))*.01,rng.normal(size=(2,1))*.001)
    ds=tuple(rng.normal(size=(4,3)) for _ in range(3))
    orders=second_order_transition_property_orders(ds,wf,wi)
    def images(wave,dim,t):
        p=np.zeros((dim,len(wave.selected)));p[list(wave.selected)]=np.eye(len(wave.selected))
        x=np.zeros_like(p);x[list(wave.external)]=wave.first
        y=np.zeros_like(p);y[list(wave.external)]=wave.second
        return p+t*x+t*t*(y-.5*p@(wave.first.T@wave.first))
    for t in (.01,.005):
        exact=images(wf,4,t).T@(ds[0]+t*ds[1]+t*t*ds[2])@images(wi,3,t)
        estimate=orders[0]+t*orders[1]+t*t*orders[2]
        assert np.max(abs(exact-estimate))<2*t**3
    d=rng.normal(size=(4,4))
    legacy=second_order_transition_property(d,wf,wf)
    now=second_order_transition_property_orders((d,np.zeros_like(d),np.zeros_like(d)),wf,wf)
    np.testing.assert_allclose(sum(now),legacy,atol=1e-14)


@pytest.mark.parametrize('curved',[False,True])
def test_single_parent_recovers_existing_normal_hw(curved):
    o=operators(curved,n=1)
    al=np.array(angular_momentum_operators(0));au=np.array(angular_momentum_operators(1))
    phi=body_fixed_direction_cosines(0,1)
    old=fundamental_taylor_dipole_orders(o,0,al,au,phi)
    new=polyad_taylor_dipole_orders(o,((0,),),((1,),),al,au,phi)
    mu=np.array([next(iter(p.terms.values()),0) for p in o.rotational_orders[0]]).reshape(3,3)
    _,u=np.linalg.eigh(np.einsum('ab,akm,bml->kl',mu,au,au))
    for actual,expected in zip(new.moment_orders,(old.zeroth,old.first,old.second)):
        np.testing.assert_allclose(actual@u.conj().T,expected,atol=2e-12)
    for actual,expected in zip(new.upper_hamiltonian_orders_cm,old.upper_hamiltonian_orders_cm):
        np.testing.assert_allclose(u@actual@u.conj().T,expected,atol=2e-10)


def test_exact_fermi_pole_requires_retained_partner():
    o=operators(True,n=2)
    al=np.array(angular_momentum_operators(0));au=np.array(angular_momentum_operators(1))
    phi=body_fixed_direction_cosines(0,1)
    with pytest.raises(ValueError,match='external Taylor pole'):
        polyad_taylor_dipole_orders(o,((0,0),),((0,1),),al,au,phi)
    result=polyad_taylor_dipole_orders(o,((0,0),),((0,1),(2,0)),al,au,phi)
    assert result.moment_orders[0].shape==(1,6)
    for matrix in result.upper_hamiltonian_orders_cm:
        np.testing.assert_allclose(matrix,matrix.conj().T,atol=1e-10)
    assert np.isfinite(sum(result.moment_orders)).all()


@pytest.mark.parametrize('window',[.01,100.])
def test_selected_h31_is_the_existing_full_contact(window):
    from matrix_trinity.normal_rovib import h31_contact,h31_contact_matrix,contract_normal_operators
    o=operators(True,n=2);states=((0,1),(2,0),(1,0))
    full=h31_contact(o,resonance_tolerance_cm=window)
    selected=h31_contact_matrix(o,states,resonance_tolerance_cm=window)
    for name,value in selected.items():
        np.testing.assert_allclose(value,contract_normal_operators(getattr(full,name),states),atol=1e-12)


@pytest.mark.parametrize('upper_J',[1,2,3,4,5])
def test_band_normalization_is_unity_without_rotation_vibration_coupling(tmp_path,upper_J):
    import json,subprocess,sys
    from pathlib import Path
    from tests.test_normal_hw_h31 import model
    w,f3,f4,mu,z,d=model(1)
    g0=np.zeros((4,4));g0[0,0]=w[0];g0[1:,1:]=mu[0]
    source=tmp_path/'operators.npz'
    np.savez(source,w=w,F1=np.zeros(1),F2=np.diag(w),F3=f3,F4=f4,
        G0=g0,G1=np.zeros((4,4,1)),G2=np.zeros((4,4,1,1)),
        **{f'd{i}':v for i,v in enumerate(d)},podolsky=-np.trace(mu[0])/8,
        kind='rectilinear-watson',provenance='independent constant-rotor limit')
    scripts=Path(__file__).resolve().parents[1]/'scripts'
    for name,extra in [('physical',['--lower-J',str(upper_J-1),'--upper-J',str(upper_J)]),('reference',['--rotationless-reference'])]:
        subprocess.run([sys.executable,str(scripts/'calculate_normal_polyad_hw.py'),
            '--operators',str(source),'--upper','[[1]]','--output',str(tmp_path/(name+'.json')),
            *extra],check=True,capture_output=True,text=True)
    target=tmp_path/'normalised.json'
    subprocess.run([sys.executable,str(scripts/'normalise_polyad_hw.py'),
        '--physical',str(tmp_path/'physical.json'),'--reference',str(tmp_path/'reference.json'),
        '--operators',str(source),'--output',str(target)],check=True,capture_output=True,text=True)
    rows=json.loads(target.read_text())['rows']
    assert rows
    np.testing.assert_allclose([r['HW_factor'] for r in rows],1.,atol=1e-12)


def test_reference_force_grades_preserve_results_without_relabeling_H30():
    from dataclasses import replace
    from matrix_trinity.occupation_operators import ladder_polynomial_from_qp
    o=operators(True,n=1)
    linear=ladder_polynomial_from_qp(1,[(.003,(('q',0),))],coordinate_id=o.coordinate_id)
    curvature=ladder_polynomial_from_qp(1,[(.001,(('q',0),('q',0)))],coordinate_id=o.coordinate_id)
    args=(((0,),),((1,),),np.array(angular_momentum_operators(0)),
          np.array(angular_momentum_operators(1)),body_fixed_direction_cosines(0,1))
    explicit=polyad_taylor_dipole_orders(o,*args,reference_linear_potential=linear,
        reference_curvature_correction=curvature)
    old_container=replace(o,h30=o.h30+linear,h40=o.h40+curvature)
    equivalent=polyad_taylor_dipole_orders(old_container,*args)
    for x,y in zip(explicit.moment_orders,equivalent.moment_orders):
        np.testing.assert_allclose(x,y,atol=1e-14)
    for x,y in zip(explicit.upper_hamiltonian_orders_cm,equivalent.upper_hamiltonian_orders_cm):
        np.testing.assert_allclose(x,y,atol=1e-12)


def test_hw_reference_uses_saved_endpoint_rotor_phases(tmp_path):
    """A rephased rotor basis must not change normalized line strengths.

    Off-diagonal retained mixing makes a sign mismatch in the reference
    observable in S_ref; constant-rotor tests alone do not expose it.
    """
    import hashlib,json,subprocess,sys
    from pathlib import Path
    def enc(v):
        v=np.asarray(v);return dict(real=v.real.tolist(),imag=v.imag.tolist())
    jl,ju=1,2;_unused_nl,_unused_nu=3,5
    mu=np.diag([4.3,.71,.61])*.5
    rotations=[];energies=[]
    for j in (jl,ju):
        aj=np.asarray(angular_momentum_operators(j))
        e,u=np.linalg.eigh(np.einsum('ab,akm,bml->kl',mu,aj,aj))
        # Deliberately choose legal phases different from a new eigensolve.
        u=u@np.diag(np.exp(1j*np.arange(2*j+1)*.71))
        energies.append(e);rotations.append(u)
    phi=np.einsum('ik,akm,mj->aij',rotations[0].conj().T,
        body_fixed_direction_cosines(jl,ju),rotations[1])
    band=np.array([.017,.009,.004]);bare=np.einsum('a,alr->lr',band,phi)
    hl=np.diag(energies[0]);hu=np.diag(1000+energies[1]).astype(complex)
    hu[0,1]=hu[1,0]=.13
    el,vl=np.linalg.eigh(hl);eu,vu=np.linalg.eigh(hu)
    final=vl.conj().T@bare@vu
    source=tmp_path/'operators.npz';np.savez(source,G0=np.pad(2*mu,((1,0),(1,0))))
    sha=hashlib.sha256(source.read_bytes()).hexdigest()
    common=dict(upper_parents=[[2]],operator_sha256=sha,
        retained_contact_complete=True,coordinate_gauge_transport_complete=True,
        coordinate_kind='independent rephased endpoint test')
    physical=dict(common,lower_J=jl,upper_J=ju,
        endpoint_rotations=list(map(enc,rotations)),
        lower_hamiltonian_orders_cm=list(map(enc,(hl,np.zeros_like(hl),np.zeros_like(hl)))),
        upper_hamiltonian_orders_cm=list(map(enc,(hu,np.zeros_like(hu),np.zeros_like(hu)))),
        upper_eigenvectors=enc(vu),lower_eigenvectors=enc(vl),
        lower_energies_cm=el.tolist(),upper_energies_cm=eu.tolist(),
        moment_orders_debye=list(map(enc,(final,np.zeros_like(final),np.zeros_like(final)))))
    reference=dict(common,rotationless_vector_reference=True,
        upper_hamiltonian_orders_cm=list(map(enc,(1000*np.eye(3),np.zeros((3,3)),np.zeros((3,3))))),
        lower_hamiltonian_orders_cm=[enc([[0]])]*3,
        retained_moment_orders_debye=list(map(enc,(band.reshape(1,3),np.zeros((1,3)),np.zeros((1,3))))))
    for name,value in (('physical',physical),('reference',reference)):
        (tmp_path/f'{name}.json').write_text(json.dumps(value))
    target=tmp_path/'normalised.json';script=Path(__file__).resolve().parents[1]/'scripts/normalise_polyad_hw.py'
    subprocess.run([sys.executable,str(script),'--physical',str(tmp_path/'physical.json'),
        '--reference',str(tmp_path/'reference.json'),'--operators',str(source),'--output',str(target)],
        check=True,capture_output=True,text=True)
    rows=json.loads(target.read_text())['rows'];assert len(rows)>4
    np.testing.assert_allclose([r['HW_factor'] for r in rows],1.,atol=1e-12)
