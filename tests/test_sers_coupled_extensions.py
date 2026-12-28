"""Independent block-response and uniform-field limits, without electronic jobs."""
import json
import numpy as np
import pytest
from matrix_trinity.optical_feedback import (
    MolecularTransitionResponse, solve_feedback, transition_core_couplings,
)
from matrix_trinity.pyscf_response import atomic_displacement_raman_tensors
from matrix_trinity.sers import sers_stokes_lines, run_sers_protocol
from matrix_trinity.omega_fqfmu import omega_fqfmu_fields


def test_atom_partition_preserves_complex_normal_derivative_and_interference():
    rng=np.random.default_rng(42)
    jac=rng.normal(size=(3,3,3,3))+1j*rng.normal(size=(3,3,3,3))
    tangent=rng.normal(size=(2,3,3))
    sites=atomic_displacement_raman_tensors(jac,tangent)
    total=np.array([sum(jac[a,x]*tangent[m,a,x] for a in range(3) for x in range(3))
                    for m in range(2)])
    np.testing.assert_allclose(sites.sum(axis=1),total,atol=2e-15)
    e=np.array([1.,1j,.5]);d=np.array([[.2,1.,1j],[1j,.3,1.]])
    kw=dict(laser_nm=514.5,temperature_k=298.)
    point=sers_stokes_lines([1000.,1500.],total,excitation=e,reciprocal=d,**kw)
    atom=sers_stokes_lines([1000.,1500.],sites,excitation=np.tile(e,(3,1)),
                           reciprocal=np.repeat(d[:,None,:],3,axis=1),**kw)
    np.testing.assert_allclose(atom.complex_tensor,point.complex_tensor,rtol=2e-14)
    np.testing.assert_allclose(atom.interference,point.interference,rtol=2e-14)


@pytest.mark.parametrize('core', [False, True])
@pytest.mark.parametrize('solver',['direct','gmres'])
def test_feedback_matches_independent_full_coupled_system(core,solver):
    rng=np.random.default_rng(3);n=2;nc=3 if core else 0;ns=2;size=4*n+nc
    a=np.diag(np.linspace(2.,4.,size)).astype(complex)
    a+=.01*rng.normal(size=(size,size))+1j*.02*np.eye(size)
    source=rng.normal(size=size)+1j*rng.normal(size=size)
    lap=np.array([[1.,-1.],[-1.,1.]])
    alpha=.3+.05j;c=.02*rng.normal(size=(ns,4*n));d=rng.normal(size=(ns,3))
    e=np.array([.6,.8]);field=np.array([1.,.2j,.3]);w=.1;gamma=.003
    cc=.01*rng.normal(size=(ns,nc)) if core else None
    factors=np.array([.5+.02j,.8+.03j,.4+.01j]) if core else None
    molecule=MolecularTransitionResponse(e,d,c,gamma,cc)
    susceptibility=1/(e-w-1j*gamma)+1/(e+w+1j*gamma)
    b=np.vstack((lap@c[:,:n].T,alpha*c[:,n:].T))
    reciprocal=c
    if core:
        b=np.vstack((b,(cc*factors).T));reciprocal=np.column_stack((c,cc))
    full=np.block([[a,b],[reciprocal,np.diag(1/susceptibility)]])
    reference=np.linalg.solve(full,np.r_[source,d@field])
    metal,mol=solve_feedback(a,source,lap,alpha,field,w,molecule,solver,core_factors=factors)
    np.testing.assert_allclose(metal,reference[:size],rtol=2e-10,atol=1e-12)
    np.testing.assert_allclose(mol,reference[size:]@d,rtol=2e-10,atol=1e-12)


def _controls():
    return dict(atoms_bohr=[[-4.1,0.,0.],[4.1,0.,0.],[0.,4.1,0.],[0.,0.,-4.1]],
        probe_bohr=[[0.,0.,8.],[1.,2.,7.]],
        material=dict(tau=1633.608,plasma_frequency=.330,atom_density=.00867,
            area=9.61,neighbor_distance=5.45,fermi_steepness=12.,fermi_scale=1.1,
            hardness=.4829,charge_width=3.378,dipole_width=2.369),
        optical_constants=[[500.,.1,1.4],[650.,.12,1.6]],polarization=[1.,.2j,1.],
        return_response=True)


@pytest.mark.parametrize('model',['sphere','epoc_ellipsoid'])
def test_core_feedback_matrix_free_matches_dense_and_zero_coupling_limit(model):
    core=dict(model=model,center_bohr=[0.,0.,0.],lmax=2,quadrature_order=8)
    core.update(dict(radius_bohr=2.) if model=='sphere' else
                dict(semiaxes_bohr=[2.,1.8,2.2],rotation=np.eye(3)))
    points=np.array([[0.,0.,8.],[.2,0.,8.5]])
    corec=transition_core_couplings(points,np.ones(2),np.array([[.1,-.1]]),core)
    c=np.array([[.001,-.001,0.,0.,*([.002]*12)]])
    mol=MolecularTransitionResponse(np.array([.3]),np.array([[.1,.2,.3]]),c,.003,corec)
    direct=omega_fqfmu_fields([514.5,570.],**_controls(),core=core,molecule=mol,solver='direct')
    fast=omega_fqfmu_fields([514.5,570.],**_controls(),core=core,molecule=mol,solver='matrix_free')
    for key in ['fields','charge','dipoles','molecular_dipole']:
        np.testing.assert_allclose(getattr(fast,key),getattr(direct,key),rtol=3e-8,atol=3e-10)
    null=MolecularTransitionResponse(mol.energies_hartree,mol.dipoles_au,np.zeros_like(c),.003,np.zeros_like(corec))
    unchanged=omega_fqfmu_fields([514.5,570.],**_controls(),core=core,molecule=null,solver='direct')
    bare=omega_fqfmu_fields([514.5,570.],**_controls(),core=core,solver='direct')
    np.testing.assert_allclose(unchanged.fields,bare.fields,atol=1e-13)
    with pytest.raises(ValueError,match='matching dielectric'):
        invalid=MolecularTransitionResponse(mol.energies_hartree,mol.dipoles_au,c,.003)
        omega_fqfmu_fields([514.5],**_controls(),core=core,molecule=invalid,solver='direct')


def test_site_protocol_accepts_external_tensors_without_gaussian(tmp_path):
    def pairs(v):return np.stack((v.real,v.imag),axis=-1).tolist()
    tensors=np.array([[np.eye(3)*(1+1j),np.eye(3)*(-.3+.1j)]])
    total=tensors.sum(axis=1)[0]
    (tmp_path/'response.json').write_text(json.dumps(dict(
        schema='matrix.trinity.raman_tensors.v1',units='angstrom^2/sqrt(amu)',
        laser_nm=514.5,damping_hartree=.003,modes=[dict(mode=1,shift_cm=1000.,tensor=pairs(total))])))
    c=_controls();c.pop('return_response');c.pop('polarization');c.pop('probe_bohr')
    probes=[[0.,0.,8.],[1.,0.,8.]]
    request=dict(schema='matrix.trinity.sers_request.v1',laser_nm=514.5,temperature_k=298.,
        raman_tensors='response.json',grid_cm=dict(start=900,stop=1100,step=5,fwhm=10),
        omega_fqfmu=dict(**c,probes_bohr=probes,incident=[[0.,0.],[0.,0.],[1.,0.]],detector=[[0.,0.],[0.,0.],[1.,0.]]),
        site_raman=dict(modes=[1],laser_nm=514.5,damping_hartree=.003,positions_bohr=[list(v) for v in probes],tensors=pairs(tensors)))
    p=tmp_path/'request.json';p.write_text(json.dumps(request));result=run_sers_protocol(p)
    assert result['intensity_complex'][0]>0
    request['site_raman']['positions_bohr'][0][0]=.1
    p.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='must share'):
        run_sers_protocol(p)
