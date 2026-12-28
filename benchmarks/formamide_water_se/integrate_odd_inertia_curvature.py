"""Restore physical inertia curvature of the explicit oscillator coordinates.

The nuclear Hamiltonian is unchanged. Its positive linear Coriolis completion
does not include this independent inverse-inertia second derivative. The
reference harmonic observable is subtracted to match the existing partition.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.inertial_rotation_curvature import inverse_inertia_second
from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from frozen_angular_basis import replay_case_basis
from matrix_trinity.coupled_bath_galerkin import harmonic_bath_matrices


def initialize():
    global mass,ref
    mass=np.array(json.loads((ROOT/'isotopologues.json').read_text())['mass_sets'][os.environ.get('IA_ODD_ISOTOPE','parent')]);ref=np.load(ROOT/'analytic_4D/native_source.npz')['reference_A']


def calculate(path):
    z=np.load(path);values=[]
    for x,D,DD in zip(z['geometry_A'],z['active_first'],z['active_second']):
        local=base.mass_eckart_cartesian_jet(x,ref,mass,D[:,:,4:6],DD[:,:,4:6,4:6]);values.append(inverse_inertia_second(local['coordinates_angstrom'],mass,local['tangents'],local['second_derivatives']))
    return z['q'],np.array(values)


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical contraction only')
    initialize();root=ROOT/'eckart_physical_mean_bath/parent';geometry=root/os.environ.get('IA_INERTIA_GEOMETRY','P4_q11_k3_w33_M80');cache=geometry/'inertia_curvature.npz'
    if cache.exists():
        z=np.load(cache)
        if not np.array_equal(z['masses_amu'],mass):raise ValueError('Inertia cache isotope masses changed')
        q=z['q'];curvature=z['curvature_cm']
    else:
        paths=sorted((geometry/'geometry_chunks').glob('*.npz'))
        if not paths:raise ValueError('Geometry cache required')
        with ProcessPoolExecutor(max_workers=8,initializer=initialize) as pool:results=list(pool.map(calculate,paths))
        q=np.concatenate([a for a,b in results]);curvature=np.concatenate([b for a,b in results]);np.savez_compressed(cache,q=q,curvature_cm=curvature,masses_amu=mass)
    center=np.argmin(np.linalg.norm(q,axis=1))
    first_chunk=np.load(geometry/'geometry_chunks/000000.npz');idx=0;x=first_chunk['geometry_A'][idx];D=first_chunk['active_first'][idx,:,:,4:6];DD=first_chunk['active_second'][idx,:,:,4:6,4:6];local=base.mass_eckart_cartesian_jet(x,x,mass,D,DD);a=inverse_inertia_second(local['coordinates_angstrom'],mass,local['tangents'],local['second_derivatives']);b=eckart_rotational_metric_second(local['coordinates_angstrom'],mass,local['tangents'],local['second_derivatives'])['inertial_second_cm'];error=float(abs(a-b).max())
    if error>1e-9:raise ValueError('Inertial jet disagrees with reference-Eckart owner')
    from matrix_dvr.periodic_hermite import periodic_surface_from_dict
    minimum=periodic_surface_from_dict(json.loads((ROOT/'physical_mean_bath/final_source_minimum_eckart/positive_w0.005_r1e-06_soft1.0.json').read_text()))
    for name in os.environ.get('IA_INERTIA_CASES','P4_q11_k7_w33_M525').split(','):
        folder=root/name;request=json.loads((folder/'request.json').read_text());nq,_,_,nw=request['quadrature'];basis=replay_case_basis(ROOT,request)
        if not np.allclose(q,basis['points'],rtol=0,atol=1e-13):raise ValueError('Different geometry quadrature')
        if not np.array_equal(mass,np.array(request['masses_amu'])):raise ValueError('Different geometry isotope masses')
        f=np.load(folder/'fields.npz');cutoff=max(request['total_quanta_cutoffs']);states=np.load(folder/f'Q{cutoff}_states.npz');M=request['active_contracted_states'];bath=harmonic_bath_matrices(f['G'][center,4:6,4:6],f['H2'][center],cutoff);nb=len(bath['occupations']);weighted=orthonormalize_physical_measure(basis['values'],basis['momenta'],np.exp(f['volume']-f['volume'][center]));wave=weighted['values']@(states['active_expansion']@states['vectors'][:,0].reshape(M,nb))
        covariance=np.empty((len(q),2,2))
        for i in range(2):
            for j in range(2):covariance[:,i,j]=np.einsum('gi,gi->g',wave.conj(),(bath['coordinate_second'][i,j]@wave.T).T).real
        dvr=np.einsum('gabij,gij->ab',curvature,covariance)/4
        H=np.zeros((6,6));H[:4,:4]=minimum.baseline.reference_hessian;H[4:,4:]=f['H2'][center];L=np.linalg.cholesky(f['G'][center,:6,:6]);e,U=np.linalg.eigh(L.T@H@L);w=np.sqrt(abs(e));A=L@U/np.sqrt(w)[None,:];positive=A[4:,e>0];reference=np.einsum('abij,ik,jk->ab',curvature[center],positive,positive)/8
        report=dict(case=name,observable_correction_MHz=((dvr-reference)*29979.2458).tolist(),DVR_inertial_term_MHz=(dvr*29979.2458).tolist(),reference_retained_inertial_term_MHz=(reference*29979.2458).tolist(),reference_owner_audit_cm=error,new_QM=0,final_DeltaVib_ready=False);base.save(folder/'odd_inertia_correction.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
