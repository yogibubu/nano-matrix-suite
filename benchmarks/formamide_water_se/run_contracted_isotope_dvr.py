"""Nested isotope Galerkin contractions of saved parent nuclear eigenfunctions.

Only the nuclear basis is contracted. Mass-specific geometry metrics, full
transverse ZPE and all native LOCK J and sym(JJ) coefficients are preserved.
Parent recovery and nested-state convergence are reported explicitly.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import hashlib

import numpy as np
from scipy.linalg import eigh


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent-case','parent-source','common','source','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--states',type=int,nargs='+',default=[64,128,256,512])
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Remote compute host required')
    root=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(root))
    import matrix_dvr,matrix_rovib
    overlay=Path(__file__).resolve().parent/'runtime'
    matrix_dvr.__path__.insert(0,str(overlay/'matrix_dvr'))
    matrix_rovib.__path__.insert(0,str(overlay/'matrix_rovib'))
    import matrix_dvr.physical_measure as physical
    importlib.reload(physical)
    from frozen_angular_basis import replay_case_basis
    from matrix_trinity.active_metric_galerkin import contract_active_metric
    from matrix_trinity.adiabatic_rotation_partition import adiabatic_rotation_partition,retained_alpha_tensor
    from matrix_rovib.contracted_rotation import solve_contracted_rotation

    def save(path,value):
        path.write_text(json.dumps(value,indent=2)+'\n')
    count=max(args.states);args.common.mkdir(parents=True,exist_ok=True)
    parent_result=json.loads((args.parent_case/'result.json').read_text())
    parent_fields=np.load(args.parent_source/'unsplit_fields.npz')
    q=parent_fields['q'];center=int(np.argmin(np.linalg.norm(q,axis=1)))
    common_request=dict(parent_states_sha256=hashlib.sha256((args.parent_case/'states.npz').read_bytes()).hexdigest(),
        parent_request_sha256=hashlib.sha256((args.parent_source/'request.json').read_bytes()).hexdigest(),
        states=count,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_QM=0)
    common_manifest=args.common/'request.json'
    if common_manifest.exists():
        if json.loads(common_manifest.read_text())!=common_request:
            raise ValueError('Saved common basis belongs to another immutable request')
    else:save(common_manifest,common_request)
    if not (args.common/'ready.json').exists():
        print(json.dumps(dict(stage='parent_eigenfunction_contraction',states=count)),flush=True)
        spec=json.loads((args.parent_source/'request.json').read_text())
        spec['active_total_degree']=parent_result['active_total_degree']
        basis=replay_case_basis(root,spec)
        if not np.array_equal(basis['points'],q):raise ValueError('Parent basis grid differs')
        z=np.load(args.parent_case/'states.npz')
        if z['vectors'].shape[1]<count:raise ValueError('Insufficient saved parent eigenfunctions')
        coefficients=z['physical_basis_transform']@z['vectors'][:,:count]
        if not np.any(coefficients.imag):coefficients=coefficients.real
        density=np.exp(.5*(parent_fields['log_volume']-parent_fields['log_volume'][center]))
        u=(basis['values']@coefficients)*density[:,None]
        np.save(args.common/'values.npy',u)
        p=np.lib.format.open_memmap(args.common/'momenta.npy',mode='w+',dtype=complex,shape=(len(q),4,count))
        for axis in range(4):
            field=basis['momenta'][:,axis]
            p[:,axis]=(1j*(field.imag@coefficients) if not np.iscomplexobj(coefficients) and not np.any(field.real)
                else field@coefficients)*density[:,None]
            p.flush()
            print(json.dumps(dict(stage='parent_eigenfunction_momenta',axis=axis)),flush=True)
        error=float(abs(u.conj().T@u-np.eye(count)).max())
        if error>1e-8:raise ValueError('Common parent basis is not orthonormal')
        save(args.common/'ready.json',dict(orthogonality_error=error,new_QM=0))
        del basis,u,p
    if args.prepare_only:return
    args.output.mkdir(parents=True,exist_ok=True)
    source=args.source;spec=json.loads((source/'request.json').read_text())
    fields=np.load(source/'unsplit_fields.npz');bo=np.load(source/'fields.npz')
    if not np.array_equal(fields['q'],q):raise ValueError('Isotope quadrature differs')
    rho=np.exp(fields['log_volume']-fields['log_volume'][center]
        -parent_fields['log_volume']+parent_fields['log_volume'][center])
    values=np.load(args.common/'values.npy',mmap_mode='r')
    momenta=np.load(args.common/'momenta.npy',mmap_mode='r')
    checkpoint=args.output/'operators.npz'
    if checkpoint.exists():
        z=np.load(checkpoint);H=z['H'];linear=z['linear'];quadratic=z['quadratic']
    else:
        weighted=physical.orthonormalize_physical_measure(values,momenta,rho,method='cholesky')
        V=bo['BO']+fields['ZPE_cm']-fields['ZPE_cm'][center]
        print(json.dumps(dict(stage='isotope_contracted_operator',isotopologue=spec['isotopologue'],states=count)),flush=True)
        operator=contract_active_metric(weighted['values'],weighted['momenta'],fields['G'],V)
        H=operator.hamiltonian_cm
        linear=np.array([operator.linear_terms[a][0][0] for a in range(3)])
        quadratic=np.array([[operator.quadratic_terms[a][b][0][0] for b in range(3)] for a in range(3)])
        np.savez_compressed(checkpoint,H=H,linear=linear,quadratic=quadratic)
        del weighted,operator
    part=np.load(source/'partition.npz');reference=np.load(root/'physical_mean_bath/full_minimum_reference_eckart.npz')
    H17=np.zeros((17,17));H17[:2,:2]=bo['H2'][center];H17[2:,2:]=part['bath_force']
    reduced=adiabatic_rotation_partition(part['reference_geometry_A'],np.array(spec['masses_amu']),
        part['reference_D'],part['reference_DD'],reference['reference_H'],np.zeros((4,4,4)),H17)['reduced']
    remainder=part['full_retained_tensor_MHz']-retained_alpha_tensor(reduced,tuple(np.flatnonzero(reduced['frequencies_cm']<0)))
    rows=[]
    for n in sorted(args.states):
        energies,C=eigh(H[:n,:n]);L=np.einsum('vi,avw,wj->aij',C.conj(),linear[:,:n,:n],C,optimize=True)
        Q=np.einsum('vi,abvw,wj->abij',C.conj(),quadratic[:,:,:n,:n],C,optimize=True)
        Q+=remainder[:,:,None,None]/29979.2458*np.eye(n)
        rotation=solve_contracted_rotation(energies,L,Q,J=1)
        gaps=(rotation['energies'][:3]-energies[0])*29979.2458;lo,mid,hi=gaps
        abc=np.array([mid+hi-lo,lo+hi-mid,lo+mid-hi])/2
        rows.append(dict(states=n,ground_energy_cm=float(energies[0]),ABC_MHz=abc.tolist(),
            max_residual_cm=float(rotation['eigen_residual_norm'].max())))
        print(json.dumps(dict(stage='nested_isotope_result',isotopologue=spec['isotopologue'],**rows[-1])),flush=True)
    difference=np.array(rows[-1]['ABC_MHz'])-np.array(rows[-2]['ABC_MHz'])
    result=dict(schema='matrix.benchmark.contracted_isotope_dvr.v1',new_QM=0,
        active_total_degree=parent_result['active_total_degree'],isotopologue=spec['isotopologue'],
        source_request_sha256=hashlib.sha256((source/'request.json').read_bytes()).hexdigest(),common=common_request,
        nuclear_electronic_model_unchanged=True,contraction_convergence_MHz=difference.tolist(),
        contraction_converged=bool(np.max(abs(difference))<.001),basis_uncertainty_under_assessment=True,
        final_DeltaVib_ready=False,rows=rows,
        rotation=[dict(variant='matched_VPT2_plus_DVR',ABC_MHz=rows[-1]['ABC_MHz'],max_residual_cm=rows[-1]['max_residual_cm'])])
    if spec['isotopologue']=='parent':
        full=next(r['ABC_MHz'] for r in parent_result['rotation'] if r['variant']=='matched_VPT2_plus_DVR')
        result['parent_full_space_difference_MHz']=(np.array(rows[-1]['ABC_MHz'])-np.array(full)).tolist()
    save(args.output/'result.json',result)


if __name__=='__main__':main()
