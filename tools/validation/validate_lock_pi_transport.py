#!/usr/bin/env python3
"""Qualify two-top PI spectra, finite-basis transport, and numerical cost."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(path) for path in (ROOT/'packages').glob('*/src')]

import argparse
import cProfile
import hashlib
import importlib.util
import json
import platform
import pstats
import time

import numpy as np
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from matrix_rovib import solve_lam_rotation, transport_lam_rotation_surface, lam_rotation_grid_wavefunctions
from matrix_rovib.pi_symmetry import _body_rotation_matrices
from matrix_dvr.lam_metric import _mass_metric, _center_geometries, _differentiate


def _reference_module():
    path=ROOT/'tests/test_matrix_lock_two_top_transport.py'
    spec=importlib.util.spec_from_file_location('lock_pi_reference',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def _median_seconds(function,repeats=7):
    times=[]
    for _ in range(repeats):
        start=time.perf_counter();function();times.append(time.perf_counter()-start)
    return float(np.median(times))


def _original_metric(masses,geometry,tangents):
    shape=geometry.shape[:-2];dimension=tangents.shape[-2]
    inertia=np.zeros(shape+(3,3));coupling=np.zeros(shape+(3,dimension));internal=np.zeros(shape+(dimension,dimension))
    for index in np.ndindex(shape):
        r,d=geometry[index],tangents[index]
        inertia[index]=sum(mass*(float(vector@vector)*np.eye(3)-np.outer(vector,vector)) for mass,vector in zip(masses,r,strict=True))
        coupling[index]=np.einsum('i,ima->am',masses,np.cross(r[:,None,:],d))
        internal[index]=np.einsum('i,ima,ina->mn',masses,d,d)
    return inertia,coupling,internal


def build_report():
    ref=_reference_module()
    with threadpool_limits(limits=1):
        surface=ref.two_top_surface()
        profile=cProfile.Profile();profile.enable()
        solved=solve_lam_rotation(surface,j_values=(0,1,2),lam_state_count=81)
        profile.disable()
        spectra={}
        for J in (0,1,2):
            H=ref.independent_hamiltonian(surface,J)
            direct=np.linalg.eigvalsh(H)
            maximum=float(np.max(abs(solved.blocks[J].energies_MHz-direct)))
            states=lam_rotation_grid_wavefunctions(surface,solved,J).reshape(len(H),-1)
            spectra[str(J)]={'dimension':len(H),'max_absolute_energy_error_MHz':maximum,
                'relative_energy_error':maximum/float(np.max(abs(direct))),
                'relative_eigenpair_residual':float(np.linalg.norm(H@states-states*solved.blocks[J].energies_MHz)/np.linalg.norm(H))}
        first,second=np.meshgrid(*surface.coordinates,indexing='ij')
        rotations=Rotation.from_rotvec(np.stack([.2*np.sin(first),.3*np.cos(second),.1*np.sin(first+second)],axis=-1).reshape(-1,3)).as_matrix()
        moved=transport_lam_rotation_surface(surface,rotations)
        W=block_diag(*_body_rotation_matrices(rotations,1,'Ir'))
        H=ref.independent_hamiltonian(surface,1)
        transport={}
        for count in (9,81):
            r=solve_lam_rotation(moved,j_values=(1,),lam_state_count=count)
            B=W@np.kron(r.basis.vectors,np.eye(3))
            eig=np.linalg.eigvalsh(B.conj().T@(W@H@W.conj().T)@B)
            transport[str(count)]=float(np.max(abs(eig-r.blocks[1].energies_MHz)))
        convergence={}
        for n,count in ((9,9),(9,25),(9,81),(15,25),(21,25)):
            r=solve_lam_rotation(ref.two_top_surface(n),j_values=(0,1),lam_state_count=count,level_count=9)
            convergence[f'{n}x{n}/{count}']=r.blocks[1].energies_MHz[:9].tolist()
        q,frames,_,contract,_=ref.two_top_fixture(21)
        masses=contract.nuclear_masses_amu();centered=_center_geometries(frames,masses)
        tangents=np.stack([_differentiate(centered,q,axis,True) for axis in (0,1)],axis=-2)
        old,new=_original_metric(masses,centered,tangents),_mass_metric(masses,centered,tangents)
        metric_parity=max(float(np.max(abs(a-b))) for a,b in zip(old,new,strict=True))
        metric_old=_median_seconds(lambda:_original_metric(masses,centered,tangents))
        metric_new=_median_seconds(lambda:_mass_metric(masses,centered,tangents))
        U=solved.basis.vectors[:,:25];field=surface.R_MHz.reshape(81,3,3)[:,0,0]
        old_contraction=lambda:U.conj().T@np.diag(field)@U
        new_contraction=lambda:U.conj().T@(field[:,None]*U)
        contraction_parity=float(np.max(abs(old_contraction()-new_contraction())))
        t_old=_median_seconds(old_contraction);t_new=_median_seconds(new_contraction)
        serial=_median_seconds(lambda:solve_lam_rotation(surface,j_values=(0,1,2),lam_state_count=25),3)
        parallel=_median_seconds(lambda:solve_lam_rotation(surface,j_values=(0,1,2),lam_state_count=25,workers=2),3)
        rs=solve_lam_rotation(surface,j_values=(0,1,2),lam_state_count=25)
        rp=solve_lam_rotation(surface,j_values=(0,1,2),lam_state_count=25,workers=2)
        parallel_error=max(float(np.max(abs(rs.blocks[J].energies_MHz-rp.blocks[J].energies_MHz))) for J in (0,1,2))
    stats=pstats.Stats(profile)
    top=sorted(stats.stats.items(),key=lambda item:item[1][3],reverse=True)[:12]
    tracked=['packages/matrix-dvr/src/matrix_dvr/lam_metric.py','packages/matrix-rovib/src/matrix_rovib/lam_rotation.py',
             'packages/matrix-rovib/src/matrix_rovib/body_frame.py','packages/matrix-chem/src/matrix_chem/permutation_inversion_scan.py',
             'packages/matrix-rovib/src/matrix_rovib/pi_symmetry.py','tests/test_matrix_lock_two_top_transport.py',
             'tests/test_matrix_oracle_pi_scan.py']
    passed=all(row['relative_energy_error']<1e-12 for row in spectra.values()) and max(transport.values())<2e-7 and metric_parity<1e-12 and parallel_error<2e-7
    return {
        'schema':'matrix.lock.pi_transport_qualification.v1','status':'pass' if passed else 'fail',
        'scope':'synthetic nonredundant bent-frame two-top rovibrational spectrum and exact transport; no two-top experimental fit',
        'platform':platform.platform(),'python':platform.python_version(),'blas_threads':1,
        'group_order':36,'spectra':spectra,'transport_projected_energy_error_MHz':transport,
        'convergence_low_J1_energies_MHz':convergence,
        'grid_15_to_21_max_error_MHz':float(np.max(abs(np.array(convergence['15x15/25'])-convergence['21x21/25']))),
        'contraction_25_to_81_max_error_MHz':float(np.max(abs(np.array(convergence['9x9/25'])-convergence['9x9/81']))),
        'performance':{
            'metric_grid_points':441,'metric_loop_seconds':metric_old,'metric_batched_seconds':metric_new,
            'metric_speedup':metric_old/metric_new,'metric_tensor_max_abs_error':metric_parity,
            'contraction_dense_diagonal_seconds':t_old,'contraction_row_scaling_seconds':t_new,
            'contraction_speedup':t_old/t_new,'contraction_max_error_MHz':contraction_parity,
            'J_blocks_serial_seconds':serial,'J_blocks_two_workers_seconds':parallel,
            'J_blocks_speedup':serial/parallel,'parallel_energy_error_MHz':parallel_error,
            'assembly_backends':list(solved.assembly_backends),
            'profile_top_cumulative':[{'file':str(Path(key[0]).name),'line':key[1],'function':key[2],'calls':val[1],'cumulative_seconds':val[3]} for key,val in top],
        },
        'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in tracked},
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();report=build_report()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('status','spectra','transport_projected_energy_error_MHz','grid_15_to_21_max_error_MHz','contraction_25_to_81_max_error_MHz','performance')},indent=2))
    return int(report['status']!='pass')


if __name__=='__main__':
    raise SystemExit(main())
