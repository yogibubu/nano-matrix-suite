#!/usr/bin/env python3
"""Prepare the next coupled block and audit its interaction with the saved core.

Frozen analytic ZAFF evaluations only. This prepares the S0 two-mode component,
not a five-mode rate or a replacement for the saved converged three-mode core.
"""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import resource
import signal
import socket
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--overlay',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    def expired(*_):raise TimeoutError('120 second preparation budget exhausted')
    signal.signal(signal.SIGALRM,expired);signal.alarm(120)
    a.output.mkdir(parents=True,exist_ok=False)
    sys.path[:0]=[str(a.overlay)]+[str(d) for d in (a.campaign/'packages').glob('*/src')]
    from scipy.linalg import eigh
    from matrix_architect.native_pic_field import load_native_pic_field
    from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
    from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
    from matrix_gf.harmonic import CM_PER_HARTREE
    started=time.perf_counter()
    manifest=json.loads((a.source/'paper-models/manifest.json').read_text())
    record=next(r for r in manifest['states'] if r['state']=='S0')
    field_path=Path(record['field']);digest=hashlib.sha256(field_path.read_bytes()).hexdigest()
    if digest!=record['field_sha256']:raise ArithmeticError('frozen field checksum differs')
    field=load_native_pic_field(field_path);plan=CompiledNativeEnergyPlan(field)
    with np.load(a.source/'final/S0/one-dimensional/frame.npz') as data:
        geometry=data['reference_angstrom'];displacements=data['displacements_angstrom']
        frequencies=data['frequencies_cm']
    origin=field.energy(geometry)
    core=np.array([19,21,22]);added=np.array([16,20]);joint=np.r_[core,added]
    parent=json.loads((a.campaign/'controls/S0-E50000/hamiltonian.json').read_text())
    if parent['potential_identifier']!=digest:raise ArithmeticError('saved core uses a different frozen field')
    report=dict(completed=False,state='S0',core_modes_1based=(core+1).tolist(),
        added_modes_1based=(added+1).tolist(),joint_coordinate_order_1based=(joint+1).tolist(),
        field_sha256=digest,memory_gib=128,threads=4,new_electronic_points=0,
        original_core_recomputed=False,original_core_modified=False,
        global_harmonic_duschinsky_to_be_preserved=True,
        full_five_mode_hamiltonian_prepared=False,molecular_rate_computed=False,
        preparation_basis_controls=[],model_scope='same frozen separate-state modal frame; not a common-internal-coordinate calculation')
    report['saved_core_parent_sha256']=parent['parent_hamiltonian_sha256']
    report['remaining_modes_1based']=(np.setdiff1d(np.arange(27),joint)+1).tolist()
    report['remaining_modes_treatment']='independent anharmonic 1D; previously saved eigensystems, molecular overlap integration pending'
    report['coupling_scope']='full frozen native potential inside joint block; no added anharmonic couplings to remaining modes; preserve existing global harmonic Duschinsky'
    def potential(q):
        xyz=geometry+np.einsum('pm,mac->pac',q,displacements)
        return (plan.energies(xyz,workers=4)-origin)*CM_PER_HARTREE
    try:
        with threadpool_limits(4):
            states=[]
            for cap,quad in ((12,24),(16,32)):
                def block_potential(q):
                    full=np.zeros((len(q),27));full[:,added]=q
                    return potential(full)
                begin=time.perf_counter()
                h=build_native_modal_hamiltonian(frequencies[added],block_potential,
                    potential_identifier=digest,maximum_total_quanta=cap,
                    maximum_harmonic_energy_cm=float(cap*max(frequencies[added])+1),
                    quadrature_points=quad,maximum_states=512,maximum_grid_points=2048,
                    maximum_workspace_bytes=1024**3)
                energies,vectors=eigh(h.dense_matrix_view)
                np.savez_compressed(a.output/f'S0-added17-21-cap{cap}.npz',basis=h.basis,
                    frequencies_cm=h.frequencies_cm,energies_cm=energies,eigenvectors=vectors)
                states.append((h,energies,vectors))
                report['preparation_basis_controls'].append(dict(maximum_total_quanta=cap,
                    quadrature_points=quad,states=len(energies),seconds=time.perf_counter()-begin))
            old,e0,u0=states[0];new,e1,u1=states[1]
            lookup={tuple(row):i for i,row in enumerate(new.basis)}
            indices=[lookup[tuple(row)] for row in old.basis]
            report['first16_maximum_energy_change_cm']=float(max(abs(e1[:16]-e0[:16])))
            report['first16_minimum_fidelity']=float(min(abs(np.sum(u0[:,:16].conj()*u1[indices,:16],axis=0))**2))
            # Inclusion-exclusion isolates interactions involving both added modes,
            # with and without displacement of the original three-mode core.
            points=np.array(list(product((-1.,0.,1.),repeat=3)))
            pair=np.array(list(product((-2.,0.,2.),repeat=2)))
            q=np.zeros((len(points)*len(pair),27))
            q[:,core]=np.repeat(points,len(pair),axis=0)
            q[:,added]=np.tile(pair,(len(points),1))
            variants=[q.copy() for _ in range(4)]
            variants[1][:,added[1]]=0;variants[2][:,added[0]]=0;variants[3][:,added]=0
            values=[potential(v) for v in variants]
            mixed=values[0]-values[1]-values[2]+values[3]
            q0=q.copy();q0[:,core]=0
            without_core=[]
            for omitted in ((),(added[1],),(added[0],),tuple(added)):
                v=q0.copy()
                if omitted:v[:,list(omitted)]=0
                without_core.append(potential(v))
            pair_only=without_core[0]-without_core[1]-without_core[2]+without_core[3]
            cross_core=values[0]-values[3]-without_core[0]+without_core[3]
            np.savez_compressed(a.output/'core-added-coupling-audit.npz',coordinates=q,
                both_added_interaction_cm=mixed,core_mediated_pair_interaction_cm=mixed-pair_only,
                core_added_interaction_cm=cross_core)
            report['coupling_audit']=dict(points=len(q),core_amplitudes=[-1.,0.,1.],
                added_amplitudes=[-2.,0.,2.],maximum_both_added_interaction_cm=float(max(abs(mixed))),
                maximum_core_mediated_pair_interaction_cm=float(max(abs(mixed-pair_only))),
                maximum_core_added_interaction_cm=float(max(abs(cross_core))),
                rate_error_bound=False,interblock_neglect_qualified=False)
            report['completed']=True
    finally:
        report['elapsed_seconds']=time.perf_counter()-started
        (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
