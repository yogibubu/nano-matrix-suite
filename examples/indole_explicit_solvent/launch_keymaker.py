"""Prepare immutable KEYMAKER requests, then run its existing MIFUNE bridge."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from matrix_mifune import RigidBodyState
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR
from matrix_epoc.boundary import build_boundary_request,boundary_signature,ANGSTROM_TO_BOHR as BOUNDARY_A2B
from matrix_gui.owner_engines.owner_bridge import _rigid_checkpoint_payload,ENGINE_CONFIG_SCHEMA
from prepare import atomic_json,sha
from keymaker_engine import build_engine


def main():
    p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('parameters',type=Path)
    p.add_argument('qualification',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--engine-factory',default='keymaker_engine:build_engine');p.add_argument('--steps',type=int,default=200000);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--replicas',type=int,nargs='+',default=[1,2,3,4]);p.add_argument('--resume',action='store_true');a=p.parse_args()
    assert platform.node()=='oracle.sns.it' or (platform.system()=='Darwin' and platform.machine()=='arm64' and 'Mac' in platform.node())
    prepared=a.prepared.resolve();parameters=a.parameters.resolve();qualification=a.qualification.resolve();out=a.output.resolve()
    q=json.loads(qualification.read_text());assert q['status']=='PASS'
    assert q['prepared_sha256']==sha(prepared/'prepared.json') and q['parameters_sha256']==sha(parameters)
    prep=json.loads((prepared/'prepared.json').read_text());axes=np.array(prep['ellipsoid_semiaxes_angstrom'])
    original=json.loads((prepared/'keymaker_boundary.json').read_text());param=json.loads(parameters.read_text());ncore=len(param['solute_atoms'])
    out.mkdir(exist_ok=True,parents=True)
    previous=None
    if (out/'jobs.json').exists():
        if not a.resume:raise RuntimeError('Existing batch: inspect and resume; duplicate launch forbidden')
        previous=json.loads((out/'jobs.json').read_text());assert previous['qualification_sha256']==sha(qualification)
        for job in previous['jobs']:
            try:os.kill(job['pid'],0)
            except ProcessLookupError:pass
            else:raise RuntimeError('A previous replica process is still active; no duplicate launch')
        atomic_json(out/f'jobs_before_resume_{a.steps}.json',previous)
    jobs=[]
    for replica in a.replicas:
        folder=out/f'replica_{replica}';folder.mkdir(exist_ok=bool(previous))
        r=next(r for r in prep['replicas'] if r['replica']==replica)
        initial=prepared/f'replica_{replica}/initial_state.json';assert sha(initial)==r['initial_state_sha256']
        state=RigidBodyState.from_state_dict(json.loads(initial.read_text()));xyz=state.atomic_coordinates_bohr()/BOUNDARY_A2B
        packing=deepcopy(original['packing']);packing['parent_assembly_sha256']=packing['sha256']
        packing['instances']=[dict(role='solute',elements=[v['element'] for v in param['solute_atoms']],coordinates_angstrom=xyz[:ncore].tolist())]
        packing['instances'] += [dict(role='solvent',elements=['O','H','H'],coordinates_angstrom=w.tolist()) for w in xyz[ncore:].reshape(-1,3,3)]
        packing['retained_solvent_count']=r['water_count'];packing['initial_state_sha256']=sha(initial)
        packing.pop('sha256');packing['sha256']=hashlib.sha256(json.dumps(packing,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        boundary=build_boundary_request(dict(kind='ellipsoid',center_angstrom=[0.,0.,0.],
            semiaxes_angstrom=(axes*ANGSTROM_TO_BOHR/BOUNDARY_A2B).tolist(),rotation=np.eye(3).tolist(),dielectric=78.4),
            xyz,'MOLECULAR_DYNAMICS',geometry_source='ARCHITECT_ICE_SPHERICAL_PARENT_KEYMAKER_TWO_SHELL',packing=packing)
        molecule_paths=[]
        for name,instance in zip(['solute','water'],[packing['instances'][0],packing['instances'][1]]):
            path=folder/f'{name}.xyz';rows=zip(instance['elements'],instance['coordinates_angstrom'])
            path.write_text(str(len(instance['elements']))+'\nFrozen KEYMAKER geometry witness\n'+''.join(f'{e} {v[0]:.16g} {v[1]:.16g} {v[2]:.16g}\n' for e,v in rows))
            molecule_paths.append(str(path))
        settings=dict(parameters=str(parameters),prepared=str(prepared),qualification=str(qualification),
            replica=replica,water_count=r['water_count'],axes_angstrom=axes.tolist(),electrostatic_backend=q['backend'])
        factory=a.engine_factory;module,name=factory.split(':');engine=getattr(importlib.import_module(module),name)(settings)
        request=dict(schema='matrix.keymaker.simulation_request.v1',sampler='MOLECULAR_DYNAMICS',
            protocol_id='solution-md-fixed-solute-ellipsoid.v1',molecule_count=r['water_count']+1,
            molecules=[dict(role='solute',count=1,xyz_path=molecule_paths[0]),dict(role='solvent',count=r['water_count'],xyz_path=molecule_paths[1])],boundary=boundary,
            search=dict(intramolecular_geometry='fixed'),
            parameters=dict(steps=a.steps,timestep_femtosecond=.5,temperature_kelvin=300.,
                friction_per_femtosecond=.001,ensemble='NVT',seed=r['seed'],sample_every=200,
                checkpoint_every_steps=2000,collision_guard=False,resume=True),
            qualification_sha256=sha(qualification),phase='equilibration')
        if previous:
            saved_request=json.loads((folder/'request.json').read_text())
            assert saved_request['boundary']==boundary
            assert saved_request['qualification_sha256']==sha(qualification)
            assert a.steps>=saved_request['parameters']['steps']
        ack=engine.configure_keymaker_simulation(request=request,boundary=boundary)
        atomic_json(folder/'request.json',request)
        atomic_json(folder/'engines.json',dict(schema=ENGINE_CONFIG_SCHEMA,engines=dict(MIFUNE=dict(factory=factory,settings=settings))))
        # Bootstrap the original prepared state through the existing v2 owner:
        # velocities, masses, fixed pose and both random streams are retained.
        if not previous:
            atomic_json(folder/'mifune-checkpoint.json',_rigid_checkpoint_payload(state,boundary,boundary_signature(boundary),None,
            dict(factory=factory,source=str(folder/'engines.json')),ack,2000,r['seed'],None))
            np.savez_compressed(folder/'mifune-trajectory.npz',schema=np.asarray('matrix.keymaker.mifune_rigid_trajectory.v1'),
            boundary_signature=np.asarray(boundary_signature(boundary)),frames_bohr=np.empty((0,len(xyz),3)),
            potential_energy_hartree=np.empty(0),sample_steps=np.empty(0,dtype=np.int64))
        else:
            checkpoint=json.loads((folder/'mifune-checkpoint.json').read_text())
            assert checkpoint['boundary_signature']==boundary_signature(boundary)
            assert (folder/'mifune-trajectory.npz').is_file()
        env=dict(os.environ,MATRIX_KEYMAKER_ENGINE_CONFIG=str(folder/'engines.json'),OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        command=[sys.executable,'-m','matrix_gui.owner_engines.owner_bridge','mifune',str(folder/'request.json')]
        with (folder/'run.log').open('ab') as stream:
            job=subprocess.Popen(command,env=env,cwd=Path(__file__).resolve().parent,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append(dict(replica=replica,pid=job.pid,command=command,request=str(folder/'request.json'),log=str(folder/'run.log')))
    atomic_json(out/'jobs.json',dict(status='LAUNCHED_NOT_COMPLETED',host=platform.node(),backend=q['backend'],
        protocol_id='solution-md-fixed-solute-ellipsoid.v1',qualification_sha256=sha(qualification),
        launcher_sha256=sha(__file__),production_started=False,jobs=jobs))
    print(out/'jobs.json')


if __name__=='__main__':main()
