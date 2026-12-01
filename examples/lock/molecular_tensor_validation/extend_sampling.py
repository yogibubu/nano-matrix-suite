"""Extend existing one-mode Cartesian charts, preserving known QC energies."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np


def extend_one_mode_sampling(plan,energy_record,new_grid=(),*,requests=None):
    if len(plan['samples'])!=len(energy_record['energies_hartree']):
        raise ValueError('sampling plan and energy record sizes differ')
    requested=np.asarray(new_grid,float)
    if requested.ndim!=1 or not np.all(np.isfinite(requested)) or len(set(requested))!=len(requested):
        raise ValueError('distinct finite extension coordinates required')
    result=deepcopy(plan);energies=list(energy_record['energies_hartree']);added=[]
    chart_keys={(c['component'],i) for c in plan['components']
                for i in range(len(plan['path_coordinates_sqrt_amu_angstrom']))}
    if requests is not None and (len(requested) or set(requests)-chart_keys):
        raise ValueError('targeted requests must reference existing charts without a global grid')
    for component in plan['components']:
        for image in range(len(plan['path_coordinates_sqrt_amu_angstrom'])):
            local_requested=np.asarray(requests.get((component['component'],image),()) if requests is not None else requested,float)
            if local_requested.ndim!=1 or not np.all(np.isfinite(local_requested)) or len(set(local_requested))!=len(local_requested):
                raise ValueError('distinct finite extension coordinates required for each chart')
            if not len(local_requested):continue
            rows=[s for s in plan['samples'] if s['component']==component['component'] and s['path_index']==image]
            q=np.array([s['dimensionless_transverse_coordinates'][0] for s in rows])
            xyz=np.asarray([s['geometry_angstrom'] for s in rows])
            if len(q)<3 or len(set(q))!=len(q) or not np.any(q==0):
                raise ValueError('complete one-mode chart with one origin required')
            design=np.column_stack([np.ones(len(q)),q])
            coefficient=np.linalg.lstsq(design,xyz.reshape(len(q),-1),rcond=None)[0]
            if np.max(abs(design@coefficient-xyz.reshape(len(q),-1)))>1e-10:
                raise ValueError('existing samples are not one consistent affine Cartesian chart')
            origin=deepcopy(rows[np.flatnonzero(q==0)[0]])
            for value in local_requested:
                if np.any(q==value):continue
                sample=deepcopy(origin)
                sample['dimensionless_transverse_coordinates']=[float(value)]
                sample['geometry_angstrom']=(coefficient[0]+value*coefficient[1]).reshape(xyz.shape[1:]).tolist()
                added.append(sample)
    # Close domains progressively; resuming the same manifest never changes order.
    added.sort(key=lambda s:(abs(s['dimensionless_transverse_coordinates'][0]),s['component'],s['path_index'],s['dimensionless_transverse_coordinates'][0]))
    result['samples'].extend(added)
    result['dimensionless_grid']=sorted(set(plan['dimensionless_grid'])|{s['dimensionless_transverse_coordinates'][0] for s in added})
    result['sampling_layout']='per-chart sample coordinates; dimensionless_grid is their union, not a full tensor grid'
    energies.extend([None]*len(added))
    result['extension_provenance']=dict(original_points=len(plan['samples']),new_points=len(added),
        chart='original affine Cartesian displacement including its original mass/frequency scaling',
        electronic_model=energy_record['electronic_model'])
    return result,dict(energy_record,energies_hartree=energies,
        source='existing source energies plus restartable domain-extension campaign')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--energies',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--coordinates',type=float,nargs='+',required=True)
    args=parser.parse_args();plan=json.loads(args.plan.read_text());energies=json.loads(args.energies.read_text())
    plan,energies=extend_one_mode_sampling(plan,energies,args.coordinates)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'sampling_plan.json').write_text(json.dumps(plan,indent=2,allow_nan=False)+'\n')
    (args.out/'initial_energies.json').write_text(json.dumps(energies,indent=2,allow_nan=False)+'\n')
    provenance=dict(schema='matrix.lock.domain_extension_campaign.v1',
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.plan,args.energies)},
        **plan['extension_provenance'])
    (args.out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance))
