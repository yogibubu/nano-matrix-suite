"""Prepare fixed-orientation radial inputs for the demonstrated scan fitter.

Proposal only: no electronic job is launched and no existing role is changed.
One retained training orientation per existing contact region is completed at
the already declared five radial nodes. Geometry alone selects the first ray
with the original hard-overlap exclusion satisfied at every node.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def prepare(case_path,root,output):
    host_identity()
    from matrix_core import sha256_file
    case=json.loads(case_path.read_text())
    source=root/'electronic/request.json';request=json.loads(source.read_text())
    construction=json.loads((root/'construction.json').read_text())
    groups=[np.array(g)-1 for g in construction['fragment_atoms']]
    ia,ib=case['reference_atoms_zero_based'];nodes=request['radial_nodes_angstrom']
    regions=sorted({j['contact_owner'] for j in request['jobs'] if j['role']=='training'})
    rays=[];jobs=[]
    for region in regions:
        candidates=sorted((j for j in request['jobs'] if j['role']=='training'
            and j.get('design_block')=='radial' and j.get('radial_index')==0
            and j['contact_owner']==region),key=lambda j:j['id'])
        chosen=None
        for parent in candidates:
            x=np.array(parent['coordinates_angstrom']);axis=x[ib]-x[ia];radius=np.linalg.norm(axis);axis/=radius
            if abs(radius-nodes[0])>1.e-8:raise ValueError('retained anchor is not at the first declared radial node')
            points=[]
            for node in nodes:
                moved=x.copy()
                if abs(node-radius)>1.e-10:moved[groups[1]]+=(node-radius)*axis
                minimum=float(np.linalg.norm(moved[groups[0]][:,None]-moved[groups[1]][None,:],axis=2).min())
                points.append((node,moved,minimum))
            if all(p[2]>=1.3 for p in points):chosen=(parent,points);break
        if chosen is None:raise ValueError('no geometrically admissible retained radial anchor for region '+str(region))
        parent,points=chosen
        rays.append(dict(region=region,parent_id=parent['id'],reused_radial_node=0,
                         nodes_angstrom=list(nodes),minimum_pair_distances_angstrom=[p[2] for p in points]))
        for k,(_,coordinates,minimum) in enumerate(points[1:],1):
            job=dict(parent,id=f'fixed_ray_region{region}_node{k}',design_block='fixed_orientation_radial',
                radial_index=k,coordinates_angstrom=coordinates.tolist(),source_training_id=parent['id'])
            jobs.append(job)
    retained=[np.array(j['coordinates_angstrom']) for j in request['jobs'] if j['role']!='separated_fragment']
    proposed=[]
    for job in jobs:
        x=np.array(job['coordinates_angstrom'])
        if any(np.allclose(x,old,atol=1.e-10,rtol=0) for old in retained):
            raise ValueError('proposed point already exists: reuse its original role and result')
        if any(np.allclose(x,other,atol=1.e-10,rtol=0) for other in proposed):
            raise ValueError('duplicate geometry in the fixed radial proposal')
        proposed.append(x)
    proposal=dict(schema='matrix.vrc.demonstrated-scan-input-proposal.v1',proposal_only=True,
        authorized=False,launched=False,case_sha256=sha256_file(case_path),
        parent_request_sha256=sha256_file(source),parent_request=str(source),
        selection='first retained training anchor per contact region with geometric overlap check at all five existing nodes',
        radial_nodes_angstrom=nodes,rays=rays,jobs=jobs,new_nuclear_geometries=len(jobs),
        retained_training_count=request['training_count'],retained_control_count=request['excluded_count'],
        controls_unchanged=True,excluded_targets_used=False,fitted_field_used_for_selection=False,
        scientific_fitting_procedure='verified original CH3OH/OH Exp-PE/Gauss, absolute-ridge Hermite and monotone C2 scan completion',
        electronic_method_unchanged=True,fit_energy_gate_hartree=1.e-4,fit_gradient_gate_au=1.e-4,
        automatic_budget_expansion=False,requires_explicit_user_approval=True)
    if output.exists():
        if json.loads(output.read_text())!=proposal:raise ValueError('existing fixed proposal changed')
    else:output.write_text(json.dumps(proposal,indent=2)+'\n')
    print(json.dumps({k:v for k,v in proposal.items() if k not in ('jobs','rays')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('case','root','output'):parser.add_argument(name,type=Path)
    a=parser.parse_args();prepare(a.case.resolve(),a.root.resolve(),a.output.resolve())
