"""Prepare, but never execute, a finite completion of the missing mixed jets."""
from pathlib import Path
from itertools import combinations
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_reference import METHOD,ATOMS,BASIS_SHA256
from fluoroethylene_acquire import BOHR


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve()
    ref=json.loads((root/'reference.json').read_text());char=np.array(ref['mode_reflection_characters'])
    x=np.array(ref['reference_xyz_bohr']);t=np.array(ref['tangent_bohr'])
    quartics=[ids for ids in combinations(range(12),4) if np.prod(char[list(ids)])==1]
    cubics={str(sign):[ids for ids in combinations(range(12),3) if np.prod(char[list(ids)])==sign] for sign in (1,-1)}
    rng=np.random.default_rng(20261121);directions=rng.normal(size=(12,12));directions/=np.max(abs(directions),axis=1)[:,None]
    h=.08;hessian_rows=list(combinations(range(12),2));ah=[];ad={str(s):[] for s in (1,-1)}
    for d in directions:
        for ij in hessian_rows:
            ah.append([np.prod(d[list(set(ids)-set(ij))]) if set(ij)<=set(ids) else 0. for ids in quartics])
        for sign in (1,-1):
            for i in range(12):
                ad[str(sign)].append([np.prod(d[[j for j in ids if j!=i]]) if i in ids else 0. for ids in cubics[str(sign)]])
    def audit(matrix):
        matrix=np.array(matrix);s=np.linalg.svd(matrix,compute_uv=False)
        rank=int(np.count_nonzero(s>s[0]*1e-10))
        return dict(observations=matrix.shape[0],unknowns=matrix.shape[1],rank=rank,
            condition_number=float(s[0]/s[-1]),passed=bool(rank==matrix.shape[1]))
    ranks=dict(quartic=audit(ah),dipole_Aprime=audit(ad['1']),dipole_Adoubleprime=audit(ad['-1']))
    if not all(value['passed'] for value in ranks.values()):raise SystemExit(('proposed mixed design is rank deficient',ranks))
    points=[];folder=root/'proposed_mixed_inputs';folder.mkdir(exist_ok=True)
    basis=(root/'3F12red.gbs').read_text()
    assert hashlib.sha256((root/'3F12red.gbs').read_bytes()).hexdigest()==BASIS_SHA256
    for i,d in enumerate(directions):
        for sign in (-1,1):
            name=f'mixed_q{i:02d}_'+('m' if sign<0 else 'p');q=sign*h*d
            desired=x+np.einsum('aik,k->ai',t,q)
            geometry='\n'.join(atom+' '+' '.join(f'{v:.12f}' for v in row*BOHR) for atom,row in zip(ATOMS,desired))
            text=f'%oldchk={root}/vinyl_freq.chk\n%chk={root}/{name}.chk\n%nprocshared=8\n%mem=16GB\n'
            text+=METHOD+' Freq Density=Current Guess=Read\n\nProposed fluoroethylene mixed-field completion; not launched\n\n0 1\n'+geometry+'\n\n'+basis+'\n'
            path=folder/(name+'.gjf');path.write_text(text)
            points.append(dict(name=name,q=q.tolist(),input_sha256=hashlib.sha256(text.encode()).hexdigest()))
    plan=dict(schema='matrix.fluoroethylene.proposed_mixed_completion.v1',host=host,approved=False,
        purpose='identify the mixed derivatives unobservable in the completed one-mode stencil',
        maximum_new_frequency_jobs=24,additional_heldouts=0,reference_and_existing_points_reused=True,
        original_holdout_data_remain_validation_only=True,step_dimensionless=h,antipodal_directions=12,
        unknown_all_distinct_quartics=quartics,unknown_all_distinct_dipole_cubics=cubics,ranks=ranks,points=points,
        expected_coverage='all symmetry-allowed quartic mechanical and cubic vector-dipole terms',
        resources=dict(maximum_concurrent_jobs=4,threads_per_job=8,memory_GB_per_job=16),
        prior_ceiling_unchanged=108,new_total_distinct_field_geometries=81,
        protocol='dvr-sparse-analytic-fit.v1',
        approval_reason='AGENTS.md: a deficient fit does not authorize new QM points; a revised finite acquisition plan requires explicit user approval',
        quantum_jobs_launched_by_this_script=0)
    text=json.dumps(plan,indent=2)+'\n';(root/'proposed_mixed_completion.json').write_text(text)
    (root/'proposed_mixed_completion.sha256').write_text(hashlib.sha256(text.encode()).hexdigest()+'\n')
    print(json.dumps(ranks,indent=2),flush=True);print('PREPARED 24 INPUTS; NO ELECTRONIC JOB LAUNCHED',flush=True)


if __name__=='__main__':main()
