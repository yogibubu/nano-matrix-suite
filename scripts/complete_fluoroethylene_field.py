"""Complete the missing mixed F4/D3 jets using the approved antipodal design.

The pre-existing eight held-outs never enter the least-squares equations.
All equations are even Hessian/dipole-Jacobian responses divided by h**2.
"""
from pathlib import Path
from itertools import combinations, permutations
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_reference import write_frozen
from fluoroethylene_higher_derivatives import extract_higher


def design(directions,indices,derivative_rows):
    return np.array([[np.prod(direction[list(set(ids)-set(row))])
        if set(row)<=set(ids) else 0. for ids in indices]
        for direction in directions for row in derivative_rows])


def solve(directions,quartics,cubics,even_hessian,even_jacobian):
    """Residuals already exclude the known semidiagonal terms and h**2."""
    pairs=list(combinations(range(12),2))
    ah=design(directions,quartics,pairs)
    rhs=np.array([[matrix[i,j] for i,j in pairs] for matrix in even_hessian]).reshape(-1)
    f4=np.zeros((12,)*4);d3=np.zeros((3,12,12,12));records={}
    def fit(matrix,target,key):
        values,_,rank,singular=np.linalg.lstsq(matrix,target,rcond=1e-10)
        if rank!=matrix.shape[1]:raise ValueError('mixed response design is rank deficient: '+key)
        records[key]=dict(rank=int(rank),unknowns=matrix.shape[1],observations=matrix.shape[0],
            condition_number=float(singular[0]/singular[-1]),
            maximum_equation_residual=float(np.max(abs(matrix@values-target))))
        return values
    for ids,value in zip(quartics,fit(ah,rhs,'F4')):
        for perm in permutations(ids):f4[perm]=value
    for component,character in enumerate((1,1,-1)):
        ids_list=cubics[str(character)]
        ad=design(directions,ids_list,[(i,) for i in range(12)])
        rhs=even_jacobian[:,component,:].reshape(-1)
        for ids,value in zip(ids_list,fit(ad,rhs,'D3_'+str(component))):
            for perm in permutations(ids):d3[(component,*perm)]=value
    return f4,d3,records


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--base',choices=['fine','richardson','partial6'],default='fine',
        help='Richardson uses the two already acquired single-axis steps; no new electronic points')
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve()
    plan_path=root/'proposed_mixed_completion.json';digest=hashlib.sha256(plan_path.read_bytes()).hexdigest()
    auth=json.loads((root/'mixed_completion_authorization.json').read_text())
    if auth.get('approved') is not True or auth['plan_sha256']!=digest:
        raise ValueError('this completion requires approval of its exact acquisition plan')
    plan=json.loads(plan_path.read_text());points=plan['points']
    values=json.loads((root/'mixed_acquired_derivatives.json').read_text())
    data=dict(np.load(root/'field_fine.npz'))
    base_sources={'fine':hashlib.sha256((root/'field_fine.npz').read_bytes()).hexdigest()}
    higher_record=None
    if a.base in ('richardson','partial6'):
        coarse=dict(np.load(root/'field_coarse.npz'))
        base_sources['coarse']=hashlib.sha256((root/'field_coarse.npz').read_bytes()).hexdigest()
        for key in ('force3_cm','force4_cm','dipole2_debye','dipole3_debye'):
            data[key]=(4*data[key]-coarse[key])/3
    if a.base=='partial6':
        higher,higher_record=extract_higher(root)
        data.update(force5_cm=higher['F5'],force6_cm=higher['F6'],dipole4_debye=higher['D4'],dipole5_debye=higher['D5'])
    h=plan['step_dimensionless'];directions=[];rh=[];rj=[]
    for i in range(12):
        minus,plus=points[2*i:2*i+2]
        qm,qp=np.array(minus['q']),np.array(plus['q'])
        if not np.allclose(qm,-qp,atol=1e-14,rtol=0):raise ValueError('non-antipodal pair')
        directions.append(qp/h)
        vm,vp=values[minus['name']],values[plus['name']]
        for point,value in [(minus,vm),(plus,vp)]:
            source=root/(point['name']+'.fchk')
            if hashlib.sha256(source.read_bytes()).hexdigest()!=value['fchk_sha256']:
                raise ValueError('acquired source fingerprint changed')
        known_h=data['force2_cm']+.5*np.einsum('ijkl,k,l->ij',data['force4_cm'],qp,qp)
        known_j=data['dipole1_debye']+.5*np.einsum('aijk,j,k->ai',data['dipole3_debye'],qp,qp)
        if a.base=='partial6':
            known_h+=np.einsum('ijklmn,k,l,m,n->ij',data['force6_cm'],qp,qp,qp,qp,optimize=True)/24
            known_j+=np.einsum('aijklm,j,k,l,m->ai',data['dipole5_debye'],qp,qp,qp,qp,optimize=True)/24
        rh.append((.5*(np.array(vm['hessian_cm'])+np.array(vp['hessian_cm']))-known_h)/h**2)
        rj.append((.5*(np.array(vm['dipole_jacobian_debye'])+np.array(vp['dipole_jacobian_debye']))-known_j)/h**2)
    f4,d3,records=solve(np.array(directions),plan['unknown_all_distinct_quartics'],
        plan['unknown_all_distinct_dipole_cubics'],np.array(rh),np.array(rj))
    data['force4_cm']=data['force4_cm']+f4
    data['dipole3_debye']=data['dipole3_debye']+d3
    for ids in plan['unknown_all_distinct_quartics']:
        for perm in permutations(ids):data['force4_coverage'][perm]=True
    # D3 coverage describes acquired modal triples; the component-specific
    # symmetry projection remains explicit in the acquisition plan.
    for triples in plan['unknown_all_distinct_dipole_cubics'].values():
        for ids in triples:
            for perm in permutations(ids):data['dipole3_coverage'][perm]=True
    label={'fine':'complete','richardson':'complete_richardson','partial6':'complete_partial6'}[a.base]
    target=root/f'field_{label}.npz'
    np.savez_compressed(target,**data)
    record=dict(schema='matrix.fluoroethylene.mixed_completion_fit.v1',host=host,
        approved_plan_sha256=digest,base_field_sha256=base_sources['fine'],base_sources=base_sources,
        single_axis_derivative_scheme=a.base,
        identifiable_higher_derivatives=higher_record,
        field_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),response_fit=records,
        coverage='all symmetry-allowed F4 and D3 terms; full F3 and D2 from fine single-mode stencil',
        completion_policy='approved-mixed-antipodal-Hermite-completion.v1',
        residual_force_retained=True,heldout_points_used_for_fit=0,
        source_fchk_sha256={name:value['fchk_sha256'] for name,value in values.items()},
        qualification='independent validation required; response coverage is not an accuracy guarantee')
    write_frozen(root/f'field_{label}_fit.json',record)
    print(json.dumps(records,indent=2),flush=True)
    print('COMPLETE FIELD FIT WRITTEN; independent validation still required',flush=True)


if __name__=='__main__':main()
