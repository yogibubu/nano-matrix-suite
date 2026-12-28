"""Same 73 electronic jets: full Hermite PES/DMS fit in nonlinear coordinates.

No held-out point enters the fit. Reference E/G/H and dipole/J are exact
constraints, including the force contraction with the inverse-map Hessian.
The inverse uses rotation-invariant bonds/angles/dihedrals, no SVD derivative.
"""
from pathlib import Path
from itertools import combinations_with_replacement,permutations
from math import factorial
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import lstsq
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import FluoroethyleneGeometry
from fluoroethylene_acquire import EH
from matrix_dvr.analytic_fit_policy import validate_sample_plan


def inverse_torch(geometry):
    import torch
    origin=torch.tensor(geometry.origin);tangent=torch.tensor(geometry.tangent)
    chart=torch.tensor(geometry.chart_origin);inverse=torch.tensor(np.linalg.inv(geometry.normal_chart))
    def value(q):
        x=origin+torch.einsum('aik,k->ai',tangent,q)
        v=torch.stack((x[1]-x[0],x[3]-x[0],x[4]-x[0],x[2]-x[1],x[5]-x[1]))
        radii=torch.linalg.vector_norm(v,dim=1);ez=v[0]/radii[0]
        ex=v[1]-torch.dot(v[1],ez)*ez;ex=ex/torch.linalg.vector_norm(ex)
        ey=torch.linalg.cross(ez,ex)
        cosine=(v[1:]@ez)/radii[1:]*torch.tensor([1.,1.,-1.,-1.])
        px=v[2:]@ex;py=v[2:]@ey
        hx,fx,gx=px.unbind();hy,fy,gy=py.unbind()
        torsions=torch.stack((torch.atan2(-hy,-hx),torch.atan2(fy,fx),
            torch.atan2(-(gy*fx-gx*fy),-(gx*fx+gy*fy))))
        u=torch.cat((torch.log(radii),.5*(torch.log1p(-cosine)-torch.log1p(cosine)),torsions))
        return inverse@(u-chart)
    return value


def basis(points,powers,scale):
    z=points/scale;count,dimension=points.shape;terms=len(powers)
    def evaluate(exponents):
        values=np.ones((count,len(exponents)))
        for i in range(dimension):values*=z[:,i,None]**exponents[None,:,i]
        return values
    v=evaluate(powers);g=np.zeros((count,dimension,terms));h=np.zeros((count,dimension,dimension,terms))
    for i in range(dimension):
        active=powers[:,i]>0;p=powers[active].copy();factor=p[:,i].copy();p[:,i]-=1
        g[:,i,active]=evaluate(p)*factor/scale
        for j in range(i+1):
            active=(powers[:,i]>0)&(powers[:,j]>(i==j));p=powers[active].copy()
            factor=p[:,i]*(p[:,j]-(i==j));p[:,i]-=1;p[:,j]-=1
            h[:,i,j,active]=evaluate(p)*factor/scale**2
            if i!=j:h[:,j,i]=h[:,i,j]
    return v,g,h


def exponents(degrees,chars,character,*,partial_higher=False):
    ids=[ids for degree in degrees for ids in combinations_with_replacement(range(12),degree)
        if np.prod(chars[list(ids)])==character and (not partial_higher or degree<5
            or max(np.bincount(ids,minlength=12))>=degree-2)]
    return ids,np.array([np.bincount(row,minlength=12) for row in ids])


def tensors(coefficients,indices,scale,degrees):
    result={degree:np.zeros((12,)*degree) for degree in degrees}
    for coefficient,ids in zip(coefficients,indices):
        powers=np.bincount(ids,minlength=12)
        raw=coefficient*np.prod([factorial(int(n)) for n in powers])/scale**len(ids)
        for perm in set(permutations(ids)):result[len(ids)][perm]=raw
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--partial-higher',action='store_true',help='also fit only identifiable repeated-index fifth/sixth terms from the existing two-step stencil')
    p.add_argument('--derivative-only',action='store_true',help='fit source gradients/Hessians; keep electronic energies as consistency checks, with reference E fixed')
    p.add_argument('--polynomial-chart',choices=['curvilinear','rectilinear'],default='curvilinear',
        help='matched rectilinear control uses the exact same source points, constraints and residual weights')
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve()
    auth=json.loads((root/'mixed_completion_authorization.json').read_text())
    if auth.get('approved') is not True or auth['plan_sha256']!=hashlib.sha256((root/'proposed_mixed_completion.json').read_bytes()).hexdigest():
        raise ValueError('approved finite mixed acquisition required')
    ref=json.loads((root/'reference.json').read_text());geometry=FluoroethyleneGeometry(ref)
    values=json.loads((root/'acquired_derivatives.json').read_text())
    values.update(json.loads((root/'mixed_acquired_derivatives.json').read_text()))
    original=json.loads((root/'vpt2_acquisition_plan.json').read_text())
    extension=json.loads((root/'proposed_mixed_completion.json').read_text())
    points=[row for row in original['points'] if row['role']!='heldout']+extension['points']
    if len(points)!=73:raise ValueError('exactly the 73 acquired derivative points are required')
    validate_sample_plan(sample_count=81,sample_budget=81,adaptive_qm=False)
    q=np.array([point['q'] for point in points]);rows=[values[point['name']] for point in points]
    for point,row in zip(points,rows):
        if hashlib.sha256((root/(point['name']+'.fchk')).read_bytes()).hexdigest()!=row['fchk_sha256']:
            raise ValueError('electronic jet source changed')
    import torch
    from torch.func import vmap,jacfwd
    from matrix_dvr.eckart_jet import audit_coordinate_jet
    torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
    inverse=inverse_torch(geometry);qt=torch.tensor(q)
    qc=vmap(inverse)(qt).detach().numpy()
    jac=vmap(jacfwd(inverse))(qt).detach().numpy()
    second=vmap(jacfwd(jacfwd(inverse)))(qt).detach().numpy()
    independent,jac_independent=geometry.inverse_rectilinear(q,jacobian=True)
    value_error=float(np.max(abs(qc-independent)));jac_error=float(np.max(abs(jac-jac_independent)))
    audit=audit_coordinate_jet(lambda delta:geometry.inverse_rectilinear(delta).reshape(-1),jac[0],second[0],step=1e-4)
    if value_error>1e-10 or jac_error>1e-9 or not audit['passed']:
        raise ValueError(('inverse coordinate jets failed independent qualification',value_error,jac_error,audit))
    if a.polynomial_chart=='rectilinear':
        qc=q.copy();jac=np.broadcast_to(np.eye(12),(len(q),12,12)).copy()
        second=np.zeros((len(q),12,12,12))
    center=values['vinyl_freq'];inv0=np.linalg.inv(jac[0])
    f1=inv0.T@np.array(center['gradient_cm'])
    f2=inv0.T@(np.array(center['hessian_cm'])-np.einsum('a,aij->ij',f1,second[0]))@inv0
    d0=np.array(center['dipole_debye']);d1=np.array(center['dipole_jacobian_debye'])@inv0
    energy=np.array([(row['energy_hartree']-center['energy_hartree'])*EH for row in rows])
    gradient=np.array([row['gradient_cm'] for row in rows]);hessian=np.array([row['hessian_cm'] for row in rows])
    dipole=np.array([row['dipole_debye'] for row in rows]);dipjac=np.array([row['dipole_jacobian_debye'] for row in rows])
    chars=np.array(ref['mode_reflection_characters']);scale=.08;fit_records={}
    def solve(matrix,target,name):
        coefficient,_,rank,singular=lstsq(matrix,target,cond=1e-10,lapack_driver='gelsd')
        if rank!=matrix.shape[1]:raise ValueError(('curvilinear Hermite fit rank deficient',name,rank,matrix.shape))
        fit_records[name]=dict(observations=matrix.shape[0],unknowns=matrix.shape[1],rank=int(rank),
            condition_number=float(singular[0]/singular[-1]),maximum_scaled_training_residual=float(np.max(abs(matrix@coefficient-target))))
        return coefficient
    degrees=(3,4,5,6) if a.partial_higher else (3,4)
    ids,powers=exponents(degrees,chars,1,partial_higher=a.partial_higher);v,g,h=basis(qc,powers,scale)
    gr=np.einsum('pai,pam->pim',jac,g,optimize=True)
    hr=np.einsum('pai,pabm,pbj->pijm',jac,h,jac,optimize=True)+np.einsum('paij,pam->pijm',second,g,optimize=True)
    base_g=f1+qc@f2.T;base_v=qc@f1+.5*np.einsum('pi,ij,pj->p',qc,f2,qc)
    base_gr=np.einsum('pai,pa->pi',jac,base_g)
    base_hr=np.einsum('pai,ab,pbj->pij',jac,f2,jac)+np.einsum('paij,pa->pij',second,base_g)
    upper=np.triu_indices(12)
    matrices=[scale*gr.reshape(-1,len(ids)),scale**2*hr[:,upper[0],upper[1]].reshape(-1,len(ids))]
    targets=[scale*(gradient-base_gr).reshape(-1),scale**2*(hessian-base_hr)[:,upper[0],upper[1]].reshape(-1)]
    if not a.derivative_only:matrices.insert(0,v);targets.insert(0,energy-base_v)
    matrix=np.concatenate(matrices);target=np.concatenate(targets)
    fitted=tensors(solve(matrix,target,'PES'),ids,scale,degrees)
    data=dict(force1_cm=f1,force2_cm=f2,force3_cm=fitted[3],force4_cm=fitted[4],
        force4_coverage=np.ones((12,)*4,bool),dipole0_debye=d0,dipole1_debye=d1,
        dipole2_debye=np.zeros((3,12,12)),dipole3_debye=np.zeros((3,12,12,12)),
        dipole3_coverage=np.ones((12,)*3,bool),polynomial_chart=np.array(a.polynomial_chart))
    for degree in degrees:
        if degree>4:data[f'force{degree}_cm']=fitted[degree]
    base_d=d0+qc@d1.T;base_dj=np.einsum('ca,pai->pci',d1,jac)
    for component,character in enumerate((1,1,-1)):
        ids,powers=exponents((2,3),chars,character);v,g,_=basis(qc,powers,scale)
        gr=np.einsum('pai,pam->pim',jac,g,optimize=True)
        matrix=np.concatenate((v,scale*gr.reshape(-1,len(ids))))
        target=np.r_[dipole[:,component]-base_d[:,component],scale*(dipjac[:,component]-base_dj[:,component]).reshape(-1)]
        fitted=tensors(solve(matrix,target,'DMS_'+str(component)),ids,scale,(2,3))
        data['dipole2_debye'][component]=fitted[2];data['dipole3_debye'][component]=fitted[3]
    label='curvilinear_partial6' if a.partial_higher else 'curvilinear_fit'
    if a.polynomial_chart=='rectilinear':label=label.replace('curvilinear','rectilinear')
    if a.derivative_only:label+='_derivative_only'
    path=root/f'field_{label}.npz';np.savez_compressed(path,**data)
    report=dict(host=host,schema='matrix.fluoroethylene.curvilinear_Hermite_fit.v1',
        training_points=73,heldout_points_used_for_fit=0,
        polynomial_chart=geometry.chart_kind if a.polynomial_chart=='curvilinear' else 'Eckart rectilinear normal coordinates',
        field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),fits=fit_records,
        inverse_map_value_error=value_error,inverse_map_jacobian_error=jac_error,inverse_coordinate_jet_audit=audit,
        reference_force_contraction_retained=True,reference_jets_exactly_constrained=True,
        electronic_energies_used_for_fit=not a.derivative_only,
        source_fchk_sha256={point['name']:row['fchk_sha256'] for point,row in zip(points,rows)},
        protocol='dvr-sparse-analytic-fit.v1',automatic_QM_enrichment=False,
        higher_derivative_coverage='only fifth/sixth terms with at least three/four repeated indices' if a.partial_higher else 'none',
        scope='independent held-out qualification required; no claim of complete sextic derivatives')
    (root/f'field_{label}_fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(fit_records,indent=2),flush=True)


if __name__=='__main__':main()
