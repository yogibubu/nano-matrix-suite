"""Frozen two-step conventional VPT2 acquisition; MAC-STUDIO only.

49 Hessian/dipole-Jacobian points including the completed reference. Eight
independent Force points validate the resident analytic model. Full quartics
and cubic dipole terms outside semidiagonal coverage are not claimed known.
"""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_reference import execute,METHOD,ATOMS,write_frozen
from matrix_gaussian.fchk import read_gaussian_fchk,lower_to_symmetric
from matrix_qm.normal_modes import cartesian_normal_modes_from_hessian,HESSIAN_EIGENVALUE_TO_CM
from matrix_dvr.analytic_fit_policy import validate_sample_plan

EH=219474.6313705;BOHR=.529177210903;DEBYE=2.541746473


def reference(root):
    path=root/'reference.json'
    if path.exists():
        data=json.loads(path.read_text())
        if data['fchk_sha256']!=hashlib.sha256((root/'vinyl_freq.fchk').read_bytes()).hexdigest():
            raise ValueError('reference checkpoint changed')
        return data
    f=read_gaussian_fchk(root/'vinyl_freq.fchk');m=f.masses_amu
    x=f.cartesian_coordinates_bohr;x=x-np.average(x,axis=0,weights=m)
    h=lower_to_symmetric(f.cartesian_hessian_lower)
    modes=cartesian_normal_modes_from_hessian(h,m,x)
    w=modes.frequencies_cm
    if len(w)!=12 or w.min()<=0:raise ValueError(('reference is not a twelve-mode minimum',w))
    inertia=np.sum(m[:,None]*x*x)*np.eye(3)-np.einsum('a,ai,aj->ij',m,x,x)
    _,rotation=np.linalg.eigh(inertia);rotation[:,0]*=np.linalg.det(rotation)
    gamma=np.sqrt(w*EH)/HESSIAN_EIGENVALUE_TO_CM
    tangent=modes.mass_weighted_modes/np.sqrt(m)[None,:,None]/gamma[:,None,None]
    tangent=np.einsum('vai,ij->vaj',tangent,rotation).transpose(1,2,0)
    xb=x@rotation
    reflected=tangent.copy();reflected[:,2]*=-1
    overlap=np.einsum('a,aik,aik->k',m,tangent,reflected)/np.einsum('a,aik,aik->k',m,tangent,tangent)
    characters=np.where(overlap>0,1,-1)
    if np.max(abs(abs(overlap)-1))>1e-7 or np.count_nonzero(characters==1)!=9:
        raise ValueError(('unqualified Cs mode characters',overlap))
    gradient=f.cartesian_gradient_hartree_per_bohr.reshape(-1,3)@rotation
    first=np.einsum('ai,aik->k',gradient,tangent)*EH
    data=dict(schema='matrix.fluoroethylene.reference.v1',host=require_compute_host(),atoms=ATOMS,
        atomic_numbers=f.atomic_numbers.tolist(),masses_amu=m.tolist(),reference_xyz_bohr=xb.tolist(),
        tangent_bohr=tangent.tolist(),frequencies_cm=w.tolist(),mode_reflection_characters=characters.tolist(),
        reference_rotation=rotation.tolist(),reference_energy_hartree=f.total_energy_hartree,
        residual_gradient_hartree_bohr=float(np.max(abs(gradient))),residual_modal_gradient_cm=first.tolist(),
        fchk_sha256=hashlib.sha256((root/'vinyl_freq.fchk').read_bytes()).hexdigest(),
        frame='center of mass, equilibrium principal axes; c normal to molecular plane',
        force_policy='retain the actual residual force; do not silently impose stationarity')
    path.write_text(json.dumps(data,indent=2)+'\n')
    print('REFERENCE',w.tolist(),'max force',data['residual_gradient_hartree_bohr'],flush=True)
    return data


def aligned_point(path,desired,tangent):
    f=read_gaussian_fchk(path);observed=f.cartesian_coordinates_bohr
    source=desired-desired.mean(axis=0);target=observed-observed.mean(axis=0)
    left,_,right=np.linalg.svd(source.T@target)
    rotation=left@np.diag([1.,1.,np.linalg.det(left@right)])@right
    error=float(np.max(abs(source@rotation-target)))
    if error>1e-7:raise ValueError(('point geometry/orientation mismatch',path,error))
    transform=np.kron(np.eye(6),rotation.T)
    t=tangent.reshape(18,12)
    gradient=transform.T@f.cartesian_gradient_hartree_per_bohr
    h=transform.T@lower_to_symmetric(f.cartesian_hessian_lower)@transform
    dip=rotation@f.dipole_moment_au*DEBYE
    jac=rotation@f.dipole_derivatives_au_per_bohr.reshape(18,3).T@transform@t*DEBYE
    return dict(energy_hartree=float(f.total_energy_hartree),gradient_cm=(t.T@gradient*EH).tolist(),
        hessian_cm=(t.T@h@t*EH).tolist(),dipole_debye=dip.tolist(),dipole_jacobian_debye=jac.tolist(),
        alignment_error_bohr=error,fchk_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();require_compute_host();root=a.campaign.resolve()
    if not 1<=a.workers<=4:raise ValueError('maximum four simultaneous eight-thread jobs')
    data=reference(root);x=np.array(data['reference_xyz_bohr']);t=np.array(data['tangent_bohr'])
    points=[dict(name='vinyl_freq',q=[0.]*12,kind='Freq',role='reference')]
    for label,step in [('coarse',.16),('fine',.08)]:
        for i in range(12):
            for sign in (-1,1):
                q=np.zeros(12);q[i]=sign*step
                points.append(dict(name=f'{label}_q{i:02d}_'+('m' if sign<0 else 'p'),q=q.tolist(),kind='Freq',role=label))
    # Fixed held-out geometries, independent of fit residuals or later grids.
    rng=np.random.default_rng(20261120)
    for i in range(8):
        q=rng.normal(size=12);q*=.4/np.max(abs(q))
        points.append(dict(name=f'validation_{i:02d}',q=q.tolist(),kind='Force',role='heldout'))
    validate_sample_plan(sample_count=len(points),sample_budget=57,adaptive_qm=False)
    plan=dict(schema='matrix.fluoroethylene.conventional_vpt2_acquisition.v1',protocol='dvr-sparse-analytic-fit.v1',
        reference_sha256=data['fchk_sha256'],maximum_geometries=57,maximum_new_displaced_frequency_jobs=48,
        maximum_heldout_force_jobs=8,steps_dimensionless=[.16,.08],points=points,
        source_coverage='full cubic PES, semidiagonal quartic PES, full quadratic DMS, semidiagonal cubic DMS',
        omitted_terms='unacquired, not measured zero; any variational model completion must be explicitly labeled',
        prior_upper_bound='campaign_plan.json; this first acquisition stays strictly below that ceiling',
        user_instruction='procedi col fluoroetilene; non ho nessun campo',automatic_QM_enrichment=False)
    write_frozen(root/'vpt2_acquisition_plan.json',plan)
    if a.prepare_only:return
    def run(point):
        name=point['name'];desired=x+np.einsum('aik,k->ai',t,point['q'])
        if point['role']=='reference':return name
        geometry='\n'.join(atom+' '+' '.join(f'{value:.12f}' for value in row*BOHR) for atom,row in zip(ATOMS,desired))
        execute(root,name,METHOD+' '+point['kind']+' Density=Current Guess=Read',geometry,old=root/'vinyl_freq.chk')
        return name
    # Acquire derivative points first; held-outs are launched only after the
    # two fields are constructed and are never used to choose added points.
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(run,point) for point in points if point['role']!='heldout']
        for f in as_completed(futures):print('AVAILABLE',f.result(),flush=True)
    values={}
    for point in points:
        if point['role']=='heldout':continue
        desired=x+np.einsum('aik,k->ai',t,point['q'])
        values[point['name']]=aligned_point(root/(point['name']+'.fchk'),desired,t)
    (root/'acquired_derivatives.json').write_text(json.dumps(values,indent=2)+'\n')
    print('DERIVATIVE ACQUISITION COMPLETE',len(values),flush=True)


if __name__=='__main__':main()
