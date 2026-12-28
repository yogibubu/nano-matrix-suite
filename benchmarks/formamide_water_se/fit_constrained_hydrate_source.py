"""Native E/G/H transport and first scalar fit of constrained hydrate minima.

Uses actual acquired torsions and retains all 21 field coordinates. Missing
points remain explicitly excluded, including their validation/training roles.
The fit is not a DVR or an SE correction.
"""
import argparse
import hashlib
import importlib
import itertools
import json
import os
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','chart','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--exclude-point',action='append',default=[],help='Explicit source IDs to retain in the archive but exclude from the fit')
    args=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    import matrix_dvr
    overlay=Path(__file__).parent/'runtime/matrix_dvr'
    if overlay.exists():
        matrix_dvr.__path__.insert(0,str(overlay))
        import matrix_dvr.periodic_hermite as periodic_owner
        importlib.reload(periodic_owner)
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.analytic_surface import run_analytic_surface_request
    from matrix_gaussian import read_gaussian_fchk,lower_to_symmetric
    cfg=json.loads(args.chart.read_text());plan=json.loads((args.source/'acquisition_plan.json').read_text())
    tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])))
    q0=np.array(cfg['reference_values']);active=np.array(cfg['active_indices']);bath=np.array([i for i in range(21) if i not in active]);order=np.r_[active,bath]
    known_ids={point['id'] for point in plan['points']}
    if set(args.exclude_point)-known_ids:raise ValueError('Excluded point ID is absent from the acquisition plan')
    sources=[('origin','reference',args.reference,np.zeros(4))];excluded=[]
    for point in plan['points']:
        if point['id'] in args.exclude_point:
            excluded.append(dict(id=point['id'],role=point['role'],reason='Explicit user exclusion; source archive preserved'));continue
        folder=args.source/'points'/point['id'];result=folder/'result.json'
        if not result.exists() or json.loads(result.read_text()).get('stage')!='complete':
            excluded.append(dict(id=point['id'],role=point['role'],reason='Acquisition not complete; no field fabricated'));continue
        sources.append((point['id'],point['role'],folder/'state.fchk',np.array(point['q_radian'])))
    out=args.output;out.mkdir(parents=True,exist_ok=True);rows=[];fields={};cm=219474.6313632;bohr=.529177210903
    for label,role,path,requested in sources:
        f=read_gaussian_fchk(path);x=np.asarray(f.cartesian_coordinates_bohr)*bohr
        if list(f.atomic_numbers)!=plan['atomic_numbers']:raise ValueError('Source identity differs')
        values=tree.values(x);target=tree.geometry(values)
        u,_,vt=np.linalg.svd((x-x.mean(0)).T@(target-target.mean(0)));R=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
        error=float(abs((x-x.mean(0))@R-(target-target.mean(0))).max())
        if error>1e-8:raise ValueError('Native chart changed source geometry')
        T=np.kron(np.eye(9),R.T);g=T@np.asarray(f.cartesian_gradient_hartree_per_bohr).ravel()/bohr
        H=T@lower_to_symmetric(f.cartesian_hessian_lower)@T.T/bohr**2
        jet=tree.cartesian_jet(target);D=jet['tangent'][:,order];DD=jet['second'][:,order][:,:,order]
        G=D.T@g;K=D.T@H@D+np.einsum('a,aij->ij',g,DD)
        Hb=K[4:,4:];eig=np.linalg.eigvalsh(Hb);positive=bool(eig.min()>0)
        delta=np.angle(np.exp(1j*(values[active]-q0[active])))
        response=values[bath]-q0[bath]
        for k,i in enumerate(bath):
            if tree.primitives[i].kind=='dihedral':response[k]=np.angle(np.exp(1j*response[k]))
        step=-np.linalg.solve(Hb,G[4:]) if positive else np.full(17,np.nan)
        schur=K[:4,:4]-K[:4,4:]@np.linalg.solve(Hb,K[4:,:4]) if positive else np.full((4,4),np.nan)
        change=.5*G[4:]@step if positive else np.nan
        record=dict(q=delta,requested_q=requested,geometry_A=target,energy_hartree=f.total_energy_hartree,
            gradient_hartree=G,hessian_hartree=K,response=response,stationarity_step=step,
            relaxed_energy_hartree=f.total_energy_hartree+change,
            relaxed_gradient_hartree=G[:4]+K[:4,4:]@step,relaxed_hessian_hartree=schur,
            dipole_au=np.asarray(f.dipole_moment_au)@R,
            dipole_jacobian_au=R.T@np.asarray(f.dipole_derivatives_au_per_bohr).reshape(27,3).T@T.T@D/bohr,
            validation=role=='held_out',reference=role=='reference')
        for key,value in record.items():fields.setdefault(key,[]).append(value)
        rows.append(dict(id=label,role=role,source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            geometry_error_A=error,target_angle_error_radian=float(abs(np.angle(np.exp(1j*(delta-requested)))).max()),
            minimum_transverse_Hessian_eigenvalue=float(eig.min()),transverse_positive=positive,
            maximum_bath_force_cm=float(abs(G[4:]).max()*cm),quadratic_stationarity_energy_change_cm=float(change*cm)))
    z={key:np.array(value) for key,value in fields.items()}
    np.savez_compressed(out/'native_source.npz',**z,coordinate_order=order,reference_values=q0)
    report=dict(new_QM=0,final_DeltaVib_ready=False,rows=rows,excluded=excluded,explicitly_excluded_point_ids=args.exclude_point,
        all_transverse_positive=all(r['transverse_positive'] for r in rows),
        plan_sha256=hashlib.sha256((args.source/'acquisition_plan.json').read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Actual-angle source transport with explicit local quadratic stationarity corrections; no surrogate replaces observed Hessians')
    (out/'source_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['all_transverse_positive']:raise ValueError('Unstable observed transverse Hessian; scalar fit not launched')
    used=~z['reference'];train=used&~z['validation'];q=z['q'];E=(z['relaxed_energy_hartree']-z['relaxed_energy_hartree'][0])*cm
    G=z['relaxed_gradient_hartree']*cm;H=z['relaxed_hessian_hartree']*cm
    pairs=[(i,j) for i in range(4) for j in range(i,4)];Y=np.array([E,*G.T,*[H[:,i,j] for i,j in pairs]])
    powers=[a for a in itertools.product(range(5),repeat=4) if 3<=sum(a)<=4]
    higher=[tuple(n*int(i==j) for i in range(4)) for n in (6,8) for j in range(4)]
    request=dict(schema='matrix.dvr.analytic_surface_request.v1',family='periodic_hermite',global_reflection_even=False,
        coordinate_unit='radian',energy_unit='cm^-1',coordinates_radian=q[used].tolist(),observations_E_G_H=Y[:,used].tolist(),
        reference_hessian_cm_per_rad2=H[0].tolist(),feature_scales_radian=np.max(abs(q[train]),axis=0).tolist(),
        geometry_weights=(1/np.sqrt(1+(E[used]/1500)**2)).tolist(),sample_budget=plan['total_points'],
        validation_indices=np.flatnonzero(z['validation'][used]).tolist(),max_validation_error_cm=2.,derivative_length_radian=.15,
        candidates=[dict(name=name,powers=terms,rcond=1e-9) for name,terms in [('cubic_quartic',powers),('cubic_quartic_self6_self8',powers+higher)]],
        output_directory='keymaker_relaxed_scalar')
    path=out/'keymaker_request.json';path.write_text(json.dumps(request,indent=2)+'\n')
    print(run_analytic_surface_request(path),flush=True)


if __name__=='__main__':main()
