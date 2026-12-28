"""Transport frozen hydrate E/G/H/property samples and fit a diagnostic PES.

All 21 internal derivatives are retained. The initial scalar fit is the
frozen-transverse cut, not a relaxed potential or a qualified DVR model.
Only the registered KeyMaker analytic-surface owner performs the scalar fit.
"""
import argparse
import hashlib
import itertools
import importlib
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified remote host required')
    overlay=Path(__file__).parent/'runtime/matrix_dvr'
    if overlay.exists():
        import matrix_dvr
        matrix_dvr.__path__.insert(0,str(overlay))
        import matrix_dvr.periodic_hermite as periodic_owner
        importlib.reload(periodic_owner)
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.analytic_surface import run_analytic_surface_request
    from matrix_gaussian import read_gaussian_fchk,lower_to_symmetric
    root=args.source.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((root/'chart.json').read_text());plan=json.loads((root/'acquisition_plan.json').read_text())
    tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])))
    q0=np.array(cfg['reference_values']);active=np.array(cfg['active_indices']);bath=np.array([k for k in range(21) if k not in active])
    f=read_gaussian_fchk(root/'reference.fchk');bohr=.529177210903;cm=219474.6313632
    x=np.asarray(f.cartesian_coordinates_bohr)*bohr;target=tree.geometry(q0)
    u,_,vt=np.linalg.svd((x-x.mean(0)).T@(target-target.mean(0)))
    rotation=u@np.diag([1,1,np.linalg.det(u@vt)])@vt;transform=np.kron(np.eye(9),rotation.T)
    origin=dict(geometry_A=target,energy_hartree=f.total_energy_hartree,
        gradient_hartree_per_bohr=transform@np.asarray(f.cartesian_gradient_hartree_per_bohr).ravel(),
        hessian_hartree_per_bohr2=transform@lower_to_symmetric(f.cartesian_hessian_lower)@transform.T,
        dipole_au=np.asarray(f.dipole_moment_au)@rotation,
        dipole_jacobian_au_per_bohr=rotation.T@np.asarray(f.dipole_derivatives_au_per_bohr).reshape(27,3).T@transform.T)
    sources=[('origin','reference',np.zeros(4),origin,root/'reference.fchk')]
    for point in plan['points']:
        path=root/'points'/point['id']/'source_payload.npz'
        sources.append((point['id'],point['role'],np.array(point['q']),np.load(path),path))
    fields={};audits=[]
    for label,role,q,data,path in sources:
        xyz=np.array(data['geometry_A']);expected=q0.copy();expected[active]+=q
        geometry_error=float(abs(tree.geometry(expected)-xyz).max())
        if geometry_error>1e-8:raise ValueError('Source geometry/chart mismatch: '+label)
        jet=tree.cartesian_jet(xyz);D=jet['tangent'];DD=jet['second']
        g=np.asarray(data['gradient_hartree_per_bohr']).ravel()/bohr
        H=np.asarray(data['hessian_hartree_per_bohr2'])/bohr**2
        G=D.T@g;K=D.T@H@D+np.einsum('a,aij->ij',g,DD)
        eig=np.linalg.eigvalsh(K[np.ix_(bath,bath)])
        row=dict(q_radian=q,geometry_A=xyz,energy_hartree=np.asarray(data['energy_hartree']),
            gradient_hartree=G,hessian_hartree=K,
            tangent_A=D,second_A=DD,dipole_au=np.asarray(data['dipole_au']),
            dipole_jacobian_au=np.asarray(data['dipole_jacobian_au_per_bohr'])@D/bohr,
            validation=np.array(role=='held_out'),reference=np.array(role=='reference'))
        for key,value in row.items():fields.setdefault(key,[]).append(value)
        audits.append(dict(id=label,role=role,source=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),geometry_error_A=geometry_error,
            wilson_condition=jet['wilson_condition'],minimum_transverse_Hessian_eigenvalue=float(eig.min()),
            transverse_Hessian_positive=bool(eig.min()>0)))
    z={key:np.array(value) for key,value in fields.items()}
    np.savez_compressed(out/'native_source.npz',**z,reference_values=q0,
        active_indices=active,bath_indices=bath,masses_amu=f.masses_amu)
    # Match the owner's lexicographic active-coordinate derivative order.
    pairs=[(active[i],active[j]) for i in range(4) for j in range(i,4)]
    E=(z['energy_hartree']-z['energy_hartree'][0])*cm
    Y=np.array([E,*z['gradient_hartree'][:,active].T*cm,
                *[z['hessian_hartree'][:,i,j]*cm for i,j in pairs]])
    used=~z['reference'];train=used&~z['validation'];q=z['q_radian']
    powers=[p for p in itertools.product(range(5),repeat=4) if 3<=sum(p)<=4]
    higher=[tuple(n*int(i==j) for i in range(4)) for n in (6,8) for j in range(4)]
    candidates=[dict(name=name,powers=pp,rcond=1e-9) for name,pp in
                [('cubic_quartic',powers),('cubic_quartic_self6_self8',powers+higher)]]
    request=dict(schema='matrix.dvr.analytic_surface_request.v1',family='periodic_hermite',
        coordinate_unit='radian',energy_unit='cm^-1',coordinates_radian=q[used].tolist(),
        observations_E_G_H=Y[:,used].tolist(),
        reference_hessian_cm_per_rad2=(z['hessian_hartree'][0][np.ix_(active,active)]*cm).tolist(),
        feature_scales_radian=np.max(abs(q[train]),axis=0).tolist(),
        geometry_weights=(1/np.sqrt(1+(E[used]/1500)**2)).tolist(),
        sample_budget=plan['QM_budget'],global_reflection_even=False,
        validation_indices=np.flatnonzero(z['validation'][used]).tolist(),
        max_validation_error_cm=2.,derivative_length_radian=.15,candidates=candidates,
        output_directory='keymaker_frozen_cut')
    report=dict(host=os.uname().nodename,new_QM=0,source_records=audits,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        active_indices=active.tolist(),bath_indices=bath.tolist(),all_transverse_positive=all(a['transverse_Hessian_positive'] for a in audits),
        reference_max_force_cm=float(abs(z['gradient_hartree'][0]).max()*cm),
        final_DeltaVib_ready=False,
        scope='Full natural-coordinate E/G/H and dipole-jet transport; initial scalar frozen-bath cut only. Transverse response, relaxed scalar potential and matched rotational counterterms remain separate.')
    (out/'transport_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    path=out/'keymaker_request.json';path.write_text(json.dumps(request,indent=2)+'\n')
    result=run_analytic_surface_request(path)
    print(json.dumps(dict(source=str(root),transport_audit=str(out/'transport_audit.json'),keymaker_result=str(result),new_QM=0)))


if __name__=='__main__':main()
