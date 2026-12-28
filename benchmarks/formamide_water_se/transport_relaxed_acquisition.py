"""Transport completed constrained sources with the complete gradient term.

This reader does not run QM, alter frozen validation roles or assume that a
constrained geometry is an unconstrained stationary point. It archives the
whole internal first/second jet before deriving active/bath diagnostics.
"""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np

ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.field_pullback import pullback_scalar_jet


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Remote force-field transport only')
    acquisition=Path(os.environ['IA_RELAXED_SOURCE'])
    out=Path(os.environ.get('IA_RELAXED_TRANSPORT_OUTPUT',str(acquisition/'transported')))
    out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((acquisition/'acquisition_plan.json').read_text())
    path=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/
        'global_angular_chart/retained_bath_continued_margin0p1.json').read_text())).path
    order=np.array(json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text())['bath_order'])
    ids=np.r_[path.active_indices,order];d=len(path.active_indices)
    permutation=np.array([np.flatnonzero(path.bath_indices==i)[0] for i in order])
    cm=219474.6313632;bohr=.529177210903;rows=[]
    for point in plan['points']:
        folder=acquisition/'points'/point['id']
        if not (folder/'result.json').exists():continue
        result=json.loads((folder/'result.json').read_text())
        if result['stage']!='complete':continue
        payload=folder/'source_payload.npz'
        if hashlib.sha256(payload.read_bytes()).hexdigest()!=result['sha256']['source_payload.npz']:
            raise ValueError('Acquired property checksum changed')
        src=np.load(payload);x=src['geometry_angstrom'];natural=path.tree.values(x)
        y=path.tree.geometry(natural)
        u,_,vt=np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)))
        R=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
        alignment=float(np.max(abs((x-x.mean(0))@R-(y-y.mean(0)))))
        if alignment>1e-7:raise ValueError('Internal-tree reconstruction changed acquired geometry')
        T=np.kron(np.eye(len(x)),R.T)
        g=T@src['gradient_hartree_per_bohr']/bohr*cm
        H=T@src['hessian_hartree_per_bohr2']@T.T/bohr**2*cm
        jet=path.tree.cartesian_jet(y);D=jet['tangent'][:,ids]
        DD=jet['second'][:,ids[:,None],ids[None,:]]
        full=pullback_scalar_jet(g,H,D,DD);gi=full['gradient'];Hi=full['hessian']
        q=np.angle(np.exp(1j*(natural[path.active_indices]-path.reference_values[path.active_indices])))
        if np.max(abs(np.angle(np.exp(1j*(q-point['q_radian'])))))>2e-5:
            raise ValueError('Acquired coordinate identity changed')
        Hb=Hi[d:,d:];eigen=np.linalg.eigvalsh(Hb)
        if eigen.min()<=0:raise ValueError('Unstable constrained transverse Hessian')
        response=-np.linalg.solve(Hb,Hi[d:,:d])
        c=path.path_field.evaluate(q[None])[0,permutation]
        c1=np.stack([path.path_field.evaluate(q[None],a)[0,permutation] for a in np.eye(d,dtype=int)],axis=-1)
        delta=natural-path.reference_values
        for k,primitive in enumerate(path.tree.primitives):
            if primitive.kind=='dihedral':delta[k]=np.angle(np.exp(1j*delta[k]))
        polish=-np.linalg.solve(Hb,gi[d:])
        mu=src['dipole_au']@R
        mu_first=R.T@src['dipole_derivatives_au_per_bohr'].reshape(3*len(x),3).T@T.T/bohr@D
        np.savez_compressed(out/(point['id']+'.npz'),q_radian=q,geometry_angstrom=y,
            energy_hartree=src['energy_hartree'],gradient_cm=gi,hessian_cm=Hi,
            bath_response=delta[order]-c,bath_response_first=response-c1,
            minimum_hessian_cm=Hi[:d,:d]+Hi[:d,d:]@response,
            dipole_au=mu,dipole_internal_derivatives_au=mu_first,
            masses_amu=src['masses_amu'],bath_order=order,
            first_cartesian_internal=D,second_cartesian_internal=DD,
            quadratic_stationarity_displacement=polish)
        rows.append(dict(id=point['id'],role=point['role'],alignment_error_angstrom=alignment,
            maximum_bath_gradient_cm=float(abs(gi[d:]).max()),
            estimated_stationarity_energy_change_cm=float(.5*gi[d:]@polish),
            estimated_stationarity_cartesian_shift_angstrom=float(np.max(abs(D[:,d:]@polish))),
            stationarity_correction_applied=False,minimum_bath_eigenvalue=float(eigen.min()),
            complete_internal_field_shape=list(Hi.shape),gradient_connection_included=True,
            source_sha256=result['sha256']))
    base.save(out/'transport_manifest.json',dict(protocol_id=plan['protocol_id'],
        source_budget=plan['total_points'],completed=len(rows),sources=rows,
        plan_sha256=hashlib.sha256((acquisition/'acquisition_plan.json').read_bytes()).hexdigest(),
        complete_parent_F3_F4_source_sha256=hashlib.sha256((ROOT/'parent_cartesian_field.npz').read_bytes()).hexdigest(),
        complete_parent_F3_F4_unchanged=True,quantum_jobs_launched_by_transport=0,
        derivative_units='cm^-1 per declared angstrom/radian coordinate powers',
        all_first_second_components_preserved=True,holdouts_reassigned=False))
    print(json.dumps(dict(completed=len(rows),budget=plan['total_points'],output=str(out))),flush=True)


if __name__=='__main__':main()
