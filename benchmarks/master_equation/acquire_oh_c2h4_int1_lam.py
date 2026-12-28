"""Approved INT1 part of the 12-configuration native torsional acquisition.

Eight configurations, at most nine force calls each. The remaining four
configurations are reserved for the qualified entrance TS1. The existing
SMITH local-torsion realization and SciPy BFGS own constrained geometry and
relaxation. No new electronic Hessian or extra angle is acquired.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,fcntl,hashlib,json,os,socket,subprocess,sys
from recover_oh_c2h4_ts1 import GDV,save


def run(root):
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('verified Oracle required')
    root=root.resolve();sys.path[:0]=[str(p) for p in sorted((root/'field_runtime/packages').glob('*/src'))]
    import numpy as np
    from scipy.optimize import minimize
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.local_torsion import build_local_torsion_section
    from matrix_gaussian.fchk import read_gaussian_fchk_point_result
    planfile=root/'lam_plan.json';approval=json.loads((root/'lam_approval.json').read_text());plan=json.loads(planfile.read_text())
    if approval['approved_plan_sha256']!=hashlib.sha256(planfile.read_bytes()).hexdigest() or approval['status']!='approved_by_user':raise ValueError('explicit frozen-plan approval required')
    if plan['new_angular_configurations_maximum']!=12 or plan['maximum_energy_gradient_evaluations']!=108:raise ValueError('approved budget changed')
    source=root/'field_preparation/INT1';packet=np.load(source/'conditional_harmonic.npz');reference=packet['xyz'];m=packet['masses'];H=packet['hessian_hartree_per_A2']
    definition=read_gic_definition_from_xyzin(source/'reference.xyzin');bonds=[(1,7),(1,2)];section0=build_local_torsion_section(definition,reference,m,central_bonds=bonds)
    seed=root/'crp_sources/INT1.chk'
    if not seed.exists():subprocess.run([str(GDV.parent/'unfchk'),str(root/'crp_sources/INT1.fchk'),str(seed)],check=True,stdout=subprocess.DEVNULL)
    output=root/'lam_acquisition';output.mkdir(exist_ok=True)
    bohr=.529177210903;atoms=['C','C','H','H','H','H','O','H']
    class BudgetEnd(Exception):pass
    def node(spec):
        rotor,angle=spec;folder=output/('INT1_OH' if rotor==0 else 'INT1_CH2')/str(angle);folder.mkdir(parents=True,exist_ok=True)
        summary=folder/'result.json'
        if summary.exists():return json.loads(summary.read_text())
        left,right=bonds[rotor];axis=reference[right-1]-reference[left-1];axis/=np.linalg.norm(axis)
        moving=np.array(section0.moving_atoms[rotor])-1;delta=reference[moving]-reference[right-1];a=np.deg2rad(angle)
        y=reference.copy();y[moving]=reference[right-1]+delta*np.cos(a)+np.cross(axis,delta)*np.sin(a)+(delta@axis)[:,None]*axis*(1-np.cos(a))
        section=build_local_torsion_section(definition,y,m,central_bonds=bonds);geometry=section.realization(folder/'geometry');ids=np.array(section.sam_indices)
        _,first,_=geometry(np.zeros(definition.rank));J=first[:,ids]
        # Transport the source Hessian only as an optimizer preconditioner.
        cross=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
        R=np.eye(3)*np.cos(a)+(1-np.cos(a))*np.outer(axis,axis)+np.sin(a)*cross
        Q=np.eye(y.size)
        for atom in moving:Q[3*atom:3*atom+3,3*atom:3*atom+3]=R
        pre=J.T@Q@H@Q.T@J;ev,U=np.linalg.eigh((pre+pre.T)/2)
        inverse=(U/np.maximum(ev,2e-4))@U.T;inverse=(inverse+inverse.T)/2
        np.linalg.cholesky(inverse)
        history=[];best=None;geometry_rejections=0
        def objective(q):
            nonlocal best,geometry_rejections
            full=np.zeros(definition.rank);full[ids]=q
            try:
                x,jac,_=geometry(full)
            except ValueError as error:
                if 'joint GIC/Eckart chart did not converge' not in str(error):raise
                # An infeasible line-search trial has no electronic energy.
                # Reject it before reserving a source evaluation; let the
                # resident optimizer shorten the step in the same section.
                geometry_rejections+=1
                print('REJECT GEOMETRY',rotor,angle,geometry_rejections,flush=True)
                if geometry_rejections>=24:raise BudgetEnd('finite geometry-rejection limit reached')
                return np.inf,np.zeros(len(ids))
            index=len(history)
            if index>=9:raise BudgetEnd('approved nine-call node budget exhausted')
            work=folder/('point_'+str(index));work.mkdir(exist_ok=True);fchk=work/'point.fchk';meta=work/'geometry.json'
            if meta.exists() and np.max(abs(np.array(json.loads(meta.read_text()))-x))>1e-11:raise RuntimeError('checkpoint replay geometry changed')
            if not fchk.exists():
                if (work/'point.gjf').exists():raise RuntimeError('unfinished electronic point preserved: '+str(work))
                # A reservation is counted even if the electronic job fails.
                with (output/'budget.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    ledger=output/'budget.json';entries=json.loads(ledger.read_text()) if ledger.exists() else []
                    if len(entries)>=plan['maximum_energy_gradient_evaluations']:raise BudgetEnd('global approved budget exhausted')
                    entries.append(str(work));save(ledger,entries)
                text=(f'%oldchk={seed}\n%chk=point.chk\n%mem=8GB\n%nprocshared=4\n'
                    '#p revDSDPBEP86D3/gen 5D 7F NoSymm Density=Current Guess=Read SCF=(XQC,Conver=10,MaxCycle=256) Integral=SuperFineGrid Force\n\nApproved native fixed-torsion SAM point\n\n0 2\n')
                text+='\n'.join(s+' '+' '.join(f'{v:.14f}' for v in row) for s,row in zip(atoms,x))+'\n\n@'+str(root/'jun-cc-pVTZ.gbs')+'\n\n'
                (work/'point.gjf').write_text(text);save(meta,x.tolist());scratch=work/'scratch';scratch.mkdir(exist_ok=True)
                env=dict(os.environ,GAUSS_SCRDIR=str(scratch),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
                print('FORCE',rotor,angle,index,flush=True)
                with (work/'launcher.log').open('a') as stream:result=subprocess.run([str(GDV),'point.gjf','point.log'],cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=14400)
                if result.returncode or 'Normal termination of Gaussian' not in (work/'point.log').read_text(errors='replace'):raise RuntimeError('force point incomplete; checkpoint retained')
                subprocess.run([str(GDV.parent/'formchk'),'point.chk','point.fchk'],cwd=work,check=True,stdout=subprocess.DEVNULL)
            data=read_gaussian_fchk_point_result(fchk)
            returned=data.cartesian_coordinates_bohr*bohr
            aa=returned-np.average(returned,axis=0,weights=m);bb=x-np.average(x,axis=0,weights=m)
            u,_,vt=np.linalg.svd((aa*m[:,None]).T@bb);rot=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
            if np.max(abs(aa@rot-bb))>1e-6:raise ValueError('GDV force geometry mismatch')
            gradient=(data.cartesian_gradient_hartree_per_bohr.reshape(-1,3)@rot).ravel()/bohr
            gq=jac[:,ids].T@gradient;energy=float(data.total_energy_hartree)
            record=dict(energy_hartree=energy,xyz_angstrom=x.tolist(),gradient_cartesian_hartree_per_A=gradient.tolist(),sam_gradient_max=float(np.max(abs(gq))),torque_hartree_per_radian=float(gradient@section.rotor_velocity(x,rotor)),point=str(work))
            history.append(record)
            if best is None or energy<best['energy_hartree']:best=record
            save(folder/'relaxation_checkpoint.json',dict(history=history,best=best,source_plan_sha256=approval['approved_plan_sha256']))
            return energy,gq
        reason='optimizer termination'
        try:
            optimize=minimize(objective,np.zeros(len(ids)),method='BFGS',jac=True,
                options={'maxiter':8,'gtol':3e-5,'hess_inv0':inverse,'norm':np.inf})
            reason=str(optimize.message)
        except BudgetEnd as error:reason=str(error)
        if best is None:raise RuntimeError('no qualified force packet acquired')
        result=dict(species='INT1',rotor='OH' if rotor==0 else 'CH2',relative_angle_deg=angle,
            held_out=angle==210,profile_zero_reused=True,source_plan_sha256=approval['approved_plan_sha256'],
            evaluations=len(history),geometry_rejections=geometry_rejections,
            converged=best['sam_gradient_max']<=3e-5,
            best=best,history=history,termination=reason,coordinate_owner='SMITH exact local-torsion section',
            preconditioner_only_curvature_floor=True)
        save(summary,result);print('LAM NODE',rotor,angle,'converged',result['converged'],'calls',len(history),flush=True);return result
    tasks=[(rotor,angle) for rotor in [0,1] for angle in [60,150,210,300]]
    with ThreadPoolExecutor(max_workers=2) as workers:records=list(workers.map(node,tasks))
    save(output/'INT1_acquisition.json',dict(rows=records,maximum_configurations=8,maximum_evaluations=72,
        remaining_TS1_configurations=4,remaining_TS1_evaluations=36,all_relaxations_converged=all(r['converged'] for r in records)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(p.parse_args().root)
