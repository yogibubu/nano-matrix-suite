"""Approved continuations at the four existing INT1 CH2 angles.

Uses SMITH's exact protected phases with reconditioned SAM combinations and
the resident SciPy BFGS optimizer. No new angle, Hessian, or dense QM grid.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,fcntl,hashlib,json,os,socket,subprocess,sys
from recover_oh_c2h4_ts1 import GDV,save


def run(root,pooled=False):
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('verified Oracle required')
    root=root.resolve();sys.path[:0]=[str(p) for p in sorted((root/'field_runtime/packages').glob('*/src'))]
    import numpy as np
    from scipy.optimize import minimize,BFGS
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.local_torsion import build_local_torsion_section
    from matrix_smith.local_torsion_reconditioning import recondition_local_torsion_section
    from matrix_smith.evaluation import evaluate_gic_values,build_gic_b_matrix
    from matrix_smith.eckart_chart import eckart_rigid_constraint_rows
    from matrix_gaussian.fchk import read_gaussian_fchk_point_result
    plan_path=root/('lam_pooled_plan.json' if pooled else 'lam_continuation_plan.json');plan=json.loads(plan_path.read_text())
    signature=hashlib.sha256(plan_path.read_bytes()).hexdigest()
    if pooled:
        if plan['approved_by_user']!='Approvo la ripartizione entro 108' or plan['global_force_evaluations_maximum']!=108 or plan['INT1_maximum_evaluations_before_TS1_acquisition']!=92:raise ValueError('explicit pooled-plan approval required')
    else:
        if plan['approved_by_user']!='Approvo la prosecuzione entro il tetto di 108':raise ValueError('explicit continuation approval required')
        if plan['additional_force_evaluations_maximum']!=16 or plan['per_angle_maximum']!=4 or plan['global_force_evaluations_maximum']!=108:raise ValueError('approved continuation limit changed')
    if plan['angles_degrees']!=[60,150,210,300]:raise ValueError('angular acquisition changed')
    output=root/'lam_acquisition';source=root/'field_preparation/INT1'
    packet=np.load(source/'conditional_harmonic.npz');reference=packet['xyz'];m=packet['masses'];H=packet['hessian_hartree_per_A2']
    definition=read_gic_definition_from_xyzin(source/'reference.xyzin')
    bonds=[(1,7),(1,2)];section0=build_local_torsion_section(definition,reference,m,central_bonds=bonds)
    bohr=.529177210903;atoms=['C','C','H','H','H','H','O','H']
    class BudgetEnd(Exception):pass
    def node(angle):
        folder=output/'INT1_CH2'/str(angle);target=folder/('pooled_result.json' if pooled else 'continuation_result.json')
        if target.exists():
            result=json.loads(target.read_text())
            if result['continuation_plan_sha256']!=signature:raise ValueError('continuation source changed')
            return result
        original=json.loads((folder/'result.json').read_text())
        previous=json.loads((folder/'continuation_result.json').read_text()) if pooled and (folder/'continuation_result.json').exists() else original
        base=previous['best']
        left,right=bonds[1];axis=reference[right-1]-reference[left-1];axis/=np.linalg.norm(axis)
        moving=np.array(section0.moving_atoms[1])-1;delta=reference[moving]-reference[right-1];a=np.deg2rad(angle)
        seed_xyz=reference.copy()
        seed_xyz[moving]=reference[right-1]+delta*np.cos(a)+np.cross(axis,delta)*np.sin(a)+(delta@axis)[:,None]*axis*(1-np.cos(a))
        old=build_local_torsion_section(definition,seed_xyz,m,central_bonds=bonds)
        x0=np.array(base['xyz_angstrom']);g0=np.array(base['gradient_cartesian_hartree_per_A'])
        section,audit=recondition_local_torsion_section(old,x0)
        original_phase=np.array(evaluate_gic_values(old.definition,coordinates_angstrom=x0))[list(old.torsion_indices)]
        seed_phase=np.array(evaluate_gic_values(old.definition,coordinates_angstrom=seed_xyz))[list(old.torsion_indices)]
        if np.max(abs(original_phase-seed_phase))>1.e-9:raise ValueError('source phase drift exceeds tolerance')
        workroot=folder/('pooled_continuation' if pooled else 'conditioned_continuation');workroot.mkdir(exist_ok=True)
        geometry=section.realization(workroot/'geometry');ids=np.array(section.sam_indices)
        _,jac,second=geometry(np.zeros(definition.rank));J=jac[:,ids]
        cross=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
        R=np.eye(3)*np.cos(a)+(1-np.cos(a))*np.outer(axis,axis)+np.sin(a)*cross
        Q=np.eye(x0.size)
        for atom in moving:Q[3*atom:3*atom+3,3*atom:3*atom+3]=R
        pre=J.T@Q@H@Q.T@J+np.einsum('i,iab->ab',g0,second[:,ids][:,:,ids])
        ev,U=np.linalg.eigh((pre+pre.T)/2)
        stiff=(U*np.maximum(ev,2.e-4))@U.T
        stiff=(stiff+stiff.T)/2
        secant_count=0
        if pooled:
            # Reuse the acquired gradients in the CURRENT coordinates. The
            # damped update changes only the optimizer's preconditioner.
            strategy=BFGS(exception_strategy='damp_update',init_scale=stiff)
            strategy.initialize(len(ids),'hess');last=None
            rigid=eckart_rigid_constraint_rows(x0,m)
            rhs=np.vstack((np.eye(definition.rank),np.zeros((6,definition.rank))))
            for old_row in original['history']+previous.get('history',[]):
                position=np.array(old_row['xyz_angstrom'])
                b=np.array(build_gic_b_matrix(section.definition,coordinates_angstrom=position).rows)
                tangent=np.linalg.solve(np.vstack((b,rigid)),rhs)[:,ids]
                coordinates=np.array(evaluate_gic_values(section.definition,coordinates_angstrom=position))[ids]
                gradient=tangent.T@np.array(old_row['gradient_cartesian_hartree_per_A'])
                if last is not None and np.linalg.norm(coordinates-last[0])>1.e-10:
                    strategy.update(coordinates-last[0],gradient-last[1]);secant_count+=1
                last=(coordinates,gradient)
            if secant_count:stiff=strategy.get_matrix()
        inverse=np.linalg.inv(stiff)
        # Bound the initial physical predictor; line search owns acceptance.
        predictor=J@inverse@(J.T@g0)
        inverse*=min(1.,.08/max(np.max(abs(predictor)),1.e-30));inverse=(inverse+inverse.T)/2
        history=[];best=dict(base,sam_gradient_max=float(np.max(abs(J.T@g0))))
        rejected=0
        def objective(q):
            nonlocal best,rejected
            full=np.zeros(definition.rank);full[ids]=q
            try:x,jac,_=geometry(full)
            except ValueError as error:
                if 'joint GIC/Eckart chart did not converge' not in str(error):raise
                rejected+=1
                if rejected>=24:raise BudgetEnd('finite geometry-rejection limit')
                return np.inf,np.zeros(len(ids))
            if np.max(abs(q))<1.e-14:return base['energy_hartree'],jac[:,ids].T@g0
            if not pooled and len(history)>=4:raise BudgetEnd('approved four-call continuation exhausted')
            phase=np.array(evaluate_gic_values(old.definition,coordinates_angstrom=x))[list(old.torsion_indices)]
            if np.max(abs(phase-original_phase))>1.e-9:raise ValueError('protected phase changed')
            work=workroot/('point_'+str(len(history)));work.mkdir(exist_ok=True)
            fchk=work/'point.fchk';meta=work/'geometry.json'
            if meta.exists() and np.max(abs(np.array(json.loads(meta.read_text()))-x))>1.e-11:raise ValueError('checkpoint replay geometry changed')
            if not fchk.exists():
                if (work/'point.gjf').exists():raise RuntimeError('unfinished electronic checkpoint preserved')
                with (output/'budget.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    ledger=output/'budget.json';entries=json.loads(ledger.read_text())
                    continued=sum('/conditioned_continuation/' in path for path in entries)
                    if pooled:
                        if len(entries)>=108 or sum('/INT1_' in path for path in entries)>=92:raise BudgetEnd('pooled budget exhausted; 16 initial TS1 evaluations reserved')
                    elif len(entries)>=108 or continued>=16 or sum('/INT1_' in path for path in entries)>=72:raise BudgetEnd('approved budget exhausted; TS1 allocation reserved')
                    entries.append(str(work));save(ledger,entries)
                oldchk=Path(base['point'])/'point.chk'
                text=(f'%oldchk={oldchk}\n%chk=point.chk\n%mem=8GB\n%nprocshared=4\n'
                    '#p revDSDPBEP86D3/gen 5D 7F NoSymm Density=Current Guess=Read SCF=(XQC,Conver=10,MaxCycle=256) Integral=SuperFineGrid Force\n\nApproved fixed-phase SAM continuation\n\n0 2\n')
                text+='\n'.join(s+' '+' '.join(f'{v:.14f}' for v in row) for s,row in zip(atoms,x))+'\n\n@'+str(root/'jun-cc-pVTZ.gbs')+'\n\n'
                (work/'point.gjf').write_text(text);save(meta,x.tolist());scratch=work/'scratch';scratch.mkdir(exist_ok=True)
                env=dict(os.environ,GAUSS_SCRDIR=str(scratch),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
                print('FORCE CH2',angle,len(history),flush=True)
                with (work/'launcher.log').open('a') as stream:
                    completed=subprocess.run([str(GDV),'point.gjf','point.log'],cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=14400)
                if completed.returncode or 'Normal termination of Gaussian' not in (work/'point.log').read_text(errors='replace'):raise RuntimeError('incomplete force packet; checkpoint retained')
                subprocess.run([str(GDV.parent/'formchk'),'point.chk','point.fchk'],cwd=work,check=True,stdout=subprocess.DEVNULL)
            data=read_gaussian_fchk_point_result(fchk)
            returned=data.cartesian_coordinates_bohr*bohr
            aa=returned-np.average(returned,axis=0,weights=m);bb=x-np.average(x,axis=0,weights=m)
            u,_,vt=np.linalg.svd((aa*m[:,None]).T@bb);rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
            if np.max(abs(aa@rotation-bb))>1.e-6:raise ValueError('returned force geometry mismatch')
            gradient=(data.cartesian_gradient_hartree_per_bohr.reshape(-1,3)@rotation).ravel()/bohr
            gq=jac[:,ids].T@gradient;energy=float(data.total_energy_hartree)
            row=dict(energy_hartree=energy,xyz_angstrom=x.tolist(),gradient_cartesian_hartree_per_A=gradient.tolist(),
                sam_gradient_max=float(np.max(abs(gq))),point=str(work),protected_phase_max_drift=float(np.max(abs(phase-original_phase))))
            history.append(row)
            if energy<best['energy_hartree']:best=row
            save(workroot/'checkpoint.json',dict(history=history,best=best,continuation_plan_sha256=signature))
            return energy,gq
        reason='optimizer termination'
        try:
            answer=minimize(objective,np.zeros(len(ids)),jac=True,method='BFGS',
                options={'maxiter':108 if pooled else 4,'gtol':3.e-5,'hess_inv0':inverse,'norm':np.inf})
            reason=str(answer.message)
        except BudgetEnd as error:reason=str(error)
        result=dict(species='INT1',rotor='CH2',relative_angle_deg=angle,held_out=angle==210,
            best=best,history=history,evaluations=previous['evaluations']+len(history),
            additional_evaluations=len(history),converged=best['sam_gradient_max']<=3.e-5,
            termination=reason,continuation_plan_sha256=signature,reconditioning=audit,
            optimizer_secant_updates_from_acquired_gradients=secant_count)
        save(target,result);print('CONTINUATION',angle,result['converged'],len(history),flush=True);return result
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(node,plan['angles_degrees']))
    save(output/('INT1_pooled.json' if pooled else 'INT1_continuation.json'),dict(rows=rows,maximum_additional_evaluations=24 if pooled else 16,
        all_relaxations_converged=all(row['converged'] for row in rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--pooled',action='store_true')
    args=p.parse_args();run(args.root,args.pooled)
