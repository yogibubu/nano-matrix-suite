"""Qualify periodic E/G fits from the finite authorized torsional campaign.

Reuse Architect's multidimensional Fourier representation and analytic rows.
The supplied minimum E/G/H is retained exactly by default. With approved
reference checks, their E/G can replace the incompatible old anchor; the
old Hessian is then omitted unless explicitly requested as a composite.
Held-out points never enter the fit. Failed fits acquire no QM points.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,socket,sys
import numpy as np
from scipy.linalg import null_space
from matrix_gaussian.fchk import _read_fchk_blocks,lower_to_symmetric
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_dvr.analytic_surface import validate_sample_plan,POLICY_SHA256


def torsion_observation(path,phases,purpose,proposal,anchor=False):
    """Project an existing Cartesian force record onto the actual rotor path."""
    path=Path(path);d=_read_fchk_blocks(path);xyz=np.asarray(d['Current cartesian coordinates']).reshape(-1,3)
    g=np.asarray(d['Cartesian Gradient']);vel=[];acc=[]
    for (left,right),indices in zip(proposal['central_bonds'],proposal['rotating_atom_indices_zero_based']):
        axis=xyz[right-1]-xyz[left-1];axis/=np.linalg.norm(axis)
        v=np.zeros_like(xyz);v[indices]=np.cross(axis,xyz[indices]-xyz[left-1]);vel.append(v.ravel())
        b=np.zeros_like(xyz);b[indices]=np.cross(axis,v[indices]);acc.append(b.ravel())
    velocity=np.array(vel).T
    r=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),phases=phases,
        purpose=purpose,energy=float(d['Total Energy']),gradient=(g@velocity).tolist())
    if anchor:
        h=lower_to_symmetric(d['Cartesian Force Constants']);r['hessian']=(velocity.T@h@velocity+np.diag([g@v for v in acc])).tolist()
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('proposal','jobs','inputs','fourier_module','output'):p.add_argument('--'+key.replace('_','-'),type=Path,required=True)
    p.add_argument('--reference-jobs',type=Path)
    p.add_argument('--retain-old-hessian',action='store_true')
    p.add_argument('--additional-proposal',type=Path,action='append',help='Approved finite refinement manifest; may be repeated')
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    proposal=json.loads((a.proposal/'proposal.json').read_text());a.output.mkdir(parents=True,exist_ok=True)
    extra={'files':[]};additional_records=[]
    for path in a.additional_proposal or []:
        addition=json.loads(path.read_text());approval=json.loads((path.parent/'approval.json').read_text())
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if approval['status']!='approved' or approval['proposal_sha256']!=digest:
            raise ValueError('Exact approved additional proposal required')
        if addition['new_electronic_job_budget']!=len(addition['files']):raise ValueError('Finite additional budget mismatch')
        extra['files'].extend(addition['files']);additional_records.append({'path':str(path),'sha256':digest,'new_electronic_jobs':len(addition['files'])})
    if len({x['file'] for x in proposal['files']+extra['files']})!=len(proposal['files']+extra['files']):
        raise ValueError('Refinement manifests must not duplicate completed geometries')
    sample_budget=(28 if a.reference_jobs else 26)+len(extra['files'])
    validate_sample_plan(sample_count=sample_budget,sample_budget=sample_budget)
    spec=importlib.util.spec_from_file_location('architect_periodic_reference',a.fourier_module)
    ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)
    report={'host':socket.getfqdn(),'protocol':'dvr-sparse-analytic-fit.v1','policy_sha256':POLICY_SHA256,
        'new_electronic_jobs':0,'sample_budget_including_two_existing_minima':sample_budget,
        'additional_proposals':additional_records,
        'fourier_module_sha256':hashlib.sha256(a.fourier_module.read_bytes()).hexdigest(),'states':{}}
    def observation(path,phases,purpose,anchor=False):
        return torsion_observation(path,phases,purpose,proposal,anchor)
    for state in ('S0','S1'):
        items=[x for x in proposal['files']+extra['files'] if x['state']==state]
        if any(not (a.jobs/Path(x['file']).stem/'execution.json').exists() or json.loads((a.jobs/Path(x['file']).stem/'execution.json').read_text())['status']!='completed' for x in items):
            report['states'][state]={'status':'awaiting-completed-qualified-jobs'};continue
        anchor=observation(next((a.inputs/'inputs').glob('p-terphenyl*'+state+'-f.fchk')),[0.,0.],'fit',True)
        old_anchor=anchor
        constrain_hessian=not a.reference_jobs or a.retain_old_hessian
        if a.reference_jobs:
            folder=a.reference_jobs/('pterphenyl-'+state+'-reference-check')
            if json.loads((folder/'execution.json').read_text())['status']!='completed':
                raise RuntimeError('Completed reference check required')
            anchor=observation(folder/(folder.name+'.fchk'),[0.,0.],'fit')
            if constrain_hessian:anchor['hessian']=old_anchor['hessian']
        data=[anchor]+[observation(a.jobs/Path(x['file']).stem/Path(x['file']).with_suffix('.fchk').name,np.deg2rad(x['relative_angles_deg']).tolist(),x['purpose']) for x in items]
        candidates=[]
        catalogs=[('leading',[(2,0),(4,0),(0,2),(0,4),(2,2),(2,-2)]),
                            ('axial-order-three',[(2,0),(4,0),(6,0),(0,2),(0,4),(0,6),(2,2),(2,-2)]),
                            ('axial-three-mixed-two',[(2,0),(4,0),(6,0),(0,2),(0,4),(0,6),(2,2),(2,-2),(4,2),(4,-2),(2,4),(2,-4)]),
                            ('tensor-order-two',[(x,y) for x in (0,2,4) for y in (-4,-2,0,2,4) if x>0 or y>0])]
        if extra['files']:
            for axial in (3,4):
                for mixed in (1,2):
                    waves=[(2*k,0) for k in range(1,axial+1)]+[(0,2*k) for k in range(1,axial+1)]
                    waves += [(2*k,2*l) for k in range(1,mixed+1) for l in range(-mixed,mixed+1) if l]
                    catalogs.append((f'axial-{axial}-mixed-{mixed}',waves))
        for label,waves in catalogs:
            def row(q,d=()):return ref._fourier_constraint_row(np.asarray(q),waves,d)
            derivatives=[(),(0,),(1,)]
            if constrain_hessian:derivatives += [(0,0),(0,1),(1,1)]
            constraint=np.array([row([0,0],d) for d in derivatives])
            observed=[0.,*anchor['gradient']]
            if constrain_hessian:observed += [anchor['hessian'][0][0],anchor['hessian'][0][1],anchor['hessian'][1][1]]
            observed=np.asarray(observed)
            particular=np.linalg.lstsq(constraint,observed,rcond=1e-12)[0];free=null_space(constraint)
            design=[];targets=[]
            for point in data:
                if point['purpose']!='fit':continue
                design.extend([row(point['phases']),row(point['phases'],(0,)),row(point['phases'],(1,))])
                targets.extend([point['energy']-anchor['energy'],*point['gradient']])
            design=np.array(design);targets=np.array(targets)
            reduced=design@free;rank=int(np.linalg.matrix_rank(reduced))
            coefficients=particular+free@np.linalg.lstsq(reduced,targets-design@particular,rcond=1e-12)[0]
            count=len(waves);surface=ref.MultiMinimumFourierSurface(tuple(map(tuple,waves)),float(coefficients[0]),tuple(coefficients[1:count+1]),tuple(coefficients[count+1:]))
            errors={}
            for purpose in ('fit','validation'):
                ev=[];gv=[]
                for point in data:
                    if point['purpose']!=purpose:continue
                    e,g,h=surface.derivatives(point['phases']);ev.append((e-point['energy']+anchor['energy'])*CM_PER_HARTREE);gv.extend((g-point['gradient'])*CM_PER_HARTREE)
                errors[purpose]={'maximum_energy_error_cm':float(max(abs(np.array(ev)))),'energy_RMS_cm':float(np.sqrt(np.mean(np.array(ev)**2))),
                    'maximum_gradient_error_cm_per_rad':float(max(abs(np.array(gv))))}
            qualified=rank==free.shape[1] and all(v['maximum_energy_error_cm']<=50. and v['maximum_gradient_error_cm_per_rad']<=250. for v in errors.values())
            candidates.append(dict(name=label,free_parameters=free.shape[1],fit_rank=rank,minimum_constraint_residual=float(max(abs(constraint@coefficients-observed))),
                surface=surface.to_dict(),errors=errors,qualified=qualified))
        # Prefer the least complex qualified fit; retain every failed candidate.
        selected=min((x for x in candidates if x['qualified']),key=lambda x:(x['free_parameters'],x['name']),default=None)
        report['states'][state]={'status':'qualified' if selected else 'fit-validation-not-passed','observations':data,'candidates':candidates,'selected':None if selected is None else selected['name'],
            'anchor_model':'new-EG-old-H-composite' if a.reference_jobs and constrain_hessian else 'new-EG-only' if a.reference_jobs else 'supplied-EGH',
            'old_anchor':old_anchor if a.reference_jobs else None}
    report['criteria']={'maximum_heldout_energy_error_cm':50.,'maximum_heldout_gradient_error_cm_per_rad':250.,'same_gates_also_required_for_training':True,'full_training_rank_required':True,'anchor_E_G_preserved':True,'old_hessian_preserved':not a.reference_jobs or a.retain_old_hessian}
    (a.output/'fit-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({s:{k:v for k,v in r.items() if k not in ('observations','candidates')} for s,r in report['states'].items()}),flush=True)


if __name__=='__main__':main()
