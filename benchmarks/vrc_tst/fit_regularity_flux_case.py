"""Finite small-coefficient regularity stage of the approved flux protocol."""
import argparse,json,time
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(root,policy_path):
    host=host_identity()
    from scipy.optimize import brentq
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction,SignedLocalRadialCorrection,fit_local_radial_coefficients
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_constrained_global import solve_linear_constraints
    from refit_capture_shepard import ray_geometry,radial_signs
    info=json.loads((root/'request.json').read_text());policy=json.loads(policy_path.read_text())
    if policy['schema']!='matrix.capture.acceptance.v3' or policy['maximum_relative_flux_error']!=.01:
        raise ValueError('approved regularity-first one-percent policy required')
    a=np.load(root/'observations.npz');x=a['radial_xyz'];frames=a['radial_frames'];y=a['radial_observations']
    template=json.loads((root/'template.json').read_text());reference=ScanCompletedPairInteraction.from_dict(json.loads(Path(info['reference']).read_text()))
    meanfield=LocalAnalyticRadialInteraction.from_dict(template).electrostatic
    def mean(xx,ff):
        def one(v,f):
            e,g,_,_=meanfield.evaluate_arrays(v)
            return np.column_stack((e,np.einsum('nka,na->nk',f,g.reshape(len(v),-1))))
        z=one(xx,ff)
        return .5*(z+one(-xx,-ff)) if info['inversion_projection'] else z
    target=y-mean(x,frames);rays=[]
    for curve in info['radial_curves']:
        patches=[p for p in reference.patches if sorted(p.training_indices)==sorted(curve['reference_patch_indices'])]
        patch=min(patches,key=lambda p:float(abs(p.chart.features(a['xyz'][list(p.training_indices)])[:,1:]).max()))
        nodes=np.asarray(patch.electronic.record['radii']);r=np.unique(np.r_[nodes,np.linspace(nodes[0],nodes[-1],2049)])
        xx,ff=ray_geometry(patch,{'xyz':a['xyz']},r);sign,margin=radial_signs(patch,r)
        rays.append(dict(patch=patch,r=r,xyz=xx,frames=ff,sign=sign,margin=margin,mean=mean(xx,ff)[:,1]))
    results=[];total=0
    for exponent in info['exponents_per_angstrom']:
        folder=root/f'regular_b{exponent:g}';folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():
            result=json.loads((folder/'result.json').read_text());results.append(result);total+=result['iterations'];continue
        record=dict(template);record['exponent_per_angstrom']=exponent
        field=LocalAnalyticRadialInteraction.from_dict(record);started=time.monotonic()
        if (folder/'initial_model.json').exists():
            field=LocalAnalyticRadialInteraction.from_dict(json.loads((folder/'initial_model.json').read_text()))
            initial_report=json.loads((folder/'initial_report.json').read_text())
        else:
            plain_e,plain_g,_,_=field.electrostatic.evaluate_arrays(x)
            plain=np.column_stack((plain_e,np.einsum('nka,na->nk',frames,plain_g.reshape(len(x),-1))))
            field,initial_report=fit_local_radial_coefficients(field,x,frames,target+plain,source_roles=['qm_training']*len(x))
            atomic_json_write(folder/'initial_model.json',field.to_dict(),allow_nan=False)
            atomic_json_write(folder/'initial_report.json',initial_report,allow_nan=False)
        design=field.design_jets(x,frames)
        matrix=design.reshape(-1,field.coefficients.size)/1e-4/np.sqrt(len(x));rhs=target.ravel()/1e-4/np.sqrt(len(x))
        scales=np.maximum(np.linalg.norm(matrix,axis=0),1e-30);normalized=matrix/scales
        h=normalized.T@normalized+1e-4*np.eye(len(scales));linear=-normalized.T@rhs
        shape=[];lower=[]
        for ray in rays:
            block=field.design_jets(ray['xyz'],ray['frames'])[:,1]
            shape.append(ray['sign'][:,None]*block/scales[None]);lower.append(ray['margin']-ray['sign']*ray['mean'])
        shape=np.concatenate(shape);lower=np.concatenate(lower)
        initial=field.coefficients.ravel()*scales
        consumed=int(json.loads((folder/'progress.json').read_text())['iteration']) if (folder/'progress.json').exists() else 0
        if consumed and (folder/'checkpoint.npz').exists():initial=np.load(folder/'checkpoint.npz')['coefficients']*scales
        def checkpoint(z,record):
            record=dict(record,iteration=consumed+record['iteration'])
            atomic_json_write(folder/'progress.json',record,allow_nan=False)
            np.savez_compressed(folder/'checkpoint.npz',coefficients=z/scales)
        if (folder/'solver.json').exists():
            solver=json.loads((folder/'solver.json').read_text());z=np.load(folder/'solved_coefficients.npz')['coefficients']*scales
        elif consumed>=60:
            z=initial;solver=dict(iterations=consumed,numerically_converged=False,message='preserved iteration cap reached')
        else:
            z,solver,dual=solve_linear_constraints(shape,lower,initial,bound_count=len(scales),hessian=h,linear=linear,maxiter=60-consumed,checkpoint=checkpoint)
            solver['iterations']+=consumed
            np.savez_compressed(folder/'solved_coefficients.npz',coefficients=z/scales)
            atomic_json_write(folder/'solver.json',solver,allow_nan=False)
        total+=solver['iterations'];field.coefficients=(z/scales).reshape(field.coefficients.shape)
        if np.any(field.coefficients<0):raise RuntimeError('native coefficient bounds violated; no clipping')
        if info['inversion_projection']:
            basis=LocalAnalyticRadialInteraction.from_dict(field.to_dict());basis.coefficients[:]=0.
            exported=SignedLocalRadialCorrection(field.electrostatic,basis,field.coefficients)
        else:exported=field
        atomic_json_write(folder/'model.json',exported.to_dict(),allow_nan=False)
        checks=[]
        for ray in rays:
            g=exported.predict_jets(ray['xyz'],ray['frames'])[:,1]
            reference_g=reference.predict_jets(ray['xyz'],ray['frames'])[:,1]
            maximum=int(np.count_nonzero(reference_g[:-1]*reference_g[1:]<0));roots=[]
            def slope(r):
                xx,ff=ray_geometry(ray['patch'],{'xyz':a['xyz']},[r]);return float(exported.predict_jets(xx,ff)[0,1])
            for i in np.flatnonzero(g[:-1]*g[1:]<0):roots.append(float(brentq(slope,ray['r'][i],ray['r'][i+1],xtol=1e-11)))
            slack=float((ray['sign']*g-ray['margin']).min())
            checks.append(dict(minimum_slack=slack,roots=roots,maximum_roots=maximum,passed=len(roots)<=maximum and slack>=-policy['radial_derivative_acceptance_slack_hartree_per_angstrom']))
        result=dict(exponent=exponent,iterations=solver['iterations'],total_production_iterations=total,
            parameter_count=len(scales),seconds=time.monotonic()-started,initial_solver=initial_report,solver=solver,
            radial_checks=checks,radial_regularity_pass=all(v['passed'] for v in checks),
            source_sha256=info['source_sha256'],policy_sha256=sha256_file(policy_path),driver_sha256=sha256_file(__file__),
            accuracy_claimed=False,flux_test_completed=False,released_for_vrc_or_md=False)
        atomic_json_write(folder/'result.json',result,allow_nan=False);results.append(result)
        print(json.dumps({k:result[k] for k in ('exponent','iterations','parameter_count','seconds','radial_regularity_pass','radial_checks')}),flush=True)
    eligible=[r for r in results if r['solver']['numerically_converged'] and r['radial_regularity_pass']]
    status=dict(completed=True,host=host,stage='REGULARITY_CANDIDATE_NEEDS_FULL_VALIDATION' if eligible else 'NO_REGULAR_CANDIDATE',
        candidates=len(results),production_iterations=total,remaining_production_iterations=240-total,
        no_new_qm=True,flux_tolerance=.01,flux_test_completed=False,released_for_vrc_or_md=False)
    atomic_json_write(root/'regularity_status.json',status,allow_nan=False);print(json.dumps(status),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--acceptance',type=Path,required=True)
    a=p.parse_args();run(a.root,a.acceptance)
