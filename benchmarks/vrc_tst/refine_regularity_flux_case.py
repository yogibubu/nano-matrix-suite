"""One approved flux-weighted refinement of the fixed small physical field."""
import argparse,json,time
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(root,integration_path):
    host=host_identity()
    from scipy.stats import qmc
    from scipy.constants import Boltzmann,physical_constants
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_constrained_global import solve_linear_constraints
    from matrix_kinetics.capture_pes import LocalHermiteSurface
    from refit_capture_shepard import ray_geometry,radial_signs
    from pilot_regularity_flux_case import prepare_context
    ctx=prepare_context(root,integration_path)
    b,engines,source,info,q,reference=(ctx[k] for k in ('binding','engines','source','info','request','reference'))
    out=root/'flux_refinement';out.mkdir(exist_ok=True)
    summary=json.loads((root/'flux_pilot/summary.json').read_text());temps=np.asarray(q['temperatures_kelvin'])
    field=ctx['candidate'];xyz=source['xyz'];frames=source['frames'];obs=source['observations']
    chart=reference.parent.chart;lengths=reference.parent.residual.lengths
    centers=chart.features(xyz)/lengths
    partition=LocalHermiteSurface((),centers,np.ones(len(xyz)))
    weights=np.zeros(len(xyz));surfaces=b.surfaces
    selected=[sorted(set(j for base in (summary['reference_bottleneck_indices'][t],summary['candidate_bottleneck_indices'][t]) for j in (base-1,base,base+1) if 0<=j<len(surfaces))) for t in range(len(temps))]
    all_indices=sorted(set(sum(selected,[])))
    for i in all_indices:
        facets=surfaces[i];v=np.load(root/f'flux_pilot/surface_{i:02d}.npz')['flux_contributions']
        for rep in range(q['quadrature']['replicates']):
            points=qmc.Sobol(6,scramble=True,seed=q['quadrature']['seed']+rep).random_base2(q['quadrature']['pilot_min_power'])
            owner=np.minimum((points[:,0]*len(facets)).astype(int),len(facets)-1)
            for k,f in enumerate(facets):
                mask=np.flatnonzero(owner==k)
                if not len(mask):continue
                center,rot,_,exposed,*_=engines[0].surface_geometry(facets,k,points[mask,1:],kinematics=True)
                a=np.broadcast_to(b.fragments[0].coordinates_angstrom,(len(mask),*b.fragments[0].coordinates_angstrom.shape))
                bb=np.einsum('nij,aj->nai',rot,b.fragments[1].coordinates_angstrom)+center[:,None]
                xx=b.original_atom_order(np.concatenate((a,bb),axis=1));qq=chart.features(xx)/lengths
                w,_=partition.partition(qq,np.empty((len(qq),0,qq.shape[1])))
                for t in range(len(temps)):
                    if i in selected[t]:
                        contribution=v[rep,0,mask,t]/summary['reference_variational_flux'][t]/len(selected[t])
                        weights+=w.T@contribution
    weights/=weights.mean();np.savez_compressed(out/'importance.npz',weights=weights)
    atomic_json_write(out/'importance.json',dict(host=host,selected_surface_indices_by_temperature=selected,
        rule='native positive reference kinetic contributions on both bottlenecks and neighbors; positive full-geometry partition',
        minimum=float(weights.min()),maximum=float(weights.max()),effective_points=float(weights.sum()**2/(weights@weights)),
        new_qm=0),allow_nan=False)
    e,g,_,_=field.electrostatic.evaluate_arrays(xyz)
    mean=np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(len(xyz),-1))))
    target=obs-mean;design=field.design_jets(xyz,frames)
    # Common RMS thermal unit, native per-geometry metric; importance is pooled over temperatures.
    thermal=float(np.sqrt(np.mean((physical_constants['Hartree energy'][0]/(Boltzmann*temps))**2)))
    row=np.sqrt(weights[:,None]/len(xyz))*thermal
    matrix=(design*row[:,:,None]).reshape(-1,field.coefficients.size);rhs=(target*row).ravel()
    scales=np.maximum(np.linalg.norm(matrix,axis=0),1e-30);norm=matrix/scales
    h=norm.T@norm+1e-4*np.eye(len(scales));linear=-norm.T@rhs
    shapes=[];lower=[];rays=[]
    for curve in info['radial_curves']:
        patches=[p for p in reference.patches if sorted(p.training_indices)==sorted(curve['reference_patch_indices'])]
        patch=min(patches,key=lambda p:float(abs(p.chart.features(xyz[list(p.training_indices)])[:,1:]).max()))
        nodes=np.asarray(patch.electronic.record['radii']);r=np.unique(np.r_[nodes,np.linspace(nodes[0],nodes[-1],2049)])
        xx,ff=ray_geometry(patch,{'xyz':xyz},r);sign,margin=radial_signs(patch,r)
        pe,pg,_,_=field.electrostatic.evaluate_arrays(xx);mg=np.einsum('nka,na->nk',ff,pg.reshape(len(xx),-1))[:,0]
        d=field.design_jets(xx,ff)[:,1];shapes.append(sign[:,None]*d/scales);lower.append(margin-sign*mg)
        rays.append((xx,ff,sign,margin))
    shape=np.concatenate(shapes);lower=np.concatenate(lower);initial=field.coefficients.ravel()*scales
    consumed=0
    if (out/'progress.json').exists():
        consumed=json.loads((out/'progress.json').read_text())['iteration'];initial=np.load(out/'checkpoint.npz')['coefficients']*scales
    def checkpoint(z,record):
        atomic_json_write(out/'progress.json',dict(record,iteration=consumed+record['iteration']),allow_nan=False)
        np.savez_compressed(out/'checkpoint.npz',coefficients=z/scales)
    start=time.monotonic()
    if (out/'solver.json').exists():
        solver=json.loads((out/'solver.json').read_text());coeff=np.load(out/'solved_coefficients.npz')['coefficients']
    elif consumed>=60:raise RuntimeError('approved fourth fit iteration cap exhausted')
    else:
        z,solver,_=solve_linear_constraints(shape,lower,initial,bound_count=len(scales),hessian=h,linear=linear,maxiter=60-consumed,checkpoint=checkpoint)
        solver['iterations']+=consumed;coeff=z/scales
        atomic_json_write(out/'solver.json',solver,allow_nan=False);np.savez_compressed(out/'solved_coefficients.npz',coefficients=coeff)
    field.coefficients=coeff.reshape(field.coefficients.shape)
    if np.any(coeff<0):raise RuntimeError('positive bound violated')
    atomic_json_write(out/'model.json',field.to_dict(),allow_nan=False)
    checks=[]
    for xx,ff,sign,margin in rays:
        slope=field.predict_jets(xx,ff)[:,1];checks.append(dict(minimum_slack=float((sign*slope-margin).min()),sampled_sign_changes=int(np.count_nonzero(slope[:-1]*slope[1:]<0))))
    result=dict(host=host,solver=solver,seconds=time.monotonic()-start,radial_checks=checks,accuracy_claimed=False,
        total_production_iterations=json.loads((root/'regularity_status.json').read_text())['production_iterations']+solver['iterations'],model_sha256=sha256_file(out/'model.json'),driver_sha256=sha256_file(__file__))
    atomic_json_write(out/'result.json',result,allow_nan=False);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--integration',type=Path,required=True)
    a=p.parse_args();run(a.root,a.integration)
