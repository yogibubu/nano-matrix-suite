"""Variable projection of the native pair mean and conservative Hermite residual.

The saved kernel is held fixed. Its coefficients are eliminated analytically
at every physical-parameter step via complete-training-configuration deletion.
Only the existing bounded native physical fitter is used for nonlinear steps.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def refine(case_path,root,*,resume=None,maximum_evaluations=1000):
    host_identity()
    from scipy.linalg import cho_factor,cho_solve
    from matrix_core import atomic_json_write,sha256_file
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_architect.capture_pair_seed import automatic_pair_seed
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_engines.virtual_sites import mapped_site_jacobian
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics import capture_pair_fit as owner
    from audit_common_capture_field import audit
    source=root/'fit_root_followed/endpoints.npz';data=np.load(source)
    xyz,frames,held=data['xyz'],data['frames'],data['held']
    train=np.setdiff1d(np.arange(len(xyz)),held)
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]));block=y.shape[1]
    selection=json.loads((root/'common_final_fit/qualification.json').read_text())['selection']
    parent_path=Path(selection['model_path']);parent=PairResidualInteraction.from_dict(json.loads(parent_path.read_text()))
    best=json.loads((parent_path.parent/'best.json').read_text());variant=best['physical_variant']
    physical_root=root/'fit_root_followed'/variant
    seed=MappedExpPEGaussianModel.from_dict(json.loads((physical_root/'seed.json').read_text()))
    case=json.loads(case_path.read_text());construction=json.loads((root/'construction.json').read_text())
    oracle=read_oracle_sonic_contract(root/'complex.xyzin');smith=read_gic_definition_from_xyzin(root/'complex.xyzin')
    groups=[np.array(g)-1 for g in construction['fragment_atoms']]
    _,parameters,_,_=automatic_pair_seed(construction['atoms'],np.array(smith.reference_coordinates_angstrom),
        groups,oracle.primary_topology,construction['electronic_pivot_seeds'],[f['charge'] for f in case['fragments']])
    parameters=owner.PairFitParameterization(seed.model,parameters.charge_groups,independent_groups=variant!='compact')
    q,jac=parent.chart.jets(xyz);dq=np.einsum('nka,nap->nkp',frames,jac)
    covariance=parent.residual.covariance(q[train],dq[train]);covariance=(covariance+covariance.T)/2
    scale=np.sqrt(np.maximum(np.diag(covariance),1.e-30));noise=np.exp(best['parameters'][-2])
    factor=cho_factor(covariance/scale[:,None]/scale[None,:]+(noise**2+1.e-12)*np.eye(len(scale)),lower=True)
    precision=cho_solve(factor,np.eye(len(scale)));transform=np.empty_like(precision)
    for i in range(len(train)):
        s=slice(i*block,(i+1)*block)
        transform[s]=np.linalg.solve(precision[s,s],precision[s])*scale[s,None]/scale[None,:]
    out=root/('joint_mean_refined' if resume is not None else 'joint_mean_fit');out.mkdir(exist_ok=True)
    initialization=(Path(resume)/'physical_checkpoint.json') if resume is not None else physical_root/'physical_checkpoint.json'
    request=dict(schema='matrix.vrc.physical-mean-variable-projection.v1',source_sha256=sha256_file(source),
        parent_sha256=sha256_file(parent_path),physical_seed_sha256=sha256_file(physical_root/'seed.json'),
        initialization_sha256=sha256_file(initialization),
        implementation_sha256={str(p):sha256_file(p) for p in (Path(__file__),Path(owner.__file__))},
        maximum_nonlinear_evaluations=maximum_evaluations,physical_prior_weight=1.e-4,
        kernel_metric_frozen=True,controls_used_for_parameters_or_selection=False,new_electronic_points=0)
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=request:
        raise ValueError('joint mean/residual request changed')
    atomic_json_write(out/'request.json',request,allow_nan=False)
    if (out/'physical_field.json').exists():
        pair=MappedExpPEGaussianModel.from_dict(json.loads((out/'physical_field.json').read_text()))
        optimization=json.loads((out/'physical_fit.json').read_text())
    else:
        checkpoint=out/'physical_checkpoint.json'
        state=json.loads((checkpoint if checkpoint.exists() else initialization).read_text())
        augmented,map_jac=mapped_site_jacobian(xyz[train],seed.recipes)
        directions=np.einsum('nka,nva->nkv',frames[train],map_jac)
        def save(vector,info):
            atomic_json_write(checkpoint,dict(parameters=vector.tolist(),**info),allow_nan=False)
        model,_,optimization=owner.fit_pair_observations(parameters,augmented,directions,y[train],
            source_ids=data['ids'][train].tolist(),source_roles=['qm_training']*len(train),
            initial=np.array(state['parameters']),max_nfev=maximum_evaluations,prior_weight=1.e-4,
            checkpoint=save,observation_transform=transform)
        pair=MappedExpPEGaussianModel(seed.atoms,seed.recipes,model)
        atomic_json_write(out/'physical_field.json',pair.to_dict(),allow_nan=False)
        atomic_json_write(out/'physical_fit.json',optimization,allow_nan=False)
    def mean(model):
        e,g,_,_=model.evaluate_arrays(xyz)
        return np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(len(xyz),-1))))
    original_mean,new_mean=mean(parent.pair),mean(pair)
    old_cv=transform@(y-original_mean)[train].ravel();new_cv=transform@(y-new_mean)[train].ravel()
    accepted=bool(np.mean(new_cv**2)<=np.mean(old_cv**2))
    used_mean=new_mean if accepted else original_mean
    alpha=cho_solve(factor,(y-used_mean)[train].ravel()/scale)/scale
    parent.residual.coefficients=alpha
    field=PairResidualInteraction(pair if accepted else parent.pair,parent.chart,parent.residual)
    atomic_json_write(out/'candidate_field.json',field.to_dict(),allow_nan=False)
    atomic_json_write(out/'best.json',best,allow_nan=False)
    prediction=field.predict_jets(xyz,frames);error=prediction-y
    np.savez_compressed(out/'predictions.npz',prediction=prediction,target=y,error=error,held=held)
    audit(root,out/'candidate_field.json')
    report=dict(schema='matrix.vrc.physical-mean-variable-projection-check.v1',
        physical_update_retained=accepted,optimizer_converged=optimization['optimizer_converged'],
        conditional_training_cv_rms_before_au=float(np.sqrt(np.mean(old_cv**2))),
        conditional_training_cv_rms_after_au=float(np.sqrt(np.mean(new_cv**2))),
        training_max_energy_hartree=float(abs(error[train,0]).max()),
        training_max_projected_gradient_au=float(abs(error[train,1:]).max()),
        control_max_energy_hartree=float(abs(error[held,0]).max()),
        control_max_projected_gradient_au=float(abs(error[held,1:]).max()),
        all_saved_observations_pass=bool(abs(error).max()<=1.e-4),
        model_sha256=sha256_file(out/'candidate_field.json'),request_sha256=sha256_file(out/'request.json'),
        potential_id=field.potential_id,production_capture_authorized=False,new_electronic_points=0,
        controls_used_for_parameters_or_selection=False)
    atomic_json_write(out/'validation.json',report,allow_nan=False);print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('case',type=Path);parser.add_argument('root',type=Path)
    parser.add_argument('--resume',type=Path);parser.add_argument('--maximum-evaluations',type=int,default=1000)
    args=parser.parse_args();refine(args.case.resolve(),args.root.resolve(),resume=args.resume,
                                  maximum_evaluations=args.maximum_evaluations)
