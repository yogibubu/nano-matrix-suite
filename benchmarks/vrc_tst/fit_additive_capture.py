"""Finite common low-order Hermite fit of saved molecular E/G observations."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def fit(root):
    host_identity()
    from scipy.linalg import cho_factor,cho_solve
    from matrix_core import atomic_json_write,sha256_file
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    from matrix_kinetics import capture_pes,additive_hermite
    source=root/'fit_root_followed/endpoints.npz';data=np.load(source)
    xyz,frames,held=data['xyz'],data['frames'],data['held']
    train=np.setdiff1d(np.arange(len(xyz)),held)
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    parent_path=root/'common_metric_refinement/candidate_field.json'
    parent=PairResidualInteraction.from_dict(json.loads(parent_path.read_text()))
    q,jac=parent.chart.jets(xyz);dq=np.einsum('nka,nap->nkp',frames,jac)
    variants=('compact','grouped','double-exponential');models={};means={};paths={}
    for variant in variants:
        paths[variant]=root/'fit_root_followed'/variant/'physical_field.json'
        models[variant]=MappedExpPEGaussianModel.from_dict(json.loads(paths[variant].read_text()))
        e,g,_,_=models[variant].evaluate_arrays(xyz)
        means[variant]=np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(len(xyz),-1))))
    targets=np.column_stack([(y-means[v])[train].ravel() for v in variants])
    count=len(targets);block=y.shape[1]
    out=root/'additive_hermite_fit';out.mkdir(exist_ok=True)
    request=dict(schema='matrix.vrc.common-additive-hermite.v1',source_sha256=sha256_file(source),
        parent_sha256=sha256_file(parent_path),physical_sha256={v:sha256_file(p) for v,p in paths.items()},
        implementation_sha256={str(p):sha256_file(p) for p in (Path(__file__),Path(capture_pes.__file__),Path(additive_hermite.__file__))},
        training_ids=data['ids'][train].tolist(),control_ids=data['ids'][held].tolist(),
        lengths_angstrom=[.25,.5,1.,2.,4.],maximum_orders=[1,2,3],
        noises=[1.e-5,1.e-4,1.e-3,1.e-2],diagonal_jitter=1.e-12,
        conditional_training_mean=True,controls_used_for_selection=False,controls_reused=True,
        new_electronic_points=0,reference='Duvenaud et al., NeurIPS 24 (2011), 226-234')
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=request:
        raise ValueError('common additive Hermite request changed')
    atomic_json_write(out/'request.json',request,allow_nan=False)
    winners=[]
    for order in request['maximum_orders']:
        if order>q.shape[1]:continue
        for length in request['lengths_angstrom']:
            path=out/f'order{order}_length{length:g}.json'
            if path.exists():
                winners.extend(json.loads(path.read_text())['admissible']);continue
            residual=EnvelopedHermiteResidual(q[train],dq[train],np.zeros(count),np.full(q.shape[1],length),
                0.,parent.residual.envelope_normalization,envelope_scale_angstrom=parent.residual.envelope_scale_angstrom,
                reflection=(1.,)*q.shape[1],envelope_indices=tuple(range(q.shape[1])),
                symmetry_permutations=parent.residual.symmetry_permutations,interaction_order=order)
            covariance=residual.covariance(q[train],dq[train]);covariance=(covariance+covariance.T)/2
            scale=np.sqrt(np.maximum(np.diag(covariance),1.e-30));matrix=covariance/scale[:,None]/scale[None,:]
            history=[];admissible=[]
            for noise in request['noises']:
                try:
                    factor=cho_factor(matrix+(noise**2+1.e-12)*np.eye(count),lower=True)
                    alpha=cho_solve(factor,targets/scale[:,None]);precision=cho_solve(factor,np.eye(count))
                    cv=np.stack([np.linalg.solve(precision[i*block:(i+1)*block,i*block:(i+1)*block],
                        alpha[i*block:(i+1)*block])*scale[i*block:(i+1)*block,None] for i in range(len(train))])
                except np.linalg.LinAlgError:continue
                training_error=((noise**2+1.e-12)*alpha*scale[:,None]).reshape(len(train),block,-1)
                for j,variant in enumerate(variants):
                    row=dict(order=order,length_angstrom=length,noise=noise,physical_variant=variant,
                        training_cv_score=float(np.sqrt(np.mean(cv[:,:,j]**2))/1.e-4),
                        training_max_error_au=float(abs(training_error[:,:,j]).max()))
                    history.append(row)
                    if row['training_max_error_au']<=1.e-4:
                        admissible.append(dict(row,coefficients=(alpha[:,j]/scale).tolist()))
            atomic_json_write(path,dict(history=history,admissible=admissible),allow_nan=False)
            winners.extend(admissible)
            print(json.dumps(dict(order=order,length=length,best=min(history,key=lambda r:r['training_cv_score']) if history else None)),flush=True)
    if not winners:raise ValueError('no training-admissible additive field')
    selected=min(winners,key=lambda row:row['training_cv_score'])
    residual=EnvelopedHermiteResidual(q[train],dq[train],np.array(selected['coefficients']),
        np.full(q.shape[1],selected['length_angstrom']),0.,parent.residual.envelope_normalization,
        envelope_scale_angstrom=parent.residual.envelope_scale_angstrom,reflection=(1.,)*q.shape[1],
        envelope_indices=tuple(range(q.shape[1])),symmetry_permutations=parent.residual.symmetry_permutations,
        interaction_order=selected['order'])
    field=PairResidualInteraction(models[selected['physical_variant']],parent.chart,residual)
    atomic_json_write(out/'candidate_field.json',field.to_dict(),allow_nan=False)
    prediction=field.predict_jets(xyz,frames);error=prediction-y
    np.savez_compressed(out/'predictions.npz',prediction=prediction,target=y,error=error,held=held)
    report=dict(selection={k:v for k,v in selected.items() if k!='coefficients'},potential_id=field.potential_id,
        model_sha256=sha256_file(out/'candidate_field.json'),request_sha256=sha256_file(out/'request.json'),
        training_max_energy_hartree=float(abs(error[train,0]).max()),
        training_max_projected_gradient_au=float(abs(error[train,1:]).max()),
        control_max_energy_hartree=float(abs(error[held,0]).max()),
        control_max_projected_gradient_au=float(abs(error[held,1:]).max()),
        all_saved_observations_pass=bool(abs(error).max()<=1.e-4),
        production_capture_authorized=False,new_electronic_points=0,controls_used_for_selection=False)
    atomic_json_write(out/'validation.json',report,allow_nan=False);print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    fit(parser.parse_args().root.resolve())
