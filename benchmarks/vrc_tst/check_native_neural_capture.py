"""Finite training-only comparison using Architect's existing E/G NN fitter.

This diagnostic does not acquire QM or promote a model to production capture.
Whole-configuration folds and model sizes are identical for every system.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(root):
    host_identity()
    import torch
    from matrix_core import atomic_json_write,sha256_file
    from matrix_architect import neural_residual as owner
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source=root/'fit_root_followed/endpoints.npz';data=np.load(source)
    xyz,frames,held=data['xyz'],data['frames'],data['held']
    train=np.setdiff1d(np.arange(len(xyz)),held)
    parent_path=root/'common_metric_refinement/candidate_field.json'
    parent=PairResidualInteraction.from_dict(json.loads(parent_path.read_text()))
    chart=parent.chart;q,jac=chart.jets(xyz);dq=np.einsum('nka,nap->nkp',frames,jac)
    e,g,_,_=parent.pair.evaluate_arrays(xyz)
    mean=np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(len(xyz),-1))))
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    operator=parent.residual.envelope_operator(q,dq);w=operator[:,0,0];dw=operator[:,1:,0]
    permutations=parent.residual.symmetry_permutations
    folds=np.empty(len(train),int);folds[np.random.default_rng(8149).permutation(len(train))]=np.arange(len(train))%3
    out=root/'native_neural_check';out.mkdir(exist_ok=True)
    request=dict(schema='matrix.vrc.native-eg-neural-check.v1',source_sha256=sha256_file(source),
        parent_sha256=sha256_file(parent_path),owner_sha256=sha256_file(owner.__file__),
        driver_sha256=sha256_file(__file__),hidden_sizes=[16,32],regularization=.001,
        adam_steps=300,lbfgs_steps=1500,folds=folds.tolist(),energy_scale_hartree=.01,
        training_ids=data['ids'][train].tolist(),control_ids=data['ids'][held].tolist(),
        controls_used_for_selection=False,controls_reused_for_assessment=True,new_electronic_points=0)
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=request:
        raise ValueError('native NN request changed')
    atomic_json_write(out/'request.json',request,allow_nan=False)
    def fit(indices,hidden,directory):
        directory.mkdir(exist_ok=True)
        final=directory/'model.json'
        if final.exists():return owner.ReferencePreservingNeuralResidual.from_dict(json.loads(final.read_text()))
        def checkpoint(calls,loss,models):
            atomic_json_write(directory/'checkpoint.json',dict(calls=calls,loss=loss,model=models[0].to_dict()),allow_nan=False)
            print(json.dumps(dict(path=str(directory),calls=calls,loss=loss)),flush=True)
        initial=None
        if (directory/'checkpoint.json').exists():
            initial={0:json.loads((directory/'checkpoint.json').read_text())['model']}
        # Only the outer training arrays are supplied to the fitting owner.
        models,_,report=owner.fit_reference_preserving_residual(q[train],dq[train],
            np.zeros_like(q[train]),np.zeros_like(dq[train]),w[train],dw[train],(y-mean)[train],
            training_indices=indices,domain_indices=np.zeros(len(train),int),
            permutations=np.array(permutations),hidden_by_domain={0:hidden},
            row_weights=np.full_like(y[train],1.e4),energy_scale_hartree=.01,
            regularization=.001,adam_steps=0 if initial else 300,lbfgs_steps=1500,
            initial_models=initial,callback=checkpoint)
        atomic_json_write(final,models[0].to_dict(),allow_nan=False)
        atomic_json_write(directory/'training_report.json',report,allow_nan=False)
        return models[0]
    def predict(model,indices):
        ee,gg=model.jets(q[indices],dq[indices],np.zeros_like(q[indices]),np.zeros_like(dq[indices]),w[indices],dw[indices])
        return np.column_stack((ee.detach().numpy(),gg.detach().numpy()))
    candidates=[]
    for hidden in request['hidden_sizes']:
        errors=[]
        for fold in range(3):
            keep=np.flatnonzero(folds!=fold);omitted=np.flatnonzero(folds==fold)
            model=fit(keep,hidden,out/f'h{hidden}_fold{fold}')
            error=predict(model,train[omitted])-(y-mean)[train[omitted]]
            errors.append(error)
        error=np.concatenate(errors)
        row=dict(hidden=hidden,training_cv_score=float(np.sqrt(np.mean(error**2))/1.e-4))
        candidates.append(row);atomic_json_write(out/'selection.json',dict(candidates=candidates),allow_nan=False)
    selected=min(candidates,key=lambda row:row['training_cv_score'])
    model=fit(np.arange(len(train)),selected['hidden'],out/'selected')
    prediction=mean+predict(model,np.arange(len(xyz)));error=prediction-y
    np.savez_compressed(out/'predictions.npz',prediction=prediction,target=y,error=error,held=held)
    report=dict(selected=selected,training_max_energy_hartree=float(abs(error[train,0]).max()),
        training_max_projected_gradient_au=float(abs(error[train,1:]).max()),
        control_max_energy_hartree=float(abs(error[held,0]).max()),
        control_max_projected_gradient_au=float(abs(error[held,1:]).max()),
        all_saved_observations_pass=bool(abs(error).max()<=1.e-4),
        production_capture_authorized=False,controls_used_for_selection=False,new_electronic_points=0)
    atomic_json_write(out/'validation.json',report,allow_nan=False);print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    run(parser.parse_args().root.resolve())
