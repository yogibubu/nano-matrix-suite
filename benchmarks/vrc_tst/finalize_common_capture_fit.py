"""Select a common curvilinear fit by training score and audit its frozen field."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from two_molecular_reactions import host_identity


def finalize(root):
    host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from audit_common_capture_field import audit
    source=root/'fit_root_followed/endpoints.npz'
    data=np.load(source);held=data['held'];train=np.setdiff1d(np.arange(len(data['xyz'])),held)
    n=len(data['xyz'])
    if (held.ndim!=1 or held.dtype.kind not in 'iu' or not len(held) or not len(train)
            or len(set(held.tolist()))!=len(held) or np.any(held<0) or np.any(held>=n)
            or len(set(data['ids'].tolist()))!=n
            or any(not np.isfinite(data[k]).all() for k in ('xyz','frames','energies','derivatives'))):
        raise ValueError('finite observations and a complete unique training/control split required')
    candidates=[]
    for power in (-4,-1,1):
        directory=root/'common_curvilinear_metric'/f'power{power}'
        request=json.loads((directory/'request.json').read_text())
        if request['source_sha256']!=sha256_file(source):raise ValueError('fit observations changed')
        if (request['coordinate_sha256']!=sha256_file(root/'complex.xyzin')
                or request['training_ids']!=data['ids'][train].tolist()
                or request['excluded_ids']!=data['ids'][held].tolist()):
            raise ValueError('coordinate definition or frozen training/control roles changed')
        for path,digest in request['implementation_sha256'].items():
            if sha256_file(path)!=digest:raise ValueError('fit implementation changed')
        for variant,digest in request['physical_sha256'].items():
            if sha256_file(root/'fit_root_followed'/variant/'physical_field.json')!=digest:
                raise ValueError('physical mean changed')
        for i in range(len(request['starts_multipliers'])):
            if not (directory/f'start{i}_finished.json').exists():
                raise ValueError('cannot finalize an unfinished optimizer start')
        best=json.loads((directory/'best.json').read_text())
        validation=json.loads((directory/'validation.json').read_text())
        model_path=directory/'candidate_field.json'
        if validation['request_sha256']!=sha256_file(directory/'request.json') or validation['model_sha256']!=sha256_file(model_path):
            raise ValueError('fit report is stale')
        candidates.append(dict(power=power,training_cv_score=best['training_cv_score'],
            model_path=str(model_path),request_sha256=sha256_file(directory/'request.json')))
    selected=min(candidates,key=lambda row:row['training_cv_score'])
    model_path=Path(selected['model_path'])
    field=PairResidualInteraction.from_dict(json.loads(model_path.read_text()))
    target=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    prediction=field.predict_jets(data['xyz'],data['frames']);error=prediction-target
    previous=np.load(model_path.parent/'predictions.npz')['prediction']
    replay_error=float(abs(prediction-previous).max())
    audit(root,model_path)
    independent=json.loads((model_path.parent/'independent_audit.json').read_text())
    sample_pass=bool(abs(error).max()<=1.e-4)
    out=root/'common_final_fit';out.mkdir(exist_ok=True)
    shutil.copyfile(model_path,out/'candidate_field.json')
    report=dict(schema='matrix.vrc.common-final-fit.v1',selection=selected,candidates=candidates,
        finalizer_sha256=sha256_file(__file__),
        source_sha256=sha256_file(source),model_sha256=sha256_file(out/'candidate_field.json'),
        potential_id=field.potential_id,training_count=len(train),control_count=len(held),
        training_max_energy_hartree=float(abs(error[train,0]).max()),
        training_max_projected_gradient_au=float(abs(error[train,1:]).max()),
        control_max_energy_hartree=float(abs(error[held,0]).max()),
        control_max_projected_gradient_au=float(abs(error[held,1:]).max()),
        energy_gate_hartree=1.e-4,projected_gradient_gate_au=1.e-4,
        sample_accuracy_pass=sample_pass,serialized_prediction_replay_max_error_au=replay_error,
        independent_derivative_checks_pass=independent['differential_checks_pass'],
        saved_observation_checks_pass=bool(sample_pass and replay_error<=1.e-12 and independent['differential_checks_pass']),
        physical_domain_qualified=False,production_capture_authorized=False,
        controls_used_for_selection=False,controls_reused_for_assessment=True,new_electronic_points=0,
        failed_controls=[dict(id=str(data['ids'][i]),energy_error_hartree=float(error[i,0]),
            maximum_projected_gradient_error_au=float(abs(error[i,1:]).max())) for i in held if abs(error[i]).max()>1.e-4])
    atomic_json_write(out/'qualification.json',report,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!='failed_controls'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    finalize(parser.parse_args().root.resolve())
