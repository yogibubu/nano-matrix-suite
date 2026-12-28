"""Read-only replay of one serialized field against its saved predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def replay(root,model_directory):
    host_identity()
    from matrix_core import sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    source=root/'fit_root_followed/endpoints.npz';data=np.load(source)
    model=model_directory/'candidate_field.json'
    field=PairResidualInteraction.from_dict(json.loads(model.read_text()))
    report=json.loads((model_directory/'validation.json').read_text())
    if report['model_sha256']!=sha256_file(model) or report['potential_id']!=field.potential_id:
        raise ValueError('serialized field identity changed')
    prediction=field.predict_jets(data['xyz'],data['frames'])
    saved=np.load(model_directory/'predictions.npz')['prediction']
    error=float(abs(prediction-saved).max())
    result=dict(source_sha256=sha256_file(source),model_sha256=sha256_file(model),
        potential_id=field.potential_id,bitwise_prediction_replay=bool(np.array_equal(prediction,saved)),
        maximum_prediction_replay_error_au=error,replay_pass=bool(error<=1.e-12),
        saved_accuracy_pass=report.get('all_saved_observations_pass',False),
        new_optimizer_evaluations=0,new_electronic_points=0,production_capture_authorized=False)
    print(json.dumps(result),flush=True)
    if not result['replay_pass']:raise ValueError('saved field failed its prediction replay')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('model_directory',type=Path)
    args=parser.parse_args();replay(args.root.resolve(),args.model_directory.resolve())
