"""Read-only feature-support diagnostic; no threshold or selection changes."""
import argparse,json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(source,fit_root,output):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    path=source/'fit_root_followed/endpoints.npz';data=np.load(path)
    field=PairResidualInteraction.from_dict(json.loads((fit_root/'selected_parent_field.json').read_text()))
    q=field.chart.features(data['xyz']);held=data['held'];train=np.setdiff1d(np.arange(len(q)),held)
    lengths=field.residual.lengths;permutations=field.residual.symmetry_permutations
    if not permutations:permutations=(tuple(range(q.shape[1])),)
    distances=np.full((len(q),len(train)),np.inf)
    for permutation in permutations:
        delta=(q[:,None]-q[train][:,list(permutation)][None])/lengths
        distances=np.minimum(distances,np.sqrt(np.sum(delta*delta,axis=2)))
    distances[train,np.arange(len(train))]=np.inf
    nearest=distances.argmin(1);minimum=distances[np.arange(len(q)),nearest]
    final=np.load(fit_root/'final_scan_complete/predictions.npz')
    errors=final['error'];rows=[]
    for i in held:
        rows.append(dict(id=str(data['ids'][i]),nearest_training_id=str(data['ids'][train[nearest[i]]]),
            feature_distance=float(minimum[i]),energy_error_hartree=float(errors[i,0]),
            maximum_projected_gradient_error_au=float(errors[i,1:].max())))
    record=dict(schema='matrix.capture.gram-support-diagnostic.v1',host=host,
        observations_sha256=sha256_file(path),model_sha256=sha256_file(fit_root/'selected_parent_field.json'),
        training_leave_one_out_nearest_quantiles_10_50_90_100=np.quantile(minimum[train],[.1,.5,.9,1.]).tolist(),
        control_nearest_quantiles_10_50_90_100=np.quantile(minimum[held],[.1,.5,.9,1.]).tolist(),
        controls=rows,selection_changed=False,observations_removed=False,
        interpretation='nearest invariant-feature distance in the selected kernel metric; not a confidence bound or proof of error cause')
    atomic_json_write(output,record,allow_nan=False)
    print(json.dumps({k:v for k,v in record.items() if k!='controls'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('source','fit_root','output'):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.source,a.fit_root,a.output)
