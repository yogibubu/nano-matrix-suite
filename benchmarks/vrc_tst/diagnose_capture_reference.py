"""Read-only decomposition of the demonstrated CH3OH/OH reference."""
import argparse,json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity
from diagnose_capture_fit_failure import stats


def run(reference,output):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    path=reference/'pair_residual_scan_monotone/model.json'
    field=ScanCompletedPairInteraction.from_dict(json.loads(path.read_text()))
    source=reference/'independent_capture/qm_observations.npz';data=np.load(source)
    x,f,y,held=data['xyz_angstrom'],data['frames'],data['observations'],data['held']
    train=np.setdiff1d(np.arange(len(x)),held)
    e,g,_,_=field.parent.pair.evaluate_arrays(x)
    physical=np.column_stack((e,np.einsum('nka,na->nk',f,g.reshape(len(x),-1))))
    kernel=field.parent.predict_jets(x,f);completed=field.predict_jets(x,f)
    active=np.zeros(len(x),bool)
    for patch in field.patches:
        q=patch.chart.features(x);lo,hi=patch.electronic.record['radii'][0],patch.electronic.record['radii'][-1]
        active|=(q[:,0]>lo-patch.transition_width)&(q[:,0]<hi+patch.transition_width)&(np.linalg.norm(q[:,1:],axis=1)<patch.support)
    q=field.parent.chart.features(x);residual=field.parent.residual
    permutations=residual.symmetry_permutations or (tuple(range(q.shape[1])),)
    distance=np.full((len(held),len(train)),np.inf)
    for permutation in permutations:
        delta=(q[held,None]-q[train][:,list(permutation)][None])/residual.lengths
        distance=np.minimum(distance,np.sqrt(np.sum(delta*delta,axis=2)))
    physical_runs=[]
    for i in range(2):
        record=json.loads((reference/f'pair_field_flexible/fit{i}.json').read_text())
        physical_runs.append({k:record[k] for k in ('optimizer_converged','optimizer_message','nfev','parameter_count','objective')})
    result=dict(host=host,potential_id=field.potential_id,model_sha256=sha256_file(path),source_sha256=sha256_file(source),
        stages={name:dict(training=stats(pred-y,train),controls=stats(pred-y,held)) for name,pred in
            (('physical',physical),('physical_plus_kernel',kernel),('final_completed',completed))},
        compact_training_support=int(active[train].sum()),compact_control_support=int(active[held].sum()),
        nearest_control_kernel_distance_quantiles_10_50_90_100=np.quantile(distance.min(1),[.1,.5,.9,1.]).tolist(),
        target_energy_min=float(y[:,0].min()),target_energy_max=float(y[:,0].max()),
        target_gradient_abs_max=float(abs(y[:,1:]).max()),physical_optimizer_runs=physical_runs,
        procedure_changed=False,new_qm_points=0)
    atomic_json_write(output,result,allow_nan=False)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.reference,a.output)
