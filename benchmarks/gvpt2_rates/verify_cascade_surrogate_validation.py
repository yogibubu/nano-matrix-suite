"""Replay a frozen validation from arrays without invoking either fit or predictor."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);a=p.parse_args();d=a.directory
    protocol=json.loads((d/'protocol.json').read_text());report=json.loads((d/'report.json').read_text());split=np.load(d/'split.npz')
    for name,digest in protocol['frozen_artifacts'].items():
        if hashlib.sha256((d/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed frozen artifact: '+name)
    held=split['held_out_states'];groups=split['polyad_group']
    if set(groups[held])&set(groups[~held]):raise ValueError('Resonance block leakage')
    extra=[]
    for model_index,name in enumerate(('ME','M')):
        full=json.loads((d/f'reference_{name}.json').read_text());cal=json.loads((d/f'calibration_{name}.json').read_text());n=np.array(full['occupations']);e=np.array(full['energies_cm']);pairs=np.array(full['pairs']);truth=np.array(full['rates_s_inverse']);allowed=np.array(full['allowed']);hi,lo=pairs.T
        np.testing.assert_array_equal(n[~held],cal['occupations']);np.testing.assert_array_equal(e[~held],cal['energies_cm'])
        trainpairs=np.all(~held[pairs],axis=1);mapping=np.full(len(n),-1);mapping[~held]=np.arange(sum(~held))
        np.testing.assert_array_equal(mapping[pairs[trainpairs]],cal['pairs']);np.testing.assert_array_equal(truth[trainpairs],cal['rates_s_inverse'])
        rows=held[hi];totals=np.bincount(hi,weights=truth,minlength=len(n));bright=held&(totals>0)
        choices=np.bincount(hi,weights=truth>0,minlength=len(n));cold=rows&(n[lo].sum(axis=1)==0)
        for kind in ('joint','conditional'):
            z=np.load(d/f'predictions_{kind}_{name}.npz');pred=z['rates_s_inverse'];pe=z['energies_cm'];support=z['supported_pairs']
            if np.any(rows&~support):raise ValueError('Unpredicted heldout transition')
            if np.any(pred[rows]<0) or not np.all(np.isfinite(pred[rows])):raise ValueError('Invalid prediction')
            np.testing.assert_array_equal(pred[~allowed],0.)
            pt=np.bincount(hi,weights=np.nan_to_num(pred),minlength=len(n));tv=[]
            for i in np.flatnonzero(bright):
                ix=hi==i;tv.append(1. if pt[i]<=0 else float(.5*sum(abs(pred[ix]/pt[i]-truth[ix]/totals[i]))))
            actual=[float(np.sqrt(np.mean((pe[held]-e[held])**2))),float(sum(abs(pred[rows]-truth[rows]))/sum(truth[rows])),float(np.mean(tv))]
            saved=next(v for v in report['results'] if v['model']==name and v['estimator']==kind)
            np.testing.assert_allclose(actual,[saved[k] for k in ('held_out_energy_rmse_cm','held_out_rate_relative_L1','mean_conditional_branching_TV')],atol=2e-13,rtol=2e-13)
        extra.append(dict(model=name,held_out_allowed_pairs=int(sum(rows&allowed)),held_out_positive_pairs=int(sum(rows&(truth>0))),held_out_cold_positive_pairs=int(sum(cold&(truth>0))),held_out_bright_columns=int(sum(bright)),held_out_columns_with_multiple_positive_selected_channels=int(sum(bright&(choices>1))),selected_rate_fraction=report['results'][2*model_index]['selected_fraction_of_full_heldout_rate']))
    value=dict(verified=True,whole_polyads_disjoint=True,calibration_values_exactly_training_subset=True,
        predictor_not_called=True,all_reported_metrics_reproduced=True,diagnostics=extra,
        limitation='One-quantum-lowering graph only; cold holdout has only one positive pair, not a C-H cold/hot validation. Branching is conditional on selected channels.')
    (d/'independent_verification.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value,indent=2))


if __name__=='__main__':main()
