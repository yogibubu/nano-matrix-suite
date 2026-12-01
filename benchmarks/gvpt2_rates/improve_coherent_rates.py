"""Fit coherent calibration moments, then compare the unchanged held-out pairs."""
from pathlib import Path
import argparse,json,sys
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
CODE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.gvpt2_rates import GVPT2RateReference
from matrix_trinity.gvpt2_rate_model import EffectiveQuantumRateModel
from matrix_trinity.gvpt2_conditional_rates import fit_coherent_quantum_rates,ConditionalQuantumRateModel
from matrix_trinity.gvpt2_rate_selection import prediction_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);args=p.parse_args();d=args.directory
    calibration=GVPT2RateReference.load(d/'calibration.json')
    base=EffectiveQuantumRateModel.load(d/'regularized_selection/model.json')
    split=np.load(d/'predictions.npz');held,held_pairs=split['held_out_states'],split['held_out_pairs']
    moments=np.load(d/'phase_aligned_moments.npz')
    selected=moments['moments_au'][~held_pairs]
    # Validate calibration identity before using any physical component target.
    cal_states=moments['occupations'][~held]
    if not np.array_equal(cal_states,calibration.occupations):raise ValueError('calibration state order differs')
    full_pairs=moments['pairs'][~held_pairs];mapping=np.full(len(held),-1,int);mapping[~held]=np.arange(sum(~held))
    if not np.array_equal(mapping[full_pairs],calibration.pairs):raise ValueError('calibration pair order differs')
    start=perf_counter()
    model=fit_coherent_quantum_rates(calibration,selected,base_model=base,
        phase_convention='positive_assigned_bare_state_overlap')
    out=d/'coherent_rates';out.mkdir(exist_ok=True);model.save(out/'model.json');model=ConditionalQuantumRateModel.load(out/'model.json')
    reference=GVPT2RateReference.load(d/'reference.json');n=reference.occupations;a,b=reference.pairs.T
    rates=model.rates(n[a],n[b],allowed=reference.allowed)
    old=np.load(d/'transitionwise_rates/predictions.npz')['predicted_rates']
    comparison={}
    for name,values in [('previous',old),('coherent',rates)]:
        target=reference.rates_s_inverse[held_pairs];relative=abs(values[held_pairs]-target)/np.maximum(target,1e-12)
        comparison[name]=dict(median_relative_error=float(np.median(relative)),p90_relative_error=float(np.quantile(relative,.9)),
            fraction_within_25_percent=float(np.mean(relative<.25)),fraction_within_10_percent=float(np.mean(relative<.1)),
            aggregate_rate_error=float(abs(values[held_pairs]-target).sum()/target.sum()))
    report=dict(held_out=prediction_metrics(model,reference,held,held_pairs),individual=comparison,diagnostics=model.diagnostics,
                seconds=perf_counter()-start,scope='Fixed development split; only calibration moments fitted')
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'predictions.npz',occupations=n,pairs=reference.pairs,reference_rates=reference.rates_s_inverse,
        predicted_rates=rates,held_out_pairs=held_pairs)
    print(json.dumps(dict(held_out=report['held_out'],individual=comparison),indent=2),flush=True)
    print('seconds',round(report['seconds'],2),'ranks',[h['retained_component_rank'] for h in model.heads.values()],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):main()
