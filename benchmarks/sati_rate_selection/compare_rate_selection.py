"""Compare positive-density TI selection on an existing two-state model.

Run on an explicitly named compute host. This driver performs no electronic
calculations and never compiles a native library implicitly.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from time import perf_counter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--native-executable',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--compute-host',required=True)
    parser.add_argument('--budgets',type=int,nargs='+',default=[100000])
    parser.add_argument('--maximum-integrals',type=int,default=24000000)
    parser.add_argument('--sigma-cm',type=float,default=50.)
    parser.add_argument('--dt-fs',type=float,default=.125)
    parser.add_argument('--time-points',type=int,default=8193)
    parser.add_argument('--maximum-quanta',type=int,default=32)
    parser.add_argument('--channel-weights',type=float,nargs=3,required=True)
    parser.add_argument('--kind',choices=['absorption','emission'],required=True)
    parser.add_argument('--selections',choices=['window','rate-point'],nargs='+',default=['window','rate-point'])
    parser.add_argument('--target-fraction',type=float,default=.99)
    parser.add_argument('--profile-tolerance',type=float,default=.05)
    parser.add_argument('--disk-backed-lines',action='store_true')
    parser.add_argument('--assignment-limit',type=int,default=50)
    parser.add_argument('--energy-range-cm',type=float,nargs=2)
    parser.add_argument('--ranking-bias',type=float)
    parser.add_argument('--checkpoint-path',type=Path)
    parser.add_argument('--transition-budget',type=int)
    args=parser.parse_args()
    host=socket.getfqdn()
    if host.casefold()!=args.compute_host.casefold():
        raise RuntimeError('Explicit compute-host identity does not match')
    if any(b<1 for b in args.budgets) or args.maximum_integrals<1:
        raise ValueError('Positive finite selection budgets required')
    if args.checkpoint_path is not None and len(args.selections)!=1:
        raise ValueError('An explicit checkpoint requires a single selection strategy')
    import numpy as np
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
    from matrix_trinity.vibronic_rates import harmonic_nonradiative_rate
    from matrix_trinity.vibronic_workflow import vibronic_json_value
    x=np.load(args.model)
    model=HarmonicVibronicModel(x['wi'],x['wf'],x['J'],x['shift'],float(x['gap']),x['mu'],x['gradient'])
    args.output.mkdir(parents=True,exist_ok=True)
    common=dict(temperature_K=0.,kind=args.kind,backend='cpp',
        native_executable=str(args.native_executable.resolve()),workers=1,operator='FCHT',
        gaussian_sigma_cm=args.sigma_cm,channel_weights=args.channel_weights,
        gradient_hartree=model.transition_gradient_dimensionless_au)
    start=perf_counter()
    td=harmonic_nonradiative_rate(model,model.transition_dipole_au,method='TD',
        time_step_fs=args.dt_fs,time_points=args.time_points,**common)
    parameters=dict(sigma_cm=args.sigma_cm,dt_fs=args.dt_fs,time_points=args.time_points,
        maximum_quanta=args.maximum_quanta,channel_weights=args.channel_weights,kind=args.kind,
        target_fraction=args.target_fraction,profile_tolerance=args.profile_tolerance,
        assignment_limit=args.assignment_limit,energy_range_cm=args.energy_range_cm,ranking_bias=args.ranking_bias,
        transition_budget=args.transition_budget)
    summary=dict(host=host,parameters=parameters,model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        new_electronic_jobs=0,td_rate_s_1=td['rate_s_1'],td_seconds=perf_counter()-start,cases=[])
    for label,extra in [('window',{}),('rate-point',dict(selection_rate_at_cm=0.))]:
        if label not in args.selections:continue
        checkpoint=args.output/(label+'-checkpoint.npz') if args.checkpoint_path is None else args.checkpoint_path
        for budget in sorted(set(args.budgets)):
            destination=args.output/f'{label}-{budget}.json'
            if destination.exists():
                saved=json.loads(destination.read_text())
                if saved.get('model_sha256')!=summary['model_sha256'] or saved.get('parameters')!=parameters:
                    raise ValueError('Existing comparison belongs to another model')
            else:
                start=perf_counter()
                result=harmonic_nonradiative_rate(model,model.transition_dipole_au,method='TI',
                    selection='targeted',selection_windows_cm=[[-3*args.sigma_cm,3*args.sigma_cm]],
                    selection_reference_controls=dict(time_step_fs=args.dt_fs,time_points=args.time_points,
                        gaussian_sigma_cm=args.sigma_cm),target_fraction=args.target_fraction,
                    maximum_states=budget,maximum_transitions=budget if args.transition_budget is None else args.transition_budget,
                    maximum_integrals=min(5*budget,args.maximum_integrals),
                    maximum_final_quanta=args.maximum_quanta,
                    maximum_class=len(model.initial_frequencies_cm),
                    selection_batch_size=4096,line_format='columns',
                    checkpoint_path=str(checkpoint),resume=checkpoint.exists(),
                    line_storage_path=str(args.output/(label+'-lines')) if args.disk_backed_lines else None,
                    selection_assignment_report_path=str(args.output/f'{label}-{budget}-assignments.json'),
                    selection_assignment_limit=args.assignment_limit,
                    selection_energy_range_cm=args.energy_range_cm,
                    selection_energy_bias_per_cm=args.ranking_bias,
                    selection_profile_peak_tolerance=args.profile_tolerance,
                    selection_profile_L1_tolerance=args.profile_tolerance,
                    **common,**extra)
                saved=dict(parameters=parameters,model_sha256=summary['model_sha256'],seconds=perf_counter()-start,
                    result=result,rate_recovery=result['rate_s_1']/td['rate_s_1'])
                destination.write_text(json.dumps(vibronic_json_value(saved),indent=2)+'\n')
            summary['cases'].append(dict(selection=label,budget=budget,**saved))
            print(json.dumps(dict(selection=label,budget=budget,rate_s_1=saved['result']['rate_s_1'],
                rate_recovery=saved['rate_recovery'],seconds=saved['seconds'])),flush=True)
    (args.output/'comparison.json').write_text(json.dumps(vibronic_json_value(summary),indent=2)+'\n')


if __name__=='__main__':main()
