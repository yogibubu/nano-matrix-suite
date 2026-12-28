"""Bounded native TI cost/coverage curve, one worker and resumed checkpoints."""
import argparse
import json
import os
from pathlib import Path
import socket
from time import perf_counter,process_time
import resource
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
from matrix_trinity.vibronic_workflow import vibronic_json_value
from matrix_trinity import NativePreparationCache,save_vibronic_columns

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_fcclasses_20261029')


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    parser=argparse.ArgumentParser()
    parser.add_argument('--native-executable',required=True)
    parser.add_argument('--output',default='native-S2-TI-pipeline-v1')
    parser.add_argument('--budgets',type=int,nargs='+',default=[100000,1000000,5000000])
    parser.add_argument('--disk-lines',action='store_true')
    parser.add_argument('--export-levels',type=int,nargs='+',default=[6])
    parser.add_argument('--reuse-preparation',action='store_true')
    parser.add_argument('--recurrence-mode',choices=('direct','levels'),default='direct')
    parser.add_argument('--recurrence-workers',type=int,default=1)
    parser.add_argument('--cpu-affinity',type=int,nargs='+')
    parser.add_argument('--batch-size',type=int,default=1024)
    parser.add_argument('--checkpoint-async',action='store_true')
    parser.add_argument('--checkpoint-seconds',type=float,default=60.)
    parser.add_argument('--checkpoint-batches',type=int,default=10)
    args=parser.parse_args()
    if args.cpu_affinity is not None:
        if not set(args.cpu_affinity)<=os.sched_getaffinity(0):raise ValueError('Requested CPU outside the permitted affinity')
        os.sched_setaffinity(0,args.cpu_affinity)
    if Path(args.output).name!=args.output:raise ValueError('Named benchmark output required')
    if args.budgets!=sorted(set(args.budgets)) or min(args.budgets)<1:raise ValueError('Increasing positive budgets required')
    if any(level<0 or level>9 for level in args.export_levels):raise ValueError('Compression levels must be zero through nine')
    preparation=NativePreparationCache() if args.reuse_preparation else None
    z=np.load(ROOT/'pyrone-S2-FCHT/model.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
    out=ROOT/args.output;out.mkdir(exist_ok=True);checkpoint=out/'checkpoint.npz'
    cumulative=0.;rows=[]
    for budget in args.budgets:
        record=out/f'budget{budget}.json'
        if record.exists():
            r=json.loads(record.read_text());cumulative=r['cumulative_wall_seconds'];rows.append(r);continue
        start=perf_counter();cpu=process_time()
        result=harmonic_vibronic_ti(model,operator='FCHT',selection='adaptive',backend='cpp',native_executable=args.native_executable,selection_proposal='gaussian_c2',
            recurrence_mode=args.recurrence_mode,recurrence_workers=args.recurrence_workers,
            target_fraction=.99,maximum_states=budget,maximum_transitions=budget,
            maximum_integrals=3*budget+10000,workers=1,selection_batch_size=args.batch_size,checkpoint_async=args.checkpoint_async,
            checkpoint_interval_seconds=args.checkpoint_seconds,checkpoint_interval_batches=args.checkpoint_batches,
            line_format='columns',checkpoint_path=checkpoint,resume=checkpoint.exists(),preparation_cache=preparation,
            line_storage_path=out/f'columns{budget}' if args.disk_lines else None)
        columns=result.pop('line_columns');result.pop('lines',None)
        calculated=perf_counter();rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        exports=[]
        for level in args.export_levels:
            before=perf_counter();path=out/f'lines{budget}-compression{level}.npz'
            save_vibronic_columns(path,columns,compression_level=level)
            exports.append(dict(compression_level=level,seconds=perf_counter()-before,bytes=path.stat().st_size))
        wall=calculated-start+exports[0]['seconds'];cumulative+=wall
        row=dict(host=socket.getfqdn(),transition_budget=budget,stage_wall_seconds=wall,
            cumulative_wall_seconds=cumulative,stage_cpu_seconds=process_time()-cpu,
            timing_scope='TI from prepared model through checkpoint/line export; Python import excluded',
            batch_size=args.batch_size,checkpoint_async=args.checkpoint_async,
            cpu_affinity=None if args.cpu_affinity is None else sorted(os.sched_getaffinity(0)),
            workers=1,recurrence_mode=args.recurrence_mode,recurrence_workers=args.recurrence_workers,repetitions=1,implementation='fused C++ batches, streamed checkpoints and optional bounded preparation cache',
            calculation_seconds=calculated-start,export_measurements=exports,peak_calculation_RSS_KiB=rss,
            disk_backed_lines=args.disk_lines,additional_export_controls_excluded_from_cumulative_time=True,ti=result)
        record.write_text(json.dumps(vibronic_json_value(row),indent=2)+'\n');rows.append(row)
        print(json.dumps(dict(budget=budget,wall_seconds=wall,cumulative_seconds=cumulative,
            captured_fraction=result['diagnostics']['captured_fraction'])),flush=True)
    (out/'result.json').write_text(json.dumps(vibronic_json_value(dict(cases=rows,
        compute_host=socket.getfqdn(),new_electronic_jobs=0,
        cumulative_export_compression_level=args.export_levels[0],
        scope='Prepared model through checkpoint, line columns and the first specified lossless export; extra compression controls timed separately')),indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
