"""Matched-budget legacy/operator-block TI comparison on an archived model."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_ti_adaptive import harmonic_vibronic_ti_adaptive
from matrix_trinity.vibronic_workflow import vibronic_json_value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--budgets',type=int,nargs='+',default=[100000,500000,1000000])
    parser.add_argument('--proposals',nargs='+',choices=['gaussian_c2','operator_c2'],default=['gaussian_c2','operator_c2'])
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':
        raise RuntimeError('verified Oracle required')
    if args.budgets!=sorted(set(args.budgets)) or min(args.budgets)<1:
        raise ValueError('strictly increasing positive budgets required')
    with np.load(args.source/'model.npz',allow_pickle=False) as z:
        model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
    source=json.loads((args.source/'result.json').read_text())
    model_hash=hashlib.sha256((args.source/'model.npz').read_bytes()).hexdigest()
    args.output.mkdir(parents=True,exist_ok=True)
    for proposal in args.proposals:
        folder=args.output/proposal;folder.mkdir(exist_ok=True)
        checkpoint=folder/'checkpoint.npz'
        columns=None
        for budget in args.budgets:
            destination=folder/f'budget{budget}.json'
            if destination.exists():
                print(destination.read_text(),flush=True)
                continue
            print(json.dumps(dict(proposal=proposal,budget=budget,event='starting',resume=checkpoint.exists())),flush=True)
            started=perf_counter();last=[started]
            def progress(value):
                if perf_counter()-last[0]>30:
                    print(json.dumps(dict(proposal=proposal,seconds=perf_counter()-started,**value)),flush=True)
                    last[0]=perf_counter()
            ti=harmonic_vibronic_ti_adaptive(model,kind=source['kind'],operator='FCHT',
                selection_proposal=proposal,target_fraction=.99,maximum_states=budget,
                maximum_transitions=budget,maximum_integrals=3*budget+10000,
                workers=8,selection_batch_size=1024,line_format='columns',
                checkpoint_path=checkpoint,resume=checkpoint.exists(),progress_callback=progress)
            seconds=perf_counter()-started
            columns=ti.pop('line_columns');ti.pop('lines',None)
            report=dict(host=socket.getfqdn(),proposal=proposal,model_sha256=model_hash,
                source=str(args.source),budget=budget,stage_seconds_including_checkpoint=seconds,ti=ti)
            destination.write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')
            print(destination.read_text(),flush=True)
            if ti['diagnostics']['converged']:
                break
        if columns is not None:
            np.savez_compressed(folder/f'lines-budget{budget}.npz',**columns)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
