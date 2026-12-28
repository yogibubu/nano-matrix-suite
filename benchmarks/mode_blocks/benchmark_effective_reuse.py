"""Same-process old/new benchmark against the committed implementation."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from benzonitrile import load_case
from matrix_trinity.effective_mode_blocks import solve_vacuum_dressed_mode_blocks
from matrix_trinity.mode_blocks import VibrationalModePartition


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True)
    p.add_argument('--partition',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    source=subprocess.check_output(['git','show','bb99bd6f:packages/matrix-trinity/src/matrix_trinity/effective_mode_blocks.py'],text=True)
    spec=importlib.util.spec_from_loader('matrix_trinity._benchmark_baseline',loader=None)
    baseline=importlib.util.module_from_spec(spec);sys.modules[spec.name]=baseline
    exec(compile(source,'bb99bd6f/effective_mode_blocks.py','exec'),baseline.__dict__)
    field,reference,_,_=load_case(a.case)
    partition=VibrationalModePartition(**json.loads(a.partition.read_text())['partition'])
    bases=[tuple(sorted({tuple(s[i] for i in b) for s in reference.states},key=lambda s:(sum(s),s))) for b in partition.blocks]
    kw=dict(coordinate_id='benchmark',candidate_states_per_block=bases,solver_options={'resonance_policy':'gdv'})
    timings={};models={};workspace={}
    for name,solver,extra in [('baseline',baseline.solve_vacuum_dressed_mode_blocks,{}),
                              ('optimized_cold',solve_vacuum_dressed_mode_blocks,{'workspace':workspace}),
                              ('optimized_reuse',solve_vacuum_dressed_mode_blocks,{'workspace':workspace})]:
        t=perf_counter();models[name]=solver(field,partition,**kw,**extra);timings[name]=perf_counter()-t
    discrepancy=0.
    for name in ('optimized_cold','optimized_reuse'):
        for expected,actual in zip(models['baseline'].results,models[name].results):
            np.testing.assert_allclose(expected.energies_cm,actual.energies_cm,atol=1e-10,rtol=0)
            discrepancy=max(discrepancy,float(max(abs(expected.energies_cm-actual.energies_cm))))
            assert len(expected.blocks)==len(actual.blocks)
            for b,c in zip(expected.blocks,actual.blocks):
                np.testing.assert_allclose(b['hamiltonian_cm'],c['hamiltonian_cm'],atol=1e-10,rtol=0)
    report=dict(seconds=timings,maximum_energy_difference_cm=discrepancy,
        candidate_pairs=models['optimized_cold'].diagnostics['candidate_pair_count'],
        all_pairs_previous=sum(len(b)*(len(b)-1)//2 for b,t in zip(bases,partition.tiers) if t=='coupled'),
        baseline_commit='bb99bd6f',local_states=list(map(len,bases)),
        caveat='Same process, one run per case; warm reuse is relevant to repeated partition searches, not a fresh calculation')
    (a.output/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
