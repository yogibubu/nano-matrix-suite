"""End-to-end synthetic LAM fits: frozen/current, parallelism and exact replay.

Run from repository root with MATRIX source packages on PYTHONPATH.
"""
from pathlib import Path
import json
import runpy
import subprocess
import sys
import types
import numpy as np
from matrix_rovib.fit_benchmark import benchmark_lam_fit
from matrix_rovib.lam_global_fit import _backend


def main():
    root=Path.cwd();out=root/'build/lock_adaptive_qm';out.mkdir(parents=True,exist_ok=True)
    baseline=types.ModuleType('matrix_rovib._full_fit_baseline');baseline.__package__='matrix_rovib'
    sys.modules[baseline.__name__]=baseline
    source=subprocess.check_output(['git','show','b7c28d80892311fc5fb9f87405e1b1610d36e8ec:packages/matrix-rovib/src/matrix_rovib/lam_fit.py'],text=True)
    exec(compile(source,'<frozen-LAM-fit>','exec'),baseline.__dict__)
    # The serialized level-selector contract is unchanged; use its registered
    # production identity so the isolated baseline can write native workspaces.
    from matrix_rovib.lam_fit import LAMLevelSelector
    baseline.LAMLevelSelector = LAMLevelSelector
    one=runpy.run_path('tests/test_matrix_lock_fit_convergence.py')['_fit_problem']()
    two=runpy.run_path('tests/test_matrix_lock_response_reuse.py')['problem'](2)
    context=_backend(*two)
    frequencies=context['predict'](np.array([1.04,.97,1.1]))[0]
    for row,value in zip(two[1]['observations'],frequencies,strict=True):row['frequency_MHz']=float(value)
    two[1]['predicates']=[dict(path=v['path'],value=1.,sigma=5.,source='synthetic benchmark predicate') for v in two[1]['variables']]
    cases=[]
    for name,(surface,request) in [('one-LAM',one),('two-LAM',two)]:
        request['options'].update(method='trust_region',convergence=dict(mode='statistical'),max_nfev=100)
        before=benchmark_lam_fit(surface,request,repeats=2,_fit_function=baseline.fit_lam_assigned_spectrum)
        after=benchmark_lam_fit(surface,request,repeats=2)
        cross_difference=float(np.max(np.abs(np.asarray(before['reference_frequencies_MHz'])-after['reference_frequencies_MHz'])))
        cross_qualified=cross_difference<=before['frequency_tolerance_MHz']
        comparisons=[]
        for old,new in zip(before['summaries'],after['summaries'],strict=True):
            comparisons.append(dict(workers=new['workers'],phase=new['phase'],qualified=old['qualified'] and new['qualified'] and cross_qualified,
                baseline_seconds=old['median_seconds'],current_seconds=new['median_seconds'],
                speedup=old['median_seconds']/new['median_seconds'] if old['qualified'] and new['qualified'] and cross_qualified else None))
        row=dict(name=name,maximum_cross_version_frequency_difference_MHz=cross_difference,baseline=before,current=after,comparisons=comparisons)
        cases.append(row)
        print(json.dumps(dict(name=name,comparisons=comparisons)),flush=True)
    report=dict(schema='matrix.lock.full_fit_comparison.v1',date='2026-10-19',
        baseline_commit='b7c28d80892311fc5fb9f87405e1b1610d36e8ec',cases=cases,
        scope='complete synthetic fits, including memory instrumentation and checkpoint I/O; shared numerical kernel dependencies; no molecular accuracy claim')
    (out/'full_fit_benchmark.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
