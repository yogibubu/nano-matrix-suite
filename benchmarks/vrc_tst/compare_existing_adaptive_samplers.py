"""Compare existing normalized samplers on the archived published OH/methanol PES.

Reuses the exact molecular/native-potential setup of the saved trajectory
control. Timing uses process CPU time because other workstation jobs may run.
No electronic calculations and no new sampling implementation are introduced.
"""
import ast
import hashlib
import json
from pathlib import Path
import socket
import sys
import time
import numpy as np


def main():
    if socket.getfqdn().lower() != 'mac-2.homenet.telecomitalia.it':
        raise RuntimeError('verified MAC-STUDIO required')
    root = Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
    source = root/'run_published_control.py'
    tree = ast.parse(source.read_text())
    ctx_line = next(n.lineno for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id=='ctx' for t in n.targets))
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) and n.lineno<ctx_line]
    setup = []; active = False
    for node in tree.body:
        names = [t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign) else []
        if 'ctx' in names: active = True
        if 'out' in names: break
        if active: setup.append(node)
    namespace = dict(__file__=str(source))
    exec(compile(ast.Module(body=imports+setup, type_ignores=[]), str(source), 'exec'), namespace)
    # Add only the existing adaptive owners to the frozen package search path.
    import matrix_kinetics
    matrix_kinetics.__path__.insert(0, str(root/'sampling_runtime/matrix_kinetics'))
    from matrix_kinetics.vrc_adaptive import adaptive_canonical_flux, canonical_flux_function
    from dataclasses import replace
    engine = namespace['engine']; initial = namespace['surface']
    temperatures = [200., 300., 500.]
    rows = []
    for radius in (5., 6.):
        facets = tuple(replace(f, radius_angstrom=radius) for f in initial)
        reference = engine.estimate(facets, temperatures, seed=20261229,
            min_power=14, max_power=14, replicates=8)
        value = np.asarray(reference.rates_cm3_molecule_s)
        error = np.asarray(reference.standard_errors_cm3_molecule_s)
        function = canonical_flux_function(engine, facets, temperatures)
        def proxy(x):
            return -np.log(np.maximum(function(x).sum(1), np.finfo(float).tiny))
        for seed in (20261225, 20261226, 20261227):
            for method in np.random.default_rng(seed).permutation(['rqmc','vegas','transport','samc_transport']):
                start = time.process_time()
                result = adaptive_canonical_flux(engine, facets, temperatures, method=str(method),
                    pilot_power=10, production_power=12, replicates=8, seed=seed,
                    proxy=proxy, samc_steps=256)
                elapsed = time.process_time()-start
                mean = np.asarray(result['mean']); se = np.asarray(result['standard_error'])
                passed = np.all(abs(mean-value) <= 6*np.sqrt(se*se+error*error)+.001*value)
                rows.append(dict(radius_angstrom=radius, seed=seed, method=str(method),
                    mean=mean.tolist(), standard_error=se.tolist(), process_cpu_seconds=elapsed,
                    maximum_relative_standard_error=float(np.max(se/mean)),
                    efficiency_cost=elapsed*float(np.max((se/mean)**2)),
                    reference=value.tolist(), reference_standard_error=error.tolist(),
                    consistency_pass=bool(passed), pilot_evaluations=result['pilot_evaluations'],
                    production_evaluations=result['production_evaluations']))
                print(radius, seed, method, elapsed, float(np.max(se/mean)), passed, flush=True)
    summary = []
    for radius in (5., 6.):
        for method in ('rqmc','vegas','transport','samc_transport'):
            rr = [x for x in rows if x['radius_angstrom']==radius and x['method']==method]
            summary.append(dict(radius_angstrom=radius, method=method,
                median_cpu_seconds=float(np.median([x['process_cpu_seconds'] for x in rr])),
                rms_maximum_relative_SE=float(np.sqrt(np.mean([x['maximum_relative_standard_error']**2 for x in rr]))),
                mean_efficiency_cost=float(np.mean([x['efficiency_cost'] for x in rr]))))
    report = dict(scope='fixed canonical surfaces on the same published PES; finite-budget comparison',
        temperatures_K=temperatures, pilot_power=10, production_power=12, replicates=8,
        seeds=[20261225,20261226,20261227],samc_steps=256,
        library_sha256=hashlib.sha256(namespace['library'].read_bytes()).hexdigest(),
        molecular_setup_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        existing_owner_sha256={n:hashlib.sha256((root/'sampling_runtime/matrix_kinetics'/n).read_bytes()).hexdigest()
            for n in ('adaptive_sampling.py','vrc_adaptive.py')},
        rows=rows, summary=summary, all_consistency_checks_pass=all(x['consistency_pass'] for x in rows))
    (root/'adaptive_sampler_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['all_consistency_checks_pass']: raise SystemExit('sampler consistency check failed')


if __name__ == '__main__': main()
