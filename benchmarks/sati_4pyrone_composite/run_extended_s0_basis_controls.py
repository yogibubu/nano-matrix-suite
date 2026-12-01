#!/usr/bin/env python3
"""Retrieve the isolated Oracle basis calculations and measure paired changes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent/'results'
REMOTE = '/example/compute-workspace/matrix_jobs/sati_s0_basis_20261022_2040'
MANIFEST = RESULTS/'s0_basis_oracle_20261022_campaign.json'
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR


def retrieve(energy):
    destination = RESULTS/f's0_active19_20_22_23_E{energy}k_levels6000.npz'
    deadline = time.monotonic()+14400
    while True:
        proc = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','oracle',
            f'cat {REMOTE}/E{energy}k.status; tail -n 1 {REMOTE}/E{energy}k.log'], capture_output=True,text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        lines = proc.stdout.splitlines()
        if lines[0] == 'FAILED':
            raise RuntimeError(f'Oracle E{energy}k failed: {proc.stdout}')
        if lines[0] == 'COMPLETE':
            record = json.loads(lines[-1])
            if record['event'] != 'complete': raise RuntimeError('incomplete state evidence')
            break
        print(f'Oracle E{energy}k: {lines[0]}', flush=True)
        if time.monotonic() >= deadline: raise TimeoutError('Oracle basis calculation not completed')
        time.sleep(30)
    if not destination.exists():
        temporary = destination.with_suffix('.npz.partial')
        if temporary.exists(): raise FileExistsError(temporary)
        subprocess.run(['scp','-q',f'oracle:{REMOTE}/{destination.name}',str(temporary)],check=True)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != record['output_sha256']:
            raise ValueError('downloaded eigenstates checksum mismatch')
        temporary.rename(destination)
    elif hashlib.sha256(destination.read_bytes()).hexdigest() != record['output_sha256']:
        raise ValueError('local state differs from completed Oracle state')
    manifest = json.loads(MANIFEST.read_text())
    job = next(j for j in manifest['jobs'] if j['energy_cutoff_cm'] == energy*1000)
    job.update(status='COMPLETE',local_file=str(destination),completion_evidence=record)
    MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Oracle E{energy}k downloaded and checksum verified',flush=True)
    return destination


def sample(reference, expanded, proposal, seed, count, transfer):
    output = RESULTS/f's0_basis_E{reference}k_E{expanded}k_{count*8}_seed{seed}.json'
    if output.exists(): raise FileExistsError(output)
    args = [sys.executable,str(Path(__file__).with_name('run_s0_paired_basis_importance.py')),
        '--reference-state',str(RESULTS/f's0_active19_20_22_23_E{reference}k_levels6000.npz'),
        '--expanded-state',str(RESULTS/f's0_active19_20_22_23_E{expanded}k_levels6000.npz'),
        '--proposal-from',str(proposal),'--seed',str(seed),'--samples-per-replica',str(count),'--output',str(output)]
    if transfer: args.append('--transfer-proposal')
    env = {**os.environ,'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4'}
    with output.with_suffix('.log').open('x') as log:
        subprocess.run(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(output.name,json.loads(output.read_text())['difference'],flush=True)
    return output


def summarize(paths):
    reports = [json.loads(p.read_text()) for p in paths]
    replicas = np.concatenate([r['importance']['difference']['replica_estimates'] for r in reports])*GOLDEN_RULE_FACTOR
    mean = float(replicas.mean())
    replica_se = float(replicas.std(ddof=1)/np.sqrt(len(replicas)))
    iid_se = float(np.sqrt(sum(r['importance']['difference']['iid_standard_error']**2 for r in reports))/len(reports)*GOLDEN_RULE_FACTOR)
    error = max(replica_se,iid_se)
    return dict(source_files=[p.name for p in paths],rate_change_s_1=mean,standard_error_s_1=error,
        descriptive_95_percent_t_interval_s_1=[mean-t.ppf(.975,len(replicas)-1)*error,mean+t.ppf(.975,len(replicas)-1)*error],
        production_proposals=sum(r['importance']['diagnostics']['total_proposals'] for r in reports),
        pilot_samples_used_in_production=False,full_molecular_rate_qualified=False)


def main():
    retrieve(38)
    oldpilot = RESULTS/'s0_basis_abschange_pilot_1k_seed831711.json'
    pilot38 = sample(34,38,oldpilot,842711,128,True)
    production38 = [sample(34,38,pilot38,seed,256,False) for seed in (842733,842737)]
    summary = {'E34k_to_E38k':summarize(production38),'full_molecular_rate_qualified':False}
    report = RESULTS/'s0_extended_basis_verification.json'
    if report.exists(): raise FileExistsError(report)
    report.write_text(json.dumps(summary,indent=2)+'\n')
    retrieve(42)
    pilot42 = sample(38,42,pilot38,842811,128,True)
    production42 = [sample(38,42,pilot42,seed,256,False) for seed in (842833,842837)]
    summary['E38k_to_E42k'] = summarize(production42)
    report.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
