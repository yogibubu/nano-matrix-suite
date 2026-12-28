"""Pool saved independent accepting quadratures in exactly the same finite space."""
import argparse
import json
import socket
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from matrix_pdvci.sampled_replicas import pool_complete_eigensystems


def run(root):
    directories = {path for pattern in ('k*-q64-source-aware', 'k*-q64-source-aware-stratified',
                                      'k*-q64-source-aware*-cubic')
                   for path in (root/'selected-coupled-acceptors').glob(pattern)}
    for directory in sorted(directories):
        with np.load(directory/'prepared.npz') as p:identity=str(p['identity']);rows=p['original_configurations']
        for power in (16,18,19,20,21):
            packets=[directory/f'p{power}-s{seed}.npz' for seed in (20261112,20261113)]
            if not all(p.exists() and p.with_suffix('.json').exists() for p in packets):continue
            destination=directory/f'p{power}-pooled.npz'
            if destination.exists():continue
            started=perf_counter();systems=[];hashes=[]
            sample_counts=[]
            for path in packets:
                report=json.loads(path.with_suffix('.json').read_text());hashes.append(report['field_hashes'])
                sample_counts.append(report.get('samples',2**power))
                with np.load(path) as p:
                    if not np.array_equal(p['original_configurations'],rows):raise ValueError('replica basis changed')
                    systems.append((p['energies'],p['vectors']))
            if hashes[0]!=hashes[1]:raise ValueError('replica frozen fields differ')
            if sample_counts[0]!=sample_counts[1]:raise ValueError('equal-count replica pooling required')
            matrix=pool_complete_eigensystems(systems,maximum_workspace_bytes=4*1024**3)
            energies,vectors=eigh(matrix,check_finite=False)
            report=dict(host=socket.getfqdn(),preparation_identity=identity,field_hashes=hashes[0],products=len(rows),
                sample_power_per_replica=power,total_samples=sum(sample_counts),replica_seeds=[20261112,20261113],
                pooling='Hamiltonians before nonlinear FGR; equal sample counts',
                maximum_eigen_residual_cm=float(np.linalg.norm(matrix@vectors-vectors*energies,axis=0).max()),
                full_molecular_rate_converged=False,seconds=perf_counter()-started)
            np.savez_compressed(destination,energies=energies,vectors=vectors,original_configurations=rows)
            destination.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('verified Oracle compute host required')
    with threadpool_limits(16):run(args.root)
