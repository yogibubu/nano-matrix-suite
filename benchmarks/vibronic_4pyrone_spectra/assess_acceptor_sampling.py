"""Compare saved Hamiltonian-replica noise without changing a molecular model."""
import argparse
import json
import socket
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_pdvci.sampled_replicas import pool_complete_eigensystems


def run(root):
    base = root/'selected-coupled-acceptors'; rows = []
    source_report = json.loads((base/'coupled-source-t1-modal-cap3-p20-comparison.json').read_text())
    for directory in sorted(base.glob('k*-q64-source-aware*')):
        for power in (18, 20, 21):
            paths = [directory/f'p{power}-s{seed}.npz' for seed in (20261112, 20261113)]
            if not all(p.exists() and p.with_suffix('.json').exists() for p in paths): continue
            matrices = []; configurations = []; reports = []
            for path in paths:
                reports.append(json.loads(path.with_suffix('.json').read_text()))
                with np.load(path) as p:
                    configurations.append(p['original_configurations'])
                    matrices.append(pool_complete_eigensystems([(p['energies'], p['vectors'])],
                                                               maximum_workspace_bytes=4*1024**3))
            if (not np.array_equal(*configurations)
                    or reports[0]['field_hashes'] != reports[1]['field_hashes']):
                raise ValueError('same physical finite basis and frozen fields required')
            counts = [r.get('samples', 2**power) for r in reports]
            if counts[0] != counts[1]: raise ValueError('equal-sample replica comparison required')
            delta = matrices[0]-matrices[1]
            frobenius = float(np.linalg.norm(delta))
            pooled_path = str((directory/f'p{power}-pooled.npz').relative_to(root))
            rates = [r['coupled_source_rates_s_1'] for r in source_report['runs']
                     if r['accepting_eigensystem'] == pooled_path]
            item = dict(directory=directory.name, products=len(configurations[0]), power=power,
                        samples_per_replica=counts[0], matrix_difference_frobenius_cm=frobenius,
                        scaled_matrix_difference_cm=frobenius*np.sqrt(counts[0]),
                        maximum_element_difference_cm=float(np.max(abs(delta))),
                        diagonal_difference_RMS_cm=float(np.sqrt(np.mean(np.diag(delta)**2))),
                        pooled_source_replica_rates_s_1=rates[0] if rates else None)
            rows.append(item); print(json.dumps(item), flush=True)
    report = dict(host=socket.getfqdn(), molecular_converged=False,
                  scope='two-replica diagnostics; sqrt(sample count) scaling is a comparison convention, not a QMC error bound',
                  runs=rows)
    (root/'acceptor-residual-control/replica-assessment.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle compute host required')
    with threadpool_limits(16): run(args.root)
