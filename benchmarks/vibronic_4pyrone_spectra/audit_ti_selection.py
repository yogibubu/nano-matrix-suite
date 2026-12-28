"""Measure proposal ordering against an oracle limited to already computed lines."""
import argparse
import json
from pathlib import Path
import socket
from time import perf_counter
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--budget',type=int,default=20000000)
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':
        raise RuntimeError('verified Oracle required')
    report=json.loads((args.folder/f'result-budget{args.budget}.json').read_text())
    total=report['ti']['diagnostics']['strength_sum_rule']['total']
    start=perf_counter()
    with np.load(args.folder/f'ti-budget{args.budget}.npz',allow_pickle=False) as z:
        weights=z['weighted_strength_au2']
    prefix=np.cumsum(weights)
    ordered=np.sort(weights)[::-1]
    best=np.cumsum(ordered)
    rows=[]
    for count in (100000,500000,1000000,5000000,10000000,20000000):
        if count>len(weights):
            continue
        fraction=float(prefix[count-1]/total)
        needed=int(np.searchsorted(best,prefix[count-1])+1)
        rows.append(dict(retained_lines=count,proposal_prefix_fraction=fraction,
            best_available_subset_fraction=float(best[count-1]/total),
            best_available_lines_for_same_strength=needed,
            possible_line_count_reduction_within_available_pool=count/needed))
    result=dict(host=socket.getfqdn(),pool_evaluated_transitions=args.budget,
        pool_positive_lines=len(weights),pool_captured_fraction=float(prefix[-1]/total),
        comparison=rows,seconds=perf_counter()-start,
        scope='post-hoc ideal sorting within the existing finite pool; not a feasible prescreener or global optimum',
        uncomputed_lines_examined=False,physical_intensities_changed=False)
    (args.folder/f'selection-audit-budget{args.budget}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
