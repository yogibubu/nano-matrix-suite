"""Compare ordered native pair contractions after JIT warmup on saved moments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import local
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from extend_cached_cascade import native_provider


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','sample','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,nargs='+',default=[1,4])
    args=parser.parse_args()
    if min(args.workers)<1:parser.error('Positive worker counts required')
    with np.load(args.sample) as sample:
        pairs=sample['pairs'];expected=sample['orders_au']
    with np.load(args.inputs/'reference.npz') as reference:
        states=reference['states'];provider=native_provider(args.inputs,reference)
    # Disable completed-moment reuse so each configuration performs fresh work.
    provider.moment_cache_bytes=0
    provider.moments(states[pairs[:1,0]],states[pairs[:1,1]])
    results=[]
    for workers in args.workers:
        provider._local=local()
        def evaluate(chunk):
            values=provider.moments(states[chunk[:,0]],states[chunk[:,1]])
            return values,int(provider.last_work.sum())
        chunks=[pairs[i:i+16] for i in range(0,len(pairs),16)]
        start=perf_counter()
        if workers==1:computed=[evaluate(chunk) for chunk in chunks]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                computed=list(pool.map(evaluate,chunks))
        elapsed=perf_counter()-start;values=np.concatenate([v for v,w in computed])
        np.testing.assert_allclose(values,expected,atol=2e-12,rtol=2e-10)
        results.append(dict(workers=workers,seconds=elapsed,
            new_contraction_nodes=sum(w for v,w in computed),
            maximum_order_amplitude_error_au=float(np.max(abs(values-expected)))))
    report=dict(pairs=len(pairs),components=provider.components,amplitude_orders=3,
        comparison=results,full_order_amplitudes_unchanged=True,sample_pairs=pairs.tolist(),
        field_cache_bytes_per_thread=provider.field_cache_bytes,
        structural_cache_bytes_per_thread=provider.structural_cache_bytes,new_electronic_jobs=0)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
