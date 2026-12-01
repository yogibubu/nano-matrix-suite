"""Compare incremental deletion scores with independent full reconstruction."""
from time import perf_counter
from pathlib import Path
import json
import numpy as np
from matrix_pdvci.effective import (canonical_wave_operator,
    second_order_effective_property, external_property_strength_scores)

rng=np.random.default_rng(125)
records=[]
for qsize in (32,64,128):
    psize=8; n=psize+qsize
    a=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    h=np.diag(np.arange(n)*10.)+.01*(a+a.conj().T)
    props=[]
    for _ in range(3):
        a=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        props.append(a+a.conj().T)
    p=np.arange(psize); q=np.arange(psize,n)
    c=np.linalg.qr(rng.normal(size=(psize,psize)))[0][:,:4]
    def brute():
        def strength(ext):
            w=canonical_wave_operator(h,p,ext,denominator_floor=1e-8)
            return sum(abs(c.conj().T@second_order_effective_property(o,w)@c)**2 for o in props)
        full=strength(q)
        return np.array([np.max(abs(full-strength(np.delete(q,i)))) for i in range(qsize)])
    def fast():
        return external_property_strength_scores(h,tuple(props),p,q,c,denominator_floor=1e-8)
    brute(); fast()
    times=[]
    for fun in (brute,fast):
        ts=[]
        for _ in range(3):
            t=perf_counter(); value=fun(); ts.append(perf_counter()-t)
        times.append(float(np.median(ts)))
    discrepancy=float(np.max(abs(brute()-fast())))
    assert discrepancy < 1e-12
    records.append(dict(P=psize,Q=qsize,reference_seconds=times[0],incremental_seconds=times[1],
                        speedup=times[0]/times[1],max_absolute_score_error=discrepancy))
Path(__file__).with_name('score_timing_results.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(records,indent=2))
