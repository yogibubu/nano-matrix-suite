"""Scalar reference versus compiled root-space scoring; fixed science/settings.

Wall times: median of three warmed calls, single-thread BLAS. Allocation
tracking is measured separately so it does not bias Python/native timing.
"""
import json,time,tracemalloc,platform
from pathlib import Path
import numpy as np
import numba
from scaling_comparison import problem
from matrix_pdvci.selection import (solve_dressed_selected_vci,DressedSelectionSettings,dressed_transition_matrix)
from scalar_reference.selection import solve_dressed_selected_vci as baseline
from scalar_reference.selection import DressedSelectionSettings as OldSettings

settings=dict(roots=5,maximum_iterations=24,promotion_batch=8,
 energy_score_threshold_cm=1e-4,wavefunction_weight_threshold=1e-7,property_strength_threshold=1e-7)

def run(n,mixed):
    h,props,states=problem(n,mixed)
    initial=tuple(sorted(states,key=lambda s:sum(m.energies_cm[i] for m,i in zip(h.modes,s)))[:8])
    records=[]; refs=None
    for name,workers in [('scalar',None),('native_serial',1),('native_parallel',4)]:
        fun=baseline if workers is None else solve_dressed_selected_vci
        options=OldSettings(**settings) if workers is None else DressedSelectionSettings(**settings,workers=workers)
        def solve():
            res=fun(h,states,initial,settings=options,selection_properties=props)
            strength=sum(abs(dressed_transition_matrix(p,res))**2 for p in props)
            return res,strength
        start=time.perf_counter(); solve(); first=time.perf_counter()-start
        times=[]
        for _ in range(3):
            t=time.perf_counter(); result,st=solve(); times.append(time.perf_counter()-t)
        tracemalloc.start(); solve(); peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
        if refs is None: refs=(result,st)
        er=float(np.max(abs(result.energies_cm-refs[0].energies_cm)))
        sr=float(np.max(abs(st-refs[1])))
        assert er<1e-8 and sr<1e-10
        assert result.variational_indices==refs[0].variational_indices
        records.append(dict(method=name,workers=workers,median_seconds=float(np.median(times)),
            first_call_seconds=first,tracked_peak_bytes=peak,selected=len(result.variational_indices),
            energy_difference_cm=er,strength_difference=sr))
    return dict(modes=n,DVR=mixed,dimension=len(states),measurements=records)

if __name__=='__main__':
    report=dict(python=platform.python_version(),numpy=np.__version__,numba=numba.__version__,
                cpu=platform.machine(),blas_threads=1,results=[])
    for n,mixed in ((3,False),(4,True),(5,False),(5,True)):
        case=run(n,mixed);report['results'].append(case)
        Path(__file__).with_name('acceleration_results.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(case),flush=True)
