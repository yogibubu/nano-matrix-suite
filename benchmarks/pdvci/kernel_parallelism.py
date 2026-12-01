"""Measure thread scaling on an actual cached 1024-state selection step."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from scaling_comparison import problem
from matrix_pdvci import score_kernel
from matrix_pdvci.selection import solve_dressed_selected_vci,DressedSelectionSettings

h,props,states=problem(5,False)
initial=tuple(sorted(states,key=lambda s:sum(m.energies_cm[i] for m,i in zip(h.modes,s)))[:8])
original=score_kernel.score_candidates
saved=[]
def capture(*arrays,workers=0):
    if not saved or arrays[0].size>saved[0][0].size:
        saved[:]=[arrays]
    return original(*arrays,workers=workers)
score_kernel.score_candidates=capture
try:
    solve_dressed_selected_vci(h,states,initial,settings=DressedSelectionSettings(
        roots=5,maximum_iterations=24,promotion_batch=8,energy_score_threshold_cm=1e-4,
        wavefunction_weight_threshold=1e-7,property_strength_threshold=1e-7),selection_properties=props)
finally:
    score_kernel.score_candidates=original
results=[]; reference=None
for workers in (1,2,4):
    original(*saved[0],workers=workers)
    timings=[]
    for _ in range(25):
        t=perf_counter(); scores=original(*saved[0],workers=workers);timings.append(perf_counter()-t)
    if reference is None: reference=scores
    np.testing.assert_array_equal(scores,reference)
    results.append(dict(workers=workers,median_seconds=float(np.median(timings))))
report=dict(external_states=saved[0][0].shape[0],selected_states=saved[0][0].shape[1],
            roots=saved[0][1].shape[1],results=results)
Path(__file__).with_name('kernel_parallelism_results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
