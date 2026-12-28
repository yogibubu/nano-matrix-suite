"""Compare Coulomb contractions on the caller's molecule/operator/grid.

No electronic setup is inferred or executed from a private script. Timing
requires an explicit output path; the operator's original backend is restored.
"""
import json
from pathlib import Path
import socket
import time

import numpy as np
from matrix_sparks.continuum.coulomb_native import DirectCoulombContraction


def benchmark_streamed_coulomb(molecule, operator, points, *, output,
        repetitions=5, host=None, contraction_factory=DirectCoulombContraction,
        clock=time.perf_counter):
    if type(repetitions) is not int or repetitions<1:
        raise ValueError('a positive integer repetition count is required')
    native=contraction_factory(molecule)
    original=operator._direct_contraction
    operator._direct_contraction=None
    try:
        methods=[lambda:operator(points),lambda:native(points,operator.density)]
        x,y=[fn() for fn in methods]
        error=float(np.max(abs(x-y)))
        np.testing.assert_allclose(x,y,atol=1e-10,rtol=2e-12)
        timings=[[],[]]
        for rep in range(repetitions):
            for i in ((0,1) if rep%2 else (1,0)):
                start=clock();methods[i]();timings[i].append(clock()-start)
    finally:
        operator._direct_contraction=original
    previous,current=[float(np.median(t)) for t in timings]
    report=dict(host=host or socket.gethostname(),threads=1,points=len(points),
        nao=molecule.nao_nr(),repetitions=repetitions,previous_seconds=previous,
        current_seconds=current,speedup=previous/current,max_absolute_error=error,
        timings=timings)
    Path(output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return report


if __name__ == '__main__':
    raise SystemExit('Call benchmark_streamed_coulomb with an explicit compute context')
