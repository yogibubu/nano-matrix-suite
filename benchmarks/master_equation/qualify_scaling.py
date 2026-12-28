"""Bounded matrix-free scaling checks on verified Mac Studio."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'packages/matrix-kinetics/src'))
    import numpy as np
    from matrix_kinetics.master_equation import StateMeasure, ExponentialDownOperator
    rows=[]
    for n in (256,1024,4096,16384):
        state=StateMeasure('A',np.arange(n)*10+5,np.full(n,10.),np.log(np.arange(1,n+1)**3),
                           'common',('SAM','rotation'))
        start=time.perf_counter()
        kernel=ExponentialDownOperator(state,300,200,1e8)
        construction=time.perf_counter()-start
        vector=np.sin(np.arange(n)*.031)
        start=time.perf_counter()
        for _ in range(3):
            actual=kernel@vector
        elapsed=(time.perf_counter()-start)/3
        stored=sum(v.nbytes for v in vars(kernel).values() if isinstance(v,np.ndarray))
        rows.append(dict(states=n,operator_array_bytes=stored,
            construction_s=construction,matvec_s=elapsed,
            conservation_absolute_s1=float(np.max(abs(kernel.rmatvec(np.ones(n))))),
            finite_action=bool(np.all(np.isfinite(actual)))))
    report=dict(host=platform.node(),scope='Exact full energy-transfer tail; no dense N by N matrix.',rows=rows)
    (root/'qualification/scaling.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
