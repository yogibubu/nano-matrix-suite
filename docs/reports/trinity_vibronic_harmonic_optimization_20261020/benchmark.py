"""Bounded synthetic benchmark against the archived pre-optimization implementation.

Run from the software repository root with its dependencies installed.
No Gaussian or FCclasses executable is timed here.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p.resolve()) for p in (ROOT/'packages').glob('*/src')]
import importlib.util
import hashlib
import json
import os
import platform
from statistics import median
from time import perf_counter
import numpy as np
import scipy
import numba
from scipy import fft
from matrix_trinity import HarmonicVibronicModel,harmonic_vibronic_ti,harmonic_vibronic_td
HERE=Path(__file__).resolve().parent
baseline={}
for method in ('ti','td'):
    spec=importlib.util.spec_from_file_location('matrix_trinity.baseline_'+method,HERE/'baseline'/f'{method}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    baseline[method]=getattr(module,'harmonic_vibronic_'+method)

def model(n):
    rng=np.random.default_rng(718);j=np.linalg.qr(rng.normal(size=(n,n)))[0]
    return HarmonicVibronicModel(np.linspace(500.,1700.,n),np.linspace(530.,1750.,n),j,
        np.linspace(.1,.5,n),20000.,[1.,.1,.2],np.full((3,n),.01))

def measure(f,*args,**kwargs):
    measurements=[]
    for _ in range(3):
        start=perf_counter();result=f(*args,**kwargs);measurements.append(perf_counter()-start)
    return median(measurements),result

# Disclose first-call loading/compilation separately, not as steady-state speedup.
start=perf_counter();harmonic_vibronic_ti(model(2),maximum_final_quanta=2);first=perf_counter()-start
rows=[]
for n in (8,12):
    m=model(n);controls=dict(maximum_final_quanta=7,maximum_class=3)
    old_time,old=measure(baseline['ti'],m,**controls)
    old_lines={(tuple(r['initial_quanta']),tuple(r['final_quanta'])):r for r in old['lines']}
    for workers in (1,4):
        elapsed,new=measure(harmonic_vibronic_ti,m,workers=workers,**controls)
        error=max(abs(old_lines[(tuple(r['initial_quanta']),tuple(r['final_quanta']))]['strength_au2']-r['strength_au2']) for r in new['lines'])
        rows.append(dict(method='TI',modes=n,workers=workers,transitions=new['diagnostics']['evaluated_transitions'],baseline_s=old_time,optimized_s=elapsed,speedup=old_time/elapsed,maximum_line_strength_error_au2=error))
for n in (20,40):
    m=model(n)
    for temperature in (0.,300.):
        controls=dict(time_points=513,temperature_K=temperature)
        old_time,old=measure(baseline['td'],m,**controls)
        for workers in (1,4):
            elapsed,new=measure(harmonic_vibronic_td,m,workers=workers,fft_workers=3,**controls)
            rows.append(dict(method='TD',modes=n,temperature_K=temperature,workers=workers,baseline_s=old_time,optimized_s=elapsed,speedup=old_time/elapsed,
                maximum_correlation_error_au2=float(np.max(abs(old['correlation']-new['correlation']))),maximum_density_error=float(np.max(abs(old['density_au2_per_cm']-new['density_au2_per_cm'])))))
rng=np.random.default_rng(3);positive=rng.normal(size=(3,65537))+1j*rng.normal(size=(3,65537))
positive[:,0]=positive[:,0].real;positive[:,-1]=positive[:,-1].real
full=np.concatenate([positive,positive[:,-2:0:-1].conj()],axis=1)
base_time,base=measure(lambda:np.fft.ifft(full,axis=-1).real*full.shape[1])
fft_rows=[]
for workers in (1,3):
    elapsed,new=measure(lambda:fft.hfft(positive.conj(),axis=-1,workers=workers))
    fft_rows.append(dict(length=full.shape[1],components=3,workers=workers,baseline_s=base_time,optimized_s=elapsed,speedup=base_time/elapsed,maximum_error=float(np.max(abs(base-new)))))
result=dict(scope='synthetic same-model comparison against archived Python implementation, NOT l718 or FCclasses performance',
    environment=dict(python=platform.python_version(),machine=platform.machine(),platform=platform.platform(),logical_cpus=os.cpu_count(),numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__),
    timing='median of three runs after warmup',first_TI_call_s=first,calculations=rows,FFT=fft_rows,
    baseline_sha256={name:hashlib.sha256((HERE/'baseline'/f'{name}.py').read_bytes()).hexdigest() for name in ('ti','td')})
(HERE/'benchmark.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
