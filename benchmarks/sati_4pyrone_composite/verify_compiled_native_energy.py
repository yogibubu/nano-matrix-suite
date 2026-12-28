#!/usr/bin/env python3
"""Verify and measure the compiled unchanged S0/T1 energy evaluator on Oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np
from scipy.special import roots_hermite
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.native_pes_controls import solve_modal_sine_grid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-campaign',type=Path,required=True)
    p.add_argument('--controls-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    import pytest
    tests=ROOT/'verification' if (ROOT/'verification/test_native_energy_plan.py').exists() else ROOT/'tests'
    code=pytest.main(['-q',*[str(tests/name) for name in (
        'test_native_energy_plan.py','test_native_pes_extension.py','test_native_mode_queue.py')]])
    if code:raise RuntimeError('Compiled energy/extension/queue tests failed')
    root=a.source_campaign/'zaff4-final-refinement1';rows=[]
    for state,relative,modes,counts in [('S0','final/S0',[19,21,22,7],[48,48,48,8]),
                                       ('T1','T1-final/T1',[9,18,22,21],[32,32,32,12])]:
        field_path=root/'paper-models'/state/'native-field.json'
        field=load_native_pic_field(field_path)
        with np.load(root/relative/'one-dimensional/frame.npz') as d:
            reference=d['reference_angstrom'];dx=d['displacements_angstrom'];frequencies=d['frequencies_cm']
        rng=np.random.default_rng(20801024)
        q=np.empty((256,4));q[:128]=rng.normal(size=(128,4))*np.repeat([.02,.5,2.,6.],32)[:,None]
        for mode,count in enumerate(counts):q[128:,mode]=roots_hermite(count)[0][rng.integers(count,size=128)]
        q[0]=0.;xyz=reference+np.einsum('pm,mac->pac',q,dx[modes])
        start=time.monotonic();plan=CompiledNativeEnergyPlan(field);construction=time.monotonic()-start
        start=time.monotonic();plan.energies(xyz[:1]);warmup=time.monotonic()-start
        slow=[];fast=[]
        for repeat in range(3):
            start=time.monotonic();expected=field.energies(xyz,batch_size=32);slow.append(time.monotonic()-start)
            start=time.monotonic();actual=plan.energies(xyz);fast.append(time.monotonic()-start)
            error=float(np.max(abs(actual-expected)))
            if not np.all(np.isfinite(actual)) or error>2e-10:
                raise ArithmeticError('Compiled/reference native energies differ beyond 2e-10 hartree')
        with np.load(a.controls_root/'modes-controls'/state/'mode23-L6-n383.npz') as d:
            old_levels=d['energies_cm']
        with np.load(root/relative/'one-dimensional/mode23-completed-L6-n383.npz') as d:
            axis=d['axis'];old_potential=d['potential_cm']
        origin=field.energy(reference)
        potential=(plan.energies(reference+axis[:,None,None]*dx[22])-origin)*CM_PER_HARTREE
        solved=solve_modal_sine_grid([frequencies[22]],potential,half_width=6,levels=16)
        level_error=float(np.max(abs(solved['energies_cm']-old_levels)))
        if level_error>1e-6:raise ArithmeticError('Compiled native 1D eigenlevels changed beyond 1e-6 cm^-1')
        row=dict(state=state,field_sha256=hashlib.sha256(field_path.read_bytes()).hexdigest(),
            geometries=256,construction_seconds=construction,warmup_seconds=warmup,
            reference_seconds=slow,compiled_seconds=fast,median_speedup=float(np.median(slow)/np.median(fast)),
            maximum_energy_difference_hartree=error,maximum_energy_difference_cm=error*CM_PER_HARTREE,
            maximum_1d_potential_difference_cm=float(np.max(abs(potential-old_potential))),
            maximum_first16_1d_eigenlevel_difference_cm=level_error,plan=plan.diagnostics)
        rows.append(row);print(json.dumps(row),flush=True)
    names=['packages/matrix-architect/src/matrix_architect/native_energy_plan.py',
        'packages/matrix-trinity/src/matrix_trinity/native_pes_extension.py',
        'benchmarks/sati_4pyrone_composite/run_native_mode_increment.py',
        'benchmarks/sati_4pyrone_composite/run_native_all_mode_queue.py']
    report=dict(passed=True,execution_host=socket.gethostname(),memory_gib=128,threads=4,
        unit_contracts=16,states=rows,
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names},
        timing_scope='energy acquisition on sampled 4D geometries; excludes matrix projection and FGR')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
