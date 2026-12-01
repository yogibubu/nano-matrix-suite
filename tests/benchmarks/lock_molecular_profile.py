"""Profile the complete native 671-component acetone ERHAM refinement."""
from pathlib import Path
from dataclasses import asdict
import argparse
import cProfile
import json
import math
import pstats
import runpy
import subprocess
import sys
import time
import types
from threadpoolctl import threadpool_limits
from matrix_rovib import erham_fit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',action='store_true')
    parser.add_argument('--iterations',type=int,default=6)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    helper=Path('examples/lock/acetone_qm_blind/verify_erham_reference.py')
    module=runpy.run_path(str(helper))
    initial,reference,rows,names,*_=module['load_fixture'](helper.with_name('erham_reference.json'))
    selected=tuple(row for row in rows if row.role=='training')
    engine=erham_fit
    if args.baseline:
        engine=types.ModuleType('matrix_rovib._profile_erham_baseline');engine.__package__='matrix_rovib'
        sys.modules[engine.__name__]=engine
        source=subprocess.check_output(['git','show','caaba1848:packages/matrix-rovib/src/matrix_rovib/erham_fit.py'],text=True)
        exec(compile(source,'<baseline-erham-fit>','exec'),engine.__dict__)
        kernel=types.ModuleType('matrix_rovib._profile_erham_kernel_baseline')
        kernel.__package__='matrix_rovib';sys.modules[kernel.__name__]=kernel
        source=subprocess.check_output(['git','show','caaba1848:packages/matrix-rovib/src/matrix_rovib/erham.py'],text=True)
        exec(compile(source,'<baseline-erham-kernel>','exec'),kernel.__dict__)
        engine.solve_erham_block=kernel.solve_erham_block
        engine.erham_hamiltonian_motion_derivative=kernel.erham_hamiltonian_motion_derivative
    motion=(erham_fit.ERHAMMotionVariable('rho',(1.,1.),(0.,0.),1e-4),
            erham_fit.ERHAMMotionVariable('beta',(0.,0.),(1.,1.),1e-3))
    profile=cProfile.Profile();start=time.perf_counter()
    with threadpool_limits(limits=1):
        result=profile.runcall(engine.fit_erham_mixed,initial,selected,names,motion,
            maximum_iterations=args.iterations,damping=1.,collapse_blends=True)
    wall=time.perf_counter()-start
    metrics,_=module['summarize'](result.model,selected)
    metrics['standard_deviation_40_parameters']=math.sqrt(metrics['chi_square']/(metrics['feature_count']-40))
    stats=pstats.Stats(profile)
    records=[dict(file=key[0],line=key[1],function=key[2],primitive_calls=value[0],calls=value[1],
        self_seconds=value[2],cumulative_seconds=value[3]) for key,value in stats.stats.items()]
    records.sort(key=lambda row:-row['cumulative_seconds'])
    report=dict(schema='matrix.lock.molecular_fit_profile.v1',baseline=args.baseline,
        baseline_commit='caaba1848',iterations=args.iterations,wall_seconds=wall,
        component_count=len(selected),linear_parameter_count=len(names),motion_parameter_count=len(motion),
        metrics=metrics,history=[asdict(row) for row in result.history],
        calculated_MHz=result.calculated_MHz.tolist(),profile=records,
        scope='complete assigned experimental acetone dataset and general native ERHAM solver; cumulative profile times overlap')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(seconds=wall,metrics=metrics,top=[{k:r[k] for k in ('function','calls','cumulative_seconds')} for r in records[:8]])),flush=True)


if __name__=='__main__':main()
