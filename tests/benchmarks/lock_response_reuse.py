"""Run from the repository root with the MATRIX source packages on PYTHONPATH."""
from pathlib import Path
import sys,subprocess,types,runpy,time,json,platform
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_rovib.lam_global_fit import _backend
from matrix_rovib.lam_fit import _lam_operator_response_jacobian as current
root=Path.cwd()
(root/'build/lock_postfreeze').mkdir(parents=True,exist_ok=True)
legacy=types.ModuleType('matrix_rovib._frozen_lam_fit');legacy.__package__='matrix_rovib'
sys.modules[legacy.__name__]=legacy
text=subprocess.check_output(['git','show','b7c28d80892311fc5fb9f87405e1b1610d36e8ec:packages/matrix-rovib/src/matrix_rovib/lam_fit.py'],text=True)
exec(compile(text,'<frozen-lam-fit>','exec'),legacy.__dict__)
problem=runpy.run_path('tests/test_matrix_lock_response_reuse.py')['problem']
rows=[]
with threadpool_limits(limits=1):
 for d,large in ((1,False),(2,False),(1,True),(2,True)):
  surface,request=problem(d)
  if large:
   request['lam_states']=13 if d==1 else 20
   request['observations']=[dict(lower=dict(J=0,reference_index=0),upper=dict(J=J,reference_index=k),
       frequency_MHz=0.,uncertainty_MHz=1.) for J in (1,3,6,10) for k in (0,2)]
   request['variables'] += [dict(path=f'R.offset.{a}.{a}',initial=0.,scale=1.) for a in range(3)]
  context=_backend(surface,request);x=context['x0']
  _,fitted,solved,mapping=context['predict'](x)
  kwargs=dict(operator_manifest=context['operator_manifest'],operator_parameters_MHz=solved.operator_parameters_MHz,
    response_states=0,workers=1,parameter_reference_surface=surface)
  args=(fitted,solved,context['variables'],x,context['observations'],mapping)
  before=legacy._lam_operator_response_jacobian(*args,**kwargs);after=current(*args,**kwargs)
  np.testing.assert_allclose(after,before,atol=1e-9,rtol=1e-10)
  old=[];new=[]
  for _ in range(9):
   t=time.perf_counter();legacy._lam_operator_response_jacobian(*args,**kwargs);old.append(time.perf_counter()-t)
   t=time.perf_counter();current(*args,**kwargs);new.append(time.perf_counter()-t)
  row=dict(case="larger" if large else "small",lam_dimensions=d,grid_shape=surface.grid_shape,retained_states=len(solved.basis.energies_MHz),
    J=sorted(solved.blocks),parameter_count=len(x),assigned_frequencies=len(context['observations']),
    baseline_seconds=float(np.median(old)),current_seconds=float(np.median(new)),
    speedup=float(np.median(old)/np.median(new)),maximum_jacobian_difference=float(np.max(abs(before-after))))
  rows.append(row);print(json.dumps(row),flush=True)
report=dict(schema='matrix.lock.response_reuse_benchmark.v1',date='2026-10-19',
 baseline_commit='b7c28d80892311fc5fb9f87405e1b1610d36e8ec',
 current='uncommitted working tree',python=sys.version,platform=platform.platform(),blas_threads=1,
 method='Interleaved nine repeats, median elapsed time; old/new derivative assembler on the same accepted eigensystem; numerical kernel dependencies shared',
 scope='Derivative evaluation only, synthetic 1D/2D LAM systems; not end-to-end molecular fit speedup',cases=rows)
Path('build/lock_postfreeze/response_benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
