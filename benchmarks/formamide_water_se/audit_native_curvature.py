"""Independent derivative qualification on every acquired molecular geometry."""
from pathlib import Path
import json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
 if p.is_dir():sys.path.insert(0,str(p))
from matrix_smith import read_gic_definition_from_xyzin,build_gic_b_matrix
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative


def main():
 if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
  raise RuntimeError('Scientific numerical work must run remotely')
 out=ROOT/'analytic_4D';z=np.load(out/'native_source.npz');definition=read_gic_definition_from_xyzin(ROOT/'smith.xyzin');rows=[]
 for n,x in enumerate(z['geometry_A']):
  obj=build_sparse_gic_b_matrix_derivative(definition,coordinates_angstrom=x);analytic=obj.to_dense()
  if obj.numerical_fallback_primitives:raise ValueError('Analytic native curvature required')
  for h in (1e-4,5e-5):
   numeric=np.empty_like(analytic)
   for k in range(x.size):
    xp=x.copy();xm=x.copy();xp.flat[k]+=h;xm.flat[k]-=h
    numeric[:,:,k]=(np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=xp).rows)-np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=xm).rows))/(2*h)
   error=np.max(abs(numeric-analytic),axis=(1,2))
   rows.append(dict(geometry=n,step_A=h,maximum_error=float(max(error)),row_errors=dict(zip(obj.coordinate_labels,error.tolist()))))
 report=dict(schema='matrix.benchmark.native_curvature_audit.v1',geometries=len(z['geometry_A']),coordinate_rows=len(analytic),primitive_families=sorted(set(p.function for p in definition.primitives)),referenced_L_modes=[p.mode for p in definition.primitives if p.function=='L' and p.ref_atoms],maximum_errors_by_step={str(h):max(r['maximum_error'] for r in rows if r['step_A']==h) for h in (1e-4,5e-5)},details=rows,new_QM=0,scope='Independent central differences of the full frozen Wilson matrix on all source geometries; production uses analytic primitive Hessians')
 report['qualified']=report['maximum_errors_by_step']['5e-05']<1e-5
 (out/'native_curvature_audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k!='details'},indent=2),flush=True)
 if not report['qualified']:raise ValueError('Native curvature audit failed')

if __name__=='__main__':main()
