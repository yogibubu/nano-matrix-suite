"""Scientific Cartesian-jet and sine quadrature audit on the Ia parent source."""
from pathlib import Path
import json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
 if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,build_gic_b_matrix
from matrix_dvr.full_metric import cartesian_internal_rotation_metric
from matrix_dvr.sine_galerkin import sine_product_quadrature


def main():
 if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote scientific audit only')
 source=ROOT/'analytic_4D';z=np.load(source/'bath_source_polynomial.npz');cfg=np.load(ROOT/'chart.npz');S=cfg['sonic_displacement_per_q']@z['coordinate_rechart'];m=cfg['masses_amu'];ref=cfg['reference_A']
 definition=read_gic_definition_from_xyzin(ROOT/'smith.xyzin');chart=build_eckart_constrained_gic_chart(definition,ref,m,tolerance=1e-12,max_iterations=120)
 def metric_at(displacement):
  x=chart.geometry_at_displacement_angstrom(S@displacement);B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=x).rows);D=np.linalg.solve(np.vstack([B,chart.rigid_constraint_rows]),np.vstack([S,np.zeros((6,21))]))
  return cartesian_internal_rotation_metric(x,m,D.reshape(9,3,21))
 rows=[]
 for point in (0,11,12):
  full=np.r_[z['q'][point],np.zeros(17)];x=chart.geometry_at_displacement_angstrom(S@full)
  analytic=cartesian_internal_rotation_metric(x,m,z['tangents_A_per_q'][point].reshape(9,3,21),z['second_A_per_q2'][point].reshape(9,3,21,21))
  for step in (2e-4,1e-4):
   error=0.;volume=0.
   for k in (0,1,2,3,4,19,20):
    p=metric_at(full+np.eye(21)[k]*step);n=metric_at(full-np.eye(21)[k]*step)
    numeric=(p['kinetic_cm']-n['kinetic_cm'])/(2*step)
    error=max(error,float(np.max(abs(numeric-analytic['kinetic_first_cm'][:,:,k]))))
    v=(np.linalg.slogdet(p['covariant_metric'])[1]-np.linalg.slogdet(n['covariant_metric'])[1])/(4*step)
    volume=max(volume,float(abs(v-analytic['log_volume_gradient'][k])))
   rows.append(dict(point=point,step_native=step,kinetic_derivative_max_error_cm=error,log_volume_derivative_max_error=volume))
 b=sine_product_quadrature(np.column_stack([-np.ones(4),np.ones(4)]),(3,)*4,(5,)*4)
 p=b['momenta'];T=.5*np.einsum('gsn,gsm->nm',p.conj(),p)
 minimum=float(np.linalg.eigvalsh(T).min());np.array(b['bounds']);nodes=b['points']
 report=dict(schema='matrix.benchmark.parent_metric_audit.v1',details=rows,sine_orthogonality_error=b['orthogonality_error'],minimum_free_kinetic_eigenvalue=minimum,quadrature_points=len(nodes),new_QM=0)
 fine=[r for r in rows if r['step_native']==1e-4]
 report['qualified']=bool(max(r['kinetic_derivative_max_error_cm'] for r in fine)<1e-4 and max(r['log_volume_derivative_max_error'] for r in fine)<1e-6 and b['orthogonality_error']<1e-10 and minimum>0)
 (source/'parent_metric_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
 if not report['qualified']:raise ValueError('Scientific full-metric audit failed')

if __name__=='__main__':main()
