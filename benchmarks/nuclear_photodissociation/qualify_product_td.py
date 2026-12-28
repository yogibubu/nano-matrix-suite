"""Dense-reference, restart and resident FFT checks for product propagation."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import eigh
from matrix_dvr.final_science import symmetric_product_correlation,split_operator_wavepacket
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR

rng=np.random.default_rng(718);sizes=(8,6);matrices=[];values=[];vectors=[]
for n in sizes:
 a=rng.normal(size=(n,n));a=(a+a.T)/(2*n);matrices.append(a);e,u=eigh(a);values.append(e);vectors.append(u)
v=rng.normal(size=sizes)*.2
source=rng.normal(size=sizes)+1j*rng.normal(size=sizes);source/=np.linalg.norm(source)
def field(x,t):return np.exp(-1j*t*v)*x
def kinetic(axis):
 def action(x,t):
  q=CurvilinearSineDVR._axis(x,axis,vectors[axis].T)
  shape=[1,1];shape[axis]=sizes[axis]
  q*=np.exp(-1j*t*values[axis]).reshape(shape)
  return CurvilinearSineDVR._axis(q,axis,vectors[axis])
 return action
actions=(field,kinetic(0),kinetic(1))
h=np.kron(matrices[0],np.eye(sizes[1]))+np.kron(np.eye(sizes[0]),matrices[1])+np.diag(v.ravel())
e,u=eigh(h);exact=(u@(np.exp(-1j*4*e)*(u.T@source.ravel()))).reshape(sizes)
coarse=symmetric_product_correlation(source,actions,.04,100)
fine=symmetric_product_correlation(source,actions,.02,200)
errors=[float(np.linalg.norm(r['final_state']-exact)) for r in [coarse,fine]]
first=symmetric_product_correlation(source,actions,.04,50)
second=symmetric_product_correlation(first['final_state'],actions,.04,50,reference=source,start_time=2.)
restart=float(np.max(abs(np.r_[first['correlation'][:-1],second['correlation']]-coarse['correlation'])))
x=rng.normal(size=12)+1j*rng.normal(size=12);potential=rng.normal(size=12);momentum=np.fft.fftfreq(12)*3;dt=.1
reference=[x.copy()];state=x.copy()
for _ in range(5):
 state=np.exp(-.5j*potential*dt)*state;state=np.fft.ifft(np.exp(-.5j*momentum**2*dt)*np.fft.fft(state));state*=np.exp(-.5j*potential*dt);reference.append(state.copy())
legacy_error=float(np.max(abs(split_operator_wavepacket(x,potential,momentum,dt,5)-reference)))
report=dict(status='passed',dense_reference_errors=errors,step_halving_ratio=errors[1]/errors[0],
 norm_drift=float(np.max(abs(fine['norms']-1))),restart_correlation_difference=restart,legacy_fft_difference=legacy_error)
assert errors[1]<.3*errors[0] and report['norm_drift']<1e-11 and restart<1e-14 and legacy_error<1e-14
Path('product_td_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
