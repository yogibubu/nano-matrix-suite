from pathlib import Path
import numpy as np,json
from scipy.constants import physical_constants
from water_optical_reference import WaterOpticalReference
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_dvr.jacobi_rotor import jacobi_rotor_basis
m=WaterOpticalReference('.')
b=jacobi_rotor_basis(48,total_J=1,parity=1)
r=np.linspace(1.6,2.8,13)[None,:,None];R=np.array([6.,8.,10.,12.,14.,16.,20.])[:,None,None];c=b.bend.cosines[None,None,:]
a,bb,cc=m.jacobi(r,R,c,first_mass=1.00782503223,center_mass=15.99491461957)
v=m.matrix(a,bb,cc);e=np.linalg.eigvalsh(v)
rows=[]
for i,x in enumerate(R.ravel()):
 rows.append(dict(R_bohr=float(x),lowest_angular_span_eV=float(np.max(np.ptp(e[i,:,:,0],axis=1))),
 lowest_diabatic_span_eV=float(np.max(np.ptp(v[i,:,:,0,0],axis=1))),
 ground_excited_coupling_eV=float(np.max(abs(v[i,:,:,0,1:]))),
 lowest_angle_average_eV=np.average(e[i,:,:,0],weights=b.bend.weights,axis=1).tolist()))
# Test representability of a free radial wave away from endpoint and bridge artifacts.
amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
mu=1.00782503223*(15.99491461957+1.00782503223)/(15.99491461957+2*1.00782503223)*amu
rows2=[]
for step in [1.,.5,.25]:
 for order in [6,8,10]:
  f=FiniteElementDVR(np.arange(0,10.001,step),order=order);x=f.nodes;w=f.weights
  for energy in [1.,3.,5.]:
   E=energy/27.21138;k=np.sqrt(2*mu*E);psi=np.sqrt(w)*np.exp(1j*k*x)
   value=f.kinetic()@psi/mu
   take=(x>2)&(x<8)
   err=np.linalg.norm((value-E*psi)[take])/np.linalg.norm((E*psi)[take])
   rows2.append(dict(step_bohr=step,order=order,energy_eV=energy,relative_action_residual=float(err)))
with np.load('optical_j64/optical_td.npz') as q:
 p=abs(q['final_packet'])**2
 spatial=dict(probability_normalized_R_gt_4=float(p[q['separation']>4].sum()/p.sum()),
 probability_normalized_r_gt_4=float(p[:,q['fragment']>4].sum()/p.sum()),
 mean_R_bohr=float(np.einsum('r,rabc->',q['separation'],p)/p.sum()),
 mean_r_bohr=float(np.einsum('a,rabc->',q['fragment'],p)/p.sum()))
report=dict(asymptotic_field=rows,free_radial_wave=rows2,final_snapshot=spatial)
Path('product_preflight.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
