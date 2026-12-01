#!/usr/bin/env python3
"""Independent finite-displacement checks of the native analytic E/G/H kernel."""
import sys,socket,resource,pickle,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_architect.native_modal_derivatives import native_factor_modal_two_jet,native_modal_derivative_design
from matrix_architect.asymptotic_pic import AsymptoticPicFactor
from matrix_architect.asymptotic_pic_hessian import NativeCorrectionHessianDesign
from matrix_chem import BOHR_TO_ANGSTROM
from threadpoolctl import threadpool_limits
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
base=ROOT/'native_zaff_4pyrone_20261023/S0'
with threadpool_limits(limits=4):
 src,f,cfg,runtime=pickle.load((base/'zaff2.pkl').open('rb'))
 xyz=src.coordinates_angstrom
 rng=np.random.default_rng(68315);directions=rng.normal(size=(3,*xyz.shape));directions/=np.linalg.norm(directions.reshape(3,-1),axis=1)[:,None,None]
 point=xyz+.003*directions[0];central=runtime(point);errors=[]
 for d in directions:
  h=1e-5;plus=runtime(point+h*d);minus=runtime(point-h*d)
  eg=(plus.energy_hartree-minus.energy_hartree)/(2*h)
  gh=(plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*h)
  errors.append(dict(energy_gradient_error_Eh_angstrom=float(abs(eg-central.gradient_hartree_per_bohr@d.ravel()/BOHR_TO_ANGSTROM)),gradient_hessian_error_Eh_bohr_angstrom=float(np.max(abs(gh-central.hessian_hartree_per_bohr2@d.ravel()/BOHR_TO_ANGSTROM)))))
 first,second=native_factor_modal_two_jet(src.primitives,xyz,directions)
 factors=((AsymptoticPicFactor(0,'inverse_distance',3),),(AsymptoticPicFactor(0,'inverse_distance',4),))
 kernel=NativeCorrectionHessianDesign(src.primitives,f,[tuple((x.primitive_index,x.form,x.power,x.harmonic) for x in term) for term in factors])
 hs=kernel.value(xyz)[2]
 jet_errors={}
 for order,key in [(3,(0,1,2)),(4,(0,0,1,2))]:
  exact=native_modal_derivative_design(first,second,factors,[key])[0]
  estimates=[]
  for h in (.001,.0005):
   hp=kernel.value(xyz+h*directions[0])[2];hm=kernel.value(xyz-h*directions[0])[2]
   delta=(hp-hm)/(2*h) if order==3 else (hp-2*hs+hm)/h**2
   estimates.append(np.einsum('i,ijk,j->k',directions[1].ravel(),delta,directions[2].ravel()))
  numerical=(4*estimates[1]-estimates[0])/3
  jet_errors[str(order)]=float(np.max(abs(numerical-exact)))
 report=dict(schema='matrix.architect.native_pic_derivative_control.v1',execution_host=socket.gethostname(),finite_displacement_controls=errors,native_product_jet_errors=jet_errors)
 values=runtime.energies(np.array([point,point+.001*directions[1],point+.001*directions[2]]))
 direct=np.array([runtime(x).energy_hartree for x in [point,point+.001*directions[1],point+.001*directions[2]]])
 report['batch_energy_error_Eh']=float(np.max(abs(values-direct)))
 from matrix_architect.native_pic_field import save_native_pic_field,load_native_pic_field
 artifact=base/'zaff2-native.json'
 if not artifact.exists():save_native_pic_field(artifact,runtime)
 restored=load_native_pic_field(artifact)
 report['serialized_energy_error_Eh']=float(abs(restored.energy(point)-central.energy_hartree))
 report['passed']=report['batch_energy_error_Eh']<1e-9 and report['serialized_energy_error_Eh']<1e-9 and all(e['energy_gradient_error_Eh_angstrom']<1e-7 and e['gradient_hessian_error_Eh_bohr_angstrom']<1e-6 for e in errors) and max(jet_errors.values())<1e-6
 (base/'analytic-derivative-control.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
