import sys,json,pickle,time,itertools,hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
repo=Path(__file__).resolve().parents[3]
for d in (repo/'packages').glob('*/src'):sys.path.insert(0,str(d))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gly_basis_hessian import Basis
from matrix_architect.asymptotic_pic import AsymptoticPicFactor,AsymptoticPicCorrection,asymptotic_pic_bonded_energy_gradient as EG
from matrix_chem.primitive_coordinates import eval_primitives,primitive_b_matrix
from matrix_chem.primitive_force_field import evaluate_primitive_functional_parameter,evaluate_torsion_fourier_parameter
from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative
from types import SimpleNamespace
from matrix_chem.nonbonded import nonbonded_cartesian_hessian_components as NB
from matrix_chem import topology_bonds_from_xyzin
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_chem.geometry_alignment import kabsch_rotation,rotate_cartesian_derivatives
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2,rectilinear_coriolis_metric_second
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
start=time.time();out=repo/'benchmarks/architect_glycine_fit/eg_only_20261015';q=np.load(out/'gly_eg_joint_data.npz');saved=np.load(out/'gly_eg_joint1024_frozen.npz');c=saved['coefficients'];p,f=pickle.load(open(out/'zaff2_reference.pkl','rb'));ref=q['reference'];axes={frozenset(p[int(i)].atoms[1:3]) for i in q['periodic_indices']};rotors={i for i,t in enumerate(p) if t.kind=='dihedral' and frozenset(t.atoms[1:3]) in axes};tids={f.primitive_type_ids[i] for i in rotors};base=replace(f,torsion_fourier_parameters=tuple(replace(t,constant=0.,terms=()) if t.primitive_type_id in tids else t for t in f.torsion_fourier_parameters),retained_couplings=tuple(t for t in f.retained_couplings if not set(t.primitive_indices)&rotors))
fac=[tuple(AsymptoticPicFactor(**t) for t in json.loads(s)) for s in np.r_[q['core_factors'],q['factors']]];coeff=np.r_[q['x0']+q['N']@c[:q['N'].shape[1]],c[q['N'].shape[1]:]];corrections=tuple(AsymptoticPicCorrection(float(v),t) for v,t in zip(coeff,fac) if v!=0)
report={'schema':'matrix.architect.fit_closure.v1','fit_sha256':hashlib.sha256((out/'gly_eg_joint1024_frozen.npz').read_bytes()).hexdigest(),'status':'REJECTED_FOR_VIBRATIONAL_USE','physical_correction_terms':len(corrections),'selected_free_coefficients':int(np.count_nonzero(c)),'comparison_with_quartic':'not used as acceptance criterion','new_QM_jobs':0}
errorsE=(q['E']@c-q['y'])*219474.6313705;errorsG=q['G']@c-q['g']
for part,rows in [('training',q['train']),('selection_validation',q['validation'])]:report[part]={'points':len(rows),'maximum_energy_cm-1':float(np.max(abs(errorsE[rows]))),'maximum_gradient_hartree_angstrom':float(np.max(abs(errorsG[rows])))}
report['thresholds']={'energy_cm-1':1.,'gradient_hartree_angstrom':.0005,'origin':'declared development thresholds; not changed for closure'}
report['certification_blockers']=['E/G selection-validation thresholds exceeded','reused development points do not provide blind certification']
# Re-evaluate all observed points with production functions, not fitted matrices.
maxE=maxG=0.
origin=EG(base,p,ref)[0]
for j,x in enumerate(q['coordinates']):
 e,g=EG(base,p,x,corrections=corrections);eb,gb=EG(base,p,x);ec,gc=EG(base,p,x,corrections=tuple(AsymptoticPicCorrection(float(v),t) for v,t in zip(q['x0'],fac[:len(q['x0'])])));maxE=max(maxE,abs((e-ec)-q['E'][j]@c));maxG=max(maxG,float(np.max(abs((g-gc)-q['G'][j]@c))))
report['production_design_disagreement']={'energy_hartree':float(maxE),'gradient_hartree_angstrom':maxG};print('production checked',report,flush=True)
# Complete nonbonded component identical to the frozen diagnostic model.
spec=json.load(open(repo/'docs/reports/architect_glycine_spectral_candidate_20261015.json'));cfg=spec['complete_nonbonded_config'];topo=topology_bonds_from_xyzin(out/'glycine.xyzin');bohr=.529177210903;cm=219474.6313705;z=np.array([6,8,8,1,6,1,1,7,1,1])
def nb(x):
 return NB(x/bohr,z,topo,charges=np.array(spec['atomic_charges']),charge_source='frozen PCS2 diagnostic',electrostatic=True,uff_vdw=True,vdw_model=cfg['vdw_model'],one_four_scale=cfg['nonbonded_14_scale'],vdw_radius_scale=1.,vdw_well_depth_scale=1.,vdw_damping_scale=cfg['vdw_damping_scale'],vdw_damping_exponent=cfg['vdw_damping_exponent'],electrostatic_model=cfg['electrostatic_model'],electrostatic_gaussian_width_scale=cfg['electrostatic_gaussian_width_scale'],topology_scaling=cfg['topology_scaling'],topology_switch_alpha_per_angstrom=cfg['topology_switch_alpha_per_angstrom'])
# Analytic native derivatives and Cartesian chain rule B^T Hq B + gradient_q B'.
allfac=[tuple((v.primitive_index,v.form,v.power,v.harmonic) for v in t.factors) for t in corrections];allc=[t.coefficient for t in corrections]
for t in base.retained_couplings:allfac.append(tuple((i,'native',1,1) for i in t.primitive_indices));allc.append(t.force_constant)
basis=Basis(p,base,allfac);allc=np.array(allc);fun={v.primitive_type_id:v for v in base.functional_parameters};tor={v.primitive_type_id:v for v in base.torsion_fourier_parameters}
def bonded_hessian(x):
 values=eval_primitives(p,x);b=primitive_b_matrix(p,x);gq=np.zeros(len(p));hq=np.zeros((len(p),len(p)));h=basis.value(x)[2]@allc
 for i,t in enumerate(p):
  v,d,dd=(evaluate_torsion_fourier_parameter(tor[base.primitive_type_ids[i]],values[i]) if t.kind=='dihedral' else evaluate_primitive_functional_parameter(fun[base.primitive_type_ids[i]],values[i]))
  dg=np.zeros(len(p));dg[i]=d;dh=np.zeros_like(hq);dh[i,i]=dd;lg=np.zeros(len(p));lh=np.zeros(len(p));ex=0.
  for j in ([] if t.kind=='bond' else basis.supports[i]):
   a=basis.alpha[j];dx=values[j]-basis.q0[j];ex-=(a*dx)**4;lg[j]=-4*a**4*dx**3;lh[j]=-12*a**4*dx**2
  sw=np.exp(ex);gq+=sw*(dg+v*lg);hq+=sw*(dh+np.outer(lg,dg)+np.outer(dg,lg)+v*(np.outer(lg,lg)+np.diag(lh)))
 h+=b.T@hq@b
 for i,t in enumerate(p):
  obj=SimpleNamespace(function={'bond':'R','angle':'A','dihedral':'D','out_of_plane':'U'}[t.kind],atoms=tuple(k+1 for k in t.atoms))
  for a,b_,v in analytic_basic_primitive_second_derivative(obj,x).entries:h[a,b_]+=gq[i]*v
 return (h+h.T)/2
checkx=ref+np.random.default_rng(4).normal(size=ref.shape)*.003;direction=np.random.default_rng(9).normal(size=ref.shape);direction/=np.linalg.norm(direction);hcheck=bonded_hessian(checkx);step=1e-5;num=(EG(base,p,checkx+step*direction,corrections=corrections)[1]-EG(base,p,checkx-step*direction,corrections=corrections)[1])/(2*step);report['analytic_hessian_direction_check_max']=float(np.max(abs(hcheck@direction.ravel()-num)));assert report['analytic_hessian_direction_check_max']<1e-5
raw=read_gaussian_fchk(repo/'benchmarks/trinity_esalci_glycine_d3bj/reference/reference.fchk');masses=np.array([12,15.99491461957,15.99491461957,1.00782503223,12,1.00782503223,1.00782503223,14.00307400443,1.00782503223,1.00782503223]);R=kabsch_rotation(np.asarray(raw.cartesian_coordinates_bohr).reshape(-1,3)*bohr,ref);_,qmH=rotate_cartesian_derivatives(np.asarray(raw.cartesian_gradient_hartree_per_bohr),R,lower_to_symmetric(raw.cartesian_hessian_lower));nbo=nb(ref);h0=bonded_hessian(ref)*bohr**2+nbo.total;h0=(h0+h0.T)/2;report['reference_gradient_max_hartree_bohr']=float(np.max(abs(EG(base,p,ref,corrections=corrections)[1]*bohr+nbo.total_gradient)));report['reference_hessian_relative_error']=float(np.linalg.norm(h0-qmH)/np.linalg.norm(qmH));w,L=_eckart_projected_cartesian_modes(h0,ref/bohr,masses,3);ds=.16/(np.sqrt(w*cm)/HESSIAN_EIGENVALUE_TO_CM);n=len(w);cart=[h0]
for k in range(n):
 for sign in (1,-1):
  x=ref+sign*bohr*ds[k]*L[:,k].reshape(-1,3);h=bonded_hessian(x)*bohr**2+nb(x).total;cart.append((h+h.T)/2)
 print('Hessians mode',k+1,'seconds',time.time()-start,flush=True)
modal=np.einsum('ai,nab,bj->nij',L,np.array(cart),L,optimize=True);f3=np.zeros((n,)*3);f4=np.zeros((n,)*4);count=np.zeros_like(f4)
for k in range(n):
 plus,minus=modal[1+2*k:3+2*k];f3[:,:,k]=(plus-minus)/(2*ds[k]);sec=(plus+minus-2*modal[0])/ds[k]**2
 for i in range(n):
  for j in range(n):
   for idx in set(itertools.permutations((i,j,k,k))):f4[idx]+=sec[i,j];count[idx]+=1
f3=sum(f3.transpose(t) for t in itertools.permutations(range(3)))/6;np.divide(f4,count,out=f4,where=count>0);metric=rectilinear_coriolis_metric_second(ref/bohr,masses,L)
np.savez_compressed(out/'frozen_fit_stencil.npz',reference=ref,modes=L,step_s=ds,cartesian_hessians=cart,F2=modal[0],F3=f3,F4=f4,metric_second=metric)
# The flexible torsion retains its established separate LAM treatment.
for axis in range(3):sl=[slice(None)]*3;sl[axis]=0;f3[tuple(sl)]=0
for axis in range(4):sl=[slice(None)]*4;sl[axis]=0;f4[tuple(sl)]=0
result=solve_sonic_gvpt2(SonicVPT2Input(modal[0],f3,f4,np.eye(n),np.zeros_like(f3),metric,0.,quartic_coverage='semidiagonal'),max_quanta=2,max_states=500,resonance_policy='fermi_auto',fermi_basis_policy='tars_auto',polyad_excluded_modes=(0,))
report['spectrum']={'harmonic_cm-1':result.frequencies_cm.tolist(),'fundamentals_cm-1':result.fundamentals_cm.tolist(),'scope':'SAM frequency diagnostic; mode 1 excluded from anharmonic potential terms, not a full coupled LAM/SAM spectrum','intensities':'not computed; a PES alone does not define dipole derivatives','step_dimensionless':.16,'hessians':'analytic bonded native functions plus analytic electrostatic/vdW; symmetrized before use','frequency_fitting':False};report['elapsed_seconds']=time.time()-start; report['certification_blockers'].append('Nonphysical negative fundamental transitions from the frozen field')
(repo/'docs/reports/architect_glycine_fit_closure_20261015.json').write_text(json.dumps(report,indent=2)+'\n');print('FINAL',json.dumps(report),flush=True)
