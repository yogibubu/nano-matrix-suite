"""Finite native-coordinate acquisition plan; remote geometry preparation only."""
from pathlib import Path
import os,sys,json,shutil,hashlib,itertools
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);RUNTIME=Path(os.environ['MATRIX_RUNTIME'])
for d in (RUNTIME/'packages').glob('*/src'):sys.path.insert(0,str(d))
from matrix_gaussian import read_gaussian_fchk,lower_to_symmetric
from matrix_qm import cartesian_normal_modes_from_hessian
from matrix_switch.keymaker_handoff import normalize_source
from matrix_oracle.keymaker_handoff import analyze_and_freeze
from matrix_smith.definition import write_gicforge_build_sections
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
from matrix_chem import read_enriched_xyz
BOHR=.529177210903

def angle(x):
 a,b,c,d=x[[0,1,7,8]];v=a-b;axis=c-b;axis/=np.linalg.norm(axis);w=d-c;v-=v@axis*axis;w-=w@axis*axis
 return np.arctan2(np.cross(axis,v)@w,v@w)
def observables(x,origin_angle):
 n=np.cross(x[1]-x[0],x[2]-x[0]);n/=np.linalg.norm(n)
 h=(x[[4,5,3]]-x[0])@n
 return np.r_[h,np.arctan2(np.sin(angle(x)-origin_angle),np.cos(angle(x)-origin_angle))]
def writejson(path,data):path.write_text(json.dumps(data,indent=2)+'\n')
def main():
 if os.uname().nodename not in ['Mac.homenet.telecomitalia.it','oracle.sns.it']:raise RuntimeError('Remote only')
 ROOT.mkdir(parents=True,exist_ok=True);f=read_gaussian_fchk(ROOT/'reference.fchk');m=f.masses_amu;x=f.cartesian_coordinates_bohr*BOHR
 atoms=['C','O','N','H','H','H','H','O','H']
 if list(f.atomic_numbers)!=[6,8,7,1,1,1,1,8,1]:raise ValueError('Atom identity')
 seed=ROOT/'reference.xyz';seed.write_text('9\nrevDSD planar Ia; unchanged reference\n'+''.join(a+' '+' '.join(f'{v:.14f}' for v in r)+'\n' for a,r in zip(atoms,x)))
 smith=ROOT/'smith.xyzin'
 if not smith.exists():
  normalize_source(seed,ROOT/'switch-seed.xyz');analyze_and_freeze(ROOT/'switch-seed.xyz',ROOT/'oracle.xyzin');shutil.copy2(ROOT/'oracle.xyzin',smith);write_gicforge_build_sections(smith,symmetrize=True)
 definition=read_gic_definition_from_xyzin(smith);ref=np.array(read_enriched_xyz(smith).coordinates_angstrom)
 aa=x-np.average(x,axis=0,weights=m);bb=ref-np.average(ref,axis=0,weights=m);u,_,vt=np.linalg.svd((aa*m[:,None]).T@bb);rot=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
 if np.max(abs(aa@rot-bb))>1e-7:raise ValueError('Canonicalization changed geometry')
 chart=build_eckart_constrained_gic_chart(definition,ref,m,tolerance=1e-12,max_iterations=120)
 normal=cartesian_normal_modes_from_hessian(lower_to_symmetric(f.cartesian_hessian_lower),m,f.cartesian_coordinates_bohr)
 velocity=normal.mass_weighted_modes/np.sqrt(m)[None,:,None]@rot
 gamma=np.sqrt(np.abs(normal.frequencies_cm)*219474.6313632)/5140.487143715055
 modal=velocity*BOHR/gamma[:,None,None];Snormal=chart.frozen_b_per_angstrom@modal.reshape(21,27).T
 a0=angle(ref);scales=np.array([.18,.18,.18,np.pi/4]);eye=np.eye(21);eps=1e-5
 W=np.column_stack([(observables(chart.geometry_at_displacement_angstrom(Snormal@(eps*e)),a0)-observables(chart.geometry_at_displacement_angstrom(Snormal@(-eps*e)),a0))/(2*eps)/scales for e in eye])
 U,s,Vt=np.linalg.svd(W,full_matrices=True)
 if np.linalg.matrix_rank(W)!=4:raise ValueError('Four physical coordinates not independent')
 A=W.T@np.linalg.inv(W@W.T);bath=Vt[4:].T;T=np.column_stack([A,bath]);S=Snormal@T
 Hcart=lower_to_symmetric(f.cartesian_hessian_lower);Dsource=(normal.mass_weighted_modes/np.sqrt(m)[None,:,None]/gamma[:,None,None]).reshape(21,27).T;Hnormal=Dsource.T@Hcart@Dsource;Hb=bath.T@Hnormal@bath
 if np.linalg.eigvalsh(Hb).min()<=0:raise ValueError('Unstable remaining bath')
 # One representative of each global-reflection pair. No individual-H parity imposed.
 points=[]
 for k in range(4):
  for r in [.5,1.,1.5]:
   q=np.zeros(4);q[k]=r;points.append((q,'training'))
 for i,j in itertools.combinations(range(4),2):
  for r in [.65,1.15]:
   for sign in [-1,1]:
    q=np.zeros(4);q[i]=r;q[j]=sign*r;points.append((q,'training'))
 for v in itertools.product([-1.,1.],repeat=3):points.append((np.array([1.,*v]),'training'))
 rng=np.random.default_rng(20261025)
 for k in range(20):
  q=rng.uniform(-1.3,1.3,4);q*=1 if q[np.argmax(abs(q))]>0 else -1;points.append((q,'training'))
 for k in range(8):points.append((rng.uniform(-1.2,1.2,4),'held_out'))
 assert len(points)==72
 records=[];fail=[]
 for i in [0,1,2,3,6,9,44,45,46,47,64,65]:
  q,role=points[i]
  record=dict(id=f'p{i:03d}',q=q.tolist(),role=role)
  try:
   full=np.r_[q,np.zeros(17)];xp=chart.geometry_at_displacement_angstrom(S@full);xm=chart.geometry_at_displacement_angstrom(-S@full)
   err=max(abs(observables(xp,a0)+observables(xm,a0)))
   if err>1e-7:raise ValueError(f'Reflection error {err}')
   record.update(geometry_A=xp.tolist(),actual_observables=observables(xp,a0).tolist(),mirror_parity_error=float(err))
  except Exception as ex:fail.append(dict(id=record['id'],error=str(ex)))
  records.append(record)
 np.savez_compressed(ROOT/'chart.npz',reference_A=ref,masses_amu=m,sonic_displacement_per_q=S,normal_to_active_bath=T,physical_observable_scales=scales,reference_angle_rad=a0,normal_frequencies_cm=normal.frequencies_cm,rotation_source_to_canonical=rot)
 plan=dict(protocol_id='dvr-sparse-analytic-fit.v1',status='qualified' if not fail else 'failed_preflight',authorization='User requested Ia HN/HC out-of-plane DVR and explicitly confirmed new QM calculations, 25 October 2026',QM_budget=12,training=10,held_out=2,wait_for_existing_running_jobs=True,atoms=atoms,active_dimension=4,bath_dimension=17,physical_coordinates=['NH2_syn_height','NH2_anti_height','HCO_height','water_wag'],coordinate_owner_chain=['SWITCH','ORACLE','SMITH','ESALC-I','EckartConstrainedGICChart'],coordinate_note='Physical-observable dual subspace at origin, completed by its null space; finite geometries remain in the full native nonlinear chart. Global reflection only.',observable_scales=scales.tolist(),jacobian_condition=float(s[0]/s[-1]),minimum_bath_hessian_hartree=float(np.linalg.eigvalsh(Hb).min()),method_route='revdsdpbep86d3/Gen 5D 7F NoSymm SCF=(Conver=10) Integral=SuperFineGrid Freq=NoRaman',observables=['energy','Cartesian_gradient','Cartesian_Hessian','dipole','dipole_derivatives'],workers=2,cores_per_job=12,memory_GB_per_job=24,gdv_directory='/home/enzo/gaussian_versions/gdv.j32/gdv',isotope_policy='Full declared field algebraic transformation before matched four-coordinate VPT2 subtraction; separate mass-specific DVR; no isotope QM',fitting_policy='Compact E/G/H-constrained parity-consistent analytic model using physical angular periodicity and justified short-range behavior; qualify on two held-out samples, no adaptive QM',fit_controls='Retain original Ia PCS4 and NERD predicates and parent priority; compare raw closure defect before any projection; reassess D_wfree',points=records,failures=fail,reference_sha256=hashlib.sha256((ROOT/'reference.fchk').read_bytes()).hexdigest())
 writejson(ROOT/'acquisition_plan.json',plan)
 print(json.dumps({k:v for k,v in plan.items() if k!='points'},indent=2),flush=True)
 if fail:raise RuntimeError('No electronic jobs: finite source plan has inadmissible points')
if __name__=='__main__':main()
