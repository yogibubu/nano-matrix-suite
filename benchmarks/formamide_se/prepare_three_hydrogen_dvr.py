"""Remote preflight for the complete three-H out-of-plane ESALC-I space.

Prepares a finite acquisition proposal, never launches electronic calculations.
The native frozen chart is retained. Three independent H heights are a local
coordinate transformation, not extra Cartesian motions added to that chart.
"""
from pathlib import Path
import hashlib,itertools,json,os,sys
import numpy as np

ROOT=Path(os.environ['FAM_CAMPAIGN_ROOT']).resolve()
for source in (ROOT/'runtime_snapshot/packages').glob('*/src'):
 sys.path.insert(0,str(source))
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart

def heights(x):
 n=np.cross(x[1]-x[0],x[2]-x[0]);n/=np.linalg.norm(n)
 return (x[[4,5,3]]-x[0])@n

def powers(degree,dimension):
 return [p for p in itertools.product(range(degree+1),repeat=dimension) if sum(p)<=degree and sum(p)%2==0]

def design(q,terms,order):
 columns=[]
 for term in terms:
  factor=1.;remaining=[]
  for p,d in zip(term,order):
   if d>p:factor=0.;remaining.append(0)
   else:
    for k in range(d):factor*=p-k
    remaining.append(p-d)
  columns.append(factor*np.prod(q**remaining,axis=1))
 return np.column_stack(columns)

def main():
 if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':
  raise RuntimeError('Run chart construction and numerical audits remotely')
 base=ROOT/'DVR_NH2';out=ROOT/'DVR_three_H';out.mkdir(exist_ok=True)
 cfg=np.load(base/'chart.npz');ref=cfg['reference_A'];m=cfg['masses_amu'];D=cfg['modal_displacement_A_per_q']
 n=np.cross(ref[1]-ref[0],ref[2]-ref[0]);n/=np.linalg.norm(n)
 normal=np.linalg.norm(D@n,axis=1);total=np.linalg.norm(D.reshape(12,-1),axis=1)
 active=np.flatnonzero(normal/total>1-1e-6)
 if len(active)!=3:raise RuntimeError('Expected exactly three pure out-of-plane modes')
 definition=read_gic_definition_from_xyzin(base/'smith.xyzin')
 chart=build_eckart_constrained_gic_chart(definition,ref,m,tolerance=1e-12,max_iterations=80)
 S=cfg['sonic_displacement_per_q'][:,active]
 step=1e-4;eye=np.eye(3)
 J=np.column_stack([(heights(chart.geometry_at_displacement_angstrom(S@(step*e)))-heights(chart.geometry_at_displacement_angstrom(S@(-step*e))))/(2*step) for e in eye])
 if np.linalg.matrix_rank(J)!=3:raise RuntimeError('Independent H-height span is incomplete')
 # Existing points use modes 1 and 3; the remaining odd mode is new.
 old=np.load(base/'native_modal_source.npz');q=np.zeros((len(old['q']),3));q[:,:2]=old['q']
 if list(active[:2])!=[0,2]:raise RuntimeError('Existing two-mode source identity changed')
 orders=[p for p in itertools.product(range(3),repeat=3) if sum(p)<=2]
 missing={}
 for degree in (4,6):
  terms=powers(degree,3);A=np.vstack([design(q,terms,o) for o in orders]);rank=int(np.linalg.matrix_rank(A))
  missing[str(degree)]=dict(coefficients=len(terms),rank_existing_E_G_H=rank,unidentified=len(terms)-rank)
 # 27 training source points, five interior independently held-out points.
 points=[dict(q=list(v),role='training') for v in itertools.product((-1.,0.,1.),(-2.,0.,2.),(.5,1.,2.))]
 points += [dict(q=list(v),role='validation') for v in ((.35,.7,.7),(-.4,1.2,1.4),(.65,-.8,1.7),(-.7,-1.3,.8),(.1,.2,1.2))]
 training_q=np.vstack([q,np.array([p['q'] for p in points if p['role']=='training'])])
 for degree in (4,6):
  terms=powers(degree,3);A=np.vstack([design(training_q,terms,o) for o in orders]);rank=int(np.linalg.matrix_rank(A))
  missing[str(degree)].update(rank_with_proposed_training=rank)
  if rank!=len(terms):raise RuntimeError('Proposed training does not identify the analytic basis')
 invalid=[]
 for i,p in enumerate(points):
  p['id']=f'p{i:03d}'
  try:
   xyz=chart.geometry_at_displacement_angstrom(S@p['q']);p['geometry_A']=xyz.tolist();p['H_heights_A']=heights(xyz).tolist()
   p['mirror_geometry_A']=chart.geometry_at_displacement_angstrom(-S@p['q']).tolist()
   p['mirror_height_parity_max_error_A']=float(max(abs(heights(np.array(p['mirror_geometry_A']))+heights(xyz))))
   if p['mirror_height_parity_max_error_A']>1e-8:raise RuntimeError('Mirror parity gate failed')
  except Exception as e:invalid.append(dict(id=p['id'],error=str(e)))
 plan=dict(schema='matrix.fam.three_H_DVR_preflight.v1',protocol_id='dvr-sparse-analytic-fit.v1',status='proposal_not_submitted',host=os.uname().nodename,reference='revDSD-PBEP86-D3/jun-cc-pVTZ planar parent',coordinate_owner_chain=['ORACLE','SMITH','ESALC-I','EckartConstrainedGICChart'],active_modes_one_based=(active+1).tolist(),frequencies_cm=cfg['frequencies_cm'][active].tolist(),hydrogen_order=['NH2_syn_H5','NH2_anti_H6','HCO_H4'],hydrogen_height_J_A_per_q=J.tolist(),hydrogen_height_J_rank=int(np.linalg.matrix_rank(J)),hydrogen_height_J_condition=float(np.linalg.cond(J)),q_per_independent_H_height_A=np.linalg.inv(J).tolist(),coordinate_note='All three native odd modes are independent. H-height Jacobian defines their invertible local transformation; finite geometries always use the native nonlinear chart.',existing_QM_points=len(q),existing_source_sha256=hashlib.sha256((base/'native_modal_source.npz').read_bytes()).hexdigest(),existing_sample_domain_q=[q.min(axis=0).tolist(),q.max(axis=0).tolist()],analytic_identifiability=missing,proposed_new_QM_budget=len(points),training_points=27,held_out_points=5,proposed_method='revdsdpbep86d3/Gen 5D 7F NoSymm SCF=(Conver=10) Integral=SuperFineGrid Freq=NoRaman',observables=['E','Cartesian_gradient','Cartesian_Hessian','dipole','dipole_derivatives'],resources=dict(host='oracle',workers=2,cores_per_job=8,memory_GB_per_job=16),points=points,invalid_geometry_points=invalid,QM_jobs_submitted=0,symmetry='Only simultaneous sign inversion of all three coordinates; no separate single-H reflection symmetry imposed',isotope_policy='Shared BO and dipole surfaces, isotope-specific full metric and DVR; no isotope QM',subtraction_policy='Complete field retained in algebraic isotope transformation. Replace the matching 3D VPT2 contribution only when assembling DeltaVib.',bath_policy='Remaining nine in-plane modes require a matched bath correction; the HCO odd mode must be removed from the old bath.',downstream=['E/G/H constrained analytic 3D fit with held-out mirror groups','Dense nodes from fit only; no QM grid refinement','Full curvilinear 3x3 kinetic metric and rotation coupling','Parent and isotope DVR, IR intensities','Matched 3D VPT2 subtraction, DeltaVib and SE refit'])
 (out/'preflight.json').write_text(json.dumps(plan,indent=2)+'\n')
 np.savez_compressed(out/'chart_3D.npz',reference_A=ref,masses_amu=m,active_modes=active,sonic_displacement_per_q=S,hydrogen_height_J_A_per_q=J)
 print(json.dumps({k:v for k,v in plan.items() if k!='points'},indent=2),flush=True)
 if invalid:raise RuntimeError('Acquisition proposal has inadmissible geometries; do not submit')
 for p in points:
  folder=out/'proposed_points'/p['id'];folder.mkdir(parents=True,exist_ok=True)
  xyz='\n'.join(a+' '+' '.join(f'{v:.14f}' for v in row) for a,row in zip(['C','O','N','H','H','H'],p['geometry_A']))
  (folder/'input.gjf').write_text('%chk=state.chk\n%mem=16GB\n%nprocshared=8\n#p '+plan['proposed_method']+'\n\nThree independent H out-of-plane source '+p['id']+'\n\n0 1\n'+xyz+'\n\n@'+str(ROOT/'jun-cc-pVTZ.gbs')+'\n\n')
if __name__=='__main__':main()
