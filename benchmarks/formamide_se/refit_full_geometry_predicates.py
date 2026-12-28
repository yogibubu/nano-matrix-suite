"""Refit all FAM geometric coordinates with native ESALC-I predicates.

Run on Mac Studio with FAM_CAMPAIGN_ROOT pointing to the existing case data.
Defaults: all 12 coordinates free, predicates on every geometric parameter,
fixed isotope 2D DeltaVib, fixed published hyperfine and quartic parameters.
STRICT_OUT_OF_PLANE_LIMITS=1 additionally bounds both pyramidalizations by
0.3 degrees. GEOMETRY_VARIANT selects nested local-planarity controls;
fully_planar eliminates both pyramidalizations and the C-N torsion exactly.
ALL_GEOMETRY_PREDICATES=0 reproduces the earlier NH2-only soft-prior control.
FAM_REFERENCE_RESULT selects an archived geometry for a restart, and
FAM_REFLECT_GROUP (NH2, formyl, H5, H6) samples different nonplanar seeds.
FAM_OOP_SIGMA_DEG, FAM_NATIVE_ANGULAR_BOX and FAM_TENSOR_ROOT select the
pyramidalization prior, native numerical search box and isotope corrections.
FAM_FIT_TAG writes a separate refinement result without overwriting controls.
FAM_TENSOR_DIMENSION selects the archived tensor prefix (default 2D).
FAM_BOND_PREDICATE_SIGMA_A and FAM_ANGLE_PREDICATE_SIGMA_DEG set soft
predicate widths. FAM_MAX_BOND_CHANGE_A and FAM_MAX_ANGLE_CHANGE_DEG set
separate hard maximum deviations; defaults preserve 0.002 A and 0.3 degrees.
FAM_SYSTEM_WEIGHT_MULTIPLIERS is a JSON object of relative objective weights;
reported line uncertainties remain the original experimental values.
FAM_SOFT_ONLY_DIAGNOSTIC=1 removes physical hard limits only for an explicitly
labelled diagnostic; its output must not be accepted under the original limits.
No electronic calculations are launched.

FAM_PREDICATE_REFERENCE_XYZ selects a supplied equilibrium geometry for both
the planar starting geometry and all physical predicate centres. The default
remains the archived NERD geometry. FAM_PREDICATE_REFERENCE_LABEL identifies
the supplied method in provenance and the reference-specific output columns.
"""
from pathlib import Path
import os,sys,json,traceback,numpy as np
ROOT=Path(os.environ.get("FAM_CAMPAIGN_ROOT",Path(__file__).resolve().parent))
sys.path.insert(0,str(ROOT))
from run_joint_geometry_spectrum import DATA,OUT,save,systems_and_nuisance,body_rotation,inertia_tensor
from matrix_rovib.global_fit import fit_global_assigned_spectra
from matrix_morpheus import SharedGeometrySpectralParameterization
from matrix_morpheus.contracts import QMParameterPredicate
from matrix_smith import read_gic_definition_from_xyzin,evaluate_gic_values
from matrix_smith.ring_path import shortest_periodic_delta
VARIANT=os.environ.get('GEOMETRY_VARIANT','fully_nonplanar')
if VARIANT not in ('fully_planar','locally_planar','NH2_pyramidal','fully_nonplanar'):
 raise ValueError('Unknown geometric planarity variant')
ALL_PREDICATES=os.environ.get('ALL_GEOMETRY_PREDICATES','1')=='1'
STRICT_OOP=os.environ.get('STRICT_OUT_OF_PLANE_LIMITS')=='1'
TARGET=ROOT/('full_geometry_strict_predicate_fits' if STRICT_OOP else 'full_geometry_all_predicate_fits' if ALL_PREDICATES else 'full_geometry_predicate_fits')/VARIANT

if os.environ.get('FAM_FIT_TAG'):TARGET=ROOT/'full_geometry_refinement_fits'/os.environ['FAM_FIT_TAG']
OOP_SIGMA=float(os.environ.get('FAM_OOP_SIGMA_DEG','.3'))
NATIVE_BOX=float(os.environ.get('FAM_NATIVE_ANGULAR_BOX','.05'))
SOFT_ONLY=os.environ.get('FAM_SOFT_ONLY_DIAGNOSTIC')=='1'
BOND_SIGMA=float(os.environ.get('FAM_BOND_PREDICATE_SIGMA_A','.002'))
ANGLE_SIGMA=float(os.environ.get('FAM_ANGLE_PREDICATE_SIGMA_DEG','.3'))
MAX_BOND=float(os.environ.get('FAM_MAX_BOND_CHANGE_A','.002'))
MAX_ANGLE=float(os.environ.get('FAM_MAX_ANGLE_CHANGE_DEG','.3'))
SYSTEM_WEIGHTS=json.loads(os.environ.get('FAM_SYSTEM_WEIGHT_MULTIPLIERS','{}'))
if not isinstance(SYSTEM_WEIGHTS,dict) or not all(isinstance(v,(int,float)) and np.isfinite(v) and v>0 for v in SYSTEM_WEIGHTS.values()):
 raise ValueError('Positive finite system weight multipliers required')
if not all(np.isfinite(v) and v>0 for v in (BOND_SIGMA,ANGLE_SIGMA,MAX_BOND,MAX_ANGLE)):
 raise ValueError('Positive finite geometric predicate widths and limits required')
TENSOR_DIMENSION=os.environ.get('FAM_TENSOR_DIMENSION','2D')
if TENSOR_DIMENSION not in ('1D','2D','3D'):
 raise ValueError('Unsupported archived tensor dimension')

def main():
 if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Numerical fits must run on Mac Studio')
 definition=read_gic_definition_from_xyzin(OUT/'smith.xyzin');nerd=np.array(DATA['reference_A'])
 reference=nerd.copy();reference_label='NERD';reference_path=os.environ.get('FAM_PREDICATE_REFERENCE_XYZ')
 if reference_path:
  from matrix_chem import read_enriched_xyz
  supplied=read_enriched_xyz(Path(reference_path))
  if tuple(supplied.atoms)!=tuple(DATA['atoms']):raise ValueError('Predicate reference atom order differs from the spectral model')
  reference=np.asarray(supplied.coordinates_angstrom,float);reference_label=os.environ.get('FAM_PREDICATE_REFERENCE_LABEL','supplied')
 oldroot=ROOT/'nonplanar_NH2_predicate_fits/previous_nonplanar'
 if os.environ.get('FAM_REFERENCE_RESULT'):oldroot=(ROOT/os.environ['FAM_REFERENCE_RESULT']).parent
 old=json.loads((oldroot/'result.json').read_text())
 ref=np.array(old['physical_parameterization']['coordinates_angstrom'])
 if os.environ.get('FIT_SEED')=='mirror':ref[:,2]*=-1
 if os.environ.get('FIT_SEED')=='planar':ref=reference.copy()
 if os.environ.get('FAM_REFLECT_GROUP'):
  # Reflect selected hydrogens in the C-O-N plane to sample distinct 3D seeds.
  normal=np.cross(ref[1]-ref[0],ref[2]-ref[0]);normal/=np.linalg.norm(normal)
  group={'NH2':(4,5),'formyl':(3,),'H5':(4,),'H6':(5,)}[os.environ['FAM_REFLECT_GROUP']]
  for atom in group:
   ref[atom]-=2*normal*np.dot(ref[atom]-ref[0],normal)
 systems,_=systems_and_nuisance()
 tensor_root=ROOT/os.environ.get('FAM_TENSOR_ROOT','variable_bath_isotopes/tensors/fixed')
 tensor={label:np.load(tensor_root/f'{TENSOR_DIMENSION}_{label}.npz') for label in systems}
 masses={label:t['masses_amu'] for label,t in tensor.items()}
 R=body_rotation(tensor['parent']['reference_A'],reference,masses['parent'])
 correction={label:R.T@t['correction_tensor_MHz']@R for label,t in tensor.items()}
 def model(label,x,m):
  pose=body_rotation(reference,x,masses['parent']);return inertia_tensor(x,m)+pose.T@correction[label]@pose
 nh=tuple(QMParameterPredicate(p['pattern'],p['value'],BOND_SIGMA if p['pattern'].startswith('R') else ANGLE_SIGMA,'NERD_NH2_soft_predicate') for p in DATA['predicates'])
 exact=(QMParameterPredicate('U(1,2,3,4)',0.,3e-5,'unchanged_planar_HCO_fragment'),QMParameterPredicate('U(3,1,5,6)',0.,3e-5,'unchanged_locally_planar_NH2_fragment'))
 if VARIANT=='fully_planar':exact=exact+(QMParameterPredicate('D(2,1,3,6)',0.,3e-5,'planar_C_N_torsion'),)
 elif VARIANT!='locally_planar':exact=exact[:1] if VARIANT=='NH2_pyramidal' else ()
 # Bounds refer to physical primitive parameters, independently of the ESALC chart.
 probe=SharedGeometrySpectralParameterization(definition,reference,DATA['atoms'],masses['parent'],masses,range(definition.rank),model)
 rows=probe.describe({n:0. for n in probe.parameter_names})['geometry_parameters']
 original_probe=SharedGeometrySpectralParameterization(definition,nerd,DATA['atoms'],masses['parent'],masses,range(definition.rank),model)
 original_rows={v['label']:v for v in original_probe.describe({n:0. for n in original_probe.parameter_names})['geometry_parameters']}
 if reference_path:
  centres={v['label']:v['value_angstrom'] if v['kind']=='bond' else v.get('value_degree') for v in rows}
  nh=tuple(QMParameterPredicate(v.label_pattern,centres[v.label_pattern],v.sigma,reference_label+'_NH2_soft_predicate') for v in nh)
 limits=tuple(QMParameterPredicate(v['label'],v['value_angstrom'] if v['kind']=='bond' else v['value_degree'],MAX_BOND if v['kind']=='bond' else MAX_ANGLE,'NERD_hard_geometric_limit') for v in rows if v['kind'] in ('bond','angle'))
 if ALL_PREDICATES:
  nh=tuple(QMParameterPredicate(v.label_pattern,v.value,BOND_SIGMA if v.label_pattern.startswith('R') else ANGLE_SIGMA,'NERD_soft_geometry_predicate') for v in limits)+(QMParameterPredicate('D(2,1,3,6)',0.,3.,'NERD_CN_torsion_soft_predicate'),QMParameterPredicate('U(1,2,3,4)',0.,OOP_SIGMA,'NERD_carbonyl_pyramidalization_soft_predicate'),QMParameterPredicate('U(3,1,5,6)',0.,OOP_SIGMA,'NERD_NH2_pyramidalization_soft_predicate'))
 if SOFT_ONLY:limits=()
 if STRICT_OOP:
  limits=limits+(QMParameterPredicate('U(1,2,3,4)',0.,.3,'NERD_carbonyl_hard_out_of_plane_limit'),QMParameterPredicate('U(3,1,5,6)',0.,.3,'NERD_NH2_hard_out_of_plane_limit'))
 if reference_path:
  nh=tuple(QMParameterPredicate(v.label_pattern,v.value,v.sigma,v.source.replace('NERD',reference_label)) for v in nh)
  limits=tuple(QMParameterPredicate(v.label_pattern,v.value,v.sigma,v.source.replace('NERD',reference_label)) for v in limits)
 p=SharedGeometrySpectralParameterization(definition,ref,DATA['atoms'],masses['parent'],masses,range(definition.rank),model,predicates=nh,exact_predicates=exact,bounded_predicates=limits,provenance=dict(reference='Previous nonplanar optimum; primitive predicates centered on original NERD',coordinate_protocol='Native ORACLE/SMITH ESALC-I',NH2='All N-H lengths and internal angles free with NERD predicates',geometry_variant=VARIANT,all_geometry_soft_predicates=ALL_PREDICATES,out_of_plane_hard_limit_degree=.3 if STRICT_OOP else None,pyramidalization_predicate_sigma_degree=OOP_SIGMA,native_angular_box=NATIVE_BOX,reference_result=os.environ.get('FAM_REFERENCE_RESULT'),reflected_group=os.environ.get('FAM_REFLECT_GROUP'),torsion_predicate_sigma_degree=3.,local_planarity_constraints=[v.label_pattern for v in exact],system_weight_multipliers=SYSTEM_WEIGHTS,bond_predicate_sigma_A=BOND_SIGMA,angle_predicate_sigma_degree=ANGLE_SIGMA,maximum_distance_change_A=None if SOFT_ONLY else MAX_BOND,maximum_valence_angle_change_degree=None if SOFT_ONLY else MAX_ANGLE,DeltaVib=f'Archived {TENSOR_DIMENSION} isotope tensors; proper tensor transport',tensor_source=str(tensor_root),tensor_numerical_qualification={label:bool(t['numerically_qualified']) if 'numerically_qualified' in t else None for label,t in tensor.items()},primitive_limit_mode='soft_only_diagnostic' if SOFT_ONLY else 'hard_maximum',new_QM_jobs=0,execution='Mac Studio'))
 p.provenance.update(predicate_reference_label=reference_label,predicate_reference_xyz=reference_path,
  predicate_reference_coordinates_angstrom=reference.tolist(),reference='Starting geometry and physical predicates use '+reference_label,
  NH2='All N-H lengths and internal angles free with '+reference_label+' predicates')
 seed_native=evaluate_gic_values(definition,coordinates_angstrom=ref);nerd_native=evaluate_gic_values(definition,coordinates_angstrom=reference)
 variables=[]
 for n in p.parameter_names:
  i=next(i for i,g in enumerate(definition.gics) if f'geometry:{g.name}'==n);g=definition.gics[i]
  if g.family=='STRETCH':lo,hi,scale=-.01,.01,BOND_SIGMA
  else:lo,hi,scale=-NATIVE_BOX,NATIVE_BOX,np.deg2rad(ANGLE_SIGMA)
  if g.family=='TORSION':
   offset=(seed_native[i]-nerd_native[i]+np.pi)%(2*np.pi)-np.pi;lo,hi=-np.deg2rad(10)-offset,np.deg2rad(10)-offset;scale=np.deg2rad(3)
  variables.append(dict(name=n,initial=0.,scale=scale,lower=lo,upper=hi))
 datasets=json.loads(json.dumps(DATA['datasets']))
 if set(SYSTEM_WEIGHTS)-{d['system'] for d in datasets}:raise ValueError('Unknown system in fit weight multipliers')
 for dataset in datasets:
  multiplier=SYSTEM_WEIGHTS.get(dataset['system'],1.)
  for observation in dataset['observations']:observation['weight']=observation.get('weight',1.)*multiplier
  if 'covariance_MHz2' in dataset:dataset['covariance_MHz2']=(np.array(dataset['covariance_MHz2'])/multiplier).tolist()
 request=dict(schema='matrix.lock.global_spectral_fit.v1',datasets=datasets,variables=variables,options=dict(max_nfev=int(os.environ.get('FAM_MAX_NFEV','250')),rank_rcond=1e-10,constrained_ftol=1e-12))
 folder=TARGET/'fixed_hyperfine';save(folder/'request.json',request)
 print('START',VARIANT,'all_predicates',ALL_PREDICATES,len(variables),'native variables',flush=True)
 result=fit_global_assigned_spectra(systems,request,parameterization=p);save(folder/'result.json',result)
 final=np.array(result['physical_parameterization']['coordinates_angstrom']);q=evaluate_gic_values(definition,coordinates_angstrom=final)
 ti=next(i for i,g in enumerate(definition.gics) if g.family=='TORSION')
 twist=np.rad2deg((q[ti]-nerd_native[ti]+np.pi)%(2*np.pi)-np.pi)
 ev=np.linalg.eigvalsh(np.linalg.inv(inertia_tensor(final,masses['parent']))*505379.0090099937)
 def rms(r,label=None):return float(np.sqrt(np.mean([v['calculated_minus_observed_MHz']**2 for v in r['comparisons'] if label is None or v['system']==label])))
 values={v['name']:v['value'] for v in result['variables']};slack=p.inequality_constraints(values)
 comparison=[];finalrows={v['label']:v for v in result['physical_parameterization']['geometry_parameters']};oldrows={v['label']:v for v in old['physical_parameterization']['geometry_parameters']}
 for v in rows:
  unit='angstrom' if v['kind']=='bond' else 'degree';key='value_'+unit
  if v['kind'] not in ('bond','angle','dihedral'):continue
  difference=finalrows[v['label']][key]-v[key]
  if v['kind']=='dihedral':difference=shortest_periodic_delta(finalrows[v['label']][key],v[key],period=360.)
  original_value=original_rows[v['label']][key];nerd_difference=finalrows[v['label']][key]-original_value
  if v['kind']=='dihedral':nerd_difference=shortest_periodic_delta(finalrows[v['label']][key],original_value,period=360.)
  comparison.append(dict(label=v['label'],kind=v['kind'],unit=unit,NERD=original_value,reference_label=reference_label,reference_value=v[key],previous_nonplanar=oldrows[v['label']][key],NH2_predicates=finalrows[v['label']][key],delta_from_NERD=nerd_difference,delta_from_reference=difference,standard_uncertainty=None))
 summary=dict(success=result['success'],status=result['status'],RMS_MHz=rms(result),previous_RMS_MHz=rms(old),parent_RMS_MHz=rms(result,'parent'),previous_parent_RMS_MHz=rms(old,'parent'),per_isotope_RMS_MHz={k:rms(result,k) for k in systems},parent_ABC_residual_MHz=np.array([result['systems']['parent']['rotor'][f'{a}_MHz'] for a in 'ABC'])-DATA['ABC_MHz']['parent'],twist_degree=twist,equilibrium_inertial_defect_amu_A2=ev[2]-ev[1]-ev[0],minimum_constraint_slack=float(min(slack)) if len(slack) else None,variables=len(variables),data_rank=result['metrics']['data_only_rank'],optimization=result['optimization'],geometry_parameters=comparison,uncertainty_caveat='No physical SE errors assigned: fixed QM correction model, systematic line residuals and objective weights. Formal curvature status and active constraints are reported separately.',new_QM_jobs=0,execution='Mac Studio')
 save(folder/'summary.json',summary)
 print('RESULT',json.dumps({k:v for k,v in summary.items() if k not in ('geometry_parameters','parent_ABC_residual_MHz','optimization')}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:save(TARGET/'error.json',dict(error=str(e),traceback=traceback.format_exc()));raise
