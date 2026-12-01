from pathlib import Path
import sys,json,pickle,socket,resource,argparse,hashlib
from dataclasses import replace
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (root/'packages').glob('*/src')]
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_oracle import analyze_structure
from matrix_architect.compiler import ZaffBuildConfig,_load_source,_fit_pic_field
from matrix_chem.primitive_force_field import SynthonTypingThresholds
from matrix_architect.asymptotic_pic import asymptotic_pic_bonded_energy_gradient
from matrix_chem import BOHR_TO_ANGSTROM,read_enriched_xyz
from matrix_qm import cartesian_hessian_section_from_hessian_input,write_cartesian_hessian_section
from matrix_chem.topology.elements import atomic_symbol
from threadpoolctl import threadpool_limits
base=root/'benchmarks/sati_4pyrone_composite/results'
parser=argparse.ArgumentParser();parser.add_argument('--population-directory',type=Path,required=True);parser.add_argument('--output-root',type=Path,required=True);args=parser.parse_args()
out=args.output_root.resolve();out.mkdir(exist_ok=True)
from matrix_apoc.service import load_apoc_analysis,attach_apoc_analysis
paths={'S0':base/'20261022-061632-gdv32-4pyrone_S0_rDSD_D3_def2TZVP_opt_freq/4pyrone_S0_rDSD_D3_def2TZVP.fchk','T1':base/'20261022-071754-gdv32-4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq/4pyrone_T1_rDSD_from_B3LYP_C2v_state3A2_opt_freq.fchk'}
with threadpool_limits(limits=4):
 for state,path in paths.items():
  directory=out/state;directory.mkdir(exist_ok=True)
  if (directory/'zaff2.pkl').exists():continue
  raw=read_gaussian_fchk(path);xyz=raw.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM
  source=directory/'reference.xyz';target=directory/'reference.xyzin'
  source.write_text(str(len(xyz))+'\nrevDSD stationary reference; immutable atom order\n'+''.join(f'{atomic_symbol(int(z))} {r[0]:.15f} {r[1]:.15f} {r[2]:.15f}\n' for z,r in zip(raw.atomic_numbers,xyz)))
  print(state,'ORACLE perception',flush=True)
  if not target.exists():
   analyze_structure(source,target,source_kind='xyz',cartesian_symmetrization='inspect')
  population_dir=args.population_directory.resolve()/state
  population_record=json.loads((population_dir/'result.json').read_text())
  if population_record.get('population_method')!='PBE0/def2-SVP' or population_record.get('protocol_id')!='apoc-electronic-analysis.v1' or population_record.get('quality_passed') is not True:raise ValueError('KEYMAKER PBE0 CM5/Mayer population baseline required')
  population_source=population_dir/'population.fchk'
  if hashlib.sha256(population_source.read_bytes()).hexdigest()!=population_record['source_sha256']:raise ValueError('population source hash changed')
  analysis=load_apoc_analysis(population_dir/'apoc-analysis.json')
  attach_apoc_analysis(target,analysis)
  perceived=read_enriched_xyz(target).coordinates_angstrom
  a=xyz-np.average(xyz,axis=0,weights=raw.masses_amu);b=perceived-np.average(perceived,axis=0,weights=raw.masses_amu)
  u,_,vt=np.linalg.svd((a*raw.masses_amu[:,None]).T@b);rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
  if np.max(abs(a@rotation-b))>1e-8:raise ValueError('ORACLE changed the internal geometry or atom order')
  tensor=np.kron(np.eye(len(xyz)),rotation.T);h=raw.to_hessian_input()
  transported=replace(h,cartesian_coordinates_bohr=perceived/BOHR_TO_ANGSTROM,cartesian_hessian=tensor@h.cartesian_hessian@tensor.T)
  write_cartesian_hessian_section(target,cartesian_hessian_section_from_hessian_input(transported,source='revDSD FCHK, rigid ORACLE frame transport'))
  np.savez_compressed(directory/'reference-frame.npz',rotation=rotation,original_xyz=xyz,oracle_xyz=perceived)
  cfg=ZaffBuildConfig(stretch_form='morse',fit_full_physical_pic_hessian=True,parallel_workers=4,allow_inexact_equilibrium=True)
  print(state,'ARCHITECT physical PIC fit',flush=True)
  src=_load_source(target,cfg)
  if "APOC CM5" not in src.charge_source or not np.allclose(src.atomic_charges,analysis.observables.cm5_charges,atol=1e-12,rtol=0):raise RuntimeError("CM5 population was not consumed exactly; fallback forbidden")
  if "APOC Mayer" not in src.bond_order_source:raise RuntimeError("APOC Mayer population was not consumed")
  cache=directory/'diagnostic-base.pkl'
  if cache.exists():f=pickle.load(cache.open('rb'))
  else:
   f=_fit_pic_field(src,SynthonTypingThresholds(coupling_relative=0.,coupling_absolute=0.),cfg)
   pickle.dump(f,cache.open('wb'))
  from matrix_architect.native_pic_field import NativePicField,FrozenNativeNonbonded,anchor_native_pic_reference
  from matrix_chem import topology_bonds_from_xyzin
  parameters=dict(electrostatic=cfg.subtract_electrostatic,uff_vdw=cfg.subtract_uff_vdw,vdw_model=cfg.vdw_model,one_four_scale=src.nonbonded_14_scale,vdw_radius_scale=src.vdw_radius_scale,vdw_well_depth_scale=src.vdw_well_depth_scale,vdw_damping_scale=src.vdw_damping_scale,vdw_damping_exponent=cfg.vdw_damping_exponent,electrostatic_model=cfg.electrostatic_model,electrostatic_gaussian_width_scale=cfg.electrostatic_gaussian_width_scale,topology_scaling=cfg.topology_scaling,topology_switch_alpha_per_angstrom=cfg.topology_switch_alpha_per_angstrom)
  nb=FrozenNativeNonbonded(tuple(src.atomic_numbers),tuple(topology_bonds_from_xyzin(target)),src.atomic_charges,parameters,src.charge_source)
  # Ensure full-precision reference centering for the switched native field.
  from matrix_chem.primitive_coordinates import eval_primitives
  centers=eval_primitives(src.primitives,src.coordinates_angstrom)
  f=replace(f,equilibrium_values=centers,coupling_reference_values=centers)
  runtime=NativePicField(src.primitives,f,nb)
  from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
  modes=gaussian_cartesian_modes_to_mass_weighted(raw.normal_modes,raw.masses_amu).reshape(27,-1,3)
  modes=np.einsum('mac,cd->mad',modes,rotation).reshape(27,-1)
  _,_,vh=np.linalg.svd(modes,full_matrices=False);modes=vh
  mh=np.repeat(np.sqrt(raw.masses_amu),3)
  reduced=modes@(src.source_hessian_bohr/mh[:,None]/mh[None,:])@modes.T
  physical=(modes.T@reduced@modes)*mh[:,None]*mh[None,:]
  runtime,audit=anchor_native_pic_reference(runtime,src.coordinates_angstrom,physical)
  audit['raw_hessian_rigid_component_max_Eh_bohr2']=float(np.max(abs(physical-src.source_hessian_bohr)))
  audit['vibrational_eigenvalue_error']=float(np.max(abs(np.linalg.eigvalsh(reduced)-np.linalg.eigvalsh(modes@(runtime(src.coordinates_angstrom).hessian_hartree_per_bohr2/mh[:,None]/mh[None,:])@modes.T))))
  print(state,'native reference anchor',audit,flush=True)
  (directory/'anchor-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
  if audit['gradient_max_abs_Eh_bohr']>1e-7 or audit['hessian_max_abs_Eh_bohr2']>1e-6:raise RuntimeError('native reference anchor failed')
  runtime.metadata.update(population_method="PBE0/def2-SVP",population_protocol="apoc-electronic-analysis.v1",population_source_sha256=population_record["source_sha256"],reference_coordinates_angstrom=src.coordinates_angstrom.tolist())
  zero=runtime(src.coordinates_angstrom).energy_hartree
  runtime.energy_offset_hartree=float(raw.total_energy_hartree)-zero
  with (directory/'zaff2.pkl').open('wb') as stream:pickle.dump((src,f,cfg,runtime),stream)
  from matrix_architect.native_pic_field import save_native_pic_field
  save_native_pic_field(directory/'zaff2-native.json',runtime)
  e,g=asymptotic_pic_bonded_energy_gradient(f,src.primitives,src.coordinates_angstrom)
  print(state,'complete',f.cartesian_reconstruction_rms,f.equilibrium_fit_status,flush=True)
  (directory/'zaff2-summary.json').write_text(json.dumps(dict(state=state,primitive_count=len(src.primitives),coupling_count=len(f.retained_couplings),cartesian_reconstruction_rms=f.cartesian_reconstruction_rms,equilibrium_status=f.equilibrium_fit_status,nonbonded_source=src.charge_source,zaff3_complete=False),indent=2)+'\n')
