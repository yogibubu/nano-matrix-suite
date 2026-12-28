"""SE-anchored dual-level HW field from existing CC harmonic literature.

Local valence derivative transfer, not a Taylor translation of the DFT PES.
Reuse the existing Cartesian mode owner, dual-level harmonic replacement,
full-jet pullback and KeyMaker literature-curvature ledger. No electronic jobs.
"""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np
from scipy.optimize import linear_sum_assignment
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import FluoroethyleneGeometry,BOHR
from matrix_qm.normal_modes import cartesian_normal_modes_from_hessian,HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.reference_consistent_composite import pullback_potential_jet
from matrix_trinity.dual_level import with_cartesian_harmonic_field
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.higher_level_curvatures import prepare_higher_level_curvature_update
from matrix_core.protocol_library import load_keymaker_protocol_library
EH=219474.6313705


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(np.ascontiguousarray(value,dtype='<f8').tobytes()).hexdigest()


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
 p.add_argument('--geometry',type=Path,required=True);p.add_argument('--literature',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--harmonic-manifest',type=Path);a=p.parse_args();host=require_compute_host()
 a.output.mkdir(exist_ok=True,parents=True)
 if (a.output/'hybrid_receipt.json').exists():
  saved=json.loads((a.output/'hybrid_receipt.json').read_text())
  if a.harmonic_manifest and saved.get('harmonic_manifest_sha256')!=sha(a.harmonic_manifest):raise ValueError('harmonic source changed; preserve completed campaign')
  print('RESUME_HYBRID');return
 old=json.loads((a.source/'reference.json').read_text());g_old=FluoroethyleneGeometry(old)
 fieldpath=a.source/'field_curvilinear_fit_derivative_only_tracecal4.npz';source=np.load(fieldpath)
 cc=np.array([481.,725.,872.,943.,954.,1179.,1332.,1418.,1700.,3178.,3221.,3282.])
 conventional=np.array([9,12,11,8,10,7,6,5,4,3,2,1]);n=12
 info=dict(primary_source='Tasinato PhD thesis (2010), chapter 8; related DOI 10.1021/jp808556e',table='8.6, cc-pVQZ column',artifact_name='Tasinato2010_thesis.pdf',basis='cc-pVQZ',core_treatment='frozen core for anharmonic part; harmonic core scope not separately stated in retrieved section',uncertainty_cm=.5,update_id='HW-SE-CCQZ-20261121')
 if a.harmonic_manifest:
  supplied=json.loads(a.harmonic_manifest.read_text())
  if supplied['mode_labels']!=conventional.tolist():raise ValueError('literature assignment order differs')
  cc=np.asarray(supplied['harmonic_frequencies_cm'],float)
  if cc.shape!=(12,) or np.any(cc<=0) or not np.all(np.isfinite(cc)):raise ValueError('twelve finite positive harmonic frequencies required')
  info.update(supplied['source'])

 rows=a.geometry.read_text().splitlines();assert int(rows[0])==6
 symbols=[line.split()[0] for line in rows[2:8]];assert symbols==['F','C','H','C','H','H']
 xyz=np.array([[float(x) for x in line.split()[1:4]] for line in rows[2:8]])[[3,1,0,5,4,2]]/BOHR
 masses=np.array(old['masses_amu']);xyz-=np.average(xyz,axis=0,weights=masses)
 origin=np.array(old['reference_xyz_bohr']);u,_,vt=np.linalg.svd((xyz*masses[:,None]).T@origin)
 xyz=xyz@(u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt)
 inertia=np.einsum('a,ai,ai->',masses,xyz,xyz)*np.eye(3)-np.einsum('a,ai,aj->ij',masses,xyz,xyz)
 _,body=np.linalg.eigh(inertia)
 for k in range(3):
  if body[k,k]<0:body[:,k]*=-1
 assert np.linalg.det(body)>0
 xyz=xyz@body
 tangent=np.einsum('aik,ij->ajk',np.array(old['tangent_bohr']),body)
 wold=np.array(old['frequencies_cm']);gamma=np.sqrt(wold*EH)/HESSIAN_EIGENVALUE_TO_CM
 old_modes=tangent*np.sqrt(masses)[:,None,None]*gamma[None,None,:]
 root=np.sqrt(np.repeat(masses,3));e=old_modes.reshape(18,n)
 h=root[:,None]*(e@np.diag((wold/HESSIAN_EIGENVALUE_TO_CM)**2)@e.T)*root[None,:]
 result=cartesian_normal_modes_from_hessian(h,masses,xyz)
 se_modes=np.asarray(result.mass_weighted_modes).reshape(n,18).T
 overlap=e.T@se_modes;ii,jj=linear_sum_assignment(-abs(overlap)**2);matched=jj[np.argsort(ii)]
 se_modes=se_modes[:,matched]
 for k in range(n):
  if e[:,k]@se_modes[:,k]<0:se_modes[:,k]*=-1
 diagonal=np.diag(e.T@se_modes)
 if min(abs(diagonal))<.98:raise ValueError(('SE mode correspondence failed',diagonal))
 gamma_cc=np.sqrt(cc*EH)/HESSIAN_EIGENVALUE_TO_CM
 new_tangent=(se_modes/root[:,None]/gamma_cc[None,:]).reshape(6,3,n)
 rec=dict(old,reference_xyz_bohr=xyz.tolist(),tangent_bohr=new_tangent.tolist(),frequencies_cm=cc.tolist(),
  reference_kind='user SE geometry / assigned CCSD(T) harmonic frequencies / transferred revDSD anharmonic field',
  geometry_sha256=sha(a.geometry),force_policy='retain transferred source residual forces; no electronic stationarity claim')
 geom=FluoroethyleneGeometry(rec)
 linear=np.linalg.solve(g_old.normal_chart,geom.normal_chart)
 maps=(linear,np.zeros((n,)*3),np.zeros((n,)*4),np.zeros((n,)*5))
 potential=pullback_potential_jet([np.array(0.)]+[source[f'force{i}_cm'] for i in range(1,5)],maps)
 dipoles=[]
 for k in range(3):
  jet=[source[f'dipole{i}_debye'][k] for i in range(4)]+[np.zeros((n,)*4)]
  dipoles.append(pullback_potential_jet(jet,maps)[:4])
 dp=[np.einsum('ba,b...->a...',body,np.stack([dipoles[k][i] for k in range(3)])) for i in range(4)]
 # Full shared-tangent high-level harmonic model; no scalar frequency added
 # to an anharmonic origin and no second application of the update.
 hhigh=root[:,None]*(se_modes@np.diag((cc/HESSIAN_EIGENVALUE_TO_CM)**2)@se_modes.T)*root[None,:]
 metric=np.diag(HESSIAN_EIGENVALUE_TO_CM**2/(cc*EH))
 low=SonicVPT2Input(potential[2]/EH,potential[3]/EH,potential[4]/EH,
      metric,np.zeros((n,)*3),np.zeros((n,)*4),0.,'full')
 hybrid=with_cartesian_harmonic_field(low,hhigh,new_tangent.reshape(18,n))
 target=hybrid.harmonic_sonic*EH
 if np.max(abs(target-np.diag(cc)))>1e-5:raise ValueError('CC harmonic normalization failed')
 np.savez_compressed(a.output/'transferred_source.npz',**{f'F{i}':v for i,v in enumerate(potential)})
 for file,name in ((a.geometry,'vinyl_fluoride_SE.xyz'),(a.literature,info['artifact_name'])):shutil.copy2(file,a.output/name)
 parent=a.output/'transferred_source.npz'
 reference=dict(geometry_sha256=digest(xyz),coordinate_sha256=digest(new_tangent),masses_sha256=digest(masses),
  parent_field_sha256=sha(parent),atom_order=old['atomic_numbers'],isotopologue='12C2-1H3-19F',conformer='planar vinyl fluoride',
  normalization='dimensionless_q_G0_diagonal_omega_ref_cm')
 mode_rows=[]
 for k,con in enumerate(conventional):
  sym="A'" if old['mode_reflection_characters'][k]==1 else 'A"'
  mode_rows.append(dict(mode_id=k,route='literature_harmonic',source_artifact_id='cc_table',source_mode_id=int(con),
   source_isotopologue=reference['isotopologue'],source_conformer=reference['conformer'],symmetry=sym,source_symmetry=sym,
   near_degenerate=False,assignment_evidence='Conventional symmetry/valence assignment; source Cartesian mode continued to SE with squared overlaps recorded; mode shapes explicitly assumed lower-level',
   current_curvature_cm=float(potential[2][k,k]),reference_frequency_cm=float(cc[k]),
   primary_source=info['primary_source'],table=info['table'],row=f'omega_{con}',
   frequency_kind='unscaled_harmonic',frequency_cm=float(cc[k]),frequency_uncertainty_cm=info['uncertainty_cm'],maximum_frequency_uncertainty_cm=info['uncertainty_cm'],
   mode_shape_policy='explicitly_assumed_same_direction'))
 request=dict(schema='matrix.trinity.higher_level_curvature_request.v1',
  protocol_sha256=load_keymaker_protocol_library().resolve('trinity-higher-level-curvatures.v1').sha256,
  update_id=info['update_id'],applied_update_ids=[],reference=reference,
  electronic_level=dict(method='CCSD(T)',basis=info['basis'],core_treatment=info['core_treatment'],triples_scaling='unscaled (T)',relativistic_scope='nonrelativistic'),
  experimental_fundamentals_used=False,modes=mode_rows,
  artifacts=[dict(id='parent',path=parent.name,sha256=sha(parent)),dict(id='cc_table',path=info['artifact_name'],sha256=sha(a.literature))])
 ledger=prepare_higher_level_curvature_update(request,artifact_root=a.output)
 (a.output/'curvature_request.json').write_text(json.dumps(request,indent=2)+'\n')
 (a.output/'curvature_ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
 # Explicit full-Hessian shared-tangent replacement owner applies the
 # reconstructed harmonic matrix; the literature ledger independently checks
 # the diagonal normalization and one-to-one assignments.
 for k,row in enumerate(ledger['rows']):assert abs(target[k,k]-row['target_curvature_cm'])<1e-5
 f=list(potential);f[2]=target
 np.savez_compressed(a.output/'field_hybrid_se_cc.npz',**{f'force{i}_cm':f[i] for i in range(1,5)},
  **{f'dipole{i}_debye':dp[i] for i in range(4)},polynomial_chart='curvilinear',force4_coverage='full',dipole3_coverage='full')
 rec['residual_modal_gradient_cm']=f[1].tolist()
 (a.output/'reference.json').write_text(json.dumps(rec,indent=2)+'\n')
 receipt=dict(host=host,source_field_sha256=sha(fieldpath),geometry_sha256=sha(a.geometry),literature_sha256=sha(a.literature),
  output_field_sha256=sha(a.output/'field_hybrid_se_cc.npz'),harmonic_manifest_sha256=(sha(a.harmonic_manifest) if a.harmonic_manifest else None),harmonic_source=info,new_electronic_jobs=0,SE_atom_permutation=[3,1,0,5,4,2],
  mode_labels=conventional.tolist(),harmonic_frequencies_cm=cc.tolist(),mode_shape_policy='lower-level Cartesian eigenvectors continued to SE; not published CC eigenvectors',
  SE_mode_diagonal_overlaps=diagonal.tolist(),local_valence_transfer=linear.tolist(),
  model_definition='SE anchored local log-valence expansion; transfer cubic/quartic and dipole tensors through common valence increments; full stationary CC quadratic identified with shared tangent; retain source residual F1',
  not_a_translation_of_DFT_PES=True,maximum_transferred_force_cm=float(np.max(abs(f[1]))),
  maximum_linear_stationary_shift_estimate=float(np.max(abs(np.linalg.solve(target,f[1])))),
  harmonic_owner='matrix_trinity.dual_level.with_cartesian_harmonic_field',
  coordinate_owner='matrix_trinity.reference_consistent_composite.pullback_potential_jet',
  kinetic_owner='FluoroethyleneGeometry/full_metric at the SE geometry; Coriolis recomputed in the transferred low-level tangent',
  no_variational_stretchings=True,upper_vibrational_parents=4)
 (a.output/'retained_partition.json').write_text(json.dumps(dict(upper_parent_blocks=[[0],[1,2,3]],reason='Retain the close nu8/nu10 Coriolis pair with 2nu9 inside the unchanged four-parent model; all stretching excitations remain perturbative',maximum_vibrational_parents=4,maximum_resonant_vibrational_parents=3,maximum_angular_dimension_J5=33),indent=2)+'\n')
 (a.output/'hybrid_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__':main()
