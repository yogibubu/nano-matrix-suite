"""Audit actual source identities and observable replacement, without new QM."""
from datetime import datetime,timezone
import hashlib,json,os
import numpy as np
from fit_three_hydrogen_surface import ROOT,BASE,save,evaluate
from matrix_trinity.rectilinear_rovibrational import contract_hybrid_deltavib
from matrix_smith import read_gic_definition_from_xyzin,evaluate_gic_values

def main():
 if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote qualification only')
 out=BASE/'validation_source_chain';z=np.load(BASE/'native_modal_source_3D.npz');model=json.loads((BASE/'analytic_fit_lowenergy/selected_potential.json').read_text());counter=json.loads((BASE/'matched_counterterms_3D/results.json').read_text());q=z['q'];zero=np.argmin(np.linalg.norm(q,axis=1));active=z['active_modes'];H=z['hessian_hartree_per_q2'][zero][np.ix_(active,active)]*219474.6313632;origin=evaluate(model,np.zeros((1,3)))[:,0];orders=[(i,j) for i in range(3) for j in range(i,3)];expected=np.array([0.,0.,0.,0.,*[H[i,j] for i,j in orders]]);anchor_error=float(max(abs(origin-expected)));rows=[]
 for label,row in counter.items():
  path=ROOT/'isotope_fields/transformed'/f'{label}.npz';source=np.load(path);alpha=np.load(ROOT/'isotope_fields/transformed'/f'{label}_alpha.npz')['alpha_MHz'];full=-.5*alpha.sum(axis=0);c=np.array(row['model_VPT2_MHz']);reference=contract_hybrid_deltavib(alpha,model_vpt2_mhz=c,additive_dvr_mhz=c);error=float(max(abs(reference['delta_vib_mhz']-full)));digest=hashlib.sha256(path.read_bytes()).hexdigest();rows.append(dict(label=label,field_shape_F2=list(source['F2'].shape),field_shape_F3=list(source['F3'].shape),field_shape_F4=list(source['F4'].shape),field_source_unchanged=digest==row['source_field_sha256'],harmonic_replacement_identity_error_MHz=error,metric_Richardson_change_MHz=row['Richardson_change_MHz'],alpha_rows=len(alpha)))
 provenance=json.loads((BASE/'analytic_fit_lowenergy/source_provenance.json').read_text());missing=[];changed=[];dipole_derivatives=0
 for name,digest in provenance['source_sha256'].items():
  path=ROOT/name
  if not path.exists():missing.append(name);continue
  if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:changed.append(name)
  p=np.load(path);jac=p['dipole_jacobian_au_per_bohr'];dipole_derivatives+=int(jac.shape==(3,18) and np.all(np.isfinite(jac)))
 cfg=np.load(BASE/'chart_3D.npz');definition=read_gic_definition_from_xyzin(ROOT/'DVR_NH2/smith.xyzin');native_zero=evaluate_gic_values(definition,coordinates_angstrom=cfg['reference_A']);coordinate_errors=[]
 for point,x in zip(q,z['geometry_A']):
  displacement=evaluate_gic_values(definition,coordinates_angstrom=x)-native_zero
  for i,gic in enumerate(definition.gics):
   if gic.family=='TORSION':displacement[i]=(displacement[i]+np.pi)%(2*np.pi)-np.pi
  coordinate_errors.append(float(np.max(abs(displacement-cfg['sonic_displacement_per_q']@point))))
 coordinate_error=max(coordinate_errors)
 expected_count=95;passed=bool(len(q)==expected_count and len(provenance['source_sha256'])==expected_count and dipole_derivatives==expected_count and not missing and not changed and anchor_error<1e-8 and coordinate_error<1e-8 and all(r['alpha_rows']==12 and r['field_shape_F4']==[12]*4 and r['field_source_unchanged'] and r['harmonic_replacement_identity_error_MHz']<1e-10 and r['metric_Richardson_change_MHz']<1e-3 for r in rows))
 report=dict(passed=passed,host=os.uname().nodename,updated_utc=datetime.now(timezone.utc).isoformat(),source_points=len(q),source_payloads_verified=expected_count-len(missing)-len(changed),dipole_derivative_payloads=dipole_derivatives,missing=missing,changed=changed,origin_E_G_H_anchor_error_cm=anchor_error,maximum_native_source_coordinate_error=coordinate_error,source_QM_jobs_after_approved_32=0,rows=rows,formula='full molecular VPT2 - matched reduced-model VPT2 + isotope-specific 3D DVR',cubic_field_exclusions=[],quartic_coverage_note='Complete transformation of the supplied model; Gaussian unprinted quartic entries remain explicitly zero, as documented in the original source archive.',final_DeltaVib_ready=False)
 save(out/'result.json',report);print(json.dumps(report,indent=2))
 if not passed:raise RuntimeError('Source chain qualification did not pass')
if __name__=='__main__':main()
