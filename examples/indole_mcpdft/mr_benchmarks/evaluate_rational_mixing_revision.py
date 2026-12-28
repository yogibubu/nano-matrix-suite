"""Recombine every retained reference with the prespecified rational law.

The same sigma-hole projection is applied to all selected n-pi* systems.
No target enters coefficients, response strengths or state assignment.
"""
import hashlib,itertools,json
from pathlib import Path
import numpy as np
import pbe_family_bridge as bridge
EV=27.211386245988


def expanded(record,d):
 c=bridge.coefficients(d);a=c['exchange'];b=c['CAS_antiparallel'];x=c['chi'];e=record['energies_hartree']
 return a*e['CASSCF']+(1-a)*e['tPBE']+(b-a)*record['Kos']+a*(1-x)*record['Css']+(a-b*x)*record['Cos']


def main():
 root=Path(__file__).resolve().parents[3];base=root/'docs/research/mr_pbe';out=base/'excited_state_comment_checks';report=base/'reference_spectral_benchmark';load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 protocol=out/'rational_mixing_protocol.json';assert load(protocol)['status']=='PRESPECIFIED_BEFORE_NEW_ERRORS'
 dataset=load(report/'molecular_validation.json');assert dataset['request']['mixing_law']=='b=1/(5-2*chi)' and dataset['request']['coefficient_owner_sha256']==sha(bridge.__file__)
 rawindole=load(out/'indole_sensitivity_input.json');oldindole=load(base/'reference_spectral_mc/validation.json')['indole'];indole_records=[]
 for i,s in enumerate(rawindole['states'].values()):
  r=dict(s['energy_record']);cas=oldindole['reference_eigenvalues_hartree'][i];r['energies_hartree']=dict(CASSCF=cas,tPBE=(r['average20_energy']-.2*cas)/.8);indole_records.append(r)
 pyr=load(report/'pyridine_cas87.json');pyr_records=[load(report/'pyridine_cas87_state_records'/(s+'.json')) for s in ['A1','B1','B2']]
 applications={}
 for name,d,records in [('indole',oldindole['ensemble_index'],indole_records),('pyridine',pyr['descriptor'],pyr_records)]:
  energies=np.array([bridge.state_energy(r,d) for r in records]);independent=np.array([expanded(r,d) for r in records]);np.testing.assert_allclose(energies,independent,atol=1e-10,rtol=0)
  applications[name]=dict(descriptor=d,coefficients=bridge.coefficients(d),operator_hartree=np.diag(energies).tolist(),excitation_ev=((energies[1:]-energies[0])*EV).tolist(),records=records)
 ingredients=load(out/'sigma_hole_ingredients.json');assert ingredients['status']=='PASS' and not ingredients['request']['uses_target_energies'];responses={};rng=np.random.default_rng(20261224)
 for name,s in ingredients['systems'].items():
  d=s['descriptor'];baseline=np.array([bridge.state_energy(r,d) for r in s['baseline_records']]);relaxed=np.array([bridge.state_energy(r,d) for r in s['relaxed_records']]);n=np.array(s['number_operator']);j=s['selected_npi_root'];loss=n[0,0]-n[j,j]
  for records,energy in [(s['baseline_records'],baseline),(s['relaxed_records'],relaxed)]:np.testing.assert_allclose(energy,[expanded(r,d) for r in records],atol=1e-10,rtol=0)
  work=float(((baseline[j]-baseline[0])-(relaxed[j]-relaxed[0]))*EV);eta=work/loss;h=np.diag(baseline)+eta/EV*(n-n[0,0]*np.eye(len(n)));values,u=np.linalg.eigh(h)
  assignment=max(itertools.permutations(range(len(n))),key=lambda p:sum(abs(u[i,p[i]])**2 for i in range(len(n))));assigned=values[list(assignment)];assert assigned[0]==min(values)
  before=(baseline[1:]-baseline[0])*EV;after=(assigned[1:]-assigned[0])*EV
  q=np.linalg.qr(rng.normal(size=h.shape)+1j*rng.normal(size=h.shape))[0];cov=float(np.max(abs(np.linalg.eigvalsh(q.conj().T@h@q)-values)));assert cov<1e-10
  responses[name]=dict(descriptor=d,coefficients=bridge.coefficients(d),selected_npi_root=j,occupation_loss=float(loss),kappa_ev=work,eta_ev=float(eta),baseline_excitation_ev=before.tolist(),corrected_excitation_ev=after.tolist(),full_sigma_excitation_ev=((relaxed[1:]-relaxed[0])*EV).tolist(),corrected_operator_hartree=h.tolist(),number_operator=n.tolist(),assignment=list(assignment),state_assignment_weights=[float(abs(u[i,assignment[i]])**2) for i in range(len(n))],projection_remainder_ev=float(after[j-1]-before[j-1]+work),covariance_error_hartree=cov)
 rows=[]
 for r in dataset['rows']:
  name=r['lower'].split('/')[1];j=[s['key'] for s in dataset['cases']['molecular/'+name]['states']].index(r['upper']);value=responses[name]['corrected_excitation_ev'][j-1] if name in responses else r['model_ev']
  if name in responses:np.testing.assert_allclose(responses[name]['baseline_excitation_ev'][j-1],r['model_ev'],atol=1e-9,rtol=0)
  rows.append(dict(id=r['id'],system=name,reference_ev=r['reference_ev'],tPBE0_ev=r['tPBE0_ev'],unrelaxed_ev=r['model_ev'],with_sigma_hole_ev=float(value)))
 mae=lambda field:float(np.mean([abs(r[field]-r['reference_ev']) for r in rows]))
 result=dict(status='PASS',request=dict(driver_sha256=sha(__file__),bridge_owner_sha256=sha(bridge.__file__),protocol_sha256=sha(protocol),molecular_source_sha256=sha(report/'molecular_validation.json'),sigma_ingredients_sha256=sha(out/'sigma_hole_ingredients.json'),parameter_fitting=False,scope='Existing fixed singlet reference sets and all six selected carbonyl/diazine n-pi* entries, plus separate pyridine application.'),applications=applications,responses=responses,rows=rows,statistics={k:dict(n=9,MAE_ev=mae(k)) for k in ['tPBE0_ev','unrelaxed_ev','with_sigma_hole_ev']})
 (out/'rational_mixing_results.json').write_text(json.dumps(result,indent=2)+'\n')
 print('RATIONAL RECOMBINATION PASS',json.dumps(result['statistics']))
 print('APPLICATIONS',[(n,r['coefficients']['CAS_antiparallel'],r['excitation_ev']) for n,r in applications.items()])
 print('SIGMA RESPONSES',[(n,r['eta_ev'],r['baseline_excitation_ev'],r['corrected_excitation_ev']) for n,r in responses.items()])


if __name__=='__main__':main()
