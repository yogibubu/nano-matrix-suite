"""Comments 1 and 5: exact spin examples and frozen-reference sensitivity.

Small matrix algebra and recombination of existing energy records only.
No optimization, electronic acquisition, or change of the adopted formula.
"""
import hashlib,json
from pathlib import Path
import numpy as np
EV=27.211386245988


def energy(record,d,n0=5.,reduction=2.,power=6):
 scale=1.-1./(n0-reduction)
 a=1./n0;chi=min(1.,(d/scale)**power);b=1./(n0-reduction*chi);e=record['energies_hartree']
 return a*e['CASSCF']+(1-a)*e['tPBE']+(b-a)*record['Kos']+a*(1-chi)*record['Css']+(a-b*chi)*record['Cos']


def spin_examples():
 annihilators=[]
 for p in range(4):
  x=np.zeros((16,16))
  for n in range(16):
   if n&(1<<p):x[n^(1<<p),n]=(-1)**((n&((1<<p)-1)).bit_count())
  annihilators.append(x)
 number=[a.T@a for a in annihilators];sz=.5*(number[0]-number[1]+number[2]-number[3]);plus=annihilators[0].T@annihilators[1]+annihilators[2].T@annihilators[3];s2=sz@sz+.5*(plus@plus.T+plus.T@plus)
 block=[6,9];values,u=np.linalg.eigh(s2[np.ix_(block,block)]);np.testing.assert_allclose(values,[0,2],atol=1e-14)
 states={}
 for name,bit in [('closed_shell',3),('triplet_Mplus1',5),('triplet_Mminus1',10)]:
  states[name]=np.eye(16)[bit]
 for name,i in [('open_shell_singlet',0),('triplet_M0',1)]:
  c=np.zeros(16);c[block]=u[:,i];states[name]=c
 rows={}
 for name,c in states.items():
  gamma=np.array([[c@(annihilators[q].T@annihilators[p])@c for q in range(4)] for p in range(4)]);index=float(np.trace(gamma-gamma@gamma)/2)
  rows[name]=dict(I=index,S2=float(c@s2@c),Ms=float(c@sz@c),spin_orbital_occupations=np.diag(gamma).tolist())
 for name,expected in [('closed_shell',0),('open_shell_singlet',.5),('triplet_M0',.5),('triplet_Mplus1',0),('triplet_Mminus1',0)]:np.testing.assert_allclose(rows[name]['I'],expected,atol=1e-14)
 return rows


def main():
 root=Path(__file__).resolve().parents[3];base=root/'docs/research/mr_pbe';out=base/'excited_state_comment_checks';out.mkdir(exist_ok=True)
 load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 source=base/'reference_spectral_benchmark/molecular_validation.json';r=load(source);cases={};current=load(out/'rational_mixing_results.json')
 for name,c in r['cases'].items():cases[name]=dict(D=c['descriptor'],records=[r['state_records'][s['key'].removeprefix('molecular/')] for s in c['states']],labels=[s['key'].rsplit('/',1)[1] for s in c['states']],expected=np.diag(c['operator_hartree']))
 indolepath=out/'indole_sensitivity_input.json';indole=load(indolepath);states=list(indole['states'].values());indole_reference=load(base/'reference_spectral_mc/validation.json')['indole']
 for i,s in enumerate(states):
  e=s['energy_record'];cas=indole_reference['reference_eigenvalues_hartree'][i]
  e['energies_hartree']=dict(CASSCF=cas,tPBE=(e['average20_energy']-.2*cas)/.8)
 cases['indole']=dict(D=indole_reference['ensemble_index'],records=[s['energy_record'] for s in states],labels=['S0','Lb','La'],expected=np.diag(current['applications']['indole']['operator_hartree']))
 pyrpath=base/'reference_spectral_benchmark/pyridine_cas87.json';pyr=load(pyrpath);cases['pyridine']=dict(D=pyr['descriptor'],records=[load(base/'reference_spectral_benchmark/pyridine_cas87_state_records'/(s+'.json')) for s in ['A1','B1','B2']],labels=['A1','B1','B2'],expected=np.diag(current['applications']['pyridine']['operator_hartree']))
 def evaluate(params):
  gaps={}
  for name,c in cases.items():
   energies=np.array([energy(p,c['D'],**params) for p in c['records']]);gaps[name]=(energies-energies[0])*EV
  return gaps
 reference=evaluate({})
 for name,c in cases.items():np.testing.assert_allclose([energy(p,c['D']) for p in c['records']],c['expected'],atol=1e-10,rtol=0)
 def measures(gaps):
  errors=[]
  for row in r['rows']:
   name=row['lower'].rsplit('/',1)[0];j=cases[name]['labels'].index(row['upper'].rsplit('/',1)[1]);errors.append(abs(gaps[name][j]-row['reference_ev']))
  return dict(molecular_MAE_ev=float(np.mean(errors)),indole_Lb_ev=float(gaps['indole'][1]),indole_La_ev=float(gaps['indole'][2]),indole_gap_ev=float(gaps['indole'][2]-gaps['indole'][1]),pyridine_npi_ev=float(gaps['pyridine'][1]),pyridine_pipi_ev=float(gaps['pyridine'][2]),pyridine_gap_ev=float(gaps['pyridine'][2]-gaps['pyridine'][1]))
 rows=[dict(parameter='baseline',relative_change=0.,value=None,**measures(reference))]
 for parameter,value in [('n0',5.),('reduction',2.),('power',6.)]:
  for change in [-.01,.01]:
   actual=value*(1+change);gaps=evaluate({parameter:actual});shift=max(float(np.max(abs(gaps[n]-reference[n]))) for n in gaps)
   rows.append(dict(parameter=parameter,relative_change=change,value=actual,max_excitation_shift_ev=shift,**measures(gaps)))
 for power in [4,8]:
  gaps=evaluate(dict(power=power));shift=max(float(np.max(abs(gaps[n]-reference[n]))) for n in gaps)
  rows.append(dict(parameter='power_control',relative_change=(power-6)/6,value=power,max_excitation_shift_ev=shift,**measures(gaps)))
 # Independent finite-difference checks of all continuous energy derivatives below the cap.
 errors=[]
 for c in cases.values():
  d=c['D'];scale=2./3;x=min(1.,(d/scale)**6)
  for p in c['records']:
   e=p['energies_hartree'];a=.2;b=1./(5-2*x)
   da=e['CASSCF']-e['tPBE']-p['Kos']+(1-x)*p['Css']+p['Cos'];db=p['Kos']-x*p['Cos']
   d_dx=2*b*b*db-a*p['Css']-b*p['Cos']
   dx_ds=-6*x/scale if d<scale else 0.
   analytic=dict(n0=-a*a*da-b*b*db+d_dx*dx_ds/9,reduction=x*b*b*db-d_dx*dx_ds/9,power=d_dx*(x*np.log(d/scale) if 0<d<scale else 0))
   for key,val in [('n0',5.),('reduction',2.),('power',6.)]:
    step=1e-5;numeric=(energy(p,d,**{key:val+step})-energy(p,d,**{key:val-step}))/(2*step);errors.append(abs(numeric-analytic[key]));assert abs(numeric-analytic[key])<1e-7
 d=cases['indole']['D'];scale=2./3;spin=spin_examples();output=dict(status='PASS',request=dict(driver_sha256=sha(__file__),molecular_source_sha256=sha(source),indole_source_sha256=sha(indolepath),pyridine_source_sha256=sha(pyrpath),relative_parameter_variation=.01,shape_controls=[4,6,8],normalizer='1-1/(n0-reduction)',orbital_optimization=False,parameter_fitting=False,response_correction_included=False),spin_examples=spin,sensitivity=rows,max_derivative_check_error_hartree=max(errors),cap=dict(indole_D=d,scale=scale,distance=scale-d,relative_distance=(scale-d)/d,indole_chi=min(1.,(d/scale)**6),chi_left_derivative_at_scale=6/scale,chi_right_derivative_at_scale=0),scope='Vertical singlet energies on unchanged references; the index includes spin coupling. Sensitivity includes prescribed powers 4, 6, 8 and does not include orbital reoptimization.')
 (out/'spin_and_sensitivity.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(dict(spin_examples=spin,sensitivity=rows,cap=output['cap']),indent=2))


if __name__=='__main__':main()
