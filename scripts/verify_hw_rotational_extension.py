"""Qualify saved rotational/gap outputs using existing HW/H31 tolerances."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from full_metric_benchmark_common import require_compute_host


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True)
 a=p.parse_args();host=require_compute_host();root=a.campaign;ext=root/'rotational_extension_20261121'
 criteria_path=root/'perturbative_overtone_closure_20261121/perturbative_closure_qualification.json'
 if not criteria_path.exists():criteria_path=root.parent/'perturbative_overtone_closure_20261121/perturbative_closure_qualification.json'
 criteria=json.loads(criteria_path.read_text())['criteria']
 summary=json.loads((ext/'rotational_gap_summary.json').read_text());rows=summary['rows'];checks=[]
 for c in [r for r in rows if r['chart']=='curvilinear']:
  r=next(x for x in rows if x['chart']=='rectilinear' and (x['upper_J'],x['rotor_level'],x['gap_shift_cm'])==(c['upper_J'],c['rotor_level'],c['gap_shift_cm']))
  def amplitudes(row):
   v=np.array([complex(x['real'],x['imag']) for x in row['signed_amplitude_orders']]);return v*np.exp(-1j*np.angle(v[1]))
  x,y=amplitudes(r),amplitudes(c)
  error=abs(sum(x)-sum(y));budget=criteria['amplitude_absolute_D']+criteria['amplitude_relative']*abs(sum(y))
  hw_error=abs(r['HW_factor']-c['HW_factor']);hw_budget=criteria['HW_absolute']+criteria['HW_relative']*abs(c['HW_factor'])
  freq_error=abs(r['frequency_cm']-c['frequency_cm'])
  assert error<=budget,(r['upper_J'],r['rotor_level'],'amplitude',error,budget)
  assert hw_error<=hw_budget,(r['upper_J'],r['rotor_level'],'HW',hw_error,hw_budget)
  assert freq_error<=criteria['frequency_cm']
  for z in (r,c):
   assert abs(z['HW_factor']*z['band_rotor_reference_D2']/z['strength_D2']-1)<1e-12
   assert abs(abs(sum(amplitudes(z)))**2/z['strength_D2']-1)<1e-12
  checks.append(dict(upper_J=r['upper_J'],rotor_level=r['rotor_level'],gap_shift_cm=r['gap_shift_cm'],
    amplitude_difference_D=float(error),HW_difference=hw_error,frequency_difference_cm=freq_error,
    relative_strength_difference=abs(r['strength_D2']/c['strength_D2']-1)))
 for j in range(1,6):
  for chart in ('rectilinear','curvilinear'):
   rec=json.loads((ext/f'J{j}'/f'{chart}_physical_closed.json').read_text())
   assert len(rec['upper_parents'])==4 and rec['stretchings']=='perturbative' and rec['Q_diagonalized'] is False
   assert rec['largest_diagonalized_block']==max(map(len,rec.get('upper_parent_blocks',[[0],[1],[2,3]])))*(2*j+1)
 normalization_corrections=[]
 for chart in ('rectilinear','curvilinear'):
  old=json.loads((root/'perturbative_overtone_closure_20261121'/f'{chart}_HW_closed.json').read_text())['rows']
  new=json.loads((ext/'J1'/f'{chart}_HW_closed.json').read_text())['rows']
  for x in old:
   y=next(z for z in new if (z['parent'],z['rotor_level'])==(x['parent'],x['rotor_level']))
   # The endpoint-phase repair intentionally changes the reference, not
   # physical amplitudes, strengths, frequencies or the molecular field.
   assert abs(x['strength_D2']-y['strength_D2'])<1e-14
   assert abs(x['frequency_cm']-y['frequency_cm'])<1e-10
   normalization_corrections.append(dict(chart=chart,band=x['band'],rotor_level=x['rotor_level'],
       previous_HW=x['HW_factor'],corrected_HW=y['HW_factor'],
       previous_reference_D2=x['band_rotor_reference_D2'],corrected_reference_D2=y['band_rotor_reference_D2']))
 report=dict(host=host,scope='fixed-field perturbative coordinate consistency, normalization and gap sensitivity; not absolute intensity validation',
  accepted=True,criteria=criteria,acceptance_changed=False,new_electronic_jobs=0,new_molecular_cases=8,
  reused_J1_and_vector_checkpoints=True,maximum_upper_J=5,upper_vibrational_parents=4,
  largest_diagonalized_resonant_block=rec['largest_diagonalized_block'],stretchings='perturbative',Q_diagonalized=False,
  tested_R_C_pairs=len(checks),J1_strength_and_frequency_regression=True,
  normalization_corrections=normalization_corrections,
  maximum_relative_strength_difference=max(c['relative_strength_difference'] for c in checks),
  maximum_frequency_difference_cm=max(c['frequency_difference_cm'] for c in checks),
  maximum_HW_difference=max(c['HW_difference'] for c in checks),
  maximum_amplitude_difference_D=max(c['amplitude_difference_D'] for c in checks),
  scientific_tests=(ext/'verification_tests.log').read_text().strip(),checks=checks,
  source_fingerprints={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'scripts').glob('*hw*py') if f.is_file()})
 (ext/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k not in ('checks','source_fingerprints')},indent=2))

if __name__=='__main__':main()
