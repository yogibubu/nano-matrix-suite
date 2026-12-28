"""Finite saved-operator gap controls, reusing the existing HW normalizer.

No new field, dressing, selection, or vibrational space. Shift only the
retained overtone diagonal after canonical dressing, keeping effective
off-diagonal couplings and dipole fixed. This is sensitivity, not a PES fit.
"""
from pathlib import Path
import argparse,json,subprocess,sys
import numpy as np
from scipy.linalg import eigh
from normalise_polyad_hw import array
from calculate_normal_polyad_hw import encoded
from full_metric_benchmark_common import require_compute_host


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign
    ext=root/'rotational_extension_20261121';old=root/'perturbative_overtone_closure_20261121'
    source=root/'perturbative_normal_20261121_axial'
    base=json.loads((old/'curvilinear_HW_closed.json').read_text())
    origins=base['rotationless_origins_cm'];gap=origins[3]-origins[2]
    experimental=dict(nu8_cm=928.117419,nu10_cm=929.486603,two_nu9_cm=968.7055,
        source='Tasinato et al., J. Phys. Chem. A 110, 13412 (2006), Table 5',doi='10.1021/jp064013w')
    expgap=experimental['two_nu9_cm']-experimental['nu10_cm']
    cc_fundamental9,cc_fundamental10,cc_x99=480.4,930.2,1.3
    cc_overtone=2*cc_fundamental9+2*cc_x99
    cc_gap=cc_overtone-cc_fundamental10
    shifts=[-5.,-2.,0.,2.,5.,expgap-gap,cc_gap-gap]
    summary=dict(host=host,new_electronic_jobs=0,P_vibrational_parents=4,
        gap_definition='rotationless dressed overtone minus out-of-plane fundamental',
        nominal_gap_cm=gap,experimental=experimental,experimental_gap_cm=expgap,
        CC_reference=dict(nu9_cm=cc_fundamental9,nu10_cm=cc_fundamental10,x99_cm=cc_x99,
            derived_overtone_cm=cc_overtone,derived_gap_cm=cc_gap,
            source='Tasinato PhD thesis (2010), Tables 8.2 and 8.7; quadratic CCSD(T)/cc-pVQZ and anharmonic CCSD(T)/cc-pVTZ',
            derivation='E(2nu9)-E(0)=2nu9+2x99; rounded published quantities; no new field assembled'),
        sensitivity_definition='post-dressing overtone diagonal shift; fixed effective couplings and dipole; no statistical uncertainty inferred',
        rows=[],coordinate_checks=[])
    for ju in range(1,6):
      d=ext/f'J{ju}'
      if not (d/'curvilinear_HW_closed.json').exists():raise FileNotFoundError(d)
      for chart in ('rectilinear','curvilinear'):
        rec=json.loads((d/f'{chart}_physical_closed.json').read_text());nr=2*ju+1
        for k,shift in enumerate(shifts):
          folder=d/f'gap_{k}';folder.mkdir(exist_ok=True)
          target=folder/f'{chart}.json';normal=folder/f'{chart}_HW.json'
          h=list(map(array,rec['upper_hamiltonian_orders_cm']))
          h[2]=h[2].copy();h[2][3*nr:4*nr,3*nr:4*nr]+=shift*np.eye(nr)
          el,vl=eigh(sum(map(array,rec['lower_hamiltonian_orders_cm'])))
          eu,vu=eigh(sum(h));mom=[vl.conj().T@v@vu for v in map(array,rec['retained_moment_orders_debye'])]
          shifted=dict(rec,gap_sensitivity_shift_cm=shift,gap_control=True,
            upper_hamiltonian_orders_cm=[encoded(v) for v in h],
            upper_eigenvectors=encoded(vu),lower_eigenvectors=encoded(vl),
            lower_energies_cm=el.tolist(),upper_energies_cm=eu.tolist(),
            frequencies_cm=(eu-el[0]).tolist(),moment_orders_debye=[encoded(v) for v in mom],
            line_strengths_D2=(abs(sum(mom)[0])**2).tolist())
          target.write_text(json.dumps(shifted,indent=2)+'\n')
          subprocess.run([sys.executable,str(Path(__file__).with_name('normalise_polyad_hw.py')),
            '--physical',str(target),'--reference',str(old/f'{chart}_vector_closed.json'),
            '--operators',str(source/f'operators_{chart}.npz'),'--output',str(normal)],
            check=True,stdout=subprocess.DEVNULL)
          for row in json.loads(normal.read_text())['rows']:
            if row['band']==3 and row['lower_level']==0 and row['rotor_level'] in (0,1):
              summary['rows'].append(dict(row,chart=chart,gap_shift_cm=shift,
                nominal_gap_control_cm=gap+shift,experimental_gap_control=k==5,CC_gap_control=k==6))
      r=json.loads((d/'rectilinear_HW_closed.json').read_text())['rows']
      c=json.loads((d/'curvilinear_HW_closed.json').read_text())['rows']
      ri={(tuple(x['parent']),x['lower_level'],x['rotor_level']):x for x in r}
      checks=[]
      for x in c:
        key=(tuple(x['parent']),x['lower_level'],x['rotor_level'])
        if key not in ri:continue
        y=ri[key]
        if x['band']==3 and x['lower_level']==0 and x['rotor_level'] in (0,1):
          checks.append(dict(lower_level=0,rotor_level=x['rotor_level'],
            relative_strength_difference=abs(x['strength_D2']-y['strength_D2'])/x['strength_D2'],
            frequency_difference_cm=abs(x['frequency_cm']-y['frequency_cm'])))
      summary['coordinate_checks'].append(dict(upper_J=ju,selected_overtone_lines=checks))
    (ext/'rotational_gap_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(gap=gap,experimental_gap=expgap,selected_rows=len(summary['rows']),coordinate_checks=summary['coordinate_checks']),indent=2))

if __name__=='__main__':main()
