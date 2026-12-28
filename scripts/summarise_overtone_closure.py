"""Frozen-criterion audit of stored perturbative amplitudes; no field evaluation."""
import argparse,json
from pathlib import Path
import numpy as np
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.hw_h31_protocol import ACCEPTANCE
from matrix_trinity.rovibrational_protocol import ACCEPTANCE_V1
from audit_overtone_retained_contact import array


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.directory
    norm=[json.loads((root/f'{c}_HW_closed.json').read_text()) for c in ('rectilinear','curvilinear')]
    source=[json.loads((root/f'{c}_physical_closed.json').read_text()) for c in ('rectilinear','curvilinear')]
    matrices=[array(s['upper_eigenvectors']) for s in source]
    moments=[list(map(array,s['moment_orders_debye'])) for s in source]
    lookup={(tuple(r['parent']),r['rotor_level']):r for r in norm[1]['rows']}
    rows=[]
    for r in norm[0]['rows']:
        c=lookup[tuple(r['parent']),r['rotor_level']];i,j=r['matched_root'],c['matched_root']
        phase=np.vdot(matrices[0][:,i],matrices[1][:,j]);phase=phase/abs(phase)
        orders_r=np.array([m[0,i] for m in moments[0]])
        orders_c=np.array([m[0,j]/phase for m in moments[1]])
        amplitude_error=float(abs(sum(orders_r)-sum(orders_c)))
        strength_error=abs(r['strength_D2']-c['strength_D2']);scale=max(r['strength_D2'],c['strength_D2'])
        amplitude_limit=ACCEPTANCE['amplitude_absolute_D']+ACCEPTANCE['amplitude_relative']*np.sqrt(scale)
        hw_error=abs(r['HW_factor']-c['HW_factor'])
        passed=(amplitude_error<=amplitude_limit and abs(r['frequency_cm']-c['frequency_cm'])<=ACCEPTANCE['frequency_cm']
          and strength_error<=ACCEPTANCE_V1['absolute_strength_D2']+ACCEPTANCE_V1['relative_strength']*scale
          and hw_error<=ACCEPTANCE['HW_absolute']+ACCEPTANCE['HW_relative']*max(r['HW_factor'],c['HW_factor']))
        rows.append(dict(parent=r['parent'],rotor_level=r['rotor_level'],frequency_R_cm=r['frequency_cm'],frequency_C_cm=c['frequency_cm'],
            strength_R_D2=r['strength_D2'],strength_C_D2=c['strength_D2'],relative_strength_difference=strength_error/scale,
            HW_R=r['HW_factor'],HW_C=c['HW_factor'],signed_amplitude_orders_R_D=[[z.real,z.imag] for z in orders_r],
            signed_amplitude_orders_C_D=[[z.real,z.imag] for z in orders_c],amplitude_difference_D=amplitude_error,
            amplitude_limit_D=float(amplitude_limit),frequency_difference_cm=abs(r['frequency_cm']-c['frequency_cm']),passed=bool(passed)))
    report=dict(host=host,scope='perturbative fixed-field coordinate/order consistency, not a variational validation',
        perturbative_results_accepted=all(r['passed'] for r in rows),
        upper_vibrational_parents=4,largest_diagonalized_block=6,stretchings='perturbative',Q_diagonalized=False,
        amplitude_order=2,external_paths='complete finite Taylor closure',new_electronic_jobs=0,
        acceptance_changed=False,criteria=dict(ACCEPTANCE),rows=rows,
        overtone_parent_harmonic_moment_zero=all(s['zero_harmonic_overtone_moment_D']<1e-14 for s in source))
    (root/'perturbative_closure_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PERTURBATIVE_COORDINATE_CLOSURE',report['perturbative_results_accepted'],flush=True)
    for r in rows:
        if sum(r['parent'])==2:print('OVERTONE',r,flush=True)
    if not report['perturbative_results_accepted']:raise SystemExit('Frozen perturbative coordinate controls failed')

if __name__=='__main__':main()
