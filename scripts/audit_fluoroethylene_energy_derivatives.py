"""Finite energy/gradient consistency checks using existing single-axis data."""
from pathlib import Path
import argparse
import json
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_acquire import EH


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign
    values=json.loads((root/'acquired_derivatives.json').read_text());center=values['vinyl_freq']
    rows=[]
    for k in range(12):
        slopes=[]
        for label,h in [('coarse',.16),('fine',.08)]:
            m,p=values[f'{label}_q{k:02d}_m'],values[f'{label}_q{k:02d}_p']
            slopes.append((p['energy_hartree']-m['energy_hartree'])*EH/(2*h))
        row=dict(mode_index=k,reference_gradient_cm=center['gradient_cm'][k],
            energy_slope_Richardson_cm=(4*slopes[1]-slopes[0])/3,simpson_checks=[])
        for sign in (-1,1):
            suffix='m' if sign<0 else 'p';fine=values[f'fine_q{k:02d}_{suffix}'];coarse=values[f'coarse_q{k:02d}_{suffix}']
            integral=sign*.16/6*(center['gradient_cm'][k]+4*fine['gradient_cm'][k]+coarse['gradient_cm'][k])
            energy=(coarse['energy_hartree']-center['energy_hartree'])*EH
            row['simpson_checks'].append(dict(sign=sign,electronic_energy_change_cm=energy,
                gradient_integral_cm=integral,energy_minus_integral_cm=energy-integral))
        rows.append(row)
    result=dict(host=host,points=rows,new_electronic_jobs=0,
        maximum_energy_integral_discrepancy_cm=max(abs(r['energy_minus_integral_cm']) for row in rows for r in row['simpson_checks']),
        maximum_reference_slope_discrepancy_cm=max(abs(row['energy_slope_Richardson_cm']-row['reference_gradient_cm']) for row in rows),
        interpretation='finite-step consistency diagnostic; discrepancies include source numerical/quadrature and Simpson truncation errors; this does not establish an electronic-engine defect',
        fitting_response='derivative-only PES Hermite fit with exact reference E/G/H; all displaced energies remain consistency checks, never corrected or overwritten')
    (root/'energy_derivative_consistency.json').write_text(json.dumps(result,indent=2)+'\n')
    print('MAX E-integral discrepancy cm',result['maximum_energy_integral_discrepancy_cm'],flush=True)


if __name__=='__main__':main()
