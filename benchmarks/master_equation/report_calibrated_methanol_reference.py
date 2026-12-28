"""Publish the single-offset empirical calibration and its temperature series."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip() != 'Mac Studio di Vincenzo':
        raise RuntimeError('verified Mac Studio required')
    root = Path(os.environ['MATRIX_ME_RUN_ROOT']).resolve()
    calibration = json.loads((root/'calibration_298K/calibration.json').read_text())
    if not calibration['converged']:
        raise ValueError('finite calibration has not met its target')
    trial = Path(calibration['selected']['trial_root'])
    selected = trial/'molecular/output/master_equation/Stanton_adjusted_pressure'
    result = json.loads((selected/'de6.25_E20000_a200.json').read_text())
    for p in (root/'packages').glob('*/src'):
        sys.path.insert(0,str(p))
    from matrix_kinetics.master_equation.xyzin import load_request
    old_request = load_request(root/'molecular/output/master_equation/Stanton_adjusted_pressure/de6.25_E20000_a200.xyzin')
    new_request = load_request(selected/'de6.25_E20000_a200.xyzin')
    for key in ('wells','capture','bath_gases','well_bath_parameters','temperatures_K','pressures_Pa'):
        if old_request[key] != new_request[key]:
            raise ValueError('a nonbarrier numerical input changed: '+key)
    CH = json.loads((trial/'molecular/output/master_equation/CH_stanton_adjusted/qualification.json').read_text())
    OH = json.loads((trial/'molecular/complete_rates_input/output/rate_assembly/R2/IRC_transverse/Stanton_adjusted/barrier_reference.json').read_text())
    reference = CH['barrier_reference']['reference']
    products = ['H2O+CH2OH','H2O+CH3O']
    extra = calibration['selected']['additional_common_shift_kj_mol']
    selected_ref = reference['spin_free_adjusted_barriers_kj_mol']
    out = root/'calibration_298K/final'; out.mkdir(exist_ok=True)
    with (out/'rates_Ar.csv').open('w',newline='') as handle:
        writer = csv.writer(handle,lineterminator='\n')
        writer.writerow(['T_K','pressure_bar','k_CH_cm3_molecule_s','k_OH_cm3_molecule_s','k_total_cm3_molecule_s'])
        for row in result['rows']:
            rates = [row['rates_cm3_molecule_s'][key]for key in products]
            writer.writerow([row['temperature_K'],row['pressure_Pa']/1e5,*rates,sum(rates)])
    summary = dict(calibration,
                   final_spin_free_barriers_kj_mol=selected_ref,
                   empirical_increase_from_Stanton_ab_initio_kj_mol=reference['empirical_increase_kj_mol'],
                   nonbarrier_master_equation_inputs_unchanged=True,
                   max_flux_closure=max(row['flux_closure']for row in result['rows']),
                   max_stationary_residual=max(row['stationary_relative_residual']for row in result['rows']),
                   CH_barrier_reference=CH['barrier_reference'],OH_barrier_reference=OH,
                   calibration_scope='computed frozen-measure mean at one temperature; tolerance is not an uncertainty on the physical reaction rate')
    sources=[root/'benchmarks/master_equation/calibrate_methanol_reference.py',
             selected/'de6.25_E20000_a200.json',selected/'de6.25_E20000_a200.xyzin',
             trial/'molecular/output/master_equation/CH_stanton_adjusted/complete_flux.npz']
    summary['source_sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()for p in sources}
    (out/'calibration.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['Common empirical barrier calibration at 298 K','=============================================','',
           'Both Stanton-adjusted electronic barriers receive the same additional',
           'offset. The single parameter is fitted to the total rate at 298 K,',
           '1 bar of Ar: 0.95e-12 cm3 molecule-1 s-1. This temperature is a',
           'calibration point and is not an independent accuracy test.','',
           'Additional common barrier offset: '+format(extra,'.9f')+' kJ/mol.',
           'Total empirical increase above the Stanton ab-initio reference: '+format(reference['empirical_increase_kj_mol'],'.9f')+' kJ/mol.',
           'Electronic barriers, including the unchanged DBOC/scalar terms:',
           'C-H '+format(selected_ref['CH'],'.9f')+' kJ/mol; O-H '+format(selected_ref['OH'],'.9f')+' kJ/mol.',
           'OH spin-orbit and our acquired ZPE are retained in their previous',
           'separate conventions, without double counting.','',
           'Every trial recomputes both transmissions, the 512 selected C-H',
           'torsional pairs, the complete statistical convolutions and the Ar',
           'master equation. Fields, effective masses, acquired DVR potentials,',
           'frozen Wang--Landau measures, statistical completions and rotation',
           'are unchanged. No new electronic or angular points were acquired.','',
           'The complex DOS, capture flux, reactant measure, collision model and',
           'temperature/pressure grids are exactly identical to the previous',
           'Stanton-adjusted calculation. Completed checkpoints are preserved.','',
           'Attained relative difference from the 298 K target: '+format(calibration['attained_relative_difference'],'.5g')+'.',
           'The finite fitting tolerance applies to the computed mean, not to',
           'the physical uncertainty of the reaction rate. Unfitted temperatures',
           'are predictions of this calibrated finite-path model.','',
           '.. list-table:: SCTST--SCT at 1 bar Ar; 10^-12 cm3 molecule^-1 s^-1',
           '   :header-rows: 1','','   * - T / K','     - C-H','     - O-H','     - Total']
    for row in result['rows']:
        if row['pressure_Pa']==1e5:
            rates=[row['rates_cm3_molecule_s'][key]for key in products]
            lines+=['   * - '+format(row['temperature_K'],'g')]+['     - '+format(v/1e-12,'.6f')for v in (*rates,sum(rates))]
    lines+=['','The pressure model retains the previously documented assumptions',
            'and numerical_diagnostic status. Calibrating the 298 K mean does',
            'not validate the capture/energy-transfer model or remove its',
            'finite-path and mixed-field approximations.','',
            'rates_Ar.csv contains all conditions; calibration.json records every',
            'trial, the selected offset and exact input identities.']
    (out/'README.rst').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
