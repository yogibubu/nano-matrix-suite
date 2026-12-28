"""Publish the paired molecular comparison with Stanton's adjusted barriers."""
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
    root = Path(os.environ['MATRIX_ME_RUN_ROOT'])
    base = root/'molecular'; source = base/'output/master_equation'
    for path in (root/'packages').glob('*/src'):
        sys.path.insert(0,str(path))
    import numpy as np
    from matrix_kinetics.master_equation.xyzin import load_request
    from molecular_barrier_controls import reference

    out = source/'Stanton_adjusted_pressure'
    selected = json.loads((out/'de6.25_E20000_a200.json').read_text())
    control = json.loads((out/'de12.5_E20000_a200.json').read_text())
    baseline = json.loads((source/'complete_pressure_rates/de6.25_E20000_a200.json').read_text())
    old_input = load_request(source/'complete_pressure_rates/de6.25_E20000_a200.xyzin')
    new_input = load_request(out/'de6.25_E20000_a200.xyzin')
    for name in ('wells','capture','bath_gases','well_bath_parameters','temperatures_K','pressures_Pa'):
        if old_input[name] != new_input[name]:
            raise ValueError('a control parameter outside the barriers changed: '+name)
    products = ['H2O+CH2OH','H2O+CH3O']
    def rates(result):
        return np.array([[row['rates_cm3_molecule_s'][name] for name in products] for row in result['rows']])
    fine = rates(selected); coarse = rates(control)
    refinement = np.max(abs(coarse/fine-1),axis=0)
    if max(refinement) > .005:
        raise ValueError('pressure regraining control exceeds 0.5%')
    CH = json.loads((source/'CH_stanton_adjusted/qualification.json').read_text())
    OH_root = base/'complete_rates_input/output/rate_assembly/R2/IRC_transverse/Stanton_adjusted'
    OH = json.loads((OH_root/'rates_dx8_de2.5.json').read_text())
    row298 = next(row for row in selected['rows'] if row['temperature_K']==298 and row['pressure_Pa']==1e5)
    total298 = sum(row298['rates_cm3_molecule_s'][name] for name in products)
    summary = dict(
        reference=reference(),host='Mac Studio di Vincenzo',
        total_298K_cm3_molecule_s=total298,
        Stanton_room_temperature_calibration_target_cm3_molecule_s=9.5e-13,
        relative_difference_to_calibration_target_298K=total298/9.5e-13-1,
        reference_scope='published room-temperature calibration target; not a digitized full-temperature Stanton rate table',
        maximum_regraining_relative_difference_by_product=refinement.tolist(),
        maximum_flux_closure=max(row['flux_closure'] for row in selected['rows']),
        maximum_stationary_residual=max(row['stationary_relative_residual'] for row in selected['rows']),
        CH_canonical_replay_max_relative_difference=float(np.max(np.abs(CH['canonical_relative_difference']))),
        OH_canonical_replay_max_relative_difference=float(np.max(np.abs(OH['microcanonical_canonical_relative_difference']))),
        nonbarrier_ME_inputs_identical=True,
        CH_field='acquired revDSD/jun-cc-pVTZ; unchanged',
        OH_field='acquired analytic PES; unchanged',
        ZPE='our acquired statistical fields; no substitution of published ZPE',
        path_shift='constant offset of each acquired finite reactive path, recomputed turning points and local core intercepts',
        populations='same frozen Wang-Landau measures, regularized reservoirs, DVR and rotation',
        source_evaluations=0,
        absolute_molecular_accuracy_certified=False,
    )
    with (out/'rates_comparison.csv').open('w',newline='') as handle:
        writer=csv.writer(handle,lineterminator='\n')
        writer.writerow(['T_K','pressure_bar','previous_CH','previous_OH','adjusted_CH','adjusted_OH','adjusted_total','adjusted_total_relative_change'])
        for old,new in zip(baseline['rows'],selected['rows']):
            if (old['temperature_K'],old['pressure_Pa']) != (new['temperature_K'],new['pressure_Pa']):
                raise ValueError('comparison conditions differ')
            old_rates=[old['rates_cm3_molecule_s'][p]for p in products]
            new_rates=[new['rates_cm3_molecule_s'][p]for p in products]
            writer.writerow([new['temperature_K'],new['pressure_Pa']/1e5,*old_rates,*new_rates,sum(new_rates),sum(new_rates)/sum(old_rates)-1])
    sources=[out/'de6.25_E20000_a200.xyzin',out/'de6.25_E20000_a200.json',
             source/'CH_stanton_adjusted/complete_flux.npz',OH_root/'spectra/statistical_spectra.npz',
             root/'benchmarks/master_equation/molecular_barrier_controls.py']
    summary['source_sha256']={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()for p in sources}
    (out/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['OH + methanol with both Stanton adjusted electronic barriers',
           '===========================================================','',
           'The electronic reference is Nguyen, Ruscic and Stanton, J. Chem. Phys.',
           '150, 084105 (2019), DOI 10.1063/1.5081827, Table I and Section IV.',
           'https://par.nsf.gov/servlets/purl/10118540','',
           'The spin-free electronic barriers include the printed DBOC/scalar',
           'terms and the published 1.55 kJ/mol increase: C-H 5.740 kJ/mol;',
           'O-H 17.051 kJ/mol. The OH -0.460 kJ/mol ground spin-orbit origin',
           'is counted once. Our ZPE and acquired force fields are retained.','',
           'The C-H reference was previously 4.057 kJ/mol without DBOC/scalar:',
           'the required electronic shift is therefore 1.683 kJ/mol. For O-H',
           'the source PES barrier is 15.0887867741 kJ/mol; the electronic',
           'shift is 1.9622132259 kJ/mol. Changing its archived spin-free OH',
           'reactant ground adds 0.460 kJ/mol to the relative reactive origin.',
           'These are electronic-reference corrections, without a ZPE double count.','',
           'All turning-point integrations and local SCTST intercepts were',
           'recomputed. Both paths retain their acquired shape and effective',
           'mass, the same occupation domains and frozen Wang--Landau measures,',
           'regularized spectral completions, two torsional spectra and rotation.',
           'The 512 selected C-H torsional pairs were recomputed. No new PES',
           'or electronic evaluations or angular samples were acquired.','',
           'The common-format master-equation input confirms that complex DOS,',
           'capture, free-reactant partition measure, Ar collision parameters',
           'and T,p conditions are exactly unchanged.','',
           '.. list-table:: SCTST--SCT at 1 bar Ar, in 10^-12 cm3 molecule^-1 s^-1',
           '   :header-rows: 1','','   * - T / K','     - C-H','     - O-H','     - Total']
    for row in selected['rows']:
        if row['pressure_Pa']==1e5:
            values=[row['rates_cm3_molecule_s'][name]for name in products]
            lines+=['   * - '+format(row['temperature_K'],'g')]+['     - '+format(v/1e-12,'.6f')for v in (*values,sum(values))]
    lines+=['','At 298 K, the total differs by '+format(summary['relative_difference_to_calibration_target_298K']*100,'.3f')+'% from the published',
            'room-temperature calibration target (9.5 +/- 0.5)e-13.',
            'This compares equal adjusted electronic barriers. Vibrational,',
            'rotational and dynamical models remain distinct; the published',
            '200--600 K curve has not been assigned unverified numerical points.','',
            'Numerical controls','------------------','',
            '* Maximum 12.5-to-6.25 cm-1 regraining change: '+format(float(max(refinement)),'.4g')+' relative.',
            '* Maximum flux-closure error: '+format(summary['maximum_flux_closure'],'.4g')+'.',
            '* C-H microcanonical/canonical replay: '+format(summary['CH_canonical_replay_max_relative_difference'],'.4g')+' relative.',
            '* O-H microcanonical/canonical replay: '+format(summary['OH_canonical_replay_max_relative_difference'],'.4g')+' relative.','',
            'The complete pressure model retains numerical_diagnostic status:',
            'single-orientation capture, estimated Ar transfer, finite path',
            'support and the O-H/complex PES approximation have the scope',
            'documented in the unchanged baseline report. The pressure coefficients',
            'are long-time product/return yields without an added stabilization sink.','',
            'rates_comparison.csv contains all temperatures and pressures.',
            'de6.25_E20000_a200.xyzin is the complete reproducible numerical input.']
    (out/'README.rst').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
