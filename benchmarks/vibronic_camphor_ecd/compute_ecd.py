"""Camphor AH ECD with the general Gaussian importer and C++ operator bank.

Reuse the approved electronic campaign. No new electronic calculations, no
absolute-value Hessian repair, and no fitted shift or intensity normalization.
"""
import argparse
import hashlib
import json
import socket
import time
from pathlib import Path

import numpy as np
from scipy.constants import elementary_charge, physical_constants, fine_structure
from matrix_gaussian.fchk import BOHR_TO_ANGSTROM
from matrix_oracle import analyze_structure, write_oracle_sonic_contract_from_xyzin
from matrix_fragments import write_fragment_build_section
from matrix_smith import build_vibronic_esalc_chart
from matrix_trinity.vibronic_gaussian import (read_gaussian_vibronic_data,
    gaussian_esalc_vibronic_model, gaussian_esalc_circular_operators)
from matrix_trinity.vibronic_optical import harmonic_circular_spectrum
from matrix_trinity.vibronic_workflow import vibronic_json_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--ti-transitions', type=int, default=500000)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle compute host required')
    root = args.root.resolve()
    output = root/'ecd'; output.mkdir(exist_ok=True)
    left = read_gaussian_vibronic_data(root/'S0_opt_freq/S0_opt_freq.fchk')
    right = read_gaussian_vibronic_data(root/'LINK_S1/backend_points/eval_00019/point_0019/gauin.fchk')
    prop = read_gaussian_vibronic_data(root/'S1_properties_at_S0/S1_properties_at_S0.fchk')
    summary = json.loads((root/'LINK_S1/result.json').read_text())
    if not summary['converged'] or not summary['exact_final_hessian']:
        raise RuntimeError('Converged S1 and exact analytic Hessian required')
    chart_path = output/'camphor_S0.xyzin'
    if not chart_path.exists():
        symbols = [s.split()[0] for s in (root/'inputs/camphor_SS.xyz').read_text().splitlines()[2:]]
        source = output/'camphor_S0.xyz'
        x = left['coordinates_bohr']*BOHR_TO_ANGSTROM
        source.write_text(str(len(x))+'\nConverged (1S,4S)-camphor S0\n'+
            '\n'.join(f'{s} {a:.12f} {b:.12f} {c:.12f}' for s,(a,b,c) in zip(symbols,x))+'\n')
        analyze_structure(source, chart_path, source_kind='xyz', cartesian_symmetrization='inspect')
        write_fragment_build_section(chart_path)
        write_oracle_sonic_contract_from_xyzin(chart_path)
    chart = build_vibronic_esalc_chart(chart_path)
    print('Automatic curvilinear ESALC-I chart:', len(chart.gics), flush=True)
    model, states = gaussian_esalc_vibronic_model(left, right, chart,
        herzberg_teller=True, property_data=prop)
    model.provenance.update(vibronic_json_value(model.provenance))
    operators = gaussian_esalc_circular_operators(states[0], prop, chart)
    if not np.allclose(operators['electric'], model.transition_dipole_au, atol=1e-12, rtol=0):
        raise RuntimeError('Circular and ordinary E1 constants use inconsistent frames')
    if not np.allclose(operators['electric_gradient'], model.transition_gradient_dimensionless_au, atol=1e-12, rtol=0):
        raise RuntimeError('Circular and ordinary E1 derivatives use inconsistent modes')
    # Independent sign/normalization check against the printed Gaussian table,
    # at its ORIGINAL unrelaxed property geometry, for all available states.
    e = prop['electronic']; table = e['states']
    debye_cgs = elementary_charge*physical_constants['Bohr radius'][0]*100*2.99792458e9
    bohr_magneton_cgs = physical_constants['Bohr magneton'][0]*1000
    raw_to_cgs = debye_cgs*bohr_magneton_cgs/1e-40
    reconstructed = -raw_to_cgs*np.sum(table[:,1:4]*table[:,7:10], axis=1)
    log = (root/'S1_properties_at_S0/S1_properties_at_S0.log').read_text()
    block = log.split('R(length)',1)[1].splitlines()[1:len(table)+1]
    printed = np.array([float(line.split()[-1]) for line in block])
    if np.max(abs(reconstructed-printed)) > 6e-5:
        raise RuntimeError('Gaussian M1 sign/unit reconstruction fails printed precision')
    np.savez(output/'model.npz', wi=model.initial_frequencies_cm,
        wf=model.final_frequencies_cm, J=model.mode_map, shift=model.final_shift_dimensionless,
        gap=model.electronic_gap_cm, **operators)
    report = dict(schema='sati.camphor.ecd.v1', host=socket.getfqdn(),
        electronic_model='B3LYP-D3(BJ)/def2-TZVP, TD-B3LYP singlet root 1',
        enantiomer='(1S,4S)', modes=len(model.initial_frequencies_cm),
        minimum_frequencies_cm=[float(min(model.initial_frequencies_cm)),float(min(model.final_frequencies_cm))],
        origin_cm=model.origin_cm, gaussian_sigma_cm=100.,
        gaussian_rotatory_strengths_cgs=reconstructed.tolist(), printed_rotatory_strengths_cgs=printed.tolist(),
        cgs_per_rotatory_strength_atomic=raw_to_cgs/(fine_structure/2),
        property_import_sha256=hashlib.sha256(Path(__import__('matrix_trinity.vibronic_gaussian',fromlist=['']).__file__).read_bytes()).hexdigest(),
        provenance=vibronic_json_value(model.provenance), cases={})
    for label, temperature, step, points in [('zero',0.,.25,4097),
            ('room',298.15,.25,4097),('room-fine',298.15,.125,8193)]:
        for approximation in ('FC','FCHT'):
            name=label+'-'+approximation; target=output/(name+'.npz')
            if target.exists():
                report['cases'][name]=json.loads((output/(name+'.json')).read_text()); continue
            start=time.perf_counter()
            result=harmonic_circular_spectrum(model, operators['electric'], operators['magnetic'],
                electric_gradient=operators['electric_gradient'] if approximation=='FCHT' else None,
                magnetic_gradient=operators['magnetic_gradient'] if approximation=='FCHT' else None,
                method='TD',temperature_K=temperature,time_step_fs=step,time_points=points,
                gaussian_sigma_cm=100.,backend='cpp',native_executable=args.executable)
            np.savez(target,wavenumbers_cm=result['wavenumbers_cm'],
                densities=result['densities_per_cm'],times_fs=result['times_fs'],
                correlations=result['correlations'],sum_rules=result['sum_rules'],
                dissymmetry=result['dissymmetry'],dissymmetry_valid=result['dissymmetry_valid'])
            rule=result['sum_rules']; row=dict(temperature_K=temperature,time_step_fs=step,
                time_points=points,wall_seconds=time.perf_counter()-start,
                sum_rules=rule.tolist(),band_g=float(4*rule[2]/(rule[0]+rule[1])),
                diagnostics=vibronic_json_value(result['diagnostics']))
            (output/(name+'.json')).write_text(json.dumps(row,indent=2)+'\n')
            report['cases'][name]=row
            print(name,'sum rules',rule,'g',row['band_g'],flush=True)
    ti=output/'TI-FCHT.npz'
    if not ti.exists():
        print('Starting adaptive TI E1/M1 bank',flush=True)
        result=harmonic_circular_spectrum(model,operators['electric'],operators['magnetic'],
            electric_gradient=operators['electric_gradient'],magnetic_gradient=operators['magnetic_gradient'],
            method='TI',selection='adaptive',target_fraction=.99,temperature_K=0.,
            maximum_transitions=args.ti_transitions,maximum_integrals=4*args.ti_transitions,
            maximum_states=args.ti_transitions,backend='cpp',native_executable=args.executable,
            checkpoint_path=output/'ti-checkpoint',resume=(output/'ti-checkpoint').exists())
        np.savez(ti,wavenumbers_cm=result['wavenumbers_cm'],strengths=result['strengths'],
            initial_quanta=result['initial_quanta'],final_quanta=result['final_quanta'])
        (output/'TI-FCHT.json').write_text(json.dumps(vibronic_json_value(dict(
            transitions=len(result['wavenumbers_cm']),sum_rules=result['sum_rules'],
            diagnostics=result['diagnostics'])),indent=2)+'\n')
    report['TI']=json.loads((output/'TI-FCHT.json').read_text())
    for row in report['cases'].values():
        rule=row['sum_rules']
        row['band_g_electric_dipole_denominator']=float(4*rule[2]/rule[0])
    (output/'summary.json').write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')
    print('ECD calculation complete',flush=True)


if __name__=='__main__':
    main()
