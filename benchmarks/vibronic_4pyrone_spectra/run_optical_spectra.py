"""Reuse general ESALC TI/TD and common-quadratic tools for pyrone spectra."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import socket
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from matrix_oracle.keymaker_handoff import analyze_and_freeze
from matrix_smith import build_vibronic_esalc_chart
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import harmonic_vibronic_ti, harmonic_vibronic_td
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data, gaussian_esalc_vibronic_model
from matrix_trinity.common_quadratic_modes import common_chart_states_from_harmonic, joint_quadratic_modes
from matrix_trinity.common_quadratic_correlation import common_quadratic_correlation
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation
from matrix_trinity.vibronic_workflow import vibronic_json_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--final', type=Path, required=True)
    parser.add_argument('--properties', type=Path)
    parser.add_argument('--chart', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kind', choices=['absorption', 'emission'], required=True)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle required')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'result.json').exists():
        print('preserving completed spectrum', args.output, flush=True)
        return
    if not args.chart.exists():
        analyze_and_freeze(args.initial, args.chart)
    definition = build_vibronic_esalc_chart(args.chart)
    initial = read_gaussian_vibronic_data(args.initial)
    final = read_gaussian_vibronic_data(args.final)
    prop = final if args.properties is None else read_gaussian_vibronic_data(args.properties)
    model, fields = gaussian_esalc_vibronic_model(initial, final, definition,
        herzberg_teller=True, property_data=prop)
    started = perf_counter()
    td = harmonic_vibronic_td(model, kind=args.kind, operator='FCHT',
        time_step_fs=.25, time_points=4097, gaussian_sigma_cm=50., workers=4)
    td_seconds = perf_counter()-started
    np.savez_compressed(args.output/'td.npz', wavenumbers_cm=td['wavenumbers_cm'],
        density_au2_per_cm=td['density_au2_per_cm'], times_fs=td['times_fs'],
        correlation=td['correlation'], **{'density_'+k:v for k,v in td['component_densities_au2_per_cm'].items()})
    started = perf_counter()
    ti = harmonic_vibronic_ti(model, kind=args.kind, operator='FCHT', selection='adaptive',
        target_fraction=.99, maximum_states=500000, maximum_transitions=500000,
        maximum_integrals=3000000, selection_batch_size=1024, line_format='columns', workers=4)
    ti_seconds = perf_counter()-started
    np.savez_compressed(args.output/'ti.npz', **ti.pop('line_columns'))
    ti.pop('lines', None)
    # The independent complete FC check needs no accepting-state enumeration.
    normalized = replace(model, transition_dipole_au=np.array([1., 0., 0.]),
        transition_gradient_dimensionless_au=np.zeros((3, len(model.mode_map))))
    states = common_chart_states_from_harmonic(model,
        coordinate_identity=fields[0].coordinate_identity+'-matched-quadratic')
    frame = joint_quadratic_modes(states)
    omega = HESSIAN_EIGENVALUE_TO_CM*np.sqrt(np.diag(frame.states[0].force_constants_hartree))
    times = td['times_fs']
    standard = harmonic_vibronic_correlation(normalized, times, kind=args.kind,
        operator='FC', workers=4)['correlation']
    ordered = frame.states if args.kind == 'absorption' else frame.states[::-1]
    gap = model.electronic_gap_cm*(1 if args.kind == 'absorption' else -1)
    common = common_quadratic_correlation(*ordered, omega, times, electronic_gap_cm=gap)
    if args.kind == 'emission':
        common['correlation'] = common['correlation'].conj()
    np.savez_compressed(args.output/'common-fc.npz', times_fs=times,
        standard_correlation=standard, common_correlation=common['correlation'])
    np.savez_compressed(args.output/'model.npz', wi=model.initial_frequencies_cm,
        wf=model.final_frequencies_cm, J=model.mode_map, shift=model.final_shift_dimensionless,
        gap=model.electronic_gap_cm, mu=model.transition_dipole_au,
        gradient=model.transition_gradient_dimensionless_au)
    report = dict(host=socket.getfqdn(), kind=args.kind, model='B3LYP/6-31+G(d) local AH-like ESALC fields',
        property_source=str(args.properties or args.final),
        property_expansion_geometry='supplied property checkpoint; exact affine tangent transport',
        origin_cm=model.origin_cm, ti=ti, td_diagnostics=td['diagnostics'],
        td_seconds=td_seconds, ti_seconds=ti_seconds,
        maximum_common_fc_correlation_error=float(np.max(abs(common['correlation']-standard))),
        common_fc_diagnostics=common['diagnostics'], provenance=model.provenance,
        absolute_cross_section_or_rate_computed=False,
        observable='dipole-strength spectrum; photon-frequency prefactors not applied',
        full_common_mode_fcht_qualification_completed=False)
    (args.output/'result.json').write_text(json.dumps(vibronic_json_value(report), indent=2)+'\n')
    print(json.dumps(vibronic_json_value(report), indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
