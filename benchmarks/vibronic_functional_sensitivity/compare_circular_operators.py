"""Compare electronic E1/M1 operators on one fixed two-surface nuclear model.

The supplied vertical excitation differences change the electronic gap while
retaining the original relaxation. No spectral shift or intensity scale is fit.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import socket
import numpy as np
from scipy.constants import fine_structure
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_smith import build_vibronic_esalc_chart
from matrix_trinity.vibronic_gaussian import (read_gaussian_vibronic_data,
    gaussian_esalc_vibronic_model, gaussian_esalc_circular_operators)
from matrix_trinity.vibronic_optical import harmonic_circular_spectrum
from matrix_trinity.vibronic_workflow import vibronic_json_value


def vertical_gap(field):
    electronic = field['electronic']
    # In a TD frequency checkpoint Total Energy is the excited-state energy.
    ground_energy = _read_fchk_blocks(Path(field['path']))['SCF Energy']
    return float(electronic['states'][electronic['target_state']-1, 0] - ground_energy)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fields', nargs=3, type=Path, required=True)
    p.add_argument('--chart', type=Path, required=True)
    p.add_argument('--property', action='append', required=True, metavar='LABEL=FCHK')
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--experimental-profile', type=Path, required=True)
    p.add_argument('--executable', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--expected-host', required=True)
    a = p.parse_args()
    if socket.getfqdn() != a.expected_host:
        raise RuntimeError('Compute host identity mismatch')
    a.output.mkdir(parents=True, exist_ok=True)
    fields = [read_gaussian_vibronic_data(f) for f in a.fields]
    chart = build_vibronic_esalc_chart(a.chart)
    model, states = gaussian_esalc_vibronic_model(*fields[:2], chart,
                                                herzberg_teller=True, property_data=fields[2])
    model.provenance.update(vibronic_json_value(model.provenance))
    baseline = vertical_gap(fields[2])
    source = json.loads(a.experiment.read_text()); observed = source['band_observations']
    exp = np.loadtxt(a.experimental_profile, delimiter=',', skiprows=1)
    wave = np.arange(np.ceil(exp[:,0].min()*4)/4, np.floor(exp[:,0].max()*4)/4+.01, .25)
    measured = np.interp(wave, exp[:,0], exp[:,1])
    report = dict(host=socket.getfqdn(), temperature_K=298.15, gaussian_sigma_cm=100.,
        time_step_fs=.25, time_points=4097, fixed_nuclear_fields=[str(f) for f in a.fields[:2]],
        source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (*a.fields, a.chart)},
        scope='Electronic operator and vertical-gap sensitivity; fixed baseline nuclear fields and relaxation',
        fitted_energy_shift_cm=0., fitted_intensity_scale=None, new_electronic_jobs=0, cases={})
    for specification in a.property:
        label, name = specification.split('=', 1); path = Path(name)
        if label in report['cases'] or Path(label).name != label:
            raise ValueError('Unique simple property labels required')
        prop = read_gaussian_vibronic_data(path)
        op = gaussian_esalc_circular_operators(states[0], prop, chart)
        delta = (vertical_gap(prop)-baseline)*219474.6313705
        changed = replace(model, electronic_gap_cm=model.electronic_gap_cm+delta,
            transition_dipole_au=op['electric'], transition_gradient_dimensionless_au=op['electric_gradient'])
        result = harmonic_circular_spectrum(changed, op['electric'], op['magnetic'],
            electric_gradient=op['electric_gradient'], magnetic_gradient=op['magnetic_gradient'],
            method='TD', temperature_K=298.15, time_step_fs=.25, time_points=4097,
            gaussian_sigma_cm=100., backend='cpp', native_executable=a.executable)
        density = result['densities_per_cm']; rule = result['sum_rules']
        g = -4*density[2]/np.maximum(density[0], np.finfo(float).tiny)
        calculated = np.interp(1e7/wave, result['wavenumbers_cm'], g)
        D = float(rule[0]); R = float(abs(rule[2])/fine_structure); band = float(4*abs(rule[2])/D)
        report['cases'][label] = dict(property_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            vertical_gap_cm=vertical_gap(prop)*219474.6313705, gap_change_cm=delta, origin_cm=changed.origin_cm,
            D_atomic=D, R_in_e2_a0_hbar_over_me=R, g_electric_dipole_denominator=band,
            D_relative_error=D/observed['D_atomic']-1, R_relative_error=R/observed['R_in_e2_a0_hbar_over_me']-1,
            g_relative_error=band/observed['g_electric_dipole_denominator']-1,
            g_profile_RMS_absolute=float(np.sqrt(np.mean((calculated-measured)**2))),
            g_max_wavelength_nm=float(wave[np.argmax(calculated)]), sum_rules=rule.tolist())
        np.savez(a.output/(label+'.npz'), wavenumbers_cm=result['wavenumbers_cm'], densities=density,
                 sum_rules=rule, wavelength_nm=wave, calculated_g=calculated, experimental_g=measured)
        (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
        print(label, report['cases'][label], flush=True)


if __name__ == '__main__':
    main()
