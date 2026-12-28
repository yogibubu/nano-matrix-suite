"""Check TD spectra against an existing acquired source, with no new rate acquisition.

The supplied rate column is converted into an isotropic strength packet for
verification only. This is not a native effective-dipole implementation and
is not a performance benchmark of computing that dipole from a force field.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import diags
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.quantum_dynamics import (
    QuantumDynamics, correlation_emission_spectrum, EINSTEIN_PER_CM3_AU2,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--polyads', type=Path, required=True)
    parser.add_argument('--source-rates', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sigma-cm', type=float, default=10.)
    parser.add_argument('--time-step-fs', type=float, default=1.)
    parser.add_argument('--time-points', type=int, default=4097)
    args = parser.parse_args()
    raw = json.loads(args.polyads.read_text())
    energies = np.asarray(raw['result']['energies_cm'], float)
    with np.load(args.source_rates, allow_pickle=False) as saved:
        source, lower, rates = int(saved['source']), saved['lower'], saved['rates']
    gaps = energies[source]-energies[lower]
    if (rates.ndim != 2 or rates.shape[1] != len(lower) or np.any(gaps <= 0)
            or not np.all(np.isfinite(rates)) or np.any(rates < 0)):
        raise ValueError('valid downward acquired rate columns required')
    strengths = rates/(EINSTEIN_PER_CM3_AU2*gaps[None, :]**3)
    packets = np.zeros((len(energies), len(rates)), complex)
    packets[lower] = np.sqrt(strengths.T)
    model = QuantumDynamics(diags(energies),
        energy_bounds_cm=(float(energies.min()), float(energies.max())), coordinate_id='prepared-gvpt2-reference')
    times = np.arange(args.time_points)*args.time_step_fs
    start = perf_counter()
    correlation = model.correlate(packets, times, initial_energy_cm=energies[source], tolerance=1e-11)
    spectrum = correlation_emission_spectrum(correlation, gaussian_sigma_cm=args.sigma_cm)
    seconds = perf_counter()-start
    grid = spectrum['wavenumbers_cm']; density = spectrum['strength_density_au2_per_cm']
    expected = np.zeros_like(density)
    for first in range(0, len(gaps), 256):
        chunk = gaps[first:first+256]
        gaussian = np.exp(-.5*((grid[:, None]-chunk[None, :])/args.sigma_cm)**2)/(args.sigma_cm*np.sqrt(2*np.pi))
        expected += gaussian@strengths[:, first:first+256].T
    step = grid[1]-grid[0]
    l1 = np.sum(abs(density-expected), axis=0)*step/strengths.sum(axis=1)
    a = gaps/args.sigma_cm
    broadened_third = ((gaps**3+3*gaps*args.sigma_cm**2)*ndtr(a)
                       +(gaps**2*args.sigma_cm+2*args.sigma_cm**3)*np.exp(-.5*a*a)/np.sqrt(2*np.pi))
    expected_rate = EINSTEIN_PER_CM3_AU2*(strengths@broadened_third)
    td_rate = spectrum['photon_rate_density_s_inverse_per_cm'].sum(axis=0)*step
    np.testing.assert_allclose(l1, 0., atol=1e-8)
    np.testing.assert_allclose(td_rate, expected_rate, rtol=2e-7)
    report = dict(states=len(energies), source=source, source_energy_cm=float(energies[source]),
        lower_endpoints=len(lower), property_models=len(rates), seconds=seconds,
        normalized_spectrum_l1_error=l1.tolist(),
        resolved_total_rates_s_inverse=rates.sum(axis=1).tolist(),
        broadened_td_total_rates_s_inverse=td_rate.tolist(),
        broadened_reference_total_rates_s_inverse=expected_rate.tolist(),
        correlation=correlation['diagnostics'], spectrum=spectrum['diagnostics'],
        scope='TD propagation and FFT checked on a molecular reference column; no new moment acquisition',
        native_effective_dipole_action_qualified=False)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(args.output/'comparison.npz', wavenumbers_cm=grid,
        td_strength_density=density, resolved_strength_density=expected,
        times_fs=times, correlation=correlation['values'])
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
