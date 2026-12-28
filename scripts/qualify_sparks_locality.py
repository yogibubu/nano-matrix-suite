#!/usr/bin/env python3
"""Benchmark exact radial-support screening, with an explicit baseline module.

Synthetic full-angular spaces quantify evaluation scaling, not molecular
spectral accuracy. H2+ pre/post assembly fixtures verify physical amplitudes.
"""
import argparse
import importlib
import json
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source
add_sparks_source()
import numpy as np
from matrix_sparks.continuum import (
    RadialBasis, RealSphericalChannels, SphericalSplineFunctions,
    SpectralRMatrixBackend, coulomb_boundary,
)


def run(baseline_module, before, after):
    baseline = importlib.import_module(baseline_module)
    report = dict(host=socket.getfqdn(), synthetic_scaling=[], amplitude_checks=[])
    rng = np.random.default_rng(261026)
    channels = RealSphericalChannels([(l, m) for l in range(5) for m in range(-l, l + 1)])
    centre, radius = np.array([0., 0., 4.]), .8
    points = centre + rng.normal(size=(512, 3)) * .15
    for box, intervals in [(25., 100), (50., 200), (100., 400)]:
        radial = RadialBasis(np.linspace(0, box, intervals + 1), degree=9)
        old = baseline.SphericalSplineFunctions(radial, channels)
        full = SphericalSplineFunctions(radial, channels)
        new = full.on_support(centre, radius)
        error = 0.
        times = {"baseline": [], "screened": []}
        for repeat in range(4):
            values = {}
            for name, functions in [("baseline", old), ("screened", new)]:
                tick = perf_counter()
                values[name] = functions.evaluate(points, gradients=True)
                elapsed = perf_counter() - tick
                if repeat:
                    times[name].append(elapsed)
            ov, og = values["baseline"]
            nv, ng = values["screened"]
            error = max(error, float(abs(ov[:, new.indices] - nv).max()),
                        float(abs(og[:, new.indices] - ng).max()))
            omitted = np.setdiff1d(full.indices, new.indices)
            error = max(error, float(abs(ov[:, omitted]).max()), float(abs(og[:, omitted]).max()))
        old_time, new_time = map(lambda key: float(np.median(times[key])), times)
        report["synthetic_scaling"].append(dict(
            box_bohr=box, radial_functions=radial.size, angular_channels=len(channels.labels),
            full_functions=full.size, active_functions=new.size,
            evaluation_speedup=old_time / new_time, baseline_seconds=old_time,
            screened_seconds=new_time, values_and_gradients_max_abs=error,
            returned_value_gradient_bytes_baseline=512 * full.size * 4 * 8,
            returned_value_gradient_bytes_screened=512 * new.size * 4 * 8,
            dense_three_real_matrices_gib=3 * (full.size**2) * 8 / 1024**3,
        ))
        if error > 1e-11:
            raise AssertionError("Local support changed values or gradients")
    for m in [0, 1]:
        old = np.load(before.with_suffix(f".m{m}.npz"))
        new = np.load(after.with_suffix(f".m{m}.npz"))
        phase = 1 if np.sum(old['sources'] * new['sources']) >= 0 else -1
        checks = dict(m=m)
        for key in ['h', 's', 'boundary']:
            checks[key + '_max_abs'] = float(abs(old[key] - new[key]).max())
        checks['sources_relative_norm'] = float(
            np.linalg.norm(old['sources'] - phase * new['sources']) / np.linalg.norm(old['sources'])
        )
        solvers = [SpectralRMatrixBackend(
            data['h'], data['s'], data['boundary'], data['sources'] * sign,
        ) for data, sign in [(old, 1), (new, phase)]]
        amplitude_error = scattering_error = 0.
        for energy in np.linspace(.01, 2., 160):
            waves = coulomb_boundary(energy, 25., [1, 3, 5, 7], 1)
            a, b = [solver.evaluate(energy, waves) for solver in solvers]
            amplitude_error = max(amplitude_error, float(
                np.linalg.norm(a.amplitudes - b.amplitudes) / np.linalg.norm(a.amplitudes)
            ))
            scattering_error = max(scattering_error, float(abs(a.scattering - b.scattering).max()))
        checks.update(amplitudes_relative_norm_max=amplitude_error,
                      scattering_max_abs=scattering_error)
        report['amplitude_checks'].append(checks)
        if amplitude_error > 1e-6 or scattering_error > 1e-6:
            raise AssertionError('Pre/post continuum equivalence failed')
    report['checks_passed'] = True
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-module', required=True)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not any(name in socket.getfqdn().lower() for name in ['oracle', 'mac.homenet']):
        raise SystemExit('Run numerical benchmarks on a verified compute host')
    result = run(args.baseline_module, args.before, args.after)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
