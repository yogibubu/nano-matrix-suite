"""Audit prepared native spectra against archived native and external profiles.

The JSON specification supplies paths, energy-unit conversion and acceptance
thresholds for each case. Native absolute tolerances are fractions of each
archived column's peak, preserving sensitivity in destructive-interference
tails across physical output units. No model, energy offset or intensity
scale is fitted; external comparisons always use the absolute spectra.
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket

import numpy as np


def digest(path):
    return hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest()


def audit_case(case):
    if any(not np.isfinite(case[key]) or case[key] < 0 for key in
           ('rtol', 'atol', 'maximum_external_peak_error')):
        raise ValueError('Finite nonnegative acceptance thresholds required')
    if not np.isfinite(case['external_energy_to_cm']) or case['external_energy_to_cm'] <= 0:
        raise ValueError('Positive finite energy conversion required')
    native = np.loadtxt(case['native'], skiprows=1)
    archived = np.loadtxt(case['archived_native'], skiprows=1)
    external = np.loadtxt(case['external'])
    if any(data.ndim != 2 or data.shape[1] < 2 or not np.isfinite(data).all()
           for data in (native, archived, external)):
        raise ValueError('Finite two-dimensional spectral arrays required')
    np.testing.assert_array_equal(native[:, 0], archived[:, 0])
    scales = np.maximum(np.max(np.abs(archived[:, 1:]), axis=0), 1e-300)
    np.testing.assert_allclose(native[:, 1:]/scales, archived[:, 1:]/scales,
                               rtol=case['rtol'], atol=case['atol'])
    axis = external[:, 0] * case['external_energy_to_cm']
    if np.any(np.diff(axis) <= 0) or np.any(np.diff(native[:, 0]) <= 0):
        raise ValueError('Strictly increasing spectral axes required')
    keep = (axis >= native[0, 0]) & (axis <= native[-1, 0])
    if np.count_nonzero(keep) < 3:
        raise ValueError('Insufficient common physical spectral window')
    axis, reference = axis[keep], external[keep, 1]
    predicted = np.interp(axis, native[:, 0], native[:, 1])
    peak = float(np.max(np.abs(reference)))
    area = float(np.trapezoid(np.abs(reference), axis))
    if peak <= 0 or area <= 0:
        raise ValueError('Nonzero external spectrum required')
    peak_error = float(np.max(np.abs(predicted-reference))/peak)
    if not np.isfinite(peak_error) or peak_error > case['maximum_external_peak_error']:
        raise ValueError(f'External profile acceptance failed: {peak_error}')
    return dict(passed=True, input_sha256={key: digest(case[key]) for key in
                ('native', 'archived_native', 'external')},
                native_peak_normalized_change=float(np.max(np.abs(native[:, 1:]-archived[:, 1:])/scales)),
                external_peak_normalized_error=peak_error,
                external_integrated_absolute_error=float(np.trapezoid(np.abs(predicted-reference), axis)/area),
                native_to_external_integrated_ratio=float(np.trapezoid(predicted, axis)/np.trapezoid(reference, axis)),
                comparison_points=len(axis), common_window_cm=[float(axis[0]), float(axis[-1])])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('specification', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--expected-host', required=True)
    a = p.parse_args()
    if socket.getfqdn() != a.expected_host:
        raise RuntimeError('Compute host identity mismatch')
    specification = json.loads(a.specification.read_text())
    result = dict(host=socket.getfqdn(), specification_sha256=digest(a.specification),
                  fitted_energy_or_intensity=False,
                  cases={name: audit_case(case) for name, case in specification.items()})
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
