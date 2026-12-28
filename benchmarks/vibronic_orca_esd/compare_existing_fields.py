"""Compare a completed ESD FC profile against the same Cartesian AH fields."""
import argparse
import json
from pathlib import Path
import socket
import numpy as np
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data, gaussian_cartesian_vibronic_model
from matrix_trinity.vibronic_native import write_native_harmonic_input, execute_prepared_native_harmonic


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fields', nargs=3, type=Path, required=True)
    p.add_argument('--external', type=Path, required=True)
    p.add_argument('--external-log', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--executable', type=Path, required=True)
    p.add_argument('--window-fs', type=float, required=True)
    p.add_argument('--sigma-cm', type=float, required=True)
    p.add_argument('--expected-host', required=True)
    a = p.parse_args()
    if socket.getfqdn() != a.expected_host:
        raise RuntimeError('Compute host identity mismatch')
    log = a.external_log.read_text()
    if 'ORCA ESD FINISHED WITHOUT ERROR' not in log:
        raise ValueError('A successful external ESD calculation is required')
    fields = [read_gaussian_vibronic_data(path) for path in a.fields]
    model = gaussian_cartesian_vibronic_model(*fields[:2], property_data=fields[2])
    a.output.mkdir(parents=True, exist_ok=True)
    external = np.loadtxt(a.external, skiprows=1)
    path = a.output/'native.dat'
    write_native_harmonic_input(model, path, method='TD', operator='FC',
        time_step_fs=.125, time_points=int(round(a.window_fs/.125))+1,
        gaussian_sigma_cm=a.sigma_cm, temperature_K=0., fft_padding_factor=8,
        lower_cm=float(external[0, 0]), upper_cm=float(external[-1, 0]), grain_cm=1.)
    result = execute_prepared_native_harmonic(path, a.output/'native', executable=a.executable)
    native = np.loadtxt(result['artifacts']['spectrum'], skiprows=1)
    # Compare shape and absolute external units separately; no energy fit.
    x = external[:, 0]
    y = np.interp(x, native[:, 0], native[:, 1])
    e = external[:, 1]
    # Audit the one-sided t=0 rectangle term, with no fitted offset.
    prefactor=float(path.read_text().splitlines()[2].split()[-1])
    dt=a.window_fs/int(__import__('re').search(r'Number of points:\s*(\d+)',log)[1])
    zero_endpoint=prefactor*result['total_strength']*2.99792458e-5*dt*x
    audited=e-zero_endpoint
    report = dict(host=socket.getfqdn(), new_electronic_jobs=0, operator='FC',
        temperature_K=0., sigma_cm=a.sigma_cm, window_fs=a.window_fs,
        external_output_step_cm=float(np.median(np.diff(x))),
        model_origin_cm=model.origin_cm,
        native_result=result, maximum_external_cm=float(x[np.argmax(e)]),
        maximum_native_cm=float(x[np.argmax(y)]),
        peak_normalized_maximum_difference=float(np.max(abs(e/e.max()-y/y.max()))),
        external_profile_integral=float(np.trapezoid(e, x)),
        native_profile_integral=float(np.trapezoid(y, x)),
        zero_endpoint_audit=dict(formula='prefactor * wavenumber * C(0) * c_cm_per_fs * dt_fs',
            dt_fs=dt, maximum_absolute_difference_relative_native_peak=float(np.max(abs(audited-y))/y.max()),
            integrated_ratio=float(np.trapezoid(audited,x)/np.trapezoid(y,x)),
            status='Analytic discretization diagnostic; original ESD output retained unchanged'),
        intensity_fitted=False, energy_fitted=False,
        scope='Normalized shape diagnostic first; physical absolute-unit conventions audited separately before claiming equivalent absolute spectra.')
    np.savetxt(a.output/'comparison.tsv', np.c_[x, e, y, audited], header='energy_cm ESD_original native ESD_zero_endpoint_audit')
    (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
