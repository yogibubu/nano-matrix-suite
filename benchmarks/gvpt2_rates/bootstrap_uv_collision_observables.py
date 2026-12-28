"""Propagate stratified packet sampling through the fixed collision/detector model.

Intervals condition on fitted collision parameters, DOS and the finite proposal
pool. They are sampling diagnostics, not experimental predictive intervals.
"""
from pathlib import Path
import argparse, hashlib, json, platform, sys, time
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.collisional_energy_transfer import exponential_collision_generator, exponential_detector_population, single_exponential_down_generator


def stratified_bootstrap_weights(strata, replicates, rng, exact=False):
    strata = np.asarray(strata)
    if exact:
        return np.full((replicates,len(strata)),1/len(strata))
    weights = np.zeros((replicates, len(strata)))
    for group in np.unique(strata):
        ix = np.flatnonzero(strata == group)
        weights[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1/len(ix)), size=replicates)/len(strata)
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('profiles', 'collisions', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--replicates', type=int, default=500)
    parser.add_argument('--compute-host', required=True)
    a = parser.parse_args()
    if platform.node() != a.compute_host:
        raise RuntimeError('unqualified compute host')
    start = time.perf_counter()
    report = json.loads((a.collisions/'report.json').read_text())
    anchors = np.array(report['conditional_profile_energies_cm'])
    factors = np.array(report['lower_to_upper_state_count_factors'])
    profile_records=json.loads((a.profiles/'report.json').read_text())['records']
    width = report['cold_absorption']['common_Gaussian_contour_FWHM_cm']
    coldpeak = report['cold_absorption']['calculated_peak_cm']
    with np.load(a.collisions/'density_of_states.npz') as z:
        energy, mass = z['energy_cm'], z['state_mass']
    x = np.arange(-400., 400.5, .5)
    kernel = np.sinc(x/(10/.8858929414))**2
    kernel /= kernel.sum()
    rng = np.random.default_rng(20261027)
    nominal, bootstrap, hashes = [], [], {}
    for anchor in anchors:
        path = a.profiles/f'E{anchor:g}/profiles.npz'
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as z:
            raw, grid, strata = z['sample_histograms'], z['grid_cm'], z['sample_strata']
            expected = gaussian_filter1d(z['profiles_relative'], width/np.sqrt(8*np.log(2))/.5, axis=-1)
        samples = gaussian_filter1d(fftconvolve(raw, kernel[None, None, :], mode='same', axes=-1),
            width/np.sqrt(8*np.log(2))/.5, axis=-1)
        mean = samples.mean(0)
        if not np.allclose(mean, expected, rtol=1e-11, atol=np.max(abs(expected))*1e-13):
            raise AssertionError('sample smoothing does not reproduce archived profile')
        record=next(row for row in profile_records if row['energy_cm']==anchor)
        weights = stratified_bootstrap_weights(strata, a.replicates, rng,record['sampling'].get('exact_enumeration',False))
        bootstrap.append((weights@samples.reshape(len(raw), -1)).reshape(a.replicates, 2, len(grid)))
        nominal.append(mean)
    nominal, bootstrap = np.asarray(nominal), np.asarray(bootstrap)
    basis = np.array([np.interp(energy, anchors, np.eye(len(anchors))[k], left=0., right=0.) for k in range(len(anchors))]).T
    initial = np.zeros((len(energy), 2))
    for column, value in enumerate((42000., 53000.)):
        initial[np.argmin(abs(energy-value)), column] = 1.
    results = []
    maximum_relative_error = 0.
    with np.load(a.collisions/'comparison.npz') as reference:
        for control in report['collision_controls']:
            scale = control['exponential_scale_cm']
            rate = control.get('fitted_collision_frequency_s_inverse', control.get('fitted_collision_attempt_rate_s_inverse'))
            if report.get('collision_model', 'metropolis') == 'single-exponential-down':
                generator = single_exponential_down_generator(energy, np.log(np.maximum(mass, np.finfo(float).tiny)),
                    bath_temperature_K=313., downward_scale_cm=scale, collision_frequency_s_inverse=rate)
            else:
                generator = exponential_collision_generator(energy, np.log(np.maximum(mass, np.finfo(float).tiny)),
                    bath_temperature_K=313., mean_proposal_loss_cm=scale, collision_attempt_rate_s_inverse=rate)
            pop = exponential_detector_population(generator, initial, 6.8e-6, 2.5e-6)
            pop /= pop.sum(0)
            coefficients = (pop.T@basis)*factors[None, :]
            signal = np.einsum('sk,kmg->mgs', coefficients, nominal)
            expected = reference[f'scale{scale:g}_gate6.8_profiles']
            error = np.max(abs(signal-expected))/np.max(abs(expected))
            maximum_relative_error = max(maximum_relative_error, float(error))
            if error > 1e-11:
                raise AssertionError('gate reconstruction differs from archived collision spectrum')
            signals = np.einsum('sk,krmg->rsmg', coefficients, bootstrap)
            rows = []
            for model, name in enumerate(('M+E', 'M')):
                y = signals[:, :, model]
                shifts = coldpeak-grid[np.argmax(y, axis=-1)]
                centroids = (y@grid)/y.sum(-1)
                rows.append(dict(model=name, nominal_redshifts_cm=(coldpeak-grid[np.argmax(signal[model], axis=0)]).tolist(),
                    redshift_interval_95_cm=np.percentile(shifts, [2.5, 97.5], axis=0).T.tolist(),
                    centroid_interval_95_cm=np.percentile(centroids, [2.5, 97.5], axis=0).T.tolist(),
                    RMS_to_two_calibration_shifts_interval_95_cm=np.percentile(np.sqrt(np.mean((shifts-[25., 45.])**2, axis=1)), [2.5, 97.5]).tolist()))
            results.append(dict(exponential_scale_cm=scale, fixed_collision_frequency_s_inverse=rate,
                missing_population_below_profiles=pop[energy<anchors.min()].sum(0).tolist(), models=rows))
    a.output.mkdir(parents=True, exist_ok=True)
    result = dict(host=platform.node(), seconds=time.perf_counter()-start, replicates=a.replicates,
        collision_model=report.get('collision_model', 'metropolis'),
        profile_sha256=hashes, collision_report_sha256=hashlib.sha256((a.collisions/'report.json').read_bytes()).hexdigest(),
        nominal_gate_reconstruction_maximum_relative_error=maximum_relative_error, controls=results,
        scope='Stratified packet bootstrap at fixed calibrated collision parameters, DOS, contour, field, packet space and finite proposal pool. Excludes parameter fitting uncertainty, field errors and packet/domain closure. Calibration is not independent experimental validation.')
    (a.output/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
