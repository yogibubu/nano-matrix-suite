"""Compare a verified sparse continuation with its frozen original checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from replay_verified_cascade import propagate, profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'model', 'acquisition', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--preparation', type=Path)
    p.add_argument('--base-inputs', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    g = np.load(a.baseline/'frozen_graph.npz')
    ref = np.load(a.model/'reference.npz')
    prep = np.load(a.preparation if a.preparation else a.model/'preparation.npz')
    np.testing.assert_array_equal(g['energies_cm'], ref['energies_cm'])
    np.testing.assert_array_equal(g['initial_population'], prep['initial_population'])
    old = {int(s): (g['lower'][g['offsets'][s]:g['offsets'][s+1]],
                   g['rates'][:, g['offsets'][s]:g['offsets'][s+1]]) for s in g['pool']}
    new = {}
    hashes = {}
    if a.base_inputs:
        from verify_cascade_probabilities import load_acquired
        new, _ = load_acquired(a.base_inputs, ref)
        base = a.base_inputs/'acquired_rates.npz'
        hashes[str(base)] = hashlib.sha256(base.read_bytes()).hexdigest()
    paths = sorted(a.acquisition.glob('source_*.npz'))+sorted(a.acquisition.glob('source_*/resolved_source.npz'))
    for path in paths:
        if '.pending' in path.name:
            continue
        with np.load(path) as z:
            key = 'identity' if 'identity' in z else 'coordinate_id'
            assert str(z[key]) == str(ref['identity'])
            s = int(z['source'])
            assert s not in new
            new[s] = z['lower'].copy(), z['rates'].copy()
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for s, (lower, rates) in old.items():
        np.testing.assert_array_equal(lower, new[s][0])
        np.testing.assert_array_equal(rates, new[s][1])
    verified = json.loads((a.acquisition/'verification.json').read_text())
    assert verified.get('verified', verified.get('all_new_source_columns_verified', False))
    assert verified.get('verified_sources', verified.get('final_sources')) == len(new)
    e, initial, edges = ref['energies_cm'], prep['initial_population'], prep['frequency_edges_cm']
    before, after = (propagate(e, initial, x, edges) for x in (old, new))
    np.testing.assert_allclose(after['frontier'].sum(axis=1), verified.get('unresolved_probability', verified.get('new_residual')), atol=1e-14)
    grid = np.linspace(2800., 3400., 2401)
    ch0, ch1 = (profile(x['line_gaps_cm'], x['line_flow'], grid) for x in (before, after))
    charea = np.trapezoid(ch0, grid, axis=1)
    energy0, energy1 = before['emitted_energy_histogram_cm'], after['emitted_energy_histogram_cm']
    photons0, photons1 = before['photon_yields'], after['photon_yields']
    energy_l1 = np.sum(abs(energy1-energy0), axis=1)/energy0.sum(axis=1)
    photon_l1 = np.sum(abs(photons1-photons0), axis=1)/photons0.sum(axis=1)
    energy_tv = np.sum(abs(energy1/energy1.sum(axis=1)[:, None]-energy0/energy0.sum(axis=1)[:, None]), axis=1)/2
    ch_l1 = np.trapezoid(abs(ch1-ch0), grid, axis=1)/charea
    result = dict(models=['M+E', 'M'], old_sources=len(old), new_sources=len(new),
        old_summary=before['summary'], new_summary=after['summary'],
        CH_profile_relative_L1=ch_l1.tolist(),
        CH_relative_integral_increment=((np.trapezoid(ch1, grid, axis=1)-charea)/charea).tolist(),
        full_photon_histogram_relative_L1=photon_l1.tolist(),
        full_energy_histogram_relative_L1=energy_l1.tolist(),
        normalized_energy_histogram_TV=energy_tv.tolist(),
        normalized_energy_profile_completion_TV_bound=[s['unresolved_energy_cm']/(s['resolved_emitted_energy_cm']+s['unresolved_energy_cm']) for s in after['summary']],
        original_columns_bitwise_unchanged=True, independently_verified_new_rates=verified,
        photon_histogram_bin_width_cm=float(edges[1]-edges[0]), CH_fwhm_cm=10.,
        scope='Nested known-column sets on identical fixed states, energies and preparation. Differences measure added coverage, not field/cutoff or experimental accuracy. Whole-spectrum values are histogram L1/TV; CH profiles use Gaussian broadening.',
        input_sha256={str(a.baseline/'frozen_graph.npz'):hashlib.sha256((a.baseline/'frozen_graph.npz').read_bytes()).hexdigest(), **hashes})
    (a.output/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    np.savez_compressed(a.output/'comparison.npz', grid_cm=grid, old_CH_profile=ch0, new_CH_profile=ch1,
        frequency_edges_cm=edges, old_photon_histogram=photons0, new_photon_histogram=photons1,
        old_energy_histogram=energy0, new_energy_histogram=energy1)
    print(json.dumps({k:v for k,v in result.items() if k not in ['input_sha256','independently_verified_new_rates']}, indent=2))

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
