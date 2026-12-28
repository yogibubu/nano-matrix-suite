"""Check saved optical TD profiles against a halved time step on Oracle."""
import argparse
import json
from pathlib import Path
import socket
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_trinity import harmonic_vibronic_td
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle required')
    for name in ('absorption-S1', 'absorption-S2', 'fluorescence-S1', 'fluorescence-S2'):
        folder = args.root/name
        destination = folder/'time-step-check.json'
        if destination.exists():
            print(destination.read_text(), flush=True)
            continue
        report = json.loads((folder/'result.json').read_text())
        with np.load(folder/'model.npz', allow_pickle=False) as z:
            model = HarmonicVibronicModel(z['wi'], z['wf'], z['J'], z['shift'],
                float(z['gap']), z['mu'], z['gradient'])
        fine = harmonic_vibronic_td(model, kind=report['kind'], operator='FCHT',
            time_step_fs=.125, time_points=8193, gaussian_sigma_cm=50., workers=4)
        with np.load(folder/'td.npz', allow_pickle=False) as saved:
            axis = saved['wavenumbers_cm']
            indices = np.searchsorted(fine['wavenumbers_cm'], axis-1e-6)
            if not np.allclose(fine['wavenumbers_cm'][indices], axis, rtol=0., atol=1e-6):
                raise RuntimeError('refinement does not share the saved frequency grid')
            difference = fine['density_au2_per_cm'][indices]-saved['density_au2_per_cm']
            peak = float(np.max(abs(saved['density_au2_per_cm'])))
            relative = float(np.max(abs(difference))/peak)
        result = dict(host=socket.getfqdn(), profile=name,
            original_time_step_fs=.25, refined_time_step_fs=.125,
            time_window_fs=1024., gaussian_sigma_cm=50.,
            maximum_density_difference_over_peak=relative,
            difference_L1_over_total_strength=float(np.sum(abs(difference))
                *(axis[1]-axis[0])/fine['diagnostics']['zero_time_sum_rule']['total']),
            fine_time_window_tail_ratio=fine['diagnostics']['time_window_tail_ratio'])
        destination.write_text(json.dumps(result, indent=2)+'\n')
        print(destination.read_text(), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
