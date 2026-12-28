"""Cross saved sources/acceptors to locate finite-basis FGR discrepancies.

No Hamiltonian is rebuilt, no source coefficient is pruned or normalized,
and the frozen three-coordinate slice is not a full molecular rate model.
"""
import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np
from scipy.special import voigt_profile
from threadpoolctl import threadpool_limits
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.gaussian_source_polynomial import GaussianSourceAmplitude
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, harmonic_gaussian_generator
from matrix_trinity.common_mode_rates import common_vci_nonradiative_rate
from qualify_native_vci import oscillator_chart, state_object


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--shell', type=int, default=34)
    parser.add_argument('--acceptor-directory', type=Path)
    parser.add_argument('--acceptor-shell', type=int, default=40)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified compute host required')
    report = json.loads((args.checkpoint/'result.json').read_text())
    if args.acceptor_directory is not None:
        cached = json.loads((args.acceptor_directory/'result.json').read_text())
        if (cached.get('field_hashes') != report['field_hashes']
                or cached.get('scope') != report['scope']):
            raise ValueError('accepting eigensystem requires identical frozen fields and physical slice')
    output_directory = args.checkpoint if args.output is None else args.output
    output_directory.mkdir(parents=True, exist_ok=True)
    z = np.load(args.root/'common-native-cuts.npz')
    modes = np.array(report['modes_1based'])-1
    midpoint = sum(-np.linalg.solve(z[s+'_kq_cm'], z[s+'_linear_cm']) for s in ('S0', 'T1'))/2
    omega = z['frequencies_cm'][modes]
    charts = {}
    for state in ('S0', 'T1'):
        a = z[state+'_kq_cm'][np.ix_(modes, modes)]
        b = z[state+'_kp_cm'][np.ix_(modes, modes)]
        linear = (z[state+'_kq_cm']@midpoint+z[state+'_linear_cm'])[modes]
        charts[state] = {'standard': oscillator_chart(a, b, linear),
                         'common': (omega, np.eye(len(modes)), np.zeros(len(modes)))}
    saved = {}
    for state in ('S0', 'T1'):
        for rep in ('common', 'standard'):
            path = (args.acceptor_directory/f'{rep}-n{args.acceptor_shell}-q96/window.npz'
                    if state == 'S0' and args.acceptor_directory is not None
                    else args.checkpoint/f'{state}-{rep}-n{args.shell}.npz')
            with np.load(path) as data:
                saved[state, rep] = {key: data[key] for key in ('basis', 'energies', 'vectors')}
    results = []
    projected_sources = {}
    gap = report['gap_final_minus_initial_cm']
    for final_rep in ('common', 'standard'):
        final = saved['S0', final_rep]
        f = state_object(final['basis'], final['energies'], final['vectors'], 'cross-control-'+final_rep)
        for initial_rep in ('common', 'standard'):
            started = time.perf_counter()
            initial = saved['T1', initial_rep]
            if initial_rep == final_rep == 'common':
                # Embed the actual selected source, not the source that happened
                # to be used when an accepting window was first prepared.
                lookup = {tuple(row):k for k,row in enumerate(final['basis'])}
                wave = np.zeros(len(final['basis']), dtype=initial['vectors'].dtype)
                for row, coefficient in zip(initial['basis'],initial['vectors'][:,0]):
                    index = lookup.get(tuple(row))
                    if index is not None:
                        wave[index] = coefficient
            else:
                wi, ci, di = charts['T1'][initial_rep]
                wf, cf, df = charts['S0'][final_rep]
                transform = np.linalg.solve(cf, ci)
                shift = np.linalg.solve(cf, di-df)
                j = transform*np.sqrt(wi)[None, :]/np.sqrt(wf)[:, None]
                model = HarmonicVibronicModel(wi, wf, j, shift, gap, np.zeros(3), np.zeros((3, 3)))
                gen = harmonic_gaussian_generator(model)
                helper = GaussianSourceAmplitude(initial['basis'], initial['vectors'][:, 0], final['basis'],
                    maximum_integrals=40000000, maximum_workspace_bytes=16*1024**3)
                wave = helper.evaluate(gen['matrix'], gen['linear'], np.exp(gen['log_ground']))
            projected_sources[initial_rep, final_rep] = wave
            initial_state = state_object(final['basis'], initial['energies'], wave[:, None], 'cross-control-'+final_rep)
            result = common_vci_nonradiative_rate(initial_state, f, electronic_gap_cm=gap,
                coupling_hartree=[report['SOC_cm']/CM_PER_HARTREE], gaussian_sigma_cm=report['gaussian_sigma_cm'])
            lines = result['lines']
            delta = lines['wavenumbers_cm'].ravel()
            strengths = lines['population_weighted_strengths'].ravel()
            weighted = strengths*voigt_profile(delta, report['gaussian_sigma_cm'], 0.)
            order = np.argsort(weighted)[::-1]
            np.savez_compressed(output_directory/f'lines-{initial_rep}-{final_rep}.npz',
                wavenumbers_cm=delta, strengths=strengths, source_wave=wave,
                basis=final['basis'], energies_cm=final['energies'])
            row = dict(source=initial_rep, acceptor=final_rep, rate_s_1=result['rate_s_1'],
                source_projection_norm=float(np.vdot(wave, wave).real), seconds=time.perf_counter()-started,
                dominant_lines=[dict(final_index=int(k), energy_cm=float(final['energies'][k]),
                    detuning_cm=float(delta[k]), strength=float(strengths[k]),
                    rate_fraction=float(weighted[k]/weighted.sum())) for k in order[:10]])
            results.append(row)
            print(json.dumps(row), flush=True)
    a, b = projected_sources['common', 'common'], projected_sources['standard', 'common']
    output = dict(host=socket.getfqdn(), scope=report['scope'], shell=args.shell,
        acceptor_shell=args.shell if args.acceptor_directory is None else args.acceptor_shell,
        field_hashes=report['field_hashes'], runs=results, source_phase_aligned_L2_difference=float(
            np.sqrt(max(0., np.vdot(a, a).real+np.vdot(b, b).real-2*abs(np.vdot(a, b))))),
        convergence_certified=False, new_electronic_points=0)
    (output_directory/'source-acceptor-cross.json').write_text(json.dumps(output, indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
