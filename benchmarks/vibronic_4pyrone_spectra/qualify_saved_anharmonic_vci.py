"""Nuclear spectral comparison on the saved frozen 3-mode pyrone ZAFF slice.

No rate or optical transition property is inferred. This reuses converged low
acceptor states and the refined source quadrature instead of repeating solves.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import harmonic_overlap_matrix


def chart(a, b, linear):
    ev, u = np.linalg.eigh(b); root = (u*np.sqrt(ev))@u.T
    ev, u = np.linalg.eigh(root@a@root); w = np.sqrt(ev)
    return w, root@u/np.sqrt(w), -np.linalg.solve(a, linear)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--levels', type=int, default=40)
    args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified compute host required')
    if not 5 <= args.levels <= 100:
        raise ValueError('bounded low-energy qualification required')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'result.json').exists():
        print((args.output/'result.json').read_text()); return
    root = args.root; saved = root/'native-vci-qualified-14-21-23-q64-i20'
    refined = root/'native-vci-qualified-14-21-23-q64-i20-sq128-ss20'
    meta = json.loads((refined/'result.json').read_text())
    z = np.load(root/'common-native-cuts.npz'); modes = np.array(meta['modes_1based'])-1
    qeq = [-np.linalg.solve(z[s+'_kq_cm'], z[s+'_linear_cm']) for s in ('S0', 'T1')]
    midpoint = (qeq[0]+qeq[1])/2; charts = {}
    for state in ('S0', 'T1'):
        a = z[state+'_kq_cm'][np.ix_(modes, modes)]
        b = z[state+'_kp_cm'][np.ix_(modes, modes)]
        linear = (z[state+'_kq_cm']@midpoint+z[state+'_linear_cm'])[modes]
        charts[state] = chart(a, b, linear)
    wi, ci, di = charts['T1']; wf, cf, df = charts['S0']
    j = np.linalg.solve(cf, ci)*np.sqrt(wi)[None, :]/np.sqrt(wf)[:, None]
    shift = np.linalg.solve(cf, di-df)
    model = HarmonicVibronicModel(wi, wf, j, shift, 0., np.zeros(3), np.zeros((3, 3)))
    report = dict(host=socket.getfqdn(), modes_1based=meta['modes_1based'],
        scope='low-energy FC nuclear spectrum on a frozen 3D S0/T1 ZAFF slice with constant projected full kinetic matrices; not all 27 modes, S1/S2 anharmonic optics, or a rate',
        field_hashes=meta['field_hashes'], potential_modified=False,
        new_electronic_points=0, source_quadrature=128, acceptor_quadrature=64,
        checkpoint_hashes={}, comparisons=[])
    pair = {}
    for representation in ('common', 'standard'):
        start = perf_counter()
        paths = [refined/f'T1-{representation}-n20.npz', saved/f'S0-{representation}-n26.npz']
        initial, final = [np.load(path) for path in paths]
        for path in paths:
            report['checkpoint_hashes'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        source = initial['vectors'][:, 0]
        if representation == 'common':
            lookup = {tuple(row): i for i, row in enumerate(final['basis'])}
            lifted = np.zeros(len(final['basis']))
            for row, coefficient in zip(initial['basis'], source):
                lifted[lookup[tuple(row)]] = coefficient
        else:
            overlap, _ = harmonic_overlap_matrix(model, initial['basis'], final['basis'],
                maximum_grid_entries=300000000, maximum_harmonic_pairs=10000000)
            lifted = overlap@source
        # All accepting lines are cheap once the saved full eigensystem exists.
        amplitudes = final['vectors'].T@lifted
        strengths = abs(amplitudes)**2
        energies = final['energies']-initial['energies'][0]
        pair[representation] = dict(energies=energies, strengths=strengths)
        report[representation] = dict(seconds=perf_counter()-start,
            source_energy_cm=float(initial['energies'][0]), finite_strength_sum=float(strengths.sum()),
            source_states=len(source), acceptor_states=len(lifted))
    count = args.levels
    ce, se = pair['common']['energies'], pair['standard']['energies']
    cs, ss = pair['common']['strengths'], pair['standard']['strengths']
    report.update(levels=count,
        maximum_line_position_error_cm=float(np.max(abs(ce[:count]-se[:count]))),
        maximum_low_line_strength_error=float(np.max(abs(cs[:count]-ss[:count]))),
        low_strength_fraction_common=float(cs[:count].sum()),
        low_strength_fraction_standard=float(ss[:count].sum()),
        maximum_12_acceptor_excitation_error_cm=float(np.max(abs((ce[:12]-ce[0])-(se[:12]-se[0])))),
        quadrature_and_source_refinement_not_equivalent_to_all_mode_convergence=True)
    np.savez_compressed(args.output/'lines.npz', common_energy_cm=ce, standard_energy_cm=se,
                        common_strengths=cs, standard_strengths=ss)
    (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        main()
