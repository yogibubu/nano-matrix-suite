"""Select resonant common-coordinate products using the saved block spectrum.

This is a proposal for a subsequent coupled accepting basis, not a coupled
Hamiltonian or a new molecular rate. All wavefunctions and fields are reused.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_trinity.vibronic_variational import FiniteVibrationalStates
from matrix_trinity.vibronic_common_basis import CommonCoordinateBlock
from matrix_trinity.vibronic_block_window import PositiveBlockWindowProposal


def run(root, power, delta):
    started = perf_counter(); output = root/'selected-common-acceptors'; output.mkdir(exist_ok=True)
    ref = json.loads((root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    z = np.load(root/'common-native-cuts.npz'); frequency = z['frequencies_cm']
    core = np.array(ref['modes_1based'])-1; bath = np.setdiff1d(np.arange(27), core)
    directory = root/'all27-molecular-convergence/n255-L20'
    ladders = [np.load(directory/f'{s}-ladders.npz') for s in ('T1', 'S0')]
    packets = [np.load(root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/T1-common-n34.npz'),
               np.load(root/'all27-molecular-convergence/core-n40-q96-complete-low.npz')]
    states = [FiniteVibrationalStates(p['basis'], p['energies'], p['vectors'], frequency[core], {}) for p in packets]
    blocks = []
    for i, mode in enumerate(bath):
        states1d = [FiniteVibrationalStates(np.arange(len(p['axis']))[:, None], p['native_energies'][i],
                    p['native_vectors'][i], frequency[mode:mode+1], {}) for p in ladders]
        blocks.append(CommonCoordinateBlock((int(mode),), *states1d, ref['common_chart_identity'], 'diagonal'))
    blocks.append(CommonCoordinateBlock(tuple(map(int, core)), *states, ref['common_chart_identity'], 'coupled'))
    lines = []; initial = 0.; ground = 0.
    for block in blocks:
        overlap = block.overlaps(np.array([0]), np.arange(len(block.final.energies_cm)))[:, 0]
        lines.append((block.final.energies_cm-block.final.energies_cm[0], abs(overlap)**2))
        initial += block.initial.energies_cm[0]; ground += block.final.energies_cm[0]
    target = float(initial-ground-ref['gap_final_minus_initial_cm'])
    proposal = PositiveBlockWindowProposal(lines, target_cm=target, sigma_cm=ref['gaussian_sigma_cm'],
                                            bin_width_cm=delta, maximum_workspace_bytes=512*1024**2)
    digest = hashlib.sha256()
    for e, w in lines: digest.update(e.tobytes()); digest.update(w.tobytes())
    digest.update(np.array([target, ref['gaussian_sigma_cm'], delta]).tobytes())
    identity = digest.hexdigest(); samples = []
    for seed in (20261105, 20261106):
        path = output/f'p{power}-s{seed}-d{delta:g}.npz'
        if path.exists():
            data = np.load(path)
            if str(data['identity']) != identity: raise ValueError('saved accepting proposal identity differs')
            rows = data['configurations']
        else:
            draws = qmc.Sobol(len(blocks), scramble=True, seed=seed).random_base2(power)
            rows = proposal.sample(draws)
            np.savez_compressed(path, configurations=rows, identity=identity)
        samples.append(rows)
    unique, count = np.unique(np.vstack(samples), axis=0, return_counts=True)
    contribution = proposal.exact_window_contributions(unique)
    order = np.argsort(contribution)[::-1]; unique = unique[order]; contribution = contribution[order]; count = count[order]
    factor = GOLDEN_RULE_FACTOR*(ref['SOC_cm']/CM_PER_HARTREE)**2
    baseline = json.loads((directory/'native-delta0.005.json').read_text())
    cumulative = factor*np.cumsum(contribution)
    table = []
    for limit in sorted(set(min(k, len(unique)) for k in (32, 128, 512, 2048, 8192, len(unique)))):
        table.append(dict(products=limit, exact_selected_block_rate_s_1=float(cumulative[limit-1]),
                          lower_fraction_of_finite_block_rate=float(cumulative[limit-1]/baseline['upper_rate_s_1'])))
    np.savez_compressed(output/f'candidates-p{power}-d{delta:g}.npz', configurations=unique,
                        exact_window_density_contributions=contribution, draw_counts=count, identity=identity)
    report = dict(host=socket.getfqdn(), samples_per_seed=2**power, seeds=[20261105, 20261106],
        unique_candidates=len(unique), mode_groups=[list(b.modes) for b in blocks],
        source='frozen three-mode core plus 24 native 1D source functions; proposal only',
        available_excitation_cm=target, total_selected_block_rate_s_1=float(cumulative[-1]),
        baseline_block_rate_s_1=baseline['rate_s_1'], coverage=table, identity=identity,
        proposal_diagnostics=proposal.diagnostics, seconds=perf_counter()-started,
        dark_resonant_coupled_partners_included=False, coupled_accepting_basis_converged=False,
        full_native_molecular_rate_converged=False)
    (output/f'result-p{power}-d{delta:g}.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True); p.add_argument('--power', type=int, default=14)
    p.add_argument('--bin-width', type=float, default=.04); args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle compute host required')
    if not 10 <= args.power <= 18 or not .01 <= args.bin_width <= .08: raise ValueError('bounded selection controls required')
    with threadpool_limits(16): run(args.root, args.power, args.bin_width)
