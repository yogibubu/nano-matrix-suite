"""Explain fixed-pool acquisition jumps and bound unknown spectral completions.

Uses frozen verified graphs only; no rates or molecular derivatives are acquired.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from compare_acquisition_orders import prefix_frontier


@njit(cache=True)
def branch_envelope(e, order, offsets, lower, rates, known):
    """Expected remaining photon upper bound, exact on known outgoing rows.

    Unknown rows may choose any strictly lower state (or remain dark). Equal
    energy groups cannot feed each other. No lower cutoff on photon gaps is used.
    """
    upper = np.zeros((2, len(e)))
    largest = np.zeros(2)
    ascending = order[::-1]
    first = 0
    while first < len(e):
        last = first+1
        while last < len(e) and e[ascending[last]] == e[ascending[first]]:
            last += 1
        for k in range(first, last):
            s = ascending[k]
            if e[s] <= 1e-9:
                continue
            for m in range(2):
                if not known[s]:
                    upper[m, s] = 1+largest[m]
                    continue
                lo, hi = offsets[s], offsets[s+1]
                total = 0.
                for j in range(lo, hi):
                    total += rates[m, j]
                if total > 0:
                    value = 1.
                    for j in range(lo, hi):
                        value += rates[m, j]*upper[m, lower[j]]/total
                    upper[m, s] = value
        for k in range(first, last):
            s = ascending[k]
            for m in range(2):
                largest[m] = max(largest[m], upper[m, s])
        first = last
    return upper


@njit(cache=True)
def terminal_probability(e, descending, offsets, lower, rates, known):
    p = np.zeros((2, len(e)))
    for source in descending[::-1]:
        if e[source] <= 1e-9:
            p[:, source] = 1.
        elif known[source]:
            lo, hi = offsets[source], offsets[source+1]
            for m in range(2):
                total = rates[m, lo:hi].sum()
                if total == 0:
                    p[m, source] = 1.
                else:
                    for j in range(lo, hi):
                        p[m, source] += rates[m, j]*p[m, lower[j]]/total
    return p


def annotations(reference, sources):
    ref = np.load(reference)
    states, w = ref['states'], ref['frequencies_cm']
    blocks = {}
    for k in range(int(ref['block_count'])):
        ids = ref[f'indices_{k}']
        for j, source in enumerate(ids):
            if int(source) in sources:
                blocks[int(source)] = (ids, ref[f'c_{k}'][:, j])
    result = {}
    for source in sources:
        ids, c = blocks.get(source, (np.array([source]), np.ones(1)))
        weights = abs(c)**2
        expected = weights@states[ids]
        dominant = np.argsort(weights)[::-1][:3]
        result[source] = dict(expected_CH_quanta=float(expected[w >= 2800].sum()),
            expected_total_quanta=float(expected.sum()),
            dominant_products=[dict(weight=float(weights[j]),
                modes_one_based=[int(i+1) for i in np.flatnonzero(states[ids[j]])],
                occupations=[int(v) for v in states[ids[j]][states[ids[j]] > 0]],
                frequencies_cm=[float(w[i]) for i in np.flatnonzero(states[ids[j]])]) for j in dominant])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--reference', type=Path, required=True)
    a = p.parse_args()
    os.nice(10)
    graph = np.load(a.directory/'frozen_graph.npz')
    orders = np.load(a.directory/'orders.npz')
    e, initial, offsets, lower, rates, pool = (graph[k] for k in
        ('energies_cm', 'initial_population', 'offsets', 'lower', 'rates', 'pool'))
    with np.load(a.reference) as z:
        np.testing.assert_allclose(z['energies_cm'], e, atol=1e-10, rtol=0)
    descending = np.argsort(e)[::-1].copy()
    args = (e, initial, descending, offsets, lower, rates)
    known = np.zeros(len(e), bool)
    known[pool] = True
    full_f, photons, _ = prefix_frontier(*args, known)
    envelopes = branch_envelope(e, descending, offsets, lower, rates, known)
    missing_photons = np.sum(full_f*envelopes, axis=1)
    initial_energy = float(initial@e)
    unresolved_energy = full_f@e
    # Compute emitted line-energy directly; no frequency-window truncation.
    from replay_verified_cascade import propagate
    acquired = {int(s): (lower[offsets[s]:offsets[s+1]], rates[:, offsets[s]:offsets[s+1]]) for s in pool}
    replay = propagate(e, initial, acquired, np.linspace(0, 3600, 361))
    emitted = np.sum(replay['line_flow']*replay['line_gaps_cm'][None, :], axis=1)
    result = dict(bounds=dict(branch_aware_missing_photon_upper=missing_photons.tolist(),
        branch_aware_two_completion_photon_bound_over_resolved=(2*missing_photons/photons).tolist(),
        energy_spectrum_missing_L1_over_initial_bound=(unresolved_energy/initial_energy).tolist(),
        normalized_energy_profile_TV_bound=(unresolved_energy/(emitted+unresolved_energy)).tolist(),
        resolved_emitted_energy_cm=emitted.tolist(), unresolved_energy_cm=unresolved_energy.tolist(),
        initial_energy_cm=initial_energy,
        assumptions='Fixed strictly downward finite graph. Known branching used exactly; unknown rows may decay to any lower state. Energy spectra weight each line by its emitted photon energy, then apply nonnegative unit-area broadening. TV bound compares the normalized resolved energy spectrum to any full completion.'),
        traces={}, annotation_rule='CH carriers: harmonic wavenumber >=2800 cm^-1. Other modes reported by occupations and frequencies, without inferring bending character from frequency alone.',
        source_sha256={str(a.reference): hashlib.sha256(a.reference.read_bytes()).hexdigest(),
                       str(a.directory/'frozen_graph.npz'): hashlib.sha256((a.directory/'frozen_graph.npz').read_bytes()).hexdigest()})
    all_sources = set()
    for name in ('frontier', 'energy_window', 'random_00'):
        order = orders[name]
        active = np.zeros(len(e), bool)
        before, _, _ = prefix_frontier(*args, active)
        q = before.sum(axis=1)
        records = []
        for k, source in enumerate(order):
            source = int(source)
            incoming = before[:, source].copy()
            active[source] = True
            after, _, _ = prefix_frontier(*args, active)
            next_q = after.sum(axis=1)
            drop = q-next_q
            assert np.min(drop) >= -2e-12
            records.append(dict(step=k+1, source=source, energy_cm=float(e[source]),
                incoming_frontier=incoming.tolist(), q_before=q.tolist(), q_after=next_q.tolist(),
                delta_q=drop.tolist(), downstream_terminal_probability=np.divide(drop, incoming,
                out=np.zeros_like(drop), where=incoming > 1e-14).tolist()))
            q, before = next_q, after
        score = np.array([max(x['delta_q']) for x in records])
        ranked = np.argsort(score)[::-1]
        top = [records[int(i)] for i in ranked[:10]]
        # Check the connectivity explanation independently through branching DP.
        for row in top:
            mask = np.zeros(len(e), bool)
            mask[order[:row['step']]] = True
            terminal = terminal_probability(e, descending, offsets, lower, rates, mask)
            expected_drop = np.array(row['incoming_frontier'])*terminal[:, row['source']]
            np.testing.assert_allclose(expected_drop, row['delta_q'], atol=3e-12, rtol=3e-10)
            row['downstream_terminal_probability'] = terminal[:, row['source']].tolist()
            all_sources.add(row['source'])
        total_drop = 1-full_f.sum(axis=1)
        fractions = {}
        for count in (1, 5, 10):
            fractions[str(count)] = (np.sum([records[int(i)]['delta_q'] for i in ranked[:count]], axis=0)/total_drop).tolist()
        result['traces'][name] = dict(largest_drops=top,
            fraction_total_residual_reduction_at_top_steps=fractions,
            zero_or_tiny_steps=int(np.sum(score < 1e-10)), full_trace=records)
        print('Trace verified', name, flush=True)
    labeled = annotations(a.reference, all_sources)
    for trace in result['traces'].values():
        for row in trace['largest_drops']:
            row['state_content'] = labeled[row['source']]
    (a.directory/'bottlenecks_and_bounds.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result['bounds']), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
