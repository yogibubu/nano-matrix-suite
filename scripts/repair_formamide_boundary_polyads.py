"""Complete open strong contacts of sub-vacuum roots using the saved generator."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from complete_formamide_comparison import iterate_formamide_targets
from full_metric_benchmark_common import require_compute_host
from matrix_pdvci.algebraic import PDVCI
from matrix_pdvci.vp2td_input import load_reference


def missing_strong_partners(generator, states, vec, stretch_count, *,
                            retained_weight=.95, minimum_amplitude=1., stretch_cap=1):
    """Complete contacts whose perturbative rotation is at least order one."""
    existing = set(states)
    weights = abs(vec)**2
    order = np.argsort(-weights)
    count = np.searchsorted(np.cumsum(weights[order]), retained_weight) + 1
    missing = {}
    for j in order[:count]:
        if weights[j] == 0:
            continue
        for partner, value in generator.connected_column(states[j]).items():
            if partner in existing or abs(value) < minimum_amplitude:
                continue
            if any(n > stretch_cap for n in partner[1:1+stretch_count]):
                continue
            missing[partner] = max(missing.get(partner, 0.), float(abs(value)))
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--stretch-cap', type=int, choices=(1,2), default=1)
    args = parser.parse_args()
    require_compute_host()
    source = args.checkpoint
    parent = source.parent
    reference, _ = load_reference(parent/'complete_reference.npz', use_native=False)
    stretch_count = 5
    protected = getattr(reference, 'protected_stretch_modes', ())
    if args.stretch_cap > 1 and not set(range(stretch_count)).issubset(protected):
        raise ValueError('Two-quanta cross contacts require the saved protected stretch reference')
    modes = len(reference.frequencies_cm)
    targets = [(0,)*(modes+1)] + [(i,)+(0,)*modes for i in (1,2,3)]
    targets.extend((0,)+tuple(int(i == j) for i in range(modes)) for j in range(modes))
    for step in range(1,args.rounds+1):
        suffix = '' if args.stretch_cap == 1 else f'_stretch{args.stretch_cap}'
        out = parent/f'{args.checkpoint.name}{suffix}_boundary_{step}'
        if (out/'mixed_refinement.json').exists() and (out/'mixed_refinement_solution.npz').exists():
            source = out
            continue
        with np.load(source/'mixed_refinement_solution.npz') as z:
            states = tuple(map(tuple,z['states']))
            energies, vectors, roots = z['energies_cm'],z['vectors'],z['tracked_roots']
        intruders = np.flatnonzero(energies < energies[roots[0]]-1e-7)
        if not intruders.size:
            print('BOUNDARY_LOWEST',str(source),len(states),flush=True)
            return
        missing = {}
        for grade, generator in enumerate((reference.generator_first, reference.generator_second), 1):
            for root in intruders:
                for partner, amplitude in missing_strong_partners(
                        generator, states, vectors[:, root], stretch_count, stretch_cap=args.stretch_cap).items():
                    missing[partner] = max(missing.get(partner, 0.), amplitude)
            if missing:
                break
        if not missing:
            raise ValueError('Sub-vacuum root persists without eligible order-one contacts in either saved generator')
        domain = tuple(sorted(set(states)|missing.keys()))
        solver = PDVCI(reference,domain,resonance_domain=domain,max_states=len(domain),
                       resonance_expansion='targeted',resonance_coupling_tolerance_cm=1e-8)
        prev = json.loads((source/'mixed_refinement.json').read_text())['history'][-1]
        last = (np.asarray(prev['origins_cm']),np.asarray(prev['intensities_km_mol']))
        out.mkdir(exist_ok=True)
        print('BOUNDARY_PROMOTIONS',step,len(missing),max(missing.values()),'grade',grade,flush=True)
        result = iterate_formamide_targets(reference,solver,targets,domain,out,
            dict(minimum_relative_character=.5,boundary_polyad_completion=True,
                 admission_generator=f'saved S{grade}',minimum_amplitude=1.,
                 maximum_stretch_occupation=args.stretch_cap,
                 retained_intruder_weight=.95,external_state_sums=0),
            len(domain),[],last,0,0.,perf_counter(),True,
            tracking_frame=(np.asarray(states),vectors[:,roots]),compact_moments=True)
        row = result['history'][-1]
        print('BOUNDARY_RESULT',step,row['products'],row['ground_is_lowest'],flush=True)
        source = out
        if row['ground_is_lowest']:
            return
    raise ValueError('The sub-vacuum state was not eliminated within the repair budget')


if __name__ == '__main__':
    main()
