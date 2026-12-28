"""Assign colliding indene labels jointly on the saved standard-field model."""

import argparse
import json
import numpy as np

from complete_indene_comparison import ROOT
from complete_formamide_comparison import iterate_formamide_targets
from matrix_pdvci.algebraic import PDVCI
from matrix_pdvci.vp2td_input import load_reference
from full_metric_benchmark_common import require_compute_host
from time import perf_counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--pair", type=int, nargs=2, action="append")
parser.add_argument("--widths", type=int, nargs="+", default=(200, 400, 800))
args = parser.parse_args()
require_compute_host()
base = ROOT/'harmonically_coupled_full_kinetic'
report = json.loads((ROOT/'final_comparison/indene_comparison.json').read_text())
before = base/'joint_assignments'
before.mkdir(exist_ok=True)
pairs = args.pair or [item["modes"] for item in report["shared_assignments"]]
for pair in map(tuple, pairs):
    indices = tuple(i-1 for i in pair)
    names = ('mu0', 'mu1', 'mu2', *(f'character{i}' for i in indices))
    ref, _ = load_reference(base/'complete_reference', use_native=False, properties=names)
    for name in ('protected_stretch_modes', 'diagonal_protection_version'):
        if not hasattr(ref, name):
            raise ValueError(f'Missing saved reference metadata: {name}')
    vac = (0,)*len(ref.frequencies_cm)
    frame = None
    last = None
    previous_n = 0.
    for width in sorted(set(args.widths)):
        out = before / f'modes_{pair[0]}_{pair[1]}' / f'W{width}'
        out.mkdir(parents=True, exist_ok=True)
        saved = out/'mixed_refinement.json'
        if saved.exists():
            d = json.loads(saved.read_text())
        else:
            domain = {vac}
            seeds = [vac]
            for i in indices:
                control = next(c for c in report['rows'][i]['controls'] if c['window_cm'] == width)
                with np.load(control['solution']) as z:
                    states = tuple(map(tuple, z['states']))
                    domain.update(states)
                    root = z['vectors'][:, z['tracked_roots'][1]]
                    order = np.argsort(-abs(root))
                    seeds.append(next(states[j] for j in order if states[j] not in seeds))
            # Enforce nesting without touching the archived per-mode checkpoints.
            if frame is not None:
                domain.update(map(tuple, frame[0]))
            domain = tuple(sorted(domain))
            print('JOINT_START', pair, width, len(domain), flush=True)
            solver = PDVCI(ref, domain, max_states=len(domain), resonance_domain=domain,
                        fixed_normal_form_states=(vac,), resonance_expansion='targeted')
            plan = dict(target_modes=list(indices), joint_modes=list(pair), window_halfwidth_cm=width,
                        minimum_relative_character=None, external_state_sums=0,
                        fixed_reference_ground=True)
            d = iterate_formamide_targets(ref, solver, tuple(seeds), domain, out, plan, len(domain),
                    [], last, 0, previous_n, perf_counter(), True, target_modes=indices,
                    tracking_frame=frame, compact_moments=True)
        with np.load(out/'mixed_refinement_solution.npz') as z:
            frame = (z['states'], z['vectors'][:, z['tracked_roots']])
            assert len(set(z['tracked_roots'])) == 3
        row = d['history'][-1]
        last = (np.array(row['origins_cm']), np.array(row['intensities_km_mol']))
        previous_n = d['nuclear_seconds']
        print('JOINT_RESULT', pair, width, row['origins_cm'], row['intensities_km_mol'],
              row['state_tracking']['squared_overlaps'], flush=True)
    del ref, solver
