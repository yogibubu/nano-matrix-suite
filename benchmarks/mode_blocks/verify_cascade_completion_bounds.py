"""Independent exhaustive small-graph check of completion envelopes (remote)."""
import itertools
import json
from pathlib import Path
import numpy as np
from analyze_cascade_bottlenecks import branch_envelope


def main():
    rng = np.random.default_rng(20261026)
    cases = 0
    for trial in range(20):
        n = 7
        e = np.array([0., 1., 2., 2., 4., 6., 9.])
        known = rng.random(n) > .45
        known[0] = True
        known[-1] = True
        rows = []
        for s in range(n):
            row = np.zeros(n)
            ids = np.flatnonzero(e < e[s])
            if len(ids) and rng.random() > .2:
                row[ids] = rng.dirichlet(np.ones(len(ids)))
            rows.append(row)
        offsets = np.arange(n+1)*n
        lower = np.tile(np.arange(n), n)
        rates = np.tile(np.concatenate(rows), (2, 1))
        upper = branch_envelope(e, np.argsort(e)[::-1].copy(), offsets, lower, rates, known)[0]
        unknown = np.flatnonzero(~known)
        choices = [[-1]+list(np.flatnonzero(e < e[s])) for s in unknown]
        initial = rng.dirichlet(np.ones(n))
        def propagate(matrix, stop):
            visits = initial.copy()
            spec = np.zeros(10)
            frontier = np.zeros(n)
            photons = 0.
            for s in np.argsort(e)[::-1]:
                if stop and not known[s]:
                    frontier[s] += visits[s]
                    continue
                for b in np.flatnonzero(matrix[s]):
                    flow = visits[s]*matrix[s,b]
                    visits[b] += flow
                    photons += flow
                    spec[int(e[s]-e[b])] += flow*(e[s]-e[b])
            return spec, frontier, photons
        base, f, photons = propagate(np.array(rows), True)
        for destinations in itertools.product(*choices):
            matrix = np.array(rows)
            for s,b in zip(unknown, destinations):
                matrix[s] = 0.
                if b >= 0:
                    matrix[s,b] = 1.
            full, _, count = propagate(matrix, False)
            assert count-photons <= f@upper+1e-12
            missing = full-base
            assert missing.min() >= -1e-12
            assert abs(missing).sum() <= f@e+1e-12
            if base.sum() and full.sum():
                tv = abs(full/full.sum()-base/base.sum()).sum()/2
                assert tv <= (f@e)/(base.sum()+f@e)+1e-12
            cases += 1
    result = dict(passed=True, graphs=20, deterministic_completions=cases,
        degenerate_energies_tested=True, known_dark_rows_tested=True,
        argument="Unknown stochastic branching is a convex mixture of deterministic choices on an acyclic graph. Energy-profile proof also applies to any nonnegative unit-area broadening.")
    Path('docs/reports/aromatic_order_baselines_20261026/completion_bound_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))

if __name__ == '__main__':
    main()
