"""Use measured combination differences to score candidate line assignments."""

from collections import defaultdict
from itertools import combinations, product
from math import exp, prod, sqrt


def rectangular_support(peaks, catalog, costs, *, max_trials=100_000):
    """Collect support for peak/transition pairs on closed four-edge paths.

    The catalog determines connectivity. Only measured frequencies and
    their uncertainties enter the cycle closure. Catalog residuals temper
    accidental combinations, while each peak is used once per cycle.
    """
    graph = defaultdict(dict)
    matches = defaultdict(list)
    for (peak, line), cost in costs.items():
        transition = catalog[line]
        if "components" in transition:
            continue
        low = str(transition["lower"]["state_id"])
        high = str(transition["upper"]["state_id"])
        if low == high:
            continue
        graph[low].setdefault(high, set()).add((line, 1))
        graph[high].setdefault(low, set()).add((line, -1))
        matches[line].append((cost, peak))

    # Bound the number of measured alternatives per transition in the
    # cycle search. All alternatives remain in the final assignment.
    for line, options in matches.items():
        matches[line] = sorted(options)[:4]
    paths = defaultdict(list)
    for middle, neighbors in graph.items():
        for start, end in combinations(sorted(neighbors), 2):
            paths[start, end].append(middle)

    support = {}
    trial_count = 0
    consistent_cycles = 0
    for (start, end), middles in sorted(paths.items()):
        for left, right in combinations(sorted(middles), 2):
            # The other diagonal describes the same four vertices.
            if (left, right) < (start, end):
                continue
            vertices = (start, left, end, right, start)
            sides = [
                [(line, sign) for line, sign in sorted(graph[a][b])]
                for a, b in zip(vertices, vertices[1:])
            ]
            best_in_cycle = {}
            for edges in product(*sides):
                options = [matches[line] for line, _ in edges]
                trial_count += prod(map(len, options))
                if trial_count > max_trials:
                    # An incomplete scan could bias the assignment.
                    return {}, dict(
                        trials=trial_count, supported_cycles=0, budget_exceeded=True
                    )
                for trial in product(*options):
                    indices = [peak for _, peak in trial]
                    if len(set(indices)) != 4:
                        continue
                    observations = [peaks[peak] for peak in indices]
                    uncertainty = sqrt(
                        sum(row["uncertainty_MHz"] ** 2 for row in observations)
                    )
                    closure = sum(
                        sign * row["frequency_MHz"]
                        for (_, sign), row in zip(edges, observations, strict=True)
                    )
                    error = closure / uncertainty
                    if abs(error) > 2.5:
                        continue
                    total = sum(cost for cost, _ in trial)
                    for (line, _), (cost, peak) in zip(edges, trial, strict=True):
                        strength = exp(-0.5 * error * error - (total - cost) / 12.0)
                        key = peak, line
                        best_in_cycle[key] = max(strength, best_in_cycle.get(key, 0.0))
            if best_in_cycle:
                consistent_cycles += 1
                for key, strength in best_in_cycle.items():
                    support[key] = max(strength, support.get(key, 0.0))
    return support, dict(
        trials=trial_count, supported_cycles=consistent_cycles, budget_exceeded=False
    )
