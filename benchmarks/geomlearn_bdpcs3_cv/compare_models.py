"""Paired scaffold-bootstrap comparison of v5 and higher-order out-of-fold models."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FIELDS = {
    "bond_mae_A": "bond_corrected_absolute_A",
    "angle_mae_deg": "angle_corrected_absolute_deg",
    "all_atom_rmsd_A": "all_atom_corrected_rmsd_A",
    "heavy_atom_rmsd_A": "heavy_atom_corrected_rmsd_A",
}


def main() -> None:
    old = json.loads((HERE / "report.json").read_text())
    new = json.loads((HERE / "report_higher_order.json").read_text())
    if (old["completed_folds"] != old["fold_count"]
            or new["completed_folds"] != new["fold_count"]
            or old["dataset_sha256"] != new["dataset_sha256"]
            or old["seed"] != new["seed"]):
        raise ValueError("Cross-validations are incomplete or not paired")
    baseline = {row["name"]: row for row in old["rows"]}
    improved = {row["name"]: row for row in new["rows"]}
    if baseline.keys() != improved.keys():
        raise ValueError("Different held-out molecule sets")
    names_by_group = defaultdict(list)
    for name, row in baseline.items():
        if row["scaffold"] != improved[name]["scaffold"]:
            raise ValueError("Scaffold changed")
        names_by_group[row["scaffold"]].append(name)
    groups = list(names_by_group.values())
    rng = np.random.default_rng(20261012)
    draws = rng.integers(0, len(groups), size=(5000, len(groups)))
    metrics = {}
    for metric, field in FIELDS.items():
        totals = np.empty((len(groups), 3))
        for g, names in enumerate(groups):
            old_values = [v for name in names for v in np.atleast_1d(baseline[name][field])]
            new_values = [v for name in names for v in np.atleast_1d(improved[name][field])]
            if len(old_values) != len(new_values):
                raise ValueError("Primitive counts changed")
            totals[g] = (sum(old_values), sum(new_values), len(old_values))
        observed = totals.sum(axis=0)
        sampled = totals[draws].sum(axis=1)
        changes = (sampled[:, 1] - sampled[:, 0]) / sampled[:, 2]
        metrics[metric] = {
            "previous": float(observed[0] / observed[2]),
            "higher_order": float(observed[1] / observed[2]),
            "change_higher_order_minus_previous": float((observed[1] - observed[0]) / observed[2]),
            "scaffold_bootstrap_95_percent_interval_for_change":
                [float(value) for value in np.quantile(changes, (0.025, 0.975))],
        }
    result = {"molecules": len(baseline), "scaffold_groups": len(groups),
              "bootstrap_replicates": len(draws), "metrics": metrics}
    (HERE / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
