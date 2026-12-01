"""Cluster-bootstrap paired error changes from the saved BDPCS3 CV report."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FIELDS = {
    "bond_mae_A": ("bond_source_absolute_A", "bond_corrected_absolute_A"),
    "angle_mae_deg": ("angle_source_absolute_deg", "angle_corrected_absolute_deg"),
    "all_atom_rmsd_A": ("all_atom_source_rmsd_A", "all_atom_corrected_rmsd_A"),
    "heavy_atom_rmsd_A": ("heavy_atom_source_rmsd_A", "heavy_atom_corrected_rmsd_A"),
}


def main() -> None:
    report = json.loads((HERE / "report.json").read_text())
    if report["completed_folds"] != report["fold_count"] or len(report["rows"]) != 152:
        raise ValueError("Cross-validation is incomplete")
    groups = defaultdict(list)
    for row in report["rows"]:
        groups[row["scaffold"]].append(row)
    clusters = list(groups.values())
    rng = np.random.default_rng(20261012)
    draws = rng.integers(0, len(clusters), size=(5000, len(clusters)))
    results = {}
    for label, (source_key, corrected_key) in FIELDS.items():
        totals = np.empty((len(clusters), 3))
        for index, cluster in enumerate(clusters):
            source = [value for row in cluster for value in np.atleast_1d(row[source_key])]
            corrected = [value for row in cluster for value in np.atleast_1d(row[corrected_key])]
            totals[index] = (sum(source), sum(corrected), len(source))
        observed = totals.sum(axis=0)
        sampled = totals[draws].sum(axis=1)
        changes = (sampled[:, 1] - sampled[:, 0]) / sampled[:, 2]
        results[label] = {
            "source": float(observed[0] / observed[2]),
            "corrected": float(observed[1] / observed[2]),
            "change_corrected_minus_source": float((observed[1] - observed[0]) / observed[2]),
            "cluster_bootstrap_95_percent_interval_for_change":
                [float(x) for x in np.quantile(changes, (0.025, 0.975))],
        }
    output = {
        "method": "5000 paired bootstrap resamples of 52 scaffold groups; all molecules in a group sampled together",
        "groups": len(clusters), "molecules": len(report["rows"]),
        "metrics": results,
    }
    (HERE / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
