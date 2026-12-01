#!/usr/bin/env python3
"""Compare assigned lines using explicit published PI cycles and native labels."""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def published_mapping(convention, action, audit, spectrum):
    operations = action["contract"]["data"]["operations"]
    natoms = len(operations[0]["permutation"])
    indices = []
    for generator in convention["generators"]:
        p = list(range(natoms))
        cycle = [x - 1 for x in generator["cycle_one_based"]]
        for a, b in zip(cycle, cycle[1:] + cycle[:1], strict=True):
            p[a] = b
        indices.append(operations.index({"permutation": p, "inverted": False}))
    orders = np.array([g["order"] for g in convention["generators"]])
    phases = np.array([audit["operations"][i]["grid_translation_radian"] for i in indices]) / (
        2 * np.pi
    )
    for i in indices:
        if not np.array_equal(audit["operations"][i]["linear"], np.eye(len(phases[0]), dtype=int)):
            raise ValueError("published cycle does not act as a pure torsional translation")
    mapping = {}
    for label, character in convention["labels"].items():
        matches = []
        for orbit in spectrum["sector_orbits"]:
            values = np.array([phases @ np.array(s) * orders for s in orbit])
            if np.max(abs(values - np.rint(values))) > 1e-8:
                raise ValueError(
                    "cyclic characters are inconsistent with the published generator order"
                )
            values = np.rint(values).astype(int) % orders
            if any(np.array_equal(v, character) for v in values):
                matches.append(orbit[0])
        if len(matches) != 1:
            raise ValueError("published species has no unique native sector orbit")
        mapping[label] = "".join(map(str, matches[0]))
    return mapping, indices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("spectrum", "tracked", "action", "audit", "convention", "lines", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = {
        name: getattr(args, name)
        for name in ("spectrum", "tracked", "action", "audit", "convention", "lines")
    }
    data = {k: json.loads(v.read_text()) for k, v in paths.items() if k != "lines"}
    mapping, generators = published_mapping(
        data["convention"], data["action"], data["audit"], data["spectrum"]
    )
    runs = data["spectrum"]["runs"]
    tracked = data["tracked"]["runs"]
    grids = sorted({int(key.split("_")[0][4:]) for key in runs})
    counts = sorted({int(key.split("_")[2][6:]) for key in runs})
    if len(grids) < 2 or len(counts) < 2:
        raise ValueError("two grids and contractions required")

    def levels(run):
        return {(x["J"], x["Ka"], x["Kc"]): x for x in run["levels"]}

    with args.lines.open() as f:
        observations = list(csv.DictReader(f))
    compared = []
    for row in observations:
        sig = mapping[row["torsional_species"]]
        key = lambda n, c: f"grid{n}_sigma{sig}_states{c}"
        final = levels(runs[key(grids[-1], counts[-1])])
        grid = levels(runs[key(grids[-2], counts[-1])])
        small = levels(runs[key(grids[-1], counts[-2])])
        tracking = levels(tracked[key(grids[-1], counts[-2])])
        upper = tuple(int(row["upper_" + k]) for k in ("J", "Ka", "Kc"))
        lower = tuple(int(row["lower_" + k]) for k in ("J", "Ka", "Kc"))
        for state in (upper, lower):
            if not tracking[state]["assignment_certified"]:
                raise ValueError(f"unresolved adiabatic assignment: {sig} {state}")
            if len({x[state]["native_eigenindex"] for x in (final, grid, small, tracking)}) != 1:
                raise ValueError(
                    f"parent correlation changes across numerical controls: {sig} {state}"
                )
        freq = lambda states: states[upper]["energy_MHz"] - states[lower]["energy_MHz"]
        predicted = freq(final)
        compared.append(
            {
                **row,
                "native_sigma": sig,
                "predicted_MHz": predicted,
                "observed_MHz": float(row["observed_GHz"]) * 1000,
                "predicted_minus_observed_MHz": predicted - float(row["observed_GHz"]) * 1000,
                "grid_change_MHz": freq(final) - freq(grid),
                "contraction_change_MHz": freq(final) - freq(small),
                "assignment_status": "GEOMETRIC_SPECIES_AND_ADIABATIC_PARENT_CERTIFIED",
            }
        )
    with (args.output / "assigned_predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(compared[0]))
        writer.writeheader()
        writer.writerows(compared)
    included = [r for r in compared if r["included_in_published_fit"] == "true"]

    def statistics(rows):
        residual = np.array([x["predicted_minus_observed_MHz"] for x in rows])
        return {
            "lines": len(rows),
            "rms_MHz": float(np.sqrt(np.mean(residual**2))),
            "maximum_absolute_MHz": float(np.max(abs(residual))),
        }

    # These four sample orbits are the independent coverage of the original
    # grid; point-deletion errors cannot certify new Fourier harmonics.
    targets = np.array(data["action"]["targets"])
    remaining = set(range(targets.shape[1]))
    orbits = []
    while remaining:
        orbit = set(targets[:, min(remaining)])
        orbits.append(sorted(orbit))
        remaining -= orbit
    report = {
        "schema": "matrix.lock.assigned_pi_prediction_comparison.v1",
        "sources": {k: {"path": str(v.resolve()), "sha256": digest(v)} for k, v in paths.items()},
        "producer_sha256": digest(Path(__file__)),
        "published_to_native_sector": mapping,
        "published_generator_indices": generators,
        "assignment_uses_observed_frequencies": False,
        "experimental_parameters_fitted": 0,
        "total_lines_retained": len(compared),
        "excluded_by_primary_source": len(compared) - len(included),
        "included_comparison": statistics(included),
        "by_species": {
            s: statistics([r for r in included if r["torsional_species"] == s]) for s in mapping
        },
        "maximum_grid_change_MHz": max(abs(r["grid_change_MHz"]) for r in included),
        "maximum_contraction_change_MHz": max(abs(r["contraction_change_MHz"]) for r in included),
        "all_assigned_lines_numerically_converged_to_1kHz": all(
            max(abs(r["grid_change_MHz"]), abs(r["contraction_change_MHz"])) < 0.001
            for r in included
        ),
        "independent_original_grid_orbits": len(orbits),
        "sampling_limitation": "The 9x9 scan has four symmetry-inequivalent grid orbits. Sixth torsional harmonics alias third harmonics on this grid. Point deletion quantifies consistency within observed orbits, not accuracy of an unmeasured orbit or higher harmonics.",
        "interpretation": "Unrefined QM-based two-LAM predictions. Numerical convergence is not experimental accuracy. No spectroscopic fit or reproduction at experimental precision is asserted.",
    }
    write(args.output / "comparison.json", report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("sources", "sampling_limitation")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
