#!/usr/bin/env python3
"""Create a matched comparison from two common CYPHER solvent analyses."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OBSERVABLES = (
    (
        "energy",
        "Energy / water",
        "kcal mol$^{-1}$",
        ("production_energy_kcal_per_mol_per_water",),
    ),
    (
        "density",
        "Bulk O density",
        r"\AA$^{-3}$",
        (
            "oxygen_density_profile",
            "bulk_like_between_replica_statistics",
        ),
    ),
    (
        "oo_peak",
        "O--O first peak",
        r"\AA",
        ("rdf", "oo_first_peak_angstrom"),
    ),
    (
        "oo_minimum",
        "O--O first minimum",
        r"\AA",
        ("rdf", "oo_first_minimum_angstrom"),
    ),
    (
        "oo_coordination",
        "RDF coordination",
        "",
        ("rdf", "oo_coordination_number"),
    ),
    (
        "geometric_shell",
        "Discrete first shell",
        "waters",
        ("pure_water_local_environment", "geometric_first_shell"),
    ),
    (
        "hbonded_neighbors",
        "Distinct H-bond partners",
        "waters",
        (
            "pure_water_local_environment",
            "distinct_hydrogen_bonded_neighbors",
        ),
    ),
    (
        "donated_hbonds",
        "Donated H bonds",
        "bonds / water",
        ("hydrogen_bonds", "mean_per_water_between_replica_statistics"),
    ),
    (
        "tetrahedral_order",
        "Tetrahedral order",
        "",
        ("tetrahedral_order",),
    ),
    (
        "dipole",
        "Total dipole",
        "D",
        ("total_dipole_debye",),
    ),
)


def _nested(payload: dict[str, object], path: tuple[str, ...]) -> object:
    value: object = payload
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise KeyError(".".join(path))
        value = value[key]
    return value


def _value_and_sem(
    payload: dict[str, object],
    path: tuple[str, ...],
) -> tuple[float, float | None]:
    value = _nested(payload, path)
    if isinstance(value, (int, float)):
        return float(value), None
    if not isinstance(value, dict):
        raise ValueError(f"{'.'.join(path)} is not a scalar observable")
    statistics = value.get("between_replica_statistics")
    if isinstance(statistics, dict):
        return float(statistics["mean"]), float(
            statistics["replica_standard_error"]
        )
    if "mean" in value and "replica_standard_error" in value:
        return float(value["mean"]), float(value["replica_standard_error"])
    if "mean" in value:
        return float(value["mean"]), None
    raise ValueError(f"{'.'.join(path)} has no mean")


def _rows(
    reference: dict[str, object],
    candidate: dict[str, object],
) -> list[dict[str, object]]:
    rows = []
    for key, label, unit, path in OBSERVABLES:
        try:
            reference_value, reference_sem = _value_and_sem(reference, path)
            candidate_value, candidate_sem = _value_and_sem(candidate, path)
        except KeyError:
            continue
        combined_sem = (
            None
            if reference_sem is None or candidate_sem is None
            else math.hypot(reference_sem, candidate_sem)
        )
        delta = candidate_value - reference_value
        rows.append(
            {
                "key": key,
                "label": label,
                "unit": unit,
                "reference": reference_value,
                "reference_sem": reference_sem,
                "candidate": candidate_value,
                "candidate_sem": candidate_sem,
                "delta": delta,
                "relative_delta": (
                    delta / reference_value if reference_value != 0.0 else None
                ),
                "combined_standard_score": (
                    delta / combined_sem
                    if combined_sem is not None and combined_sem > 0.0
                    else None
                ),
            }
        )
    return rows


def _read_curve(directory: Path, filename: str) -> np.ndarray:
    with (directory / filename).open(encoding="utf-8") as stream:
        return np.genfromtxt(stream, delimiter=",", names=True)


def _draw(
    reference_directory: Path,
    candidate_directory: Path,
    rows: list[dict[str, object]],
    output: Path,
    reference_label: str,
    candidate_label: str,
) -> None:
    reference_rdf = _read_curve(reference_directory, "rdf.csv")
    candidate_rdf = _read_curve(candidate_directory, "rdf.csv")
    reference_density = _read_curve(reference_directory, "density_profile.csv")
    candidate_density = _read_curve(candidate_directory, "density_profile.csv")
    figure, panels = plt.subplots(1, 3, figsize=(10.8, 3.25), constrained_layout=True)
    panels[0].plot(
        reference_rdf["radius_angstrom"],
        reference_rdf["g_OO"],
        lw=2.0,
        label=reference_label,
    )
    panels[0].plot(
        candidate_rdf["radius_angstrom"],
        candidate_rdf["g_OO"],
        lw=1.5,
        label=candidate_label,
    )
    panels[0].set(
        xlabel=r"$r_{\rm OO}$ / $\mathrm{\AA}$",
        ylabel=r"$g_{\rm OO}(r)$",
    )
    panels[0].legend(frameon=False)
    panels[1].plot(
        reference_density["homothetic_rho"],
        reference_density["oxygen_number_density_angstrom3"],
        lw=2.0,
        label=reference_label,
    )
    panels[1].plot(
        candidate_density["homothetic_rho"],
        candidate_density["oxygen_number_density_angstrom3"],
        lw=1.5,
        label=candidate_label,
    )
    panels[1].set(
        xlabel=r"homothetic coordinate $\rho$",
        ylabel=r"$\rho_{\rm O}$ / $\mathrm{\AA}^{-3}$",
    )
    selected = [
        row
        for row in rows
        if row["key"]
        in {
            "oo_coordination",
            "geometric_shell",
            "hbonded_neighbors",
            "donated_hbonds",
            "tetrahedral_order",
        }
    ]
    y = np.arange(len(selected))
    relative = np.asarray(
        [float(row["candidate"]) / float(row["reference"]) for row in selected]
    )
    panels[2].barh(y, relative, color="#4F78A8")
    panels[2].axvline(1.0, color="#333333", lw=1.0)
    panels[2].set_yticks(y, [str(row["label"]) for row in selected])
    panels[2].set_xlabel(f"{candidate_label} / {reference_label}")
    panels[2].invert_yaxis()
    for axis, label in zip(panels, ("(a)", "(b)", "(c)"), strict=True):
        axis.text(
            0.02,
            0.98,
            label,
            transform=axis.transAxes,
            va="top",
            fontweight="bold",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    figure.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(figure)


def _latex(rows: list[dict[str, object]], path: Path) -> None:
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Matched MC--MD pure-water observables obtained with the common CYTHER analysis.}",
        r"\label{tab:mc-md-comparison}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Observable & MC & MD & MD$-$MC\\",
        r"\midrule",
    ]
    for row in rows:
        unit = f" ({row['unit']})" if row["unit"] else ""
        lines.append(
            f"{row['label']}{unit} & {float(row['reference']):.6g} & "
            f"{float(row['candidate']):.6g} & {float(row['delta']):+.3g}\\\\"
        )
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table}"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_directory", type=Path)
    parser.add_argument("candidate_directory", type=Path)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--reference-label", default="MC")
    parser.add_argument("--candidate-label", default="MD")
    args = parser.parse_args()
    reference = json.loads(
        (args.reference_directory / "summary.json").read_text(encoding="utf-8")
    )
    candidate = json.loads(
        (args.candidate_directory / "summary.json").read_text(encoding="utf-8")
    )
    rows = _rows(reference, candidate)
    args.output_directory.mkdir(parents=True, exist_ok=True)
    with (args.output_directory / "comparison.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "schema": "matrix.cyther.solvent_ensemble_comparison.v1",
        "reference": str(args.reference_directory),
        "candidate": str(args.candidate_directory),
        "reference_label": args.reference_label,
        "candidate_label": args.candidate_label,
        "rows": rows,
    }
    (args.output_directory / "comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _latex(rows, args.output_directory / "comparison.tex")
    _draw(
        args.reference_directory,
        args.candidate_directory,
        rows,
        args.output_directory / "comparison.pdf",
        args.reference_label,
        args.candidate_label,
    )
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
