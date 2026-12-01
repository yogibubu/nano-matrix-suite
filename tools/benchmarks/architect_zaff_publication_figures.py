#!/usr/bin/env python3
"""Render publication figures for ZAFF Hessian reduction and Wilson-GF audits."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "benchmarks" / "zaff" / "results"
DEFAULT_FIELDS = ROOT / "benchmarks" / "zaff" / "data"
DEFAULT_FIGURES = ROOT / "benchmarks" / "zaff" / "figures"
CASES = ("glycine", "phenol", "uracil", "cyclohexanol")
HARTREE_TO_KCAL_PER_MOL = 627.5094740631

METHOD_STYLES = {
    "numerical_refitted_control": ("Numerical refit", ":"),
    "physical_exact_qm_terms": ("Exact QM terms", "--"),
    "protected_core_hybrid": ("Production hybrid", "-"),
}
BASIS_COLORS = {
    "PIC": ("PIC", "#4477AA"),
    "SONIC_LOCAL": ("local SONIC", "#EE7733"),
    "HYBRID_LOCAL": ("ring hybrid", "#228833"),
}
LEVEL_LABELS = {"Z0": "5% contract", "Z1": "2% contract", "Z2": "1% contract"}
UNIT_LABELS = {
    "stretch-stretch": r"$|K_{ij}|$ / kcal mol$^{-1}$ $\AA^{-2}$",
    "stretch-angular": r"$|K_{ij}|$ / kcal mol$^{-1}$ $\AA^{-1}$ rad$^{-1}$",
    "angular-angular": r"$|K_{ij}|$ / kcal mol$^{-1}$ rad$^{-2}$",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--fields", type=Path, default=DEFAULT_FIELDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_FIGURES)
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = {
        case: json.loads((args.results / f"{case}.json").read_text(encoding="utf-8"))
        for case in CASES
    }
    fields = {
        case: json.loads((args.fields / f"{case}.zaff.json").read_text(encoding="utf-8"))
        for case in CASES
    }
    _write_gf_audit_csv(results, args.output / "zaff_gf_frequency_audit.csv")
    _plot_gf_propagation(results, args.output / "zaff_gf_error_propagation.png")
    _plot_gf_region_propagation(
        results,
        args.output / "zaff_gf_region_propagation.png",
    )
    _plot_gf_parameter_efficiency(
        results,
        args.output / "zaff_gf_parameter_efficiency.png",
    )
    _plot_mode_overlap_matrices(
        results,
        args.output / "zaff_mode_overlap_matrices_1pct.png",
    )
    _plot_nonbonded_sensitivity(
        results,
        args.output / "zaff_nonbonded_sensitivity.png",
    )
    eliminated = _eliminated_coupling_rows(fields)
    _write_eliminated_csv(eliminated, args.output / "zaff_eliminated_force_constants.csv")
    _plot_eliminated_force_constants(
        eliminated,
        args.output / "zaff_eliminated_force_constants.png",
    )
    for name in (
        "zaff_gf_frequency_audit.csv",
        "zaff_gf_error_propagation.png",
        "zaff_gf_region_propagation.png",
        "zaff_gf_parameter_efficiency.png",
        "zaff_mode_overlap_matrices_1pct.png",
        "zaff_nonbonded_sensitivity.png",
        "zaff_eliminated_force_constants.csv",
        "zaff_eliminated_force_constants.png",
    ):
        print(args.output / name)
    return 0


def _write_gf_audit_csv(results: dict[str, dict[str, Any]], path: Path) -> None:
    fieldnames = (
        "case",
        "method",
        "basis",
        "parameter_count",
        "retained_coupling_count",
        "hessian_eigenvalue_relative_l2_error_percent",
        "gf_frequency_rms_error_cm",
        "gf_frequency_maximum_absolute_error_cm",
        "gf_imaginary_mode_mismatch_count",
        "gf_low_frequency_rms_error_cm",
        "gf_fingerprint_rms_error_cm",
        "gf_stretching_rms_error_cm",
        "gf_mode_mean_squared_overlap",
        "gf_mode_minimum_absolute_overlap",
        "gf_regional_mode_shape_error",
        "gf_low_frequency_mean_squared_overlap",
        "gf_fingerprint_mean_squared_overlap",
        "gf_stretching_mean_squared_overlap",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for case, payload in results.items():
            for method, comparison in payload["basis_comparison_methods"].items():
                for basis, records in comparison["frontiers"].items():
                    for record in records:
                        writer.writerow(
                            {
                                "case": case,
                                "method": method,
                                "basis": basis,
                                "parameter_count": record["parameter_count"],
                                "retained_coupling_count": record["retained_coupling_count"],
                                "hessian_eigenvalue_relative_l2_error_percent": record[
                                    "relative_l2_eigenvalue_error_percent"
                                ],
                                "gf_frequency_rms_error_cm": record[
                                    "gf_frequency_rms_error_cm"
                                ],
                                "gf_frequency_maximum_absolute_error_cm": record[
                                    "gf_frequency_maximum_absolute_error_cm"
                                ],
                                "gf_imaginary_mode_mismatch_count": record[
                                    "gf_imaginary_mode_mismatch_count"
                                ],
                                "gf_low_frequency_rms_error_cm": record[
                                    "gf_region_metrics"
                                ]["low_frequency"]["rms_error_cm"],
                                "gf_fingerprint_rms_error_cm": record[
                                    "gf_region_metrics"
                                ]["fingerprint"]["rms_error_cm"],
                                "gf_stretching_rms_error_cm": record[
                                    "gf_region_metrics"
                                ]["stretching"]["rms_error_cm"],
                                "gf_mode_mean_squared_overlap": record[
                                    "gf_mode_overlap_metrics"
                                ]["mean_squared_overlap"],
                                "gf_mode_minimum_absolute_overlap": record[
                                    "gf_mode_overlap_metrics"
                                ]["minimum_absolute_overlap"],
                                "gf_regional_mode_shape_error": record[
                                    "gf_regional_mode_shape_error"
                                ],
                                "gf_low_frequency_mean_squared_overlap": record[
                                    "gf_mode_overlap_metrics"
                                ]["regions"]["low_frequency"]["mean_squared_overlap"],
                                "gf_fingerprint_mean_squared_overlap": record[
                                    "gf_mode_overlap_metrics"
                                ]["regions"]["fingerprint"]["mean_squared_overlap"],
                                "gf_stretching_mean_squared_overlap": record[
                                    "gf_mode_overlap_metrics"
                                ]["regions"]["stretching"]["mean_squared_overlap"],
                            }
                        )


def _plot_gf_propagation(results: dict[str, dict[str, Any]], path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))
    for axis, case in zip(axes.flat, CASES, strict=True):
        methods = results[case]["basis_comparison_methods"]
        for method, (_method_label, line_style) in METHOD_STYLES.items():
            for basis, (_basis_label, color) in BASIS_COLORS.items():
                records = methods[method]["frontiers"].get(basis, ())
                if not records:
                    continue
                hessian_error = np.asarray(
                    [record["relative_l2_eigenvalue_error_percent"] for record in records]
                )
                gf_error = np.asarray(
                    [record["gf_frequency_rms_error_cm"] for record in records]
                )
                axis.plot(
                    np.maximum(hessian_error, 1.0e-4),
                    np.maximum(gf_error, 1.0e-3),
                    color=color,
                    linestyle=line_style,
                    linewidth=1.4,
                    marker="o",
                    markersize=2.6,
                    alpha=0.9,
                )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.grid(True, which="both", linewidth=0.35, alpha=0.35)
        axis.set_title(case.capitalize())
        axis.set_xlabel("Projected-Hessian eigenvalue error / %")
        axis.set_ylabel(r"Wilson--GF frequency RMS error / cm$^{-1}$")

    basis_handles = [
        plt.Line2D([0], [0], color=color, linewidth=2.0, label=label)
        for label, color in BASIS_COLORS.values()
    ]
    method_handles = [
        plt.Line2D([0], [0], color="black", linestyle=style, linewidth=1.6, label=label)
        for label, style in METHOD_STYLES.values()
    ]
    figure.legend(
        handles=basis_handles + method_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=6,
        frameon=False,
    )
    figure.suptitle(
        "Propagation of Hessian reduction error into same-geometry Wilson--GF frequencies",
        y=0.995,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _plot_nonbonded_sensitivity(
    results: dict[str, dict[str, Any]],
    path: Path,
) -> None:
    available_cases = tuple(
        case
        for case in CASES
        if "vdw_form_sensitivity"
        in results[case]["basis_comparison"].get("nonbonded_optimization", {})
    )
    if not available_cases:
        raise ValueError("no complete nonbonded-sensitivity audits were found")
    colors = dict(zip(CASES, ("#4477AA", "#EE7733", "#228833", "#AA3377"), strict=True))
    controls = (
        ("frozen_cm5_and_nonbonded", "CM5 frozen"),
        ("optimized_charges_fixed_vdw", "charges only"),
        ("optimized_charges_and_nonbonded", "collective optimized"),
        ("nonbonded_omitted_and_absorbed_by_pic", "collective omitted"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for case in available_cases:
        audit = results[case]["basis_comparison"]["nonbonded_optimization"]
        form_rows = audit["vdw_form_sensitivity"]
        models = [row["vdw_model"] for row in form_rows]
        gf = [
            float(row["pic_diagonal_control"]["gf_frequency_rms_error_cm"])
            for row in form_rows
        ]
        overlap = [
            float(
                row["pic_diagonal_control"]["gf_mode_overlap_metrics"][
                    "mean_squared_overlap"
                ]
            )
            for row in form_rows
        ]
        axes[0, 0].plot(models, gf, marker="o", color=colors[case], label=case.capitalize())
        axes[0, 1].plot(models, overlap, marker="o", color=colors[case])

    width = 0.72 / len(available_cases)
    centers = np.arange(len(controls), dtype=float)
    for case_index, case in enumerate(available_cases):
        audit = results[case]["basis_comparison"]["nonbonded_optimization"]
        values = audit["pic_diagonal_controls"]
        offset = (case_index - 0.5 * (len(available_cases) - 1)) * width
        axes[1, 0].bar(
            centers + offset,
            [float(values[key]["gf_frequency_rms_error_cm"]) for key, _label in controls],
            width=width,
            color=colors[case],
        )
        axes[1, 1].bar(
            centers + offset,
            [
                float(values[key]["gf_mode_overlap_metrics"]["mean_squared_overlap"])
                for key, _label in controls
            ],
            width=width,
            color=colors[case],
        )

    axes[0, 0].set_ylabel(r"PIC-diagonal GF RMS / cm$^{-1}$")
    axes[0, 1].set_ylabel(r"PIC-diagonal mean squared mode overlap")
    for axis in axes[0]:
        axis.set_xlabel("nonbonded radial form")
        axis.grid(True, linewidth=0.4, alpha=0.35)
    labels = [label for _key, label in controls]
    for axis in axes[1]:
        axis.set_xticks(centers, labels, rotation=15, ha="right")
        axis.grid(True, axis="y", linewidth=0.4, alpha=0.35)
    axes[1, 0].set_ylabel(r"PIC-diagonal GF RMS / cm$^{-1}$")
    axes[1, 1].set_ylabel(r"PIC-diagonal mean squared mode overlap")
    handles = [
        plt.Line2D([0], [0], color=colors[case], linewidth=2.0, label=case.capitalize())
        for case in available_cases
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=len(available_cases),
        frameon=False,
    )
    figure.suptitle(
        "Collective-field charge and radial-form sensitivity",
        y=0.995,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.885))
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _plot_gf_parameter_efficiency(
    results: dict[str, dict[str, Any]],
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 8.0))
    for axis, case in zip(axes.flat, CASES, strict=True):
        methods = results[case]["basis_comparison_methods"]
        for method, (_method_label, line_style) in METHOD_STYLES.items():
            for basis, (_basis_label, color) in BASIS_COLORS.items():
                records = methods[method]["frontiers"].get(basis, ())
                if not records:
                    continue
                parameter_count = np.asarray([record["parameter_count"] for record in records])
                gf_error = np.asarray(
                    [record["gf_frequency_rms_error_cm"] for record in records]
                )
                order = np.argsort(parameter_count)
                axis.plot(
                    parameter_count[order],
                    np.maximum(gf_error[order], 1.0e-3),
                    color=color,
                    linestyle=line_style,
                    linewidth=1.4,
                    marker="o",
                    markersize=2.6,
                    alpha=0.9,
                )
        axis.set_yscale("log")
        axis.grid(True, which="both", linewidth=0.35, alpha=0.35)
        axis.set_title(case.capitalize())
        axis.set_xlabel("Independent harmonic parameters")
        axis.set_ylabel(r"Wilson--GF frequency RMS error / cm$^{-1}$")

    basis_handles = [
        plt.Line2D([0], [0], color=color, linewidth=2.0, label=label)
        for label, color in BASIS_COLORS.values()
    ]
    method_handles = [
        plt.Line2D([0], [0], color="black", linestyle=style, linewidth=1.6, label=label)
        for label, style in METHOD_STYLES.values()
    ]
    figure.legend(
        handles=basis_handles + method_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=6,
        frameon=False,
    )
    figure.suptitle("Parameter efficiency under the Wilson--GF frequency contract", y=0.995)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _plot_gf_region_propagation(
    results: dict[str, dict[str, Any]],
    path: Path,
) -> None:
    regions = (
        ("low_frequency", "Low frequency (<500 cm$^{-1}$)\ndiagnostic only"),
        ("fingerprint", "Fingerprint (500--2000 cm$^{-1}$)"),
        ("stretching", r"X--H stretching ($\geq$2000 cm$^{-1}$)"),
    )
    colors = dict(zip(CASES, ("#4477AA", "#EE7733", "#228833", "#AA3377"), strict=True))
    figure, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    for axis, (region, title) in zip(axes, regions, strict=True):
        for case in CASES:
            comparison = results[case]["basis_comparison_methods"]["protected_core_hybrid"]
            records = comparison["frontiers"]["SONIC_LOCAL"]
            hessian_error = np.asarray(
                [record["relative_l2_eigenvalue_error_percent"] for record in records]
            )
            region_error = np.asarray(
                [record["gf_region_metrics"][region]["rms_error_cm"] for record in records]
            )
            axis.plot(
                np.maximum(hessian_error, 1.0e-4),
                np.maximum(region_error, 1.0e-3),
                color=colors[case],
                linewidth=1.7,
                marker="o",
                markersize=2.8,
                label=case.capitalize(),
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.grid(True, which="both", linewidth=0.35, alpha=0.35)
        axis.set_title(title)
        axis.set_xlabel("Projected-Hessian eigenvalue error / %")
        axis.set_ylabel(r"Regional GF frequency RMS / cm$^{-1}$")
    handles = [
        plt.Line2D([0], [0], color=colors[case], linewidth=2.0, label=case.capitalize())
        for case in CASES
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=4,
        frameon=False,
    )
    figure.suptitle("Frequency-region response of the production local-SONIC frontier", y=0.995)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.80))
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _strict_target_record(comparison: dict[str, Any], basis: str) -> dict[str, Any]:
    target = min(
        comparison["targets"],
        key=lambda row: abs(float(row["relative_l2_error_target"]) - 0.01),
    )
    record = target.get(basis)
    if record is None:
        raise ValueError(f"no {basis} candidate reaches the 1% overlap-matrix contract")
    return record


def _plot_mode_overlap_matrices(
    results: dict[str, dict[str, Any]],
    path: Path,
) -> None:
    rows = (
        ("pic_diagonal_frozen", "PIC diagonal\nCM5 frozen"),
        ("pic_diagonal_optimized", "PIC diagonal\nZAFF non-bonded"),
        ("numerical_refitted_control", "Coupled numerical"),
        ("protected_core_hybrid", "Production hybrid"),
    )
    figure, axes = plt.subplots(len(rows), 4, figsize=(12.0, 10.2))
    image = None
    for row, (method, label) in enumerate(rows):
        for column, case in enumerate(CASES):
            axis = axes[row, column]
            comparison = results[case]["basis_comparison_methods"][
                "protected_core_hybrid"
            ]
            nonbonded_audit = results[case]["basis_comparison"].get(
                "nonbonded_optimization",
                results[case]["basis_comparison"].get(
                    "electrostatic_charge_optimization",
                    {},
                ),
            )
            if (
                method in {"pic_diagonal_frozen", "pic_diagonal_optimized"}
                and "pic_diagonal_controls" not in nonbonded_audit
            ):
                axis.axis("off")
                axis.text(
                    0.5,
                    0.5,
                    "collective-field\naudit unavailable",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
                continue
            if method == "pic_diagonal_frozen":
                record = nonbonded_audit["pic_diagonal_controls"][
                    "frozen_cm5_and_nonbonded"
                ]
            elif method == "pic_diagonal_optimized":
                record = nonbonded_audit["pic_diagonal_controls"][
                    "optimized_charges_and_nonbonded"
                ]
            else:
                comparison = results[case]["basis_comparison_methods"][method]
                record = _strict_target_record(comparison, "SONIC_LOCAL")
            overlap = np.asarray(record["gf_mode_overlap_matrix"], dtype=float)
            assignment = np.asarray(record["gf_mode_assignment"], dtype=int) - 1
            matched_order = overlap[:, assignment]
            image = axis.imshow(
                matched_order,
                origin="lower",
                vmin=0.0,
                vmax=1.0,
                cmap="magma_r",
                interpolation="nearest",
                aspect="equal",
            )
            frequencies = np.abs(
                np.asarray(comparison["gf_reference_frequencies_cm"], dtype=float)
            )
            for boundary in (500.0, 2000.0):
                index = int(np.searchsorted(frequencies, boundary)) - 0.5
                if 0.0 < index < overlap.shape[0] - 1:
                    axis.axhline(index, color="white", linewidth=0.8, alpha=0.9)
                    axis.axvline(index, color="white", linewidth=0.8, alpha=0.9)
            if row == 0:
                axis.set_title(case.capitalize())
            axis.text(
                0.03,
                0.96,
                f"N={record['parameter_count']}",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=7,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75},
            )
            if column == 0:
                axis.set_ylabel(f"{label}\nQM mode index")
            else:
                axis.set_ylabel("QM mode index")
            if row == len(rows) - 1:
                axis.set_xlabel("matched model mode index")
            axis.tick_params(labelsize=7)
    if image is not None:
        colorbar_axis = figure.add_axes((0.915, 0.16, 0.014, 0.68))
        colorbar = figure.colorbar(image, cax=colorbar_axis)
        colorbar.set_label("absolute mass-weighted overlap")
    figure.suptitle(
        "PIC-diagonal standard versus joint 1% local-SONIC models",
        y=0.992,
    )
    figure.subplots_adjust(
        left=0.075,
        right=0.88,
        bottom=0.07,
        top=0.94,
        wspace=0.28,
        hspace=0.25,
    )
    figure.savefig(path, dpi=300)
    plt.close(figure)


def _coordinate_dimension(label: str) -> str:
    prefix = str(label).split(":", 1)[0].upper()
    return "stretch" if prefix.startswith("STRE") else "angular"


def _coupling_unit_family(labels: list[str] | tuple[str, str]) -> str:
    dimensions = tuple(_coordinate_dimension(label) for label in labels)
    if dimensions == ("stretch", "stretch"):
        return "stretch-stretch"
    if "stretch" in dimensions:
        return "stretch-angular"
    return "angular-angular"


def _eliminated_coupling_rows(fields: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case, payload in fields.items():
        levels = {level["identifier"]: level for level in payload["zoom_levels"]}
        complete = levels["Z3"]
        complete_basis = complete["coordinate_basis"]
        complete_couplings = complete["metadata"]["retained_couplings"]
        complete_by_key = {
            tuple(int(value) for value in coupling["coordinate_indices"]): coupling
            for coupling in complete_couplings
        }
        for level_id in ("Z0", "Z1", "Z2"):
            level = levels[level_id]
            if level["coordinate_basis"] != complete_basis:
                continue
            retained = {
                tuple(int(value) for value in coupling["coordinate_indices"])
                for coupling in level["metadata"]["retained_couplings"]
            }
            for key, coupling in complete_by_key.items():
                if key in retained:
                    continue
                value = float(coupling["force_constant"]) * HARTREE_TO_KCAL_PER_MOL
                labels = list(coupling["coordinate_labels"])
                family = _coupling_unit_family(labels)
                rows.append(
                    {
                        "case": case,
                        "level": level_id,
                        "contract": LEVEL_LABELS[level_id],
                        "basis": complete_basis,
                        "coordinate_indices": f"{key[0]}:{key[1]}",
                        "left_label": labels[0],
                        "right_label": labels[1],
                        "chemical_relation": coupling["relation"],
                        "unit_family": family,
                        "force_constant_chemical_units": value,
                        "absolute_force_constant_chemical_units": abs(value),
                    }
                )
    return rows


def _write_eliminated_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError("no common-basis eliminated ZAFF couplings were found")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=tuple(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_eliminated_force_constants(rows: list[dict[str, Any]], path: Path) -> None:
    families = tuple(UNIT_LABELS)
    levels = tuple(LEVEL_LABELS)
    colors = dict(zip(CASES, ("#4477AA", "#EE7733", "#228833", "#AA3377"), strict=True))
    figure, axes = plt.subplots(3, 3, figsize=(11.0, 9.0))
    for row_index, family in enumerate(families):
        for column_index, level in enumerate(levels):
            axis = axes[row_index, column_index]
            for case in CASES:
                values = np.asarray(
                    [
                        record["absolute_force_constant_chemical_units"]
                        for record in rows
                        if record["case"] == case
                        and record["level"] == level
                        and record["unit_family"] == family
                    ],
                    dtype=float,
                )
                values = np.sort(values[values > 1.0e-12])
                if not values.size:
                    continue
                remaining = values.size - np.arange(values.size)
                axis.step(values, remaining, where="post", color=colors[case], label=case)
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.grid(True, which="both", linewidth=0.35, alpha=0.35)
            if row_index == 0:
                axis.set_title(LEVEL_LABELS[level])
            if column_index == 0:
                axis.set_ylabel("Eliminated couplings\nabove threshold")
            if row_index == len(families) - 1:
                axis.set_xlabel(UNIT_LABELS[family])
            else:
                axis.set_xlabel(UNIT_LABELS[family])
    handles = [
        plt.Line2D([0], [0], color=colors[case], linewidth=2.0, label=case.capitalize())
        for case in CASES
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=4,
        frameon=False,
    )
    figure.suptitle(
        "Chemical magnitudes of couplings eliminated from the complete local-SONIC model",
        y=0.995,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    figure.savefig(path, dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
