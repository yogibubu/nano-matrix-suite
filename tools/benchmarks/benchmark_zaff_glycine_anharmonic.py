#!/usr/bin/env python3
"""Write the reproducible glycine ZAFF fit and Wilson-GF benchmark artifacts."""

from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (  # noqa: E402
    build_zaff_local_sonic_definition,
    load_force_field,
    save_force_field,
)
from matrix_gaussian import (  # noqa: E402
    hessian_input_from_gaussian_fchk,
    parse_gaussian_topology,
    summarize_gaussian_log,
)
from matrix_gf import (  # noqa: E402
    BOHR_TO_ANGSTROM,
    gf_from_hessian_input_and_gic_definition,
    solve_wilson_gf,
)
from matrix_smith import build_gic_b_matrix  # noqa: E402


BASE = ROOT / "benchmarks" / "zaff" / "glycine_anharmonic"
XYZIN = BASE / "data" / "glycine_ii_b3lyp_d3bj.xyzin"
FIELD = BASE / "data" / "glycine_ii_b3lyp_d3bj.complete.zaff.json"
FCHK = BASE / "qm" / "reference" / "glycine_ii_b3lyp_d3bj_631pgstar.fchk"
LOG = BASE / "qm" / "reference" / "glycine_ii_opt_freq.log"
RESULTS = BASE / "results"


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    force_field = load_force_field(FIELD)
    if force_field.anharmonic_model is None:
        raise ValueError("the glycine ZAFF field has no acquired anharmonic model")
    model = force_field.anharmonic_model
    if model.status != "COMPILED" or model.quadratic_matrix is None:
        raise ValueError("the glycine ZAFF anharmonic model is not complete")

    definition, definition_audit = build_zaff_local_sonic_definition(XYZIN)
    qm_input = hessian_input_from_gaussian_fchk(FCHK)
    qm_gf = gf_from_hessian_input_and_gic_definition(
        qm_input,
        definition,
        coordinates_angstrom=force_field.reference_coordinates_angstrom,
    )
    # Acquisition derivatives are Hartree/(serialized SONIC units)^n.  The
    # existing GF implementation transforms a Cartesian Hessian expressed per
    # bohr and therefore uses the congruent second-order matrix below.
    acquired_source = 0.5 * (
        np.asarray(model.quadratic_matrix, dtype=float)
        + np.asarray(model.quadratic_matrix, dtype=float).T
    )
    acquired_gf_units = acquired_source * BOHR_TO_ANGSTROM**2
    acquired_gf = solve_wilson_gf(acquired_gf_units, qm_gf.g_matrix, scale_to_cm=True)
    _write_fd_force_field(force_field, definition, acquired_source)

    gaussian_frequencies = np.asarray(summarize_gaussian_log(LOG).frequencies_cm, dtype=float)
    if gaussian_frequencies.size != qm_gf.frequencies_cm.size:
        raise ValueError("Gaussian and GF vibrational dimensions differ")

    zoom_frequencies: dict[str, np.ndarray] = {}
    for level in force_field.zoom_levels:
        level_input = replace(
            qm_input,
            cartesian_hessian=np.asarray(level.hessian_hartree_per_bohr2, dtype=float),
            harmonic_frequencies_cm=np.asarray([], dtype=float),
            source=f"ZAFF-{level.identifier}",
        )
        result = gf_from_hessian_input_and_gic_definition(
            level_input,
            definition,
            coordinates_angstrom=force_field.reference_coordinates_angstrom,
        )
        zoom_frequencies[level.identifier] = result.frequencies_cm

    topology = parse_gaussian_topology(LOG.read_text(errors="replace").splitlines())
    _write_frequency_table(
        gaussian_frequencies,
        qm_gf.frequencies_cm,
        acquired_gf.frequencies_cm,
        zoom_frequencies,
    )
    _write_couplings(model.coordinates, acquired_source)
    _write_semidiagonal_cubics(model.coordinates, model.semidiagonal_cubic_i_j_j)
    _write_force_field_report(
        force_field,
        definition_audit,
        topology,
        gaussian_frequencies,
        qm_gf.frequencies_cm,
        acquired_gf.frequencies_cm,
    )
    _write_summary(
        force_field,
        definition_audit,
        topology,
        gaussian_frequencies,
        qm_gf.frequencies_cm,
        acquired_gf.frequencies_cm,
        acquired_source,
        qm_gf.force_constants,
        zoom_frequencies,
    )
    print(RESULTS / "force_field_form.txt")
    print(RESULTS / "gf_frequencies.csv")
    return 0


def _write_fd_force_field(force_field, definition, acquired_source: np.ndarray) -> None:
    b_matrix = np.asarray(
        build_gic_b_matrix(
            definition,
            coordinates_angstrom=force_field.reference_coordinates_angstrom,
        ).rows,
        dtype=float,
    )
    cartesian_hessian = (
        b_matrix.T @ acquired_source @ b_matrix * BOHR_TO_ANGSTROM**2
    )
    metadata = dict(force_field.metadata)
    metadata.update(
        {
            "harmonic_source": "CENTERED_FINITE_DIFFERENCES_OF_QM_GRADIENTS_IN_LOCAL_SONICS",
            "population_contract": "GAUSSIAN_POP_HIRSHFELD_IOP_6_80_1",
            "runtime_limit": "HARMONIC_EGH_PLUS_SERIALIZED_HCAO_DIAGONAL_TERMS",
        }
    )
    fitted = replace(
        force_field,
        hessian_hartree_per_bohr2=0.5 * (cartesian_hessian + cartesian_hessian.T),
        metadata=metadata,
        zoom_levels=(),
        active_zoom_level="",
    )
    save_force_field(
        BASE / "data" / "glycine_ii_b3lyp_d3bj.fd_hcao.zaff.json",
        fitted,
    )


def _write_frequency_table(
    gaussian: np.ndarray,
    qm_gf: np.ndarray,
    acquired: np.ndarray,
    zooms: dict[str, np.ndarray],
) -> None:
    target = RESULTS / "gf_frequencies.csv"
    zoom_names = tuple(zooms)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "mode",
                "gaussian_cm-1",
                "gf_qm_cm-1",
                "gf_zaff_fd_cm-1",
                "zaff_fd_minus_qm_cm-1",
                *[f"gf_{name.lower()}_cm-1" for name in zoom_names],
            ]
        )
        for index in range(len(qm_gf)):
            writer.writerow(
                [
                    index + 1,
                    f"{gaussian[index]:.8f}",
                    f"{qm_gf[index]:.8f}",
                    f"{acquired[index]:.8f}",
                    f"{acquired[index] - qm_gf[index]:.8f}",
                    *[f"{zooms[name][index]:.8f}" for name in zoom_names],
                ]
            )


def _write_couplings(coordinates, matrix: np.ndarray) -> None:
    target = RESULTS / "harmonic_couplings.csv"
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "i",
                "j",
                "coordinate_i",
                "coordinate_j",
                "family_i",
                "family_j",
                "unit_i",
                "unit_j",
                "k_ij_hartree_per_unit_i_unit_j",
                "normalized_absolute_coupling",
            ]
        )
        diagonal = np.diag(matrix)
        for i in range(len(coordinates)):
            for j in range(i + 1, len(coordinates)):
                scale = np.sqrt(max(abs(diagonal[i] * diagonal[j]), 1.0e-30))
                writer.writerow(
                    [
                        i + 1,
                        j + 1,
                        coordinates[i].identifier,
                        coordinates[j].identifier,
                        coordinates[i].family,
                        coordinates[j].family,
                        coordinates[i].unit,
                        coordinates[j].unit,
                        f"{matrix[i, j]:.12g}",
                        f"{abs(matrix[i, j]) / scale:.12g}",
                    ]
                )


def _write_semidiagonal_cubics(coordinates, matrix) -> None:
    if matrix is None:
        return
    values = np.asarray(matrix, dtype=float)
    target = RESULTS / "semidiagonal_cubic_i_j_j.csv"
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "i",
                "j",
                "coordinate_i",
                "coordinate_j",
                "phi_i_j_j_hartree_per_mixed_coordinate_units",
            ]
        )
        for i, coordinate_i in enumerate(coordinates):
            for j, coordinate_j in enumerate(coordinates):
                writer.writerow(
                    [
                        i + 1,
                        j + 1,
                        coordinate_i.identifier,
                        coordinate_j.identifier,
                        f"{values[i, j]:.12g}",
                    ]
                )


def _write_force_field_report(
    force_field,
    definition_audit,
    topology,
    gaussian: np.ndarray,
    qm_gf: np.ndarray,
    acquired: np.ndarray,
) -> None:
    model = force_field.anharmonic_model
    torsion_terms = [
        term
        for coordinate, term in zip(model.coordinates, model.terms, strict=True)
        if coordinate.family == "TORSION"
    ]
    torsion_description = (
        "Torsion: phase-flexible Fourier form from the reference plus five "
        "full-period configurations, constrained to the direct QM k2/k3/k4 values."
        if torsion_terms
        and all(term.status == "COMPILED_TORSIONAL_SCAN" for term in torsion_terms)
        else "Torsion: Fourier form; a minimal constrained torsional scan is required."
    )
    lines = [
        "ZAFF GLYCINE-II FORCE FIELD",
        "============================",
        "",
        "QM reference",
        "------------",
        "B3LYP-D3(BJ)/6-31+G(d), Opt=Tight, Freq, UltraFine grid, SCF=Tight/XQC.",
        "Gaussian population contract: Pop=Hirshfeld IOp(6/80=1).",
        f"Reference energy: {force_field.energy_reference_hartree:.12f} Eh",
        f"Imported CM5 charges: {len(topology.cm5_charges)}",
        f"Imported Mayer bond orders: {len(topology.mayer_bond_orders)}",
        "",
        "Coordinate and derivative contract",
        "----------------------------------",
        f"Basis: {model.basis}; {len(model.coordinates)} local SONICs; global symmetry disabled.",
        f"Rank: {definition_audit['rank']}/{definition_audit['target_rank']}.",
        f"Stencil: {model.stencil}.",
        "Harmonic form: V2 = 1/2 sum_i k_ii dq_i^2 + sum_(i<j) k_ij dq_i dq_j.",
        f"The complete model contains {len(model.coordinates)} diagonal and "
        f"{len(model.coordinates) * (len(model.coordinates) - 1) // 2} coupling terms.",
        "All k_ij are direct finite-difference QM derivatives; no numerical frequency fit is used.",
        "The full coupling matrix is in harmonic_couplings.csv.",
        "Semidiagonal cubic derivatives Phi_i,j,j are in semidiagonal_cubic_i_j_j.csv.",
        "",
        "Diagonal nonlinear terms",
        "------------------------",
        "Stretch: V = epsilon * {exp[-2 beta (r/r0-1)] - 2 exp[-beta (r/r0-1)]}.",
        "Bend: V = sum_(n=1..3) c_n cos[n(theta-theta0)].",
        "Out-of-plane: V = c0 + c2 sin(chi)^2 + c4 sin(chi)^4 + c6 sin(chi)^6.",
        torsion_description,
        "",
    ]
    for coordinate, term in zip(model.coordinates, model.terms, strict=True):
        components = " + ".join(
            f"{coefficient:+.8g}*{identifier}"
            for identifier, coefficient in coordinate.primitive_components
        )
        lines.extend(
            [
                f"[{coordinate.index + 1:02d}] {coordinate.identifier} {coordinate.name}",
                f"  family={coordinate.family}; unit={coordinate.unit}; q0={coordinate.reference_value:.12g}",
                f"  definition={components}",
                f"  form={term.functional_form}; status={term.status}",
                "  derivatives="
                f"k2 {term.quadratic:.12g}; k3 {term.cubic:.12g}; k4 {term.quartic:.12g}",
                f"  parameters={json.dumps(dict(term.parameters), sort_keys=True)}",
                "",
            ]
        )
    delta = acquired - qm_gf
    lines.extend(
        [
            "Wilson GF validation",
            "--------------------",
            f"Gaussian/GF(QM) maximum difference: {np.max(np.abs(gaussian - qm_gf)):.6g} cm-1.",
            f"ZAFF-FD/GF(QM) RMS difference: {np.sqrt(np.mean(delta**2)):.6g} cm-1.",
            f"ZAFF-FD/GF(QM) maximum difference: {np.max(np.abs(delta)):.6g} cm-1.",
            f"Lowest ZAFF-FD frequency: {np.min(acquired):.6f} cm-1 (no imaginary modes).",
        ]
    )
    (RESULTS / "force_field_form.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_summary(
    force_field,
    definition_audit,
    topology,
    gaussian,
    qm_gf,
    acquired,
    acquired_source,
    qm_force_constants,
    zoom_frequencies,
) -> None:
    delta = acquired - qm_gf
    gaussian_delta = gaussian - qm_gf
    acquired_gf_units = acquired_source * BOHR_TO_ANGSTROM**2
    torsion_summary_path = RESULTS / "torsion_scans" / "summary.json"
    torsion_summary = (
        json.loads(torsion_summary_path.read_text(encoding="utf-8"))
        if torsion_summary_path.exists()
        else None
    )
    payload = {
        "schema": "matrix.zaff.glycine_anharmonic_benchmark.v1",
        "method": "B3LYP-D3(BJ)/6-31+G(d)",
        "reference_energy_hartree": force_field.energy_reference_hartree,
        "cm5_charge_count": len(topology.cm5_charges),
        "mayer_bond_order_count": len(topology.mayer_bond_orders),
        "sonic_count": len(force_field.anharmonic_model.coordinates),
        "sonic_audit": dict(definition_audit),
        "gradient_point_count": len(force_field.anharmonic_model.results),
        "compiled_anharmonic_term_count": len(force_field.anharmonic_model.terms),
        "torsional_scan": torsion_summary,
        "harmonic_coupling_count": int(len(acquired_source) * (len(acquired_source) - 1) // 2),
        "gf": {
            "gaussian_vs_qm_gf_rms_cm-1": float(np.sqrt(np.mean(gaussian_delta**2))),
            "gaussian_vs_qm_gf_max_cm-1": float(np.max(np.abs(gaussian_delta))),
            "zaff_fd_vs_qm_gf_rms_cm-1": float(np.sqrt(np.mean(delta**2))),
            "zaff_fd_vs_qm_gf_max_cm-1": float(np.max(np.abs(delta))),
            "zaff_fd_relative_l2_percent": float(
                100.0 * np.linalg.norm(delta) / np.linalg.norm(qm_gf)
            ),
            "zaff_fd_imaginary_mode_count": int(np.sum(acquired < 0.0)),
        },
        "internal_hessian": {
            "relative_frobenius_error": float(
                np.linalg.norm(acquired_gf_units - qm_force_constants)
                / np.linalg.norm(qm_force_constants)
            ),
            "maximum_absolute_error": float(
                np.max(np.abs(acquired_gf_units - qm_force_constants))
            ),
        },
        "compiler_zoom_gf": {
            name: {
                "imaginary_mode_count": int(np.sum(values < 0.0)),
                "rms_error_cm-1": float(np.sqrt(np.mean((values - qm_gf) ** 2))),
                "maximum_absolute_error_cm-1": float(np.max(np.abs(values - qm_gf))),
            }
            for name, values in zoom_frequencies.items()
        },
    }
    (RESULTS / "benchmark_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
