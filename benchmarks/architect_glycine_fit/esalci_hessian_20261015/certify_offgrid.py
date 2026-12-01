"""Certify the frozen ZAFF3 dynamics field on independent Oracle points."""

from __future__ import annotations

import json
import pickle

import numpy as np

from fit import BOHR, CM, OUT, Baseline
from matrix_architect.asymptotic_pic import asymptotic_pic_correction_design
from matrix_chem import kabsch_rotation, rotate_cartesian_derivatives
from matrix_gaussian import read_gaussian_fchk, read_gaussian_fchk_point_result


def field_value(primitives, baseline, field, corrections, xyz):
    base = baseline(xyz)
    factors = tuple(item.factors for item in corrections)
    coefficients = np.asarray([item.coefficient for item in corrections])
    energy, gradient = asymptotic_pic_correction_design(
        field, primitives, xyz, factors,
    )
    return (
        base.energy_hartree + float(energy @ coefficients),
        base.gradient_hartree_per_bohr.reshape(xyz.shape)
        + (gradient @ coefficients).reshape(xyz.shape) * BOHR,
    )


def main() -> None:
    source = OUT / "oracle_offgrid"
    points = json.loads((OUT / "offgrid_points.json").read_text())
    primitives, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    fit_path = OUT / "local_fit_dynamics_final.pkl"
    fit = pickle.load(open(fit_path, "rb"))
    baseline = Baseline(primitives, base)
    reference_record = read_gaussian_fchk(
        OUT.parents[1] / "trinity_esalci_glycine_d3bj/reference/reference.fchk"
    )
    reference_xyz = np.asarray(reference_record.cartesian_coordinates_bohr) * BOHR
    reference_gradient = np.asarray(
        reference_record.cartesian_gradient_hartree_per_bohr,
    ).reshape(reference_xyz.shape)
    reference_energy = float(reference_record.total_energy_hartree)
    field_reference_energy, field_reference_gradient = field_value(
        primitives, baseline, field, fit.corrections, reference_xyz,
    )
    rows = []
    for point in points["points"]:
        intended = np.asarray(point["coordinates_angstrom"], dtype=float)
        record = read_gaussian_fchk_point_result(source / f"{point['name']}.fchk")
        returned = np.asarray(record.cartesian_coordinates_bohr) * BOHR
        rotation = kabsch_rotation(returned, intended)
        qm_gradient, _ = rotate_cartesian_derivatives(
            np.asarray(record.cartesian_gradient_hartree_per_bohr), rotation,
        )
        qm_gradient = qm_gradient.reshape(intended.shape)
        field_energy, field_gradient = field_value(
            primitives, baseline, field, fit.corrections, intended,
        )
        displacement_bohr = (intended - reference_xyz) / BOHR
        corrected_qm_energy = (
            float(record.total_energy_hartree) - reference_energy
            - float(np.sum(reference_gradient * displacement_bohr))
        )
        corrected_field_energy = field_energy - field_reference_energy
        qm_delta_gradient = qm_gradient - reference_gradient
        field_delta_gradient = field_gradient - field_reference_gradient
        rows.append({
            "name": point["name"],
            "primitive_index": point["primitive_index"],
            "offset_degree": point["offset_degree"],
            "energy_error_cm-1": float(
                (corrected_field_energy - corrected_qm_energy) * CM
            ),
            "gradient_max_error_Eh_angstrom": float(np.max(np.abs(
                (field_delta_gradient - qm_delta_gradient) / BOHR
            ))),
        })
    energy_max = max(abs(row["energy_error_cm-1"]) for row in rows)
    gradient_max = max(row["gradient_max_error_Eh_angstrom"] for row in rows)
    report = {
        "schema": "matrix.architect.zaff3.offgrid_certificate.v1",
        "field": fit_path.name,
        "electronic_level": points["electronic_level"],
        "stationary_reference_convention": "subtract reference QM energy and gradient",
        "energy_tolerance_cm-1": 0.5,
        "gradient_tolerance_Eh_angstrom": 5.0e-4,
        "energy_max_error_cm-1": energy_max,
        "gradient_max_error_Eh_angstrom": gradient_max,
        "accepted": energy_max <= 0.5 and gradient_max <= 5.0e-4,
        "points": rows,
    }
    (OUT / "offgrid_certificate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
