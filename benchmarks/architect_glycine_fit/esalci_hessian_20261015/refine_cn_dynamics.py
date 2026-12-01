"""Refit the periodic dynamics continuation with an independent C--N scan."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import pickle

import numpy as np

from fit import BOHR, CM, OUT, Baseline
from improve_dynamics import key
from matrix_architect.asymptotic_pic import (
    AsymptoticPicCorrection,
    asymptotic_pic_correction_design,
)
from matrix_architect.native_refinement import (
    fit_native_point_observations,
    native_refinement_catalog,
)
from matrix_chem import kabsch_rotation, rotate_cartesian_derivatives
from matrix_gaussian import read_gaussian_fchk, read_gaussian_fchk_point_result


def field_value(primitives, baseline, field, corrections, xyz):
    value = baseline(xyz)
    factors = tuple(item.factors for item in corrections)
    coefficients = np.asarray([item.coefficient for item in corrections])
    energy, gradient = asymptotic_pic_correction_design(
        field, primitives, xyz, factors,
    )
    return (
        value.energy_hartree + float(energy @ coefficients),
        value.gradient_hartree_per_bohr.reshape(xyz.shape)
        + (gradient @ coefficients).reshape(xyz.shape) * BOHR,
    )


def main() -> None:
    primitives, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    current = pickle.load(open(OUT / "local_fit.pkl", "rb"))
    old_design = np.load(OUT / "dynamics_refinement_design.npz")
    old_errors = np.load(OUT / "scan_validation.npz")
    baseline = Baseline(primitives, base)

    catalog = native_refinement_catalog(
        primitives,
        periodic_indices=(26, 30),
        maximum_active_primitives=2,
        maximum_fourier_order=6,
        periodic_coupling_shells=2,
        maximum_periodic_pair_fourier_order=4,
        periodic_window_start=0.045,
        periodic_window_end=0.250,
    )
    occupied = {key(term.factors) for term in current.corrections}
    factors = tuple(
        term for term in catalog
        if any(item.form in {"jet_sin", "jet_cos"} for item in term)
        and key(term) not in occupied
    )
    if old_design["energy_design"].shape[1] != len(factors):
        raise RuntimeError("the frozen periodic candidate catalog changed")

    reference_record = read_gaussian_fchk(
        OUT.parents[1] / "trinity_esalci_glycine_d3bj/reference/reference.fchk"
    )
    reference_xyz = np.asarray(reference_record.cartesian_coordinates_bohr) * BOHR
    reference_gradient = np.asarray(
        reference_record.cartesian_gradient_hartree_per_bohr,
    ).reshape(reference_xyz.shape)
    reference_energy = float(reference_record.total_energy_hartree)
    model_reference_energy, model_reference_gradient = field_value(
        primitives, baseline, field, current.corrections, reference_xyz,
    )

    datasets = (
        (json.loads((OUT / "cn_training_points.json").read_text()),
         OUT / "oracle_cn_training"),
        (json.loads((OUT / "cn_training_extension_points.json").read_text()),
         OUT / "oracle_cn_training_extension"),
    )
    new_energy_design = []
    new_gradient_design = []
    new_target_energy = []
    new_target_gradient = []
    training_points = []
    for metadata, source in datasets:
        for point in metadata["points"]:
            training_points.append(point["name"])
            xyz = np.asarray(point["coordinates_angstrom"], dtype=float)
            record = read_gaussian_fchk_point_result(source / f"{point['name']}.fchk")
            returned = np.asarray(record.cartesian_coordinates_bohr) * BOHR
            rotation = kabsch_rotation(returned, xyz)
            qm_gradient, _ = rotate_cartesian_derivatives(
                np.asarray(record.cartesian_gradient_hartree_per_bohr), rotation,
            )
            qm_gradient = qm_gradient.reshape(xyz.shape)
            model_energy, model_gradient = field_value(
                primitives, baseline, field, current.corrections, xyz,
            )
            displacement_bohr = (xyz - reference_xyz) / BOHR
            qm_delta_energy = (
                float(record.total_energy_hartree) - reference_energy
                - float(np.sum(reference_gradient * displacement_bohr))
            )
            model_delta_energy = model_energy - model_reference_energy
            new_target_energy.append(qm_delta_energy - model_delta_energy)
            new_target_gradient.append(
                ((qm_gradient - reference_gradient)
                 - (model_gradient - model_reference_gradient)).reshape(-1) / BOHR
            )
            energy, gradient = asymptotic_pic_correction_design(
                field, primitives, xyz, factors,
            )
            new_energy_design.append(energy)
            new_gradient_design.append(gradient)

    energy_design = np.vstack((
        old_design["energy_design"], np.asarray(new_energy_design),
    ))
    gradient_design = np.concatenate((
        old_design["gradient_design"], np.asarray(new_gradient_design),
    ), axis=0)
    target_energy = np.r_[
        -old_errors["energy_error_cm"] / CM,
        np.asarray(new_target_energy),
    ]
    target_gradient = np.vstack((
        -old_errors["gradient_error_Eh_angstrom"],
        np.asarray(new_target_gradient),
    ))
    old_training = np.r_[np.arange(36), np.arange(152, 216)]
    new_training = np.arange(216, len(energy_design))
    training = np.r_[old_training, new_training]
    validation = np.arange(36, 152)
    result = fit_native_point_observations(
        energy_design,
        gradient_design,
        target_energy,
        target_gradient,
        training_indices=training,
        validation_indices=validation,
        energy_tolerance=0.5 / CM,
        gradient_tolerance=5.0e-4,
        maximum_terms=len(factors),
        condition_limit=1.0e5,
    )
    selected = np.flatnonzero(result.coefficients)
    added = tuple(
        AsymptoticPicCorrection(float(result.coefficients[index]), factors[index])
        for index in selected
    )
    combined = replace(
        current,
        corrections=current.corrections + added,
        coefficients=np.r_[current.coefficients, result.coefficients[selected]],
        resolved_rank=current.resolved_rank + len(added),
        candidate_count=current.candidate_count + len(factors),
        local_derivatives_pass=True,
    )
    output = OUT / "local_fit_dynamics_cn.pkl"
    pickle.dump(combined, open(output, "wb"))
    correction_energy = energy_design @ result.coefficients
    correction_gradient = np.einsum(
        "pdt,t->pd", gradient_design, result.coefficients,
    )

    def errors(rows):
        return {
            "energy_max_cm-1": float(np.max(np.abs(
                correction_energy[rows] - target_energy[rows]
            )) * CM),
            "gradient_max_Eh_angstrom": float(np.max(np.abs(
                correction_gradient[rows] - target_gradient[rows]
            ))),
        }

    report = {
        "schema": "matrix.architect.zaff3.cn-dynamics-refinement.v1",
        "training_points": training_points,
        "holdouts_used_for_fit": False,
        "selected_terms": len(added),
        "condition_number": result.condition_number,
        "accepted": result.accepted,
        "old_training_errors": errors(old_training),
        "cn_training_errors": errors(new_training),
        "saved_validation_errors": errors(validation),
        "fit_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "corrections": [
            {"coefficient": item.coefficient,
             "factors": [asdict(factor) for factor in item.factors]}
            for item in added
        ],
    }
    (OUT / "cn_dynamics_refinement.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if not result.accepted:
        output.unlink(missing_ok=True)
        raise RuntimeError(
            "C--N periodic refinement did not pass E/G selection and validation gates"
        )
    np.savez_compressed(
        OUT / "cn_dynamics_refinement_design.npz",
        energy_design=energy_design,
        gradient_design=gradient_design,
        target_energy=target_energy,
        target_gradient=target_gradient,
        training=training,
        validation=validation,
        coefficients=result.coefficients,
    )
    print(json.dumps({key: value for key, value in report.items()
                      if key != "corrections"}, indent=2))


if __name__ == "__main__":
    main()
