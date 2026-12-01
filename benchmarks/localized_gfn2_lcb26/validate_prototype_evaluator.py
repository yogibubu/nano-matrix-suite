"""Certify fitted prototype radial model against the standalone evaluator."""

from __future__ import annotations

import json

import numpy as np

from matrix_fragment_ndo.intrabond_prototypes import (
    PrototypeBondChannel,
    PrototypeIntrabondModel,
    evaluate_prototype_intrabond_correction,
    interpolate_prototypes,
    prototype_cardinal_transform,
)

from audit_targets import ROOT
from fit_intrabond_synthon_continuous import _prepare
from fit_intrabond_synthon_prototypes import _descriptors, radial_values
from fit_local_geminal import DATA, _corrected_gradient, _corrected_hessian


FIT = ROOT / "docs/reports/localized_gfn2_lcb26_intrabond_prototypes_fit_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_prototype_evaluator_certificate_20261003.json"


def main() -> None:
    data = json.loads(DATA.read_text())
    fit = json.loads(FIT.read_text())
    model = PrototypeIntrabondModel.from_fit_report(fit)
    prototype_vectors = [entry["descriptor"] for entry in fit["prototype_definitions"]]
    transform = prototype_cardinal_transform(prototype_vectors, fit["descriptor_scales"])
    errors_energy = []
    errors_gradient = []
    errors_hessian = []
    for raw in data["cases"]:
        case = _prepare(raw)
        descriptors = _descriptors(case)
        weights = np.asarray([
            interpolate_prototypes(row, prototype_vectors, fit["descriptor_scales"], transform)
            for row in descriptors
        ])
        case["prototype_weights"] = weights
        channels = tuple(
            PrototypeBondChannel(
                *bond["atoms_zero_based"], bond["distance_bohr"],
                bond["local_gap_hartree"], case["center"][index],
                tuple(weights[index]),
            )
            for index, bond in enumerate(raw["bonds"])
        )
        xyz = np.asarray(raw["coordinates_angstrom"]) * 1.8897261246257702
        result = evaluate_prototype_intrabond_correction(
            xyz, channels, model, compute_hessian=case["baseline_hessian"] is not None)
        energies, first, second = radial_values(case, np.asarray(fit["coefficients"]))
        errors_energy.append(abs(result.energy_hartree - np.sum(energies)))
        fit_gradient = _corrected_gradient(case, first) - case["baseline_gradient"]
        errors_gradient.append(float(np.max(np.abs(
            result.gradient_hartree_per_bohr - fit_gradient))))
        if result.hessian_hartree_per_bohr2 is not None:
            fit_hessian = _corrected_hessian(case, first, second) - case["baseline_hessian"]
            errors_hessian.append(float(np.max(np.abs(
                result.hessian_hartree_per_bohr2 - fit_hessian))))
    report = {
        "schema": "matrix.localized_gfn2_lcb26_prototype_evaluator_certificate.v1",
        "fit": str(FIT.relative_to(ROOT)),
        "cases": len(data["cases"]), "hessian_cases": len(errors_hessian),
        "maximum_energy_difference_hartree": max(errors_energy),
        "maximum_gradient_difference_hartree_per_bohr": max(errors_gradient),
        "maximum_hessian_difference_hartree_per_bohr2": max(errors_hessian),
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
