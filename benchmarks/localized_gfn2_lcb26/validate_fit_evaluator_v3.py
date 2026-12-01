"""Check the bond-descriptor fit against its production evaluator."""

from __future__ import annotations

import json

import numpy as np

from matrix_fragment_ndo.intrabond_v3 import (
    IntrabondChannelV3,
    IntrabondGeminalModelV3,
    evaluate_intrabond_correction_v3,
)
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT
from fit_local_geminal import _corrected_gradient, _corrected_hessian
from fit_local_geminal_v3 import _prepare_descriptors, radial_values


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
FIT = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_v3_20261003.json"
NONCOVALENT = ROOT / "docs/reports/localized_gfn2_full_noncovalent_water_dimer_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_fit_evaluator_certificate_v3_20261003.json"


def main() -> None:
    data = json.loads(DATA.read_text())
    fit = json.loads(FIT.read_text())
    model = IntrabondGeminalModelV3.from_fit_report(fit)
    names = tuple(fit["classes"])
    indices = {name: index for index, name in enumerate(names)}
    gap_model = np.asarray([
        (fit["classes"][name]["gap_at_median_hartree"],
         fit["classes"][name]["median_distance_bohr"],
         fit["classes"][name]["gap_log_slope_per_bohr"])
        for name in names
    ])
    order_median = np.asarray([
        fit["classes"][name]["median_pauling_order"] for name in names
    ])
    polarization_median = np.asarray([
        fit["classes"][name]["median_bonding_polarization"] for name in names
    ])
    parameters = np.asarray(
        [fit["classes"][name]["amplitude_a_hartree"] for name in names]
        + [fit["classes"][name]["linear_b_hartree_per_bohr"] for name in names]
        + [fit["classes"][name]["quadratic_c_hartree_per_bohr2"] for name in names]
        + [fit["beta_per_bohr2"], fit["d_order_hartree"],
           fit["d_electronegativity_hartree"],
           fit["d_orbital_polarization_hartree"]]
    )
    energy_error = gradient_error = hessian_error = 0.0
    active = unsupported = harmonic_cases = 0
    for raw in data["cases"]:
        case = _prepare_descriptors(raw, indices)
        energy, first, second = radial_values(
            case, parameters, gap_model, order_median, polarization_median
        )
        channels = tuple(
            IntrabondChannelV3(
                *bond["atoms_zero_based"], bond["class"],
                bond["pauling_order"], bond["distance_bohr"],
                bond["bonding_coefficient_weight_difference"],
            )
            for bond in raw["bonds"]
        )
        xyz = np.asarray(raw["coordinates_angstrom"]) * ANGSTROM_TO_BOHR
        evaluated = evaluate_intrabond_correction_v3(
            xyz, channels, model, compute_hessian=case["baseline_hessian"] is not None
        )
        active += evaluated.active_channels
        unsupported += evaluated.unsupported_channels
        energy_error = max(energy_error, abs(evaluated.energy_hartree - np.sum(energy)))
        gradient_error = max(gradient_error, float(np.max(np.abs(
            raw["gfn2_gradient_hartree_per_bohr"]
            + evaluated.gradient_hartree_per_bohr
            - _corrected_gradient(case, first)
        ))))
        if case["baseline_hessian"] is not None:
            harmonic_cases += 1
            hessian_error = max(hessian_error, float(np.max(np.abs(
                case["baseline_hessian"] + evaluated.hessian_hartree_per_bohr2
                - _corrected_hessian(case, first, second)
            ))))

    if max(energy_error, gradient_error, hessian_error) > 1.0e-10:
        raise RuntimeError("quadratic fit and evaluator disagree")
    report = {
        "schema": "matrix.localized_gfn2_lcb26_fit_evaluator_certificate.v3",
        "fit": str(FIT.relative_to(ROOT)),
        "fit_data": str(DATA.relative_to(ROOT)),
        "cases": len(data["cases"]),
        "harmonic_hessian_cases": harmonic_cases,
        "active_channels": active,
        "unsupported_channels": unsupported,
        "maximum_energy_error_hartree": energy_error,
        "maximum_gradient_error_hartree_per_bohr": gradient_error,
        "maximum_hessian_error_hartree_per_bohr2": hessian_error,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
