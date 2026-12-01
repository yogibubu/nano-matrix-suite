"""Certify that the fitted and exported intrabond evaluators agree."""

from __future__ import annotations

import json

import numpy as np

from matrix_fragment_ndo import (
    IntrabondChannel,
    IntrabondGeminalModel,
    evaluate_intrabond_correction,
    prepare_intrabond_channels,
)
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT
from fit_local_geminal import _prepare_case, _radial_values, _corrected_gradient, _corrected_hessian


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
FIT = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_20261003.json"
NONCOVALENT = ROOT / "docs/reports/localized_gfn2_full_noncovalent_water_dimer_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_fit_evaluator_certificate_20261003.json"


def main() -> None:
    data = json.loads(DATA.read_text())
    fit = json.loads(FIT.read_text())
    model = IntrabondGeminalModel.from_fit_report(fit)
    names = tuple(fit["classes"])
    indices = {name: index for index, name in enumerate(names)}
    gap_model = np.asarray([
        (fit["classes"][name]["gap_at_median_hartree"],
         fit["classes"][name]["median_distance_bohr"],
         fit["classes"][name]["gap_log_slope_per_bohr"])
        for name in names
    ])
    parameters = np.asarray(
        [fit["classes"][name]["P_hartree2"] for name in names]
        + [fit["classes"][name]["radial_center_bohr"] for name in names]
        + [fit["beta_per_bohr2"]]
    )
    energy_error = gradient_error = hessian_error = 0.0
    active_channels = unsupported_channels = 0
    for raw in data["cases"]:
        case = _prepare_case(raw, indices)
        energy, first, second = _radial_values(case, parameters, gap_model)
        channels = tuple(
            IntrabondChannel(*bond["atoms_zero_based"], bond["class"])
            for bond in raw["bonds"]
        )
        xyz = np.asarray(raw["coordinates_angstrom"]) * ANGSTROM_TO_BOHR
        evaluated = evaluate_intrabond_correction(xyz, channels, model)
        active_channels += evaluated.active_channels
        unsupported_channels += evaluated.unsupported_channels
        energy_error = max(energy_error, abs(evaluated.energy_hartree - np.sum(energy)))
        gradient_error = max(gradient_error, float(np.max(np.abs(
            raw["gfn2_gradient_hartree_per_bohr"]
            + evaluated.gradient_hartree_per_bohr
            - _corrected_gradient(case, first)
        ))))
        if case["baseline_hessian"] is not None:
            hessian_error = max(hessian_error, float(np.max(np.abs(
                case["baseline_hessian"] + evaluated.hessian_hartree_per_bohr2
                - _corrected_hessian(case, first, second)
            ))))

    water = json.loads(NONCOVALENT.read_text())
    xyz = np.asarray(water["coordinates_angstrom"])
    symbols = water["symbols"]
    monomer_channels = prepare_intrabond_channels(symbols[:3], xyz[:3])
    translated = tuple(
        IntrabondChannel(channel.atom_a + 3, channel.atom_b + 3, channel.bond_class)
        for channel in monomer_channels
    )
    complex_correction = evaluate_intrabond_correction(
        xyz * ANGSTROM_TO_BOHR, monomer_channels + translated, model
    )
    separate = [
        evaluate_intrabond_correction(
            xyz[offset:offset + 3] * ANGSTROM_TO_BOHR, monomer_channels, model
        )
        for offset in (0, 3)
    ]
    interaction_error = abs(
        complex_correction.energy_hartree
        - sum(item.energy_hartree for item in separate)
    )
    interaction_gradient_error = float(np.max(np.abs(
        complex_correction.gradient_hartree_per_bohr
        - np.vstack([item.gradient_hartree_per_bohr for item in separate])
    )))
    if max(energy_error, gradient_error, hessian_error,
           interaction_error, interaction_gradient_error) > 1.0e-10:
        raise RuntimeError("fitted and exported intrabond models disagree")
    report = {
        "schema": "matrix.localized_gfn2_lcb26_fit_evaluator_certificate.v1",
        "fit": str(FIT.relative_to(ROOT)),
        "fit_data": str(DATA.relative_to(ROOT)),
        "cases": len(data["cases"]),
        "active_channels": active_channels,
        "unsupported_channels": unsupported_channels,
        "maximum_energy_error_hartree": energy_error,
        "maximum_gradient_error_hartree_per_bohr": gradient_error,
        "maximum_hessian_error_hartree_per_bohr2": hessian_error,
        "water_dimer_local_correction_interaction_error_hartree": interaction_error,
        "water_dimer_local_correction_interaction_gradient_error_hartree_per_bohr": interaction_gradient_error,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
