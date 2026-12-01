"""Evaluate glycine-I PT2D with published composite harmonics.

The composite reference is Table 4 and the experimental assignment is
Table 8 of Barone et al., PCCP 15, 10094 (2013), DOI 10.1039/C3CP50439E.
Both tables describe conformer Ip/ttt; mode numbers descend in frequency.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = "https://doi.org/10.1039/C3CP50439E"

# Table 4, Ip/ttt, "best" column, in the published mode order 1,...,24.
BEST_HARMONIC = (
    3762.67, 3592.48, 3515.73, 3107.13, 3061.70, 1808.01,
    1675.00, 1469.44, 1412.92, 1391.40, 1313.19, 1191.68,
    1177.00, 1137.48, 918.72, 915.72, 826.57, 639.24,
    638.23, 507.95, 466.62, 254.24, 200.38, 67.35,
)
# Table 8, Ip/ttt, experimental bands. The lowest torsion is not listed.
EXPERIMENT = (
    3585, 3410, 3359, 2969, 2943, 1779, 1608, 1429,
    1405, 1340, 1297, 1166, 1136, 1101, 907, 883, 801,
    619, 615, 500, 458, 250, 204, None,
)


def build() -> dict:
    comparison = json.loads((ROOT / "comparison.json").read_text())["esalci"]
    adiabatic = json.loads((ROOT / "torsion_other_fundamentals.json").read_text())
    bath = json.loads((ROOT / "torsion_bath_anharmonic.json").read_text())
    if bath["source_full_pt2d_max_residual_cm"] > 0.01:
        raise ValueError("the saved sparse field does not reproduce full PT2D")
    harmonic = comparison["harmonic_cm"]
    pt2d = comparison["fundamentals_cm"]
    records = {}
    for band in adiabatic["bands"]:
        parent = band["parent_mode_one_based"]
        bath_index = band["constrained_mode_one_based"] - 1
        literature_mode = 25 - parent
        if not np.isclose(
            band["constrained_harmonic_cm"],
            bath["bath_harmonic_cm"][bath_index], atol=0.01,
        ):
            raise ValueError("the adiabatic and anharmonic bath bases differ")
        torsion_shift = band["torsion_averaging_shift_cm"]
        harmonic_input = bath["hybrid_input_harmonic_cm"][bath_index]
        if not np.isclose(harmonic_input, BEST_HARMONIC[literature_mode - 1] + torsion_shift):
            raise ValueError("PT2D input does not contain the expected best harmonic")
        omega_parent = harmonic[parent - 1]
        omega_best = BEST_HARMONIC[literature_mode - 1]
        hybrid = bath["hybrid_pt2d_fundamentals_by_bath_cm"][bath_index]
        total_shift = hybrid - omega_best
        experiment = EXPERIMENT[literature_mode - 1]
        records[literature_mode] = {
            "literature_mode": literature_mode,
            "parent_mode_one_based": parent,
            "constrained_mode_one_based": bath_index + 1,
            "parent_to_bath_overlap": band["parent_to_constrained_overlap"],
            "assignment_reliable": band["parent_assignment_reliable"],
            "omega_b3lyp_d3bj_cm": omega_parent,
            "omega_best_literature_cm": omega_best,
            "torsion_averaging_shift_cm": torsion_shift,
            "pt2d_input_harmonic_cm": harmonic_input,
            "total_correction_cm": total_shift,
            "hybrid_fundamental_cm": hybrid,
            "full_field_pt2d_cm": pt2d[parent - 1],
            "experimental_cm": experiment,
            "hybrid_minus_experiment_cm": None if experiment is None else hybrid - experiment,
        }
    torsion_harmonic = harmonic[0]
    torsion_final = adiabatic["torsion_adiabatic_gap_cm"]
    torsion_shift = torsion_final - torsion_harmonic
    records[24] = {
        "literature_mode": 24,
        "parent_mode_one_based": 1,
        "assignment_reliable": True,
        "omega_b3lyp_d3bj_cm": torsion_harmonic,
        "omega_best_literature_cm": BEST_HARMONIC[23],
        "total_correction_cm": torsion_shift,
        "hybrid_fundamental_cm": BEST_HARMONIC[23] + torsion_shift,
        "full_field_pt2d_cm": pt2d[0],
        "experimental_cm": None,
        "hybrid_minus_experiment_cm": None,
    }
    rows = [records[i] for i in range(1, 25)]
    all_errors = [abs(row["hybrid_minus_experiment_cm"]) for row in rows
                  if row["experimental_cm"] is not None]
    reliable_errors = [abs(row["hybrid_minus_experiment_cm"]) for row in rows
                       if row["experimental_cm"] is not None
                       and row["assignment_reliable"]]
    return {
        "schema": "trinity.glycine_literature_harmonic_transfer.v1",
        "source": SOURCE,
        "source_harmonics": "Table 4, Ip/ttt, best composite",
        "source_experiment": "Table 8, Ip/ttt, compiled experimental bands",
        "method": (
            "Correct the B3LYP ESALC-I semidiagonal quartic tensor with "
            "the symmetry-broken C1-limit reference Hessian for odd modes. "
            "Project the cubic, corrected quartic, and metric-derivative "
            "field into the torsion-free bath. Replace "
            "its quadratic diagonal with (best composite harmonic + "
            "adiabatic torsion-averaging shift)^2 and rerun PT2D so the "
            "composite harmonics enter all denominators, Fermi tests, "
            "and selected polyads. For the torsion, use "
            "omega_literature_best + (nu_torsion_DVR_adiabatic - "
            "omega_B3LYP_parent)."
        ),
        "limitations": (
            "Five low-frequency parent-to-bath assignments have overlap "
            "below 0.95 and are diagnostic only. The bath projection omits "
            "unacquired all-distinct quartic derivatives; the "
            "torsion-averaged harmonic inputs omit explicit mixed "
            "higher-order couplings. The experimental values are compiled "
            "from multiple low-temperature measurements."
        ),
        "all_assigned_mae_cm": float(np.mean(all_errors)),
        "reliable_assigned_mae_cm": float(np.mean(reliable_errors)),
        "reliable_assigned_count": len(reliable_errors),
        "bands": rows,
    }


if __name__ == "__main__":
    result = build()
    output = ROOT / "literature_harmonic_transfer.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {output}")
    print(f"MAE all: {result['all_assigned_mae_cm']:.2f} cm-1")
    print(f"MAE reliable: {result['reliable_assigned_mae_cm']:.2f} cm-1")
