#!/usr/bin/env python3
"""Qualify the non-equivalent two-top ERHAM path with 24DMFB constants."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "packages" / "matrix-rovib" / "src"))

from matrix_rovib.erham import (  # noqa: E402
    ERHAMFourierTerm,
    ERHAMKPRTerm,
    ERHAMModel,
    ERHAMPeriodicMotion,
    erham_hamiltonian_motion_derivative,
    erham_operator_matrices,
)
from matrix_rovib.erham_fit import erham_model_coefficients  # noqa: E402


def model() -> ERHAMModel:
    # Rotational constants, rho values and axis angles are the published
    # BELGI-Cs-2Tops values.  Fourier coefficients below are dimensionless
    # numerical probes in MHz; they are not a fit of the 885 transitions.
    terms = (
        ERHAMFourierTerm("probe10", 1.0, ((1, 0),)),
        ERHAMFourierTerm("probe01", 0.7, ((0, 1),)),
        ERHAMFourierTerm("probe11", 0.2, ((1, 1),)),
        ERHAMFourierTerm("probe21", -0.1, ((2, 1),)),
    )
    return ERHAMModel(
        motions=(
            ERHAMPeriodicMotion(0.012953, math.radians(132.97)),
            ERHAMPeriodicMotion(0.018843, math.radians(12.29)),
        ),
        species={
            "00": (0, 0), "10": (1, 0), "01": (0, 1),
            "11": (1, 1), "12": (1, -1),
        },
        rotational_MHz=(2927.5, 1277.53, 909.3679),
        fourier_terms=terms,
        kpr_terms=(
            ERHAMKPRTerm("probe-kpr10", 0.01, (1, 0), 2, 0, 0),
            ERHAMKPRTerm("probe-kpr01", -0.02, (0, 1), 1, 2, 1, -1, True),
        ),
        equivalent_motions=False,
        projection_sign=-1,
        symmetry_code=0,
    )


def hamiltonian(candidate: ERHAMModel, J: int, species: str) -> np.ndarray:
    matrices = erham_operator_matrices(candidate, J, species)
    coefficients = erham_model_coefficients(candidate)
    return sum(
        (coefficients[name] * matrix for name, matrix in matrices.items()),
        np.zeros((2 * J + 1, 2 * J + 1), dtype=complex),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "docs" / "reports" / "lock_erham_24dmfb_20261018.json",
    )
    args = parser.parse_args()
    candidate = model()
    hermiticity = []
    species_separations = []
    for J in (0, 5, 12, 20):
        spectra = []
        for species in candidate.species:
            matrix = hamiltonian(candidate, J, species)
            hermiticity.append(float(np.max(np.abs(matrix - matrix.conj().T))))
            spectra.append(np.linalg.eigvalsh(matrix))
        if J:
            species_separations.append(min(
                float(np.max(np.abs(left - right)))
                for index, left in enumerate(spectra)
                for right in spectra[index + 1:]
            ))

    derivative_errors = []
    step = 1.0e-5
    for motion_index in range(2):
        for field in ("rho", "beta_rad", "alpha_rad"):
            displaced = []
            for sign in (1.0, -1.0):
                motions = list(candidate.motions)
                motion = motions[motion_index]
                motions[motion_index] = replace(
                    motion, **{field: getattr(motion, field) + sign * step}
                )
                displaced.append(replace(candidate, motions=tuple(motions)))
            finite = (
                hamiltonian(displaced[0], 5, "12")
                - hamiltonian(displaced[1], 5, "12")
            ) / (2.0 * step)
            analytic = erham_hamiltonian_motion_derivative(
                candidate, 5, "12", motion_index, field
            )
            derivative_errors.append(float(np.max(np.abs(finite - analytic))))

    payload = {
        "schema": "matrix.lock.erham-inequivalent-two-top-qualification.v1",
        "system": "2,4-dimethylfluorobenzene",
        "source": {
            "doi": "10.1039/D3CP04748B",
            "published_lines": 885,
            "published_BELGI_rms_kHz": 4.5,
        },
        "physical_seed": {
            "rotational_MHz": list(candidate.rotational_MHz),
            "rho": [motion.rho for motion in candidate.motions],
            "axis_angle_degree": [
                math.degrees(motion.beta_rad) for motion in candidate.motions
            ],
            "barrier_cm-1": [233.92, 16.860],
        },
        "checks": {
            "species": list(candidate.species),
            "J": [0, 5, 12, 20],
            "maximum_hermiticity_defect_MHz": max(hermiticity),
            "minimum_pairwise_species_separation_MHz": min(species_separations),
            "maximum_motion_derivative_difference_MHz": max(derivative_errors),
        },
        "scope": (
            "Independent non-equivalent-top operator and derivative qualification. "
            "The public 885-line BELGI-Cs-2Tops fit is an external target; this artifact "
            "does not claim its native reproduction."
        ),
        "status": "qualified" if (
            max(hermiticity) <= 1.0e-10
            and min(species_separations) > 1.0e-6
            and max(derivative_errors) <= 2.0e-5
        ) else "not qualified",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["status"] == "qualified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
