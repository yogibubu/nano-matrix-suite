"""MIFUNE NVE validation of the fitted, asymptotically correct ZAFF3 field."""

from __future__ import annotations

import argparse
import json
import pickle

import numpy as np

from fit import ATOMS, BOHR, MASSES, OUT, Baseline
from matrix_architect.asymptotic_pic import asymptotic_pic_correction_design
from matrix_chem.primitive_coordinates import eval_primitives
from matrix_mifune import CartesianState, VelocityVerlet, analyze_energy_conservation
from matrix_mifune.cartesian import (
    AMU_TO_ELECTRON_MASS,
    AnalyticEvaluation,
    maxwell_boltzmann_velocities,
)


class FittedZaff3Evaluator:
    def __init__(self, primitives, baseline, field, corrections):
        self.primitives = primitives
        self.baseline = baseline
        self.field = field
        self.factors = tuple(item.factors for item in corrections)
        self.coefficients = np.asarray([item.coefficient for item in corrections])

    def energy_gradient(self, coordinates_bohr):
        xyz = np.asarray(coordinates_bohr) * BOHR
        base = self.baseline(xyz)
        energy, gradient = asymptotic_pic_correction_design(
            self.field, self.primitives, xyz, self.factors,
        )
        return AnalyticEvaluation(
            base.energy_hartree + float(energy @ self.coefficients),
            base.gradient_hartree_per_bohr.reshape(xyz.shape)
            + (gradient @ self.coefficients).reshape(xyz.shape) * BOHR,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--field", default="local_fit_dynamics_final.pkl")
    parser.add_argument("--output", default="dynamics_nve_validation.json")
    args = parser.parse_args()
    primitives, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    fitted = pickle.load(open(OUT / args.field, "rb"))
    reference = np.load(OUT / "point_residuals.npz")["coordinates"][0]
    evaluator = FittedZaff3Evaluator(
        primitives, Baseline(primitives, base), field, fitted.corrections,
    )
    masses = MASSES * AMU_TO_ELECTRON_MASS
    velocities, rng_state = maxwell_boltzmann_velocities(
        masses, 100.0, seed=20261015,
    )
    state = CartesianState(
        reference / BOHR, velocities, masses, np.ones(len(masses), dtype=bool),
        removed_degrees_of_freedom=3,
        rng_state=rng_state,
    )
    integrator = VelocityVerlet.from_femtoseconds(0.10)
    diagnostics = []
    maximum_rotor_displacement = {26: 0.0, 30: 0.0}
    q0 = eval_primitives(primitives, reference)
    for _ in range(500):
        state, record = integrator.step(state, evaluator)
        diagnostics.append(record)
        q = eval_primitives(primitives, state.coordinates_bohr * BOHR)
        for rotor in maximum_rotor_displacement:
            delta = np.arctan2(np.sin(q[rotor] - q0[rotor]), np.cos(q[rotor] - q0[rotor]))
            maximum_rotor_displacement[rotor] = max(
                maximum_rotor_displacement[rotor], abs(float(delta)),
            )
    conservation = analyze_energy_conservation(diagnostics)
    finite_coordinates = bool(np.all(np.isfinite(state.coordinates_bohr)))
    accepted = bool(
        finite_coordinates
        and conservation.maximum_deviation_hartree <= 1.0e-5
        and abs(conservation.endpoint_drift_hartree) <= 1.0e-6
    )
    report = {
        "schema": "matrix.architect.zaff3_dynamics_validation.v1",
        "integrator_owner": "MIFUNE",
        "integrator": "velocity-verlet",
        "steps": 500,
        "time_step_fs": 0.10,
        "temperature_seed_K": 100.0,
        "field": args.field,
        "acceptance_thresholds": {
            "maximum_deviation_hartree": 1.0e-5,
            "absolute_endpoint_drift_hartree": 1.0e-6,
        },
        "accepted": accepted,
        "maximum_rotor_displacement_rad": {
            str(key): value for key, value in maximum_rotor_displacement.items()
        },
        "window_transition_sampled": any(
            value > 0.05 for value in maximum_rotor_displacement.values()
        ),
        "energy_conservation": conservation.__dict__,
        "final_coordinates_angstrom": (state.coordinates_bohr * BOHR).tolist(),
        "atoms": list(ATOMS),
    }
    (OUT / args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
