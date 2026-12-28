"""Prepare packed Watson kinetic tensors for H2(32)S and D2(32)S."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from matrix_cfour.parsers import hessian_input_from_cfour_files
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_rovib.vibin import modes_from_hessian
from matrix_trinity.normal_rovib import rectilinear_watson_metric_jets
from matrix_trinity.rectilinear_rovibrational import rectilinear_kinetic_taylor
from matrix_trinity.sonic_rovibrational import _ROTATIONAL_METRIC_CM


def prepare(hessian, masses, destination):
    coords = hessian.cartesian_coordinates_bohr * BOHR_TO_ANGSTROM
    cart = hessian.cartesian_hessian
    omega, modes = modes_from_hessian(masses, cart[np.tril_indices(len(cart))], coords)
    result = rectilinear_kinetic_taylor(coords, masses, modes, omega)
    metric = result.metric_cm
    kin = result.kinematics
    zeta = np.array([kin.coriolis[k] for k in ("x", "y", "z")])
    first = np.stack([metric[i,] for i in range(3)], axis=-1)
    second = np.empty((6, 6, 3, 3))
    for i, j in product(range(3), repeat=2):
        second[:, :, i, j] = (1 + (i == j)) * metric[tuple(sorted((i, j)))]
    watson = rectilinear_watson_metric_jets(omega,
        (metric[()][3:, 3:], first[3:, 3:], second[3:, 3:]), zeta)
    low_order_error = max(np.max(abs(a - b)) for a, b in
                          zip((metric[()], first, second), watson, strict=True))
    assert low_order_error < 5e-10

    geom = kin.coordinates_principal_A / BOHR_TO_ANGSTROM
    displacement = kin.modes_principal_mw * np.sqrt(
        _ROTATIONAL_METRIC_CM / (omega[:, None, None] * masses[None, :, None])
    )

    def exact(q):
        shifted = geom + np.einsum("i,iab->ab", q, displacement)
        rotations = np.cross(np.eye(3)[:, None], shifted[None, :])
        velocities = np.concatenate((displacement, rotations))
        gram = np.einsum("aic,i,bic->ab", velocities, masses, velocities)
        return _ROTATIONAL_METRIC_CM * np.linalg.inv(gram)

    def series(q, maximum_order):
        return sum(value * np.prod(q[list(key)]) for key, value in metric.items()
                   if len(key) <= maximum_order)

    errors = {}
    for vector in ([.12, -.08, .09], [-.15, .05, -.11]):
        q = np.asarray(vector)
        reference = exact(q)
        errors[str(vector)] = [float(np.max(abs(series(q, n) - reference))) for n in (2, 3, 6)]
        assert errors[str(vector)][2] < 1e-9
        assert errors[str(vector)][2] < errors[str(vector)][1] < errors[str(vector)][0]

    destination.parent.mkdir(parents=True, exist_ok=True)
    keys = tuple(metric)
    padded_keys = np.full((len(keys), 6), -1, dtype=np.int8)
    for index, key in enumerate(keys):
        padded_keys[index, :len(key)] = key
    np.savez_compressed(
        destination,
        mode_indices=padded_keys,
        frequencies_cm=omega,
        mass_amu=masses,
        equilibrium_principal_A=kin.coordinates_principal_A,
        modes_principal_mw=kin.modes_principal_mw,
        coriolis=zeta,
        metric_cm=np.array([metric[key] for key in keys]),
        podolsky_cm=np.array([result.podolsky_cm[key] for key in keys]),
    )
    return {
        "frequencies_cm": omega.tolist(),
        "abc_cm": (np.diag(metric[()][3:, 3:]) / 2).tolist(),
        "packed_monomials": len(keys),
        "max_rotational_cubic_coefficient_cm": max(
            float(np.max(abs(value[3:, 3:]))) for key, value in metric.items() if len(key) == 3
        ),
        "max_G0_G1_G2_difference_cm": float(low_order_error),
        "direct_metric_max_errors_by_displacement_cm_G2_G3_G6": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fcmfinal", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    hessian = hessian_input_from_cfour_files(args.fcmfinal)
    if not np.array_equal(hessian.atomic_numbers, [16, 1, 1]):
        raise ValueError("the Hessian must be ordered S, H, H")
    isotopes = {"H2S": 1.00782503223, "D2S": 2.01410177812}
    summary = {key: prepare(hessian, np.array([31.9720711744, mass, mass]),
                            args.output_directory / f"{key}_Watson_kinetic.npz")
               for key, mass in isotopes.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
