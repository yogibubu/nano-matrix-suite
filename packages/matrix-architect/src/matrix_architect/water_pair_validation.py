"""Numerical qualification of a composed fixed-solute water interaction.

MIFUNE owns the interaction, ZAFF owns the replacement scalar and SMITH owns
the rigid scan. These checks do not request electronic data or launch MD.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from matrix_smith.fragment_response import fixed_contact_radius_geometries


def verify_water_pair_runtime(baseline, calibrated, samples_bohr, *, step_bohr=1e-5):
    """Check physical Cartesian forces and unchanged water/electrostatic data."""
    unchanged = dict(
        solute_charges=np.array_equal(baseline.q, calibrated.q),
        water_charges=np.array_equal(baseline.water.charges, calibrated.water.charges),
        water_sigma=baseline.water.sigma_bohr == calibrated.water.sigma_bohr,
        water_epsilon=baseline.water.epsilon_hartree == calibrated.water.epsilon_hartree,
    )
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    maximum_force_error = maximum_energy_covariance = maximum_force_covariance = 0.0
    count = 0
    for sample in samples_bohr:
        xyz = np.asarray(sample, dtype=float)
        evaluated = calibrated.interaction_energy_gradient(xyz)
        for i in range(len(xyz)):
            for j in range(3):
                plus, minus = xyz.copy(), xyz.copy()
                plus[i, j] += step_bohr
                minus[i, j] -= step_bohr
                numeric = (calibrated.interaction_energy_gradient(plus).energy_hartree-
                           calibrated.interaction_energy_gradient(minus).energy_hartree)/(2*step_bohr)
                maximum_force_error = max(maximum_force_error,
                    abs(numeric-evaluated.gradient_hartree_per_bohr[i, j]))
        transformed = xyz @ rotation.T + [2., -3., 1.]
        check = calibrated.interaction_energy_gradient(transformed)
        maximum_energy_covariance = max(maximum_energy_covariance,
            abs(check.energy_hartree-evaluated.energy_hartree))
        maximum_force_covariance = max(maximum_force_covariance,
            float(np.max(abs(check.gradient_hartree_per_bohr-
                             evaluated.gradient_hartree_per_bohr @ rotation.T))))
        count += 1
    passed = (count > 0 and all(unchanged.values()) and maximum_force_error <= 1e-6
              and maximum_energy_covariance <= 1e-9 and maximum_force_covariance <= 1e-8)
    return dict(passed=bool(passed), samples=count, unchanged_parameters=unchanged,
        finite_difference_step_bohr=step_bohr,
        Cartesian_force_max_error_hartree_bohr=maximum_force_error,
        rigid_energy_covariance_error_hartree=maximum_energy_covariance,
        rigid_force_covariance_error_hartree_bohr=maximum_force_covariance)


def verify_water_pair_profile(host, definition):
    """Check the minimum of the composed potential along a fixed SMITH scan."""
    angstrom_to_bohr = 1.8897261254578281
    reference = np.asarray(definition["reference_coordinates_angstrom"], dtype=float)
    moving = np.asarray(definition["moving_atoms_zero_based"], dtype=int)
    contact = tuple(definition["contact_atoms_zero_based"])
    vector = reference[contact[1]]-reference[contact[0]]
    direction = vector/np.linalg.norm(vector)
    low, high = map(float, definition["acquired_interval_angstrom"])
    outer = float(definition.get("analytic_tail_check_to_angstrom", high))
    if not 0 < low < high <= outer:
        raise ValueError("ordered positive acquisition and tail-check intervals required")

    def evaluate(radius):
        xyz = fixed_contact_radius_geometries(reference[None], moving, contact, radius)[0]
        value = host.interaction_energy_gradient(xyz*angstrom_to_bohr)
        derivative = float(value.gradient_hartree_per_bohr[moving].sum(axis=0) @ direction)
        return float(value.energy_hartree), derivative

    # Stay inside the acquired inner boundary to avoid a roundoff excursion
    # outside the deliberately finite short-range scalar representation.
    grid = np.linspace(low+1e-7, outer, 1001)
    values = [evaluate(r) for r in grid]
    roots = []
    for i in range(len(grid)-1):
        left, right = values[i][1], values[i+1][1]
        if left < 0 < right:
            radius = float(brentq(lambda r: evaluate(r)[1], grid[i], grid[i+1], xtol=1e-11))
            roots.append(dict(distance_angstrom=radius, energy_hartree=evaluate(radius)[0]))
    negative = [row for row in roots if row["energy_hartree"] < 0]
    best = min(roots, key=lambda row: row["energy_hartree"]) if roots else None
    expected_r = float(definition["target_minimum_angstrom"])
    expected_e = float(definition["target_energy_hartree"])
    position_error = abs(best["distance_angstrom"]-expected_r) if best else None
    energy_error = abs(best["energy_hartree"]-expected_e) if best else None
    passed = (len(negative) == 1 and best is not None and
              position_error <= float(definition.get("distance_tolerance_angstrom", 1e-4)) and
              energy_error <= 1e-4 and values[0][1] < 0 and values[-1][1] > 0)
    return dict(passed=bool(passed), scope="declared rigid dimer path and analytic separated branch",
        electronic_interval_angstrom=[low, high], analytic_tail_check_to_angstrom=outer,
        negative_wells=negative, minimum=best, minimum_position_error_angstrom=position_error,
        minimum_energy_error_hartree=energy_error, new_electronic_points=0)


def qualify_water_pair_host(result, validation):
    """Bind the fit to standard MIFUNE hosts and physical-atom checks."""
    from copy import deepcopy
    from matrix_mifune.fixed_solute_water import FixedSoluteTIP3PFB, FixedVirtualSiteTIP3PFB

    kinds = {"fixed_charge": FixedSoluteTIP3PFB, "external_bisector": FixedVirtualSiteTIP3PFB}
    kind = validation["host_kind"]
    if kind not in kinds:
        raise ValueError("declare the existing published host; do not infer a different model")
    parameters = deepcopy(validation["baseline_parameters"])
    if parameters.get("water_contact_pair_fits"):
        raise ValueError("the reference host must not contain a previous pair replacement")
    axes = validation.get("construction_semiaxes_angstrom", [30., 30., 30.])
    count = int(validation.get("water_count", 1))
    baseline = kinds[kind](parameters, axes, count, require_fmm=False)
    fitted = deepcopy(parameters)
    fitted["water_contact_pair_fits"] = [result]
    calibrated = kinds[kind](fitted, axes, count, require_fmm=False)
    samples = np.asarray(validation["Cartesian_control_geometries_angstrom"], dtype=float)
    forces = verify_water_pair_runtime(baseline, calibrated, samples*1.8897261254578281)
    profile = verify_water_pair_profile(calibrated, validation["profile"])
    return dict(passed=bool(forces["passed"] and profile["passed"]),
                parameter_id=result["parameter_id"], forces=forces, profile=profile)
