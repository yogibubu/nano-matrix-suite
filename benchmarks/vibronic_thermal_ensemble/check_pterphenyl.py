"""Test a vertical-gap ensemble on the archived coupled p-terphenyl torsions."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from matrix_architect.multiminimum import MultiMinimumFourierSurface
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.local_adiabatic_pair import LocalAdiabaticPair, PeriodicGapResidualSurface
from matrix_dvr.periodic_hermite_kernel import PeriodicHermiteKernelField
from matrix_dvr.rigid_rotor_metric import RigidRotorMetric
from matrix_dvr.thermal_ensemble import (
    sample_coordinate_ensemble, thermal_coordinate_probabilities,
)
from matrix_trinity.hdc_hamiltonian import sam_thermal_populations

CM = 219474.6313705
TEMPERATURE = 298.15


def solve_low_states(dvr, levels):
    # Same sine weak-form contractions as torsion_thermal_sensitivity.py.
    size = dvr.shape[0]
    unit = np.eye(size).reshape(dvr.counts + (size,))
    values = dvr._transform(unit).reshape(-1, size)
    derivatives = [
        dvr._transform(unit, axis).reshape(-1, size)
        - dvr.connection[..., axis].reshape(-1, 1) * values
        for axis in range(2)
    ]
    metric = dvr.metric.reshape(-1, 2, 2)
    hamiltonian = values.T @ (dvr.potential.reshape(-1, 1) * values)
    for axis, derivative in enumerate(derivatives):
        flux = sum(metric[:, axis, j, None] * derivatives[j] for j in range(2))
        hamiltonian += .5 * (derivative.T @ flux)
    energies, vectors = eigh((hamiltonian + hamiltonian.T) / 2,
                             subset_by_index=(0, levels - 1), check_finite=False)
    residual = np.max(abs(hamiltonian @ vectors - vectors * energies))
    waves = dvr._transform(vectors.reshape(dvr.counts + (levels,))).reshape(-1, levels)
    return energies, waves, residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--counts", type=int, nargs="+", default=[41, 51])
    parser.add_argument("--levels", type=int, default=640)
    args = parser.parse_args()
    root = args.archive
    plan = json.loads((root / "proposal.json").read_text())
    fit = json.loads((root / "fit-report.json").read_text())["states"]["S0"]
    lower = MultiMinimumFourierSurface.from_dict(next(
        x["surface"] for x in fit["candidates"] if x["name"] == fit["selected"]))
    candidate = json.loads((root / "torsion-frozen-44.json").read_text())["candidates"][48]
    upper = PeriodicGapResidualSurface(
        LocalAdiabaticPair.from_dict(candidate["gap_model"]), candidate["reference_gap"],
        PeriodicHermiteKernelField.from_dict(candidate["residual_reference"]),
        PeriodicHermiteKernelField.from_dict(candidate["residual_correction"]))
    with np.load(root / "native-fields.npz") as fields:
        rotor = RigidRotorMetric(
            fields["xyz0"], fields["mass0"] * 1822.888486209,
            tuple(tuple(index-1 for index in pair) for pair in plan["central_bonds"]),
            tuple(tuple(fragment) for fragment in plan["rotating_atom_indices_zero_based"]))
    offset = np.deg2rad([8.673265-37.07872, -8.670543+37.07931])
    bound = np.deg2rad(75.)
    minimum = minimize(lambda q: lower.derivatives(q + offset)[0], -offset,
                       jac=lambda q: lower.derivatives(q + offset)[1], method="BFGS",
                       options={"gtol": 1e-11}).x
    minimum_value, _, hessian = lower.derivatives(minimum + offset)
    stiffness = CM * np.diag(hessian)
    if np.any(stiffness <= 0):
        raise ValueError("The independent harmonic reference requires positive curvatures")
    frozen_metric = np.diag(np.diag(rotor.fields(minimum[None, :] + offset)[0][0]))

    def lower_grid(points):
        return CM * np.array([lower.derivatives(q + offset)[0] for q in points])

    def independent_grid(points):
        x = np.column_stack((points[:, 0], np.full(len(points), minimum[1])))
        y = np.column_stack((np.full(len(points), minimum[0]), points[:, 1]))
        return lower_grid(x) + lower_grid(y) - CM * minimum_value

    def harmonic_grid(points):
        return CM * minimum_value + .5 * (points - minimum)**2 @ stiffness

    def coupled_fields(points):
        return rotor.fields(points + offset)

    def independent_fields(points):
        return np.broadcast_to(frozen_metric, (len(points), 2, 2)), np.zeros_like(points)

    cases = [
        ("harmonic", harmonic_grid, independent_fields),
        ("independent_anharmonic", independent_grid, independent_fields),
        ("coupled_potential", lower_grid, independent_fields),
        ("coupled", lower_grid, coupled_fields),
    ]
    report, spectra = {}, {}
    rng = np.random.default_rng(50129)
    for count in args.counts:
        for label, potential, fields in cases:
            cache = {}

            def kinetic(points):
                if "fields" not in cache:
                    cache["fields"] = fields(points)
                return cache["fields"]

            dvr = CurvilinearSineDVR([[-bound, bound]]*2, [count]*2, [2*count+1]*2,
                                    lambda q: kinetic(q)[0], lambda q: kinetic(q)[1],
                                    potential)
            energies, waves, residual = solve_low_states(dvr, levels=args.levels)
            weights = sam_thermal_populations(SimpleNamespace(energies_cm=energies),
                                              TEMPERATURE)
            probabilities = thermal_coordinate_probabilities(waves, weights)
            np.testing.assert_allclose(probabilities.sum(), 1., atol=2e-12, rtol=0)
            points = dvr.points
            gaps = upper.evaluate(points)[0] - lower_grid(points)
            edges = np.arange(np.floor(gaps.min()/5)*5-500,
                              np.ceil(gaps.max()/5)*5+505, 5)
            _, sample = sample_coordinate_ensemble(points, probabilities, 200_000, rng)
            exact = gaussian_filter1d(np.histogram(gaps, edges, weights=probabilities)[0], 20.)
            sampled = gaussian_filter1d(np.histogram(gaps[sample], edges)[0].astype(float)
                                        / len(sample), 20.)
            retained = args.levels * 3 // 4
            truncated = thermal_coordinate_probabilities(waves[:, :retained], weights[:retained])
            truncated /= truncated.sum()
            smaller = gaussian_filter1d(np.histogram(gaps, edges, weights=truncated)[0], 20.)
            center = float(probabilities @ gaps)
            case = f"{label}_{count}"
            report[case] = dict(
                origin_relative_gap_mean_cm=center,
                gap_sd_cm=float(np.sqrt(probabilities @ (gaps-center)**2)),
                high_S0_energy_population=float(probabilities[lower_grid(points)
                                                             > CM*minimum_value+2000].sum()),
                outer_10_degree_population=float(probabilities[
                    np.any(abs(points) > np.deg2rad(65.), axis=1)].sum()),
                gap_sample_error_cm=float(gaps[sample].mean()-center),
                profile_sample_half_L1=float(.5*abs(exact-sampled).sum()),
                top_8_state_population=float(weights[-8:].sum()),
                population_above_control=float(weights[retained:].sum()),
                half_L1_thermal_state_control=float(.5*abs(exact-smaller).sum()),
                maximum_eigen_residual_cm=float(residual),
            )
            spectra[case + "_axis_cm"] = (edges[:-1]+edges[1:])/2
            spectra[case + "_density"] = exact/5
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "pterphenyl-profiles.npz", **spectra)
    print(json.dumps(dict(temperature_K=TEMPERATURE, gaussian_sigma_cm=100.,
                          oscillator_strength="unit", thermal_levels=args.levels,
                          control_levels=args.levels * 3 // 4, cases=report), indent=2))


if __name__ == "__main__":
    main()
