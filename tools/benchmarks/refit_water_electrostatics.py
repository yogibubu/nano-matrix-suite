#!/usr/bin/env python3
"""Stretching/bending refit pilot; no library writes.

--preserve-equilibria implements the current protocol: keep the original
parameter equilibrium geometry and diagonal curvature with full electrostatics,
refitting the same functional families once at construction. The default
scan mode is retained solely to reproduce the earlier residual-fit experiment.
For water, --semiexperimental-angle replaces only the angular geometry target
with LCB25-SE; original O-H targets and diagonal curvatures are retained.

This water seed has Morse stretches, NOT original Exp-PE stretches. Its
actual non-electrostatic surface is retained as the reference. A conversion
control fits Exp-PE without electrostatics; the corrected fit includes the
complete original Gaussian + QEq/SQE energy, with NO 1-2/1-3 exclusions.
GFN-FF is not substituted for this already covered case.
"""

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits, threadpool_info

from matrix_architect.electrostatic_refit import ResidualScan, fit_residual_scans
from matrix_architect.force_field_pipeline import prepare_equilibrium_refitted_terms
from matrix_architect import SonicFamilyRegistry, SonicTermSpecification, build_zaff_sonic_objective
from matrix_oracle import OracleForceFieldTopology
from matrix_link.lcb25 import resolve_lcb25_geometry
from matrix_zaff.bonded import BondOrderDampedAnglePotential, BondOrderRadialFactor
from matrix_zaff.radial import ExpPEPotential, MorsePotential, MinimumDerivatives, exppe_from_minimum
from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime
from matrix_zaff.sonic_bonded import ScalarSonicKernel, SmallBlockSonicKernel
from matrix_zaff.sonic_nonbonded import SonicNonbondedRuntime
from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM as B
from qualify_adaptive_water import chart_for, CompleteChargeResponse


ROOT = Path(__file__).resolve().parents[2]


class ZeroElectrostatics:
    def evaluate(self, xyz):
        return SimpleNamespace(energy_hartree=0., gradient_hartree_per_bohr=np.zeros(xyz.size))

    def hessian_vector_product(self, xyz, direction):
        return np.zeros(xyz.size)


def geometry(q):
    r1, r2, theta = q
    c, s = np.cos(theta), np.sin(theta)
    xyz = np.array([[0., 0., 0.], [r1, 0., 0.], [r2*c, r2*s, 0.]]) / B
    jac = np.zeros((9, 3))
    jac[3, 0] = 1/B
    jac[6:8, 1] = np.array([c, s])/B
    jac[6:8, 2] = r2*np.array([-s, c])/B
    return xyz, jac


def internal(xyz_angstrom):
    a, b = xyz_angstrom[1:] - xyz_angstrom[0]
    lengths = np.array([np.linalg.norm(a), np.linalg.norm(b)])
    return np.r_[lengths, np.arccos(np.clip(a @ b / np.prod(lengths), -1., 1.))]


def semiexperimental_water(cache_root):
    """Resolve SE explicitly; PCS2 is not an interchangeable SE reference."""
    path = resolve_lcb25_geometry(cache_root, "water", dataset="SE")
    raw = path.read_bytes()
    rows = [line.split() for line in raw.decode().splitlines()[2:] if line.strip()]
    symbols = [row[0] for row in rows]
    if sorted(symbols) != ["H", "H", "O"]:
        raise ValueError("LCB25 water SE reference has unexpected atom ordering/content")
    xyz = np.array([[float(value) for value in row[1:4]] for row in rows])
    ordering = [symbols.index("O")] + [i for i, symbol in enumerate(symbols) if symbol == "H"]
    return {"dataset": "SE", "source": "https://www.skies-village.it/WebTools/Databases/LCB25/index.html",
            "xyz_path": str(path), "xyz_sha256": hashlib.sha256(raw).hexdigest(),
            "q_angstrom_radian": internal(xyz[ordering]).tolist(),
            "use": "independent equilibrium geometry assessment, not energies or curvatures",
            "experimental_uncertainty": "not supplied in the XYZ archive"}


def comparison_to_se(report, gfnff_report=None):
    reference = np.array(report["semiexperimental_reference"]["q_angstrom_radian"])
    rows = []
    cases = [(name, run["start"], np.array(run["final_q"]))
             for name, runs in report["optimization"].items() for run in runs]
    if gfnff_report is not None:
        if gfnff_report["input_sha256"] != report["input_sha256"]:
            raise ValueError("GFN-FF comparison used a different input artifact")
        cases += [("GFN-FF/SYCART_previous_geometry_seed_tolerance", run["case"],
                   internal(np.array(run["final_xyz_angstrom"])))
                  for run in gfnff_report["runs"] if run["method"] == "GFN-FF/SYCART" and run["converged"]]
    for name, start, q in cases:
        rows.append({"model": name, "start": start,
                     "mean_oh_angstrom": float(np.mean(q[:2])), "angle_degrees": float(np.degrees(q[2])),
                     "mean_oh_error_angstrom": float(np.mean(q[:2]-reference[:2])),
                     "angle_error_degrees": float(np.degrees(q[2]-reference[2]))})
    return rows


def bonded(q, stretches, angle):
    angular = angle.derivatives(*q)
    energy, gradient = angular.energy, np.array(angular.gradient)
    hessian = np.array(angular.hessian)
    for i, potential in enumerate(stretches):
        value = potential.derivatives(q[i])
        energy += value.energy
        gradient[i] += value.first
        hessian[i, i] += value.second
    return energy, gradient, hessian


class WaterReference:
    def __init__(self, payload):
        self.payload, self.model = payload, payload["zaff"]
        if self.model["atoms"] != ["O", "H", "H"] or len(self.model["bonds"]) != 2 or len(self.model["angles"]) != 1:
            raise ValueError("this pilot requires the archived three-atom water seed")
        self.stretches = tuple(MorsePotential(raw["d_e_hartree"], raw["r0_angstrom"],
                                              raw["alpha_per_angstrom"]*raw["r0_angstrom"])
                               for raw in self.model["bonds"])
        raw = self.model["angles"][0]
        self.factors = tuple(BondOrderRadialFactor(r["reference_distance_angstrom"],
                                                   r["covalent_radius_sum_angstrom"])
                             for r in raw["radial_factors"])
        self.angle = self.angle_for([2*raw["k_hartree_per_radian2"], raw["theta0_radian"]])
        self.q0 = np.array([p.r_min for p in self.stretches] + [self.angle.theta0])
        self.runtime = ZaffSeedDynamicsRuntime(self.model)
        self.electro = CompleteChargeResponse(self.runtime)
        self.zero = ZeroElectrostatics()
        self.nonbonded = self.nonbonded_for(self.zero)
        self.cache = {}

    def angle_for(self, parameters):
        return BondOrderDampedAnglePotential(*parameters, *self.factors)

    def nonbonded_for(self, electro):
        atoms = self.model["nonbonded_atoms"]
        return SonicNonbondedRuntime([r["epsilon_hartree"] for r in atoms],
                                    [r["rmin_half_angstrom"] for r in atoms],
                                    cutoff_angstrom=self.model["nonbonded"]["short_range_cutoff_angstrom"],
                                    backend="external_response", charge_response_operator=electro)

    def components(self, q):
        key = tuple(q)
        if key not in self.cache:
            xyz, jac = geometry(q)
            nb = self.nonbonded.evaluate(xyz)
            el = self.electro.evaluate(xyz)
            old = bonded(q, self.stretches, self.angle)
            nonbonded = (nb.energy_hartree, jac.T @ nb.gradient_hartree_per_bohr)
            self.cache[key] = ((old[0]+nonbonded[0], old[1]+nonbonded[1]),
                               (el.energy_hartree, jac.T @ el.gradient_hartree_per_bohr), nonbonded)
        return self.cache[key]

    def field(self, q, stretches, angle, include_electrostatics):
        _, el, nb = self.components(q)
        value = bonded(q, stretches, angle)
        return (value[0]+nb[0]+(el[0] if include_electrostatics else 0.),
                value[1]+nb[1]+(el[1] if include_electrostatics else 0.))

    def curvature(self, q, stretches, angle, include_electrostatics):
        """Analytic 3x3 local-coordinate diagnostic, not a global Hessian path."""
        xyz, jac = geometry(q)
        hessian = bonded(q, stretches, angle)[2].copy()
        nonbonded = self.nonbonded_for(self.electro if include_electrostatics else self.zero)
        for column in range(3):
            value = nonbonded.evaluate(xyz, direction_bohr=jac[:, column].reshape(3, 3))
            hessian[:, column] += jac.T @ value.hessian_vector_hartree_per_bohr
        force = value.gradient_hartree_per_bohr.reshape(3, 3)[2]
        r2, theta = q[1:]
        mixed = force @ (np.array([-np.sin(theta), np.cos(theta), 0.])/B)
        hessian[1, 2] += mixed
        hessian[2, 1] += mixed
        hessian[2, 2] += force @ (-r2*np.array([np.cos(theta), np.sin(theta), 0.])/B)
        np.testing.assert_allclose(hessian, hessian.T, atol=2e-9)
        return hessian


class AngleSlice:
    def __init__(self, angle, lengths):
        self.angle, self.lengths = angle, lengths

    def derivatives(self, theta):
        value = self.angle.derivatives(*self.lengths, theta)
        return SimpleNamespace(energy=value.energy, first=value.gradient[2], second=value.hessian[2][2])


def make_scan(water, index, offsets, stretches, include_electrostatics):
    records, coordinates = [], []
    for offset in offsets:
        q = water.q0.copy()
        q[index] += offset
        reference, electro, nb = water.components(q)
        if index < 2:
            angular = water.angle.derivatives(*q)
            other = water.stretches[1-index].derivatives(q[1-index])
            fixed = (nb[0]+angular.energy+other.energy, nb[1][index]+angular.gradient[index])
        else:
            fixed = (nb[0]+sum(p.derivatives(r).energy
                               for p, r in zip(stretches, q[:2], strict=True)), nb[1][index])
        records.append(((reference[0], reference[1][index]),
                        (electro[0], electro[1][index]) if include_electrostatics else (0., 0.), fixed))
        coordinates.append(q[index])
    data = np.asarray(records)
    return ResidualScan(np.array(coordinates), data[:, 0], data[:, 1], data[:, 2],
                        int(np.argmin(np.abs(offsets))), max(abs(np.asarray(offsets))),
                        f"archived ZAFF Morse/angle reference; coordinate {index}; electrostatics={include_electrostatics}")


def fit(water, include_electrostatics, stretch_half_width=.10):
    offsets = np.linspace(-stretch_half_width, stretch_half_width, 15)
    stretch_scans = [make_scan(water, i, offsets, None, include_electrostatics) for i in (0, 1)]
    old = water.stretches[0]
    trials = []
    for scale in (.3, 1., 3.):
        initial = exppe_from_minimum(MinimumDerivatives(
            old.epsilon*scale, old.r_min, old.derivatives(old.r_min).second))
        trials.append(fit_residual_scans(
            stretch_scans, lambda p: ExpPEPotential(*p),
            [initial.epsilon, initial.r_min, initial.alpha],
            ([1e-4, .65, 4.001], [2., 1.4, 40.])))
    parameters, stretch_report = min(trials, key=lambda trial: trial[1]["weighted_cost"])
    stretch_report["multistart_parameters"] = [trial[0].tolist() for trial in trials]
    stretch_report["multistart_costs"] = [trial[1]["weighted_cost"] for trial in trials]
    stretches = (ExpPEPotential(*parameters),)*2  # One shared O-H type, not atom-specific fits.
    angle_scan = make_scan(water, 2, np.deg2rad(np.linspace(-12., 12., 17)), stretches, include_electrostatics)
    parameters, angle_report = fit_residual_scans(
        [angle_scan], lambda p: AngleSlice(water.angle_for(p), water.q0[:2]),
        [water.angle.force_constant, water.angle.theta0],
        ([1e-4, np.deg2rad(65.)], [2., np.deg2rad(150.)]))
    angle = water.angle_for(parameters)
    return stretches, angle, {"stretch": stretch_report, "bend": angle_report,
                              "stretch_parameters": asdict(stretches[0]),
                              "bend_parameters": {"force_constant": angle.force_constant, "theta0": angle.theta0},
                              "training": {"stretch_offsets_angstrom": offsets.tolist(),
                                           "bend_offsets_degrees": np.linspace(-12., 12., 17).tolist()}}


def water_equilibrium_target(water, semiexperimental_reference=None):
    """Optional water-specific SE angular override; never mutate the donor."""
    q = water.q0.copy()
    if semiexperimental_reference is not None:
        values = np.asarray(semiexperimental_reference["q_angstrom_radian"], dtype=float)
        if (semiexperimental_reference.get("dataset") != "SE" or values.shape != (3,)
                or not np.all(np.isfinite(values)) or not 0 < values[2] < np.pi):
            raise ValueError("water angle target requires a valid LCB25-SE reference")
        q[2] = values[2]
    return q


def fit_preserving_equilibrium(water, semiexperimental_reference=None):
    """Full Q, unchanged families; optional SE angle with old O-H/curvatures."""
    q = water_equilibrium_target(water, semiexperimental_reference)
    target_diagonal = np.diag(bonded(water.q0, water.stretches, water.angle)[2])
    prior = bonded(q, water.stretches, water.angle)
    total = water.field(q, water.stretches, water.angle, True)
    full_h = water.curvature(q, water.stretches, water.angle, True)
    specs = [SonicTermSpecification("RADIAL", (f"r{i+1}",), p, "existing ZAFF stretch")
             for i, p in enumerate(water.stretches)]
    specs.append(SonicTermSpecification("ANGLE", ("r1", "r2", "a"), water.angle, "existing ZAFF bend"))
    specs, report = prepare_equilibrium_refitted_terms(
        specs, ("r1", "r2", "a"), coordinates=q, target_diagonal=target_diagonal,
        fixed_gradient=total[1]-prior[1], fixed_diagonal=np.diag(full_h-prior[2]),
        provenance={"donor": "existing MM3-GAFF/ORACLE water seed parameters",
                    "geometry_target": ("original r0; LCB25-SE water angle"
                                        if semiexperimental_reference is not None
                                        else "original r0 and theta0; NOT LCB25-SE"),
                    "curvature_target": "original bonded diagonal at parameter equilibrium",
                    "explicit_field": "full original Gaussian + relaxed QEq/SQE + unchanged nonbonded Exp-PE"})
    if semiexperimental_reference is not None:
        report["provenance"]["angular_reference"] = dict(
            semiexperimental_reference,
            use="angular geometry target only; O-H and curvatures are original ZAFF")
    stretches, angle = tuple(t.parameters for t in specs[:2]), specs[2].parameters
    hessian = water.curvature(q, stretches, angle, True)
    report["local_full_hessian"] = hessian.tolist()
    report["local_full_hessian_eigenvalues"] = np.linalg.eigvalsh(hessian).tolist()
    if min(report["local_full_hessian_eigenvalues"]) <= 0:
        raise ValueError("stationary compensated water is not a local minimum")
    model = deepcopy(water.model)
    for record, potential in zip(model["bonds"], stretches, strict=True):
        record["r0_angstrom"] = potential.r_min
        record["alpha_per_angstrom"] = potential.beta/potential.r_min
        record["initial_curvature_hartree_per_angstrom2"] = potential.derivatives(potential.r_min).second
    model["angles"][0]["k_hartree_per_radian2"] = angle.force_constant/2
    model["angles"][0]["theta0_radian"] = angle.theta0
    # Reload the serializable model into the existing compiled runtime. The
    # native shifted Morse and scalar Morse differ by the fixed sum of D_e.
    native = ZaffSeedDynamicsRuntime(json.loads(json.dumps(model)))
    checks = []
    for delta in ([0., 0., 0.], [.03, -.02, .07], [-.04, .05, -.09]):
        point = q+delta
        xyz, jac = geometry(point)
        value = native.evaluate(xyz*B)
        expected = water.field(point, stretches, angle, True)
        checks.append({"energy": float(abs(value.energy_hartree-expected[0]-sum(p.epsilon for p in stretches))),
                       "gradient": float(np.max(np.abs(jac.T @ value.gradient_hartree_per_bohr.reshape(-1)-expected[1])))})
    report["serialized_native_parity"] = checks
    if max(max(row.values()) for row in checks) > 2e-8:
        raise ValueError(f"serialized compiled model parity failed: {checks}")
    model["equilibrium_refit"] = report
    report = dict(report, compensated_seed_model=model)
    return stretches, angle, report


def validation(water, stretches, angle, include_electrostatics):
    origin = water.field(water.q0, stretches, angle, include_electrostatics)[0]
    ref0 = water.components(water.q0)[0][0]
    groups = {}
    points = []
    for i, offsets in enumerate((np.linspace(-.093, .093, 14), np.linspace(-.093, .093, 14),
                                  np.deg2rad(np.linspace(-11.3, 11.3, 16)))):
        for offset in offsets:
            q = water.q0.copy()
            q[i] += offset
            points.append(("stretch_holdout" if i < 2 else "bend_holdout", q))
    rng = np.random.default_rng(20260911)
    points += [("mixed_holdout", water.q0+rng.uniform(-1, 1, 3)*[.10, .10, np.deg2rad(12)]) for _ in range(40)]
    points += [("wide_stress_not_training", water.q0+rng.uniform(-1, 1, 3)*[.20, .20, np.deg2rad(25)]) for _ in range(20)]
    for group, q in points:
        energy, gradient = water.field(q, stretches, angle, include_electrostatics)
        reference = water.components(q)[0]
        groups.setdefault(group, []).append({"q": q.tolist(), "energy_error": energy-origin-reference[0]+ref0,
                                             "gradient_error": (gradient-reference[1]).tolist()})
    report = {group: {"energy_rmse_hartree": float(np.sqrt(np.mean([r["energy_error"]**2 for r in rows]))),
                    "energy_max_abs_hartree": max(abs(r["energy_error"]) for r in rows),
                    "gradient_rmse_by_coordinate": np.sqrt(np.mean(np.array([r["gradient_error"] for r in rows])**2, axis=0)).tolist(),
                    "points": rows} for group, rows in groups.items()}
    original_h = water.curvature(water.q0, water.stretches, water.angle, False)
    fitted_h = water.curvature(water.q0, stretches, angle, include_electrostatics)
    numerical = np.empty((3, 3))
    for column in range(3):
        delta = np.eye(3)[column]*1e-5
        numerical[:, column] = (water.field(water.q0+delta, stretches, angle, include_electrostatics)[1]
                                - water.field(water.q0-delta, stretches, angle, include_electrostatics)[1])/(2e-5)
    derivative_error = float(np.max(np.abs(numerical-fitted_h)))
    if derivative_error > 2e-7:
        raise RuntimeError(f"analytic local curvature check failed: {derivative_error}")
    report["reference_geometry_curvatures"] = {
        "coordinate_units": ["angstrom", "angstrom", "radian"],
        "reference_hessian": original_h.tolist(), "fitted_hessian": fitted_h.tolist(),
        "diagonal_relative_errors": (np.diag(fitted_h)/np.diag(original_h)-1).tolist(),
        "analytic_vs_finite_difference_max": derivative_error}
    return report


def sonic_objective(water, xyz_angstrom, stretches, angle, include_electrostatics):
    topology = OracleForceFieldTopology.from_dict(water.payload["topology"])
    chart, variables, embedding = chart_for(topology, xyz_angstrom)
    registry = SonicFamilyRegistry()
    registry.register("RADIAL", lambda context, primitive, potential: ScalarSonicKernel(potential))
    registry.register("ANGLE", lambda context, primitive, potential: SmallBlockSonicKernel(potential))
    specs = [SonicTermSpecification("RADIAL", (f"r{i+1}",), potential, "explicit offline water fit/reference")
             for i, potential in enumerate(stretches)]
    specs.append(SonicTermSpecification("ANGLE", ("r1", "r2", "a"), angle, "separate bending fit/reference"))
    return build_zaff_sonic_objective(
        topology, chart, variables, embedding, specifications=specs, registry=registry,
        nonbonded_factory=lambda context: water.nonbonded_for(water.electro if include_electrostatics else water.zero))


def optimize(water, start, stretches, angle, include_electrostatics):
    xyz = np.asarray(start["xyz_angstrom"])
    objective = sonic_objective(water, xyz, stretches, angle, include_electrostatics)
    q = internal(xyz)
    _, first, _ = objective.geometry_map.variables.inverse(np.zeros(3))
    # Analytic bonded model only, no numerical molecular Hessian.
    diagonal = np.maximum(np.diag(bonded(q, stretches, angle)[2])*first**2, .02)
    result = minimize(objective.energy_gradient, np.zeros(3), jac=True, method="BFGS",
                      options={"gtol": 1e-8, "maxiter": 200, "hess_inv0": np.diag(1/diagonal)})
    value = objective.evaluate(result.x)
    final_q = internal(value.coordinates_bohr*B)
    probe, direction, h = np.array([.01, -.008, .012]), np.array([.07, -.04, .03]), 1e-5
    check = objective.evaluate(probe, direction=direction)
    physical = internal(check.coordinates_bohr*B)
    exact = water.field(physical, stretches, angle, include_electrostatics)
    state = objective.geometry_map.realize(probe)
    _, physical_first, _ = objective.geometry_map.variables.inverse(state.natural_values)
    parity = {"energy": abs(check.energy_hartree-exact[0]),
              "gradient": float(np.max(np.abs(check.gradient_sonic-exact[1]*physical_first))),
              "hvp": float(np.max(np.abs(check.hessian_vector_sonic-(
                  objective.evaluate(probe+h*direction).gradient_sonic-
                  objective.evaluate(probe-h*direction).gradient_sonic)/(2*h))))}
    if max(parity.values()) > 2e-7:
        raise RuntimeError(f"SONIC parity failed: {parity}")
    return {"start": start["name"], "success": bool(result.success), "message": str(result.message),
            "iterations": int(result.nit), "gradient_max": float(np.max(np.abs(value.gradient_sonic))),
            "final_q": final_q.tolist(), "final_xyz_angstrom": (value.coordinates_bohr*B).tolist(),
            "parity": parity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--semiexperimental-root", type=Path)
    parser.add_argument("--gfnff-reference", type=Path)
    parser.add_argument("--preserve-equilibria", action="store_true",
                        help="refit existing families to exact donor equilibria/diagonal curvature; no SE retargeting")
    parser.add_argument("--semiexperimental-angle", action="store_true",
                        help="use LCB25-SE water angle, keeping original O-H and curvature targets")
    args = parser.parse_args()
    if args.semiexperimental_angle and (not args.preserve_equilibria or not args.semiexperimental_root):
        parser.error("--semiexperimental-angle requires --preserve-equilibria and --semiexperimental-root")
    data = args.input.read_bytes()
    payload = json.loads(data)
    report = {"schema": "matrix.benchmark.water_electrostatic_refit.v1", "host": platform.node(),
              "input_sha256": hashlib.sha256(data).hexdigest(), "python": platform.python_version(),
              "source_sha256": {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
                  "tools/benchmarks/refit_water_electrostatics.py",
                  "packages/matrix-architect/src/matrix_architect/electrostatic_refit.py",
                  "packages/matrix-architect/src/matrix_architect/force_field_pipeline.py",
                  "packages/matrix-architect/src/matrix_architect/equilibrium_refit.py")},
              "reference": "archived Morse stretches + BO-damped angle + original nonbonded Exp-PE; no electrostatics",
              "scope": "molecular pilot, not transferable parameters or production performance benchmark",
              "electrostatic_policy": "full original ZAFF Gaussian + variational QEq/SQE; no exclusions",
              "fits": {}, "optimization": {}}
    if args.semiexperimental_root:
        report["semiexperimental_reference"] = semiexperimental_water(args.semiexperimental_root)
    with threadpool_limits(limits=1):
        report["threadpools"] = threadpool_info()
        water = WaterReference(payload)
        choices = {"original_without_electrostatics": (water.stretches, water.angle, False),
                   "original_with_electrostatics": (water.stretches, water.angle, True)}
        scans = (("conversion_control", False, .10), ("electrostatic_refit", True, .10),
                 ("local_conversion_control", False, .04), ("local_electrostatic_refit", True, .04))
        if args.preserve_equilibria:
            angular_reference = report["semiexperimental_reference"] if args.semiexperimental_angle else None
            stretches, angle, diagnostics = fit_preserving_equilibrium(water, angular_reference)
            report["reference"] = "old seed r0/theta0 and bonded diagonal curvature; exact stationarity of full field"
            compensated_name = "semiexperimental_angle" if args.semiexperimental_angle else "preserved_equilibria"
            if args.semiexperimental_angle:
                report["reference"] = "LCB25-SE water angle; original O-H and diagonal curvatures; full-field stationarity"
                report["semiexperimental_reference"]["use"] = "angle is calibration target; O-H is independent assessment"
            report["fits"][compensated_name] = diagnostics
            choices[compensated_name] = stretches, angle, True
            scans = ()
            print(compensated_name, json.dumps({k: diagnostics[k] for k in (
                "target_coordinates", "total_gradient", "relative_diagonal_error",
                "local_full_hessian_eigenvalues")}), flush=True)
        for name, electro, width in scans:
            stretches, angle, diagnostics = fit(water, electro, width)
            diagnostics["validation"] = validation(water, stretches, angle, electro)
            report["fits"][name] = diagnostics
            choices[name] = stretches, angle, electro
            print(name, json.dumps({key: value for key, value in diagnostics.items() if key not in ("validation", "training")}), flush=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        for name, (stretches, angle, electro) in choices.items():
            report["optimization"][name] = []
            for start in payload["starts"]:
                result = optimize(water, start, stretches, angle, electro)
                if name in ("preserved_equilibria", "semiexperimental_angle"):
                    target = np.array(report["fits"][name]["target_coordinates"])
                    result["target_coordinate_error"] = (np.array(result["final_q"])-target).tolist()
                    if not result["success"] or max(abs(np.array(result["target_coordinate_error"]))) > 2e-6:
                        raise RuntimeError("compensated optimization failed the donor equilibrium gate")
                report["optimization"][name].append(result)
                print(name, json.dumps(result), flush=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        if args.semiexperimental_root:
            gfnff = None if args.gfnff_reference is None else json.loads(args.gfnff_reference.read_text())
            report["comparison_to_lcb25_se"] = comparison_to_se(report, gfnff)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
