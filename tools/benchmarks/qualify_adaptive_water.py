#!/usr/bin/env python3
"""Molecular qualification of ARCHITECT GFN-FF and direct ZAFF/SONIC.

Three distorted geometries of one real water molecule, not replicated
kernel workloads. Uses LINK's matrix-free SYCART and L-BFGS components in
an explicit qualification driver, not the production optimizer dispatcher.
GFN-FF has its own PES; compare coordinate efficiency only between the two
ZAFF routes. Shared geometry-seed stopping criteria are evaluated in the
same projected Cartesian metric. No QM or external executable is launched.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import time
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, lsmr
from threadpoolctl import threadpool_limits, threadpool_info

from matrix_architect import (
    SonicFamilyRegistry, SonicTermSpecification, build_gfnff_runtime,
    build_zaff_sonic_objective, compile_zaff_seed_model,
)
from matrix_chem import build_topology_objects
from matrix_link.optimizer_limited_memory import LimitedMemoryBFGS
from matrix_link.sycart_matrix_free import build_matrix_free_sycart_runtime
from matrix_oracle import OracleForceFieldTopology, freeze_force_field_topology
from matrix_smith import bind_force_field_chart
from matrix_smith.models import GICDefinition, GICPrimitive
from matrix_smith.evaluation import evaluate_primitive_values
from matrix_zaff.bonded import BondOrderDampedAnglePotential, BondOrderRadialFactor
from matrix_zaff.gfnff_session import NativeGFNFFCurvatures
from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM as B
from matrix_zaff.radial import MorsePotential
from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime
from matrix_zaff.sonic_bonded import ScalarSonicKernel, SmallBlockSonicKernel
from matrix_zaff.sonic_embedding import SparseSonicEmbedding
from matrix_zaff.sonic_geometry import SonicGeometryMap
from matrix_zaff.sonic_nonbonded import SonicNonbondedRuntime
from matrix_zaff.sonic_variables import SonicVariableMap, NaturalSonicVariable


ROOT = Path(__file__).resolve().parents[2]


def prepare(path):
    spec = importlib.util.spec_from_file_location("water_parity", ROOT / "tests/test_matrix_gfnff_libxtb_parity.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    xyz = fixture.XYZ_BOHR * B
    _, graph, _, synthons, _ = build_topology_objects(xyz, (8, 1, 1))
    topology = freeze_force_field_topology(("O", "H", "H"), graph.bonds, synthons,
                                           reliable=True, provenance="ORACLE water parity geometry")
    seed = compile_zaff_seed_model(topology.atoms, xyz, topology.charges,
                                   mayer_bond_orders={(a, b): value for a, b, value in topology.bond_orders},
                                   charge_source="ORACLE frozen charges", bond_order_source="ORACLE frozen orders")
    if seed["torsions"] or seed["ring_coordinates"]:
        raise ValueError("water qualification must contain only bonds and angles")
    np.testing.assert_allclose(seed["electronic_observables"]["charges"], topology.charges, atol=1e-12)
    starts = []
    for name, s1, s2, angle in (("mild", 1.10, .95, -.15), ("stretched", 1.20, 1.15, .20),
                                ("asymmetric", .85, 1.25, -.25)):
        point = xyz.copy()
        point[1] = xyz[0] + s1 * (xyz[1] - xyz[0])
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        point[2] = xyz[0] + s2 * (rotation @ (xyz[2] - xyz[0]))
        starts.append({"name": name, "xyz_angstrom": point.tolist()})
    payload = {"topology": topology.to_dict(), "gfnff": fixture._complete_water_model(),
               "zaff": seed, "starts": starts,
               "convergence": {"gradient_l2_hartree_per_bohr": 1e-3, "energy_change_hartree": 5e-6,
                               "profile": "geometry_seed", "max_steps": 120}}
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def chart_for(topology, xyz):
    primitives = (GICPrimitive("r1", "r1", "STRETCH", "R", (1, 2)),
                  GICPrimitive("r2", "r2", "STRETCH", "R", (1, 3)),
                  GICPrimitive("a", "a", "BEND", "A", (2, 1, 3)))
    definition = GICDefinition(
        backend="matrix-smith-explicit-native.v1", point_group="CS", symmetrize=True,
        target_rank=3, rank=3, candidate_count=3,
        reference_coordinates_angstrom=tuple(map(tuple, xyz)), primitives=primitives, gics=())
    q = evaluate_primitive_values(definition)
    variables = SonicVariableMap([NaturalSonicVariable(kind, q[p.identifier]) for p, kind in
                                  zip(primitives, ("inverse_distance", "inverse_distance", "cosine_angle"))])
    # All three water vibrations are A' in the frozen molecular-plane Cs group.
    embedding = SparseSonicEmbedding(sparse.eye(3, format="csr"), local_labels=("r1", "r2", "a"),
                                     labels=("r1", "r2", "a"), reference_natural=np.zeros(3))
    return bind_force_field_chart(definition, atoms=topology.atoms, oracle_topology=topology.to_dict()), variables, embedding


class CompleteChargeResponse:
    """The existing ZAFF Gaussian baseline PLUS its variational QEq/SQE correction."""

    def __init__(self, reference):
        self.reference = reference

    def evaluate(self, xyz):
        base = self.reference.electrostatics.evaluate(xyz)
        response = self.reference.charge_response.solve(xyz)
        return SimpleNamespace(energy_hartree=base.energy_hartree + response.energy_correction_hartree,
                               gradient_hartree_per_bohr=(base.gradient_hartree_per_bohr.reshape(-1)
                                                         + response.gradient_correction_hartree_per_bohr.reshape(-1)))

    def hessian_vector_product(self, xyz, direction):
        return (self.reference.electrostatics.hessian_vector_product(xyz, direction).reshape(-1)
                + self.reference.charge_response.hessian_vector_product(xyz, direction).reshape(-1))


def construct_zaff(topology, model, chart, variables, embedding, *, exclude_electrostatics_12_13=False):
    reference = ZaffSeedDynamicsRuntime(model, exclude_electrostatics_12_13=exclude_electrostatics_12_13)
    registry = SonicFamilyRegistry()
    registry.register("MORSE", lambda context, primitives, raw: ScalarSonicKernel(
        # The radial kernel uses beta*(r/r0-1), whereas the compiled seed
        # stores alpha*(r-r0): beta is dimensionless and equals alpha*r0.
        MorsePotential(raw["d_e_hartree"], raw["r0_angstrom"],
                       raw["alpha_per_angstrom"] * raw["r0_angstrom"])))

    def angle(context, primitives, raw):
        factors = [BondOrderRadialFactor(item["reference_distance_angstrom"], item["covalent_radius_sum_angstrom"])
                   for item in raw["radial_factors"]]
        return SmallBlockSonicKernel(BondOrderDampedAnglePotential(
            2 * raw["k_hartree_per_radian2"], raw["theta0_radian"], *factors))

    registry.register("DAMPED_ANGLE", angle)
    specs = [SonicTermSpecification("MORSE", (f"r{i+1}",), raw, raw["source"])
             for i, raw in enumerate(model["bonds"])]
    if [sorted(raw["atoms"]) for raw in model["bonds"]] != [[0, 1], [0, 2]]:
        raise ValueError("unexpected water bond ordering")
    if len(model["angles"]) != 1 or model["angles"][0]["atoms"] != [1, 0, 2]:
        raise ValueError("unexpected water angle ordering")
    specs.append(SonicTermSpecification("DAMPED_ANGLE", ("r1", "r2", "a"), model["angles"][0],
                                        model["angles"][0]["source"]))
    atoms = model["nonbonded_atoms"]
    nonbonded = SonicNonbondedRuntime(
        [a["epsilon_hartree"] for a in atoms], [a["rmin_half_angstrom"] for a in atoms],
        cutoff_angstrom=model["nonbonded"]["short_range_cutoff_angstrom"], backend="external_response",
        charge_response_operator=CompleteChargeResponse(reference))
    objective = build_zaff_sonic_objective(
        topology, chart, variables, embedding, specifications=specs, registry=registry,
        nonbonded_factory=lambda context: nonbonded,
        energy_reference_hartree=sum(raw["d_e_hartree"] for raw in model["bonds"]))
    return objective, reference


def run_case(payload, start, method, *, exclude_electrostatics_12_13=False):
    topology = OracleForceFieldTopology.from_dict(payload["topology"])
    xyz = np.asarray(start["xyz_angstrom"])
    begin = time.perf_counter()
    chart, variables, embedding = chart_for(topology, xyz)
    operations = [SimpleNamespace(rotation=np.eye(3), permutation=(1, 2, 3)),
                  SimpleNamespace(rotation=np.diag([1., 1., -1.]), permutation=(1, 2, 3))]
    sycart = build_matrix_free_sycart_runtime(SimpleNamespace(point_group="CS", operations=operations), xyz,
                                             expected_active_rank=3)
    geometry = SonicGeometryMap(chart.definition, variables, embedding)
    state = geometry.realize(np.zeros(3))
    parity = None
    if method == "GFN-FF/SYCART":
        runtime = build_gfnff_runtime(topology, payload["gfnff"])
        curvature, _ = NativeGFNFFCurvatures(runtime).primitive_curvatures(chart.definition.primitives, xyz)
        cart_evaluate = runtime.evaluate
    else:
        objective, reference = construct_zaff(
            topology, payload["zaff"], chart, variables, embedding,
            exclude_electrostatics_12_13=exclude_electrostatics_12_13)
        cart_evaluate = lambda point: reference.evaluate(point * B)
        curvature = np.array([2 * raw["d_e_hartree"] * raw["alpha_per_angstrom"]**2
                              for raw in payload["zaff"]["bonds"]]
                             + [2 * payload["zaff"]["angles"][0]["k_hartree_per_radian2"]])
        probe, direction, eps = np.array([.015, -.01, .02]), np.array([.1, -.05, .03]), 1e-5
        value = objective.evaluate(probe, direction=direction)
        exact = cart_evaluate(value.coordinates_bohr)
        realized = objective.geometry_map.realize(probe)
        parity = {"energy_error": abs(value.energy_hartree - exact.energy_hartree),
                  "gradient_error": float(np.max(np.abs(value.gradient_sonic - realized.pull(exact.gradient_hartree_per_bohr)))),
                  "hvp_error": float(np.max(np.abs(value.hessian_vector_sonic - (
                      objective.evaluate(probe + eps * direction).gradient_sonic
                      - objective.evaluate(probe - eps * direction).gradient_sonic) / (2 * eps))))}
        if max(parity.values()) > 2e-7:
            raise ValueError(f"ZAFF complete-field parity failed: {parity}")
    sonic = method == "ZAFF/SONIC"
    point = np.zeros(3) if sonic else xyz.reshape(-1) / B
    _, inverse_first, _ = variables.inverse(np.zeros(3))
    diagonal = np.maximum(curvature * inverse_first**2, 1e-4)
    bmatrix = state.physical_b

    def inverse_action(vector):
        if sonic:
            return vector / diagonal
        def action(v):
            pv = sycart.project(v)
            return sycart.project(bmatrix.T @ (curvature * (bmatrix @ pv))) + 1e-4 * pv + (v - pv)
        operator = LinearOperator((9, 9), matvec=action, rmatvec=action)
        result = lsmr(operator, vector, atol=1e-12, btol=1e-12, maxiter=100)
        if np.linalg.norm(operator @ result[0] - vector) > 1e-8 * max(1., np.linalg.norm(vector)):
            raise ValueError("model Hessian inverse did not converge")
        return result[0]

    calls, evaluation_seconds = 0, 0.
    def evaluate(p):
        nonlocal calls, evaluation_seconds
        tick = time.perf_counter()
        if sonic:
            val = objective.evaluate(p)
            realized = objective._state
            gradient = val.gradient_sonic
            cart_gradient = sycart.project(realized.natural_b.T @ gradient)
            result = val.energy_hartree, gradient, val.coordinates_bohr, cart_gradient
        else:
            val = cart_evaluate(p.reshape(3, 3))
            gradient = sycart.project(val.gradient_hartree_per_bohr)
            result = val.energy_hartree, gradient, p.reshape(3, 3), gradient
        calls += 1
        evaluation_seconds += time.perf_counter() - tick
        return result

    setup_seconds = time.perf_counter() - begin
    begin = time.perf_counter()
    energy, gradient, geometry_xyz, cart_gradient = evaluate(point)
    initial_energy, initial_norm = energy, float(np.linalg.norm(cart_gradient))
    lbfgs = LimitedMemoryBFGS(len(point), max_history=12)
    history, converged = [], False
    for iteration in range(1, payload["convergence"]["max_steps"] + 1):
        step = lbfgs.direction(gradient, initial_inverse_action=inverse_action).step
        cart_step = objective._state.push(step) if sonic else sycart.project(step)
        step *= min(1., .2 / max(np.max(np.linalg.norm(cart_step.reshape(3, 3), axis=1)), 1e-30))
        alpha = 1.
        for _ in range(25):
            trial_point = point + alpha * step
            try:
                trial = evaluate(trial_point)
            except (ValueError, RuntimeError, FloatingPointError):
                alpha *= .5
                continue
            if trial[0] <= energy + 1e-4 * alpha * float(gradient @ step):
                break
            alpha *= .5
        else:
            raise RuntimeError("qualification line search failed")
        difference = trial[0] - energy
        lbfgs.update(trial_point - point, trial[1] - gradient)
        point = trial_point
        energy, gradient, geometry_xyz, cart_gradient = trial
        norm = float(np.linalg.norm(cart_gradient))
        history.append({"iteration": iteration, "energy": float(energy), "delta_energy": float(difference),
                        "gradient_cartesian_l2": norm, "evaluations": calls})
        if norm <= 1e-3 and -5e-6 <= difference <= 1e-14:
            converged = True
            break
    return {"case": start["name"], "method": method, "converged": converged,
            "iterations": len(history), "evaluations": calls, "setup_seconds": setup_seconds,
            "optimization_seconds": time.perf_counter() - begin, "evaluation_seconds": evaluation_seconds,
            "initial_energy": float(initial_energy), "initial_gradient_norm": initial_norm,
            "final_energy": float(energy), "final_gradient_norm": float(np.linalg.norm(cart_gradient)),
            "final_xyz_angstrom": (geometry_xyz * B).tolist(), "parity": parity, "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--exclude-electrostatics-12-13", action="store_true",
                        help="Diagnostic ZAFF-only fixed-topology exclusions; no parameter refit")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.prepare:
            prepare(args.prepare)
            return
        data = args.input.read_bytes()
        payload = json.loads(data)
        report = {"host": platform.node(), "python": platform.python_version(),
                  "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "exclusion_source_sha256": {
                      name: hashlib.sha256((ROOT / "packages/matrix-zaff/src/matrix_zaff" / name).read_bytes()).hexdigest()
                      for name in ("electrostatic_exclusions.py", "charge_response.py", "seed_runtime.py")},
                  "input_sha256": hashlib.sha256(data).hexdigest(), "threadpools": threadpool_info(),
                  "zaff_electrostatic_pair_policy": "EXCLUDE_12_13" if args.exclude_electrostatics_12_13 else "ALL_PAIRS_REFERENCE",
                  "convergence": payload["convergence"], "runs": []}
        for start in payload["starts"]:
            for method in ("GFN-FF/SYCART", "ZAFF/SYCART-reference", "ZAFF/SONIC"):
                try:
                    result = run_case(payload, start, method,
                                      exclude_electrostatics_12_13=args.exclude_electrostatics_12_13)
                except Exception as exc:
                    result = {"case": start["name"], "method": method, "converged": False,
                              "error": f"{type(exc).__name__}: {exc}"}
                report["runs"].append(result)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                print(json.dumps({k: v for k, v in result.items() if k not in ("history", "final_xyz_angstrom")}), flush=True)


if __name__ == "__main__":
    main()
