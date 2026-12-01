"""NH3 C3v real-canonical ESALC-I/C control at G16 B3LYP/6-31G(d)."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from itertools import product
from math import factorial, sqrt
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.curvilinear_vpt2 import acquire_sonic_vpt2_from_cartesian_evaluator
from matrix_trinity.coordinate_gauge import (
    quadratic_chart_connection, transport_fermi_polyad,
    transport_resonance_polyad, transport_sonic_field_second_order,
    transport_sonic_property_second_order,
)
from matrix_trinity.gvpt2_spectroscopy import (
    IR_TRANSITION_FACTOR, acquire_modal_property_derivatives_from_gradients,
)
from matrix_trinity.sonic_rovibrational import acquire_sonic_rovibrational_constants


ATOMS = ("N", "H", "H", "H")
MASSES = np.array((14.00307400443, 1.00782503223, 1.00782503223, 1.00782503223))
SALC = np.array(((1, 1, 1), (2, -1, -1), (0, 1, -1)), dtype=float)
SALC /= np.linalg.norm(SALC, axis=1)[:, None]
TRANSFORM = np.zeros((6, 6))
TRANSFORM[:3, :3] = SALC
TRANSFORM[3:, 3:] = SALC
GRID = os.environ.get("MATRIX_NH3_GRID", "UltraFine")
ROUTE = f"#p B3LYP/6-31G(d) Freq=NoRaman Int={GRID} output=pickett"
ROOT = Path(__file__).resolve().parent
OPTIMIZED = Path(os.environ.get("MATRIX_NH3_OPTIMIZED_FCHK",
                                "/tmp/matrix-nh3-b3lyp-tight/ammonia.fchk"))
GDV = Path(os.environ.get("MATRIX_NH3_GDV", shutil.which("gdv") or
                           "/example/local-workspace/gdv_j32p/gdv/gdv"))
FORMCHK = Path(os.environ.get("MATRIX_NH3_FORMCHK", shutil.which("formchk") or
                               str(GDV.with_name("formchk"))))
STEP = float(os.environ.get("MATRIX_NH3_STEP", "0.16"))


def align_eckart(xyz: np.ndarray, reference: np.ndarray) -> np.ndarray:
    center = np.average(xyz, axis=0, weights=MASSES)
    target_center = np.average(reference, axis=0, weights=MASSES)
    source, target = xyz - center, reference - target_center
    u, _, vt = np.linalg.svd((source * MASSES[:, None]).T @ target)
    rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
    return source @ rotation + target_center


def exact_c3v_reference() -> np.ndarray:
    if not OPTIMIZED.exists():
        source = Path(__file__).resolve().parents[2] / "data/lcb26/geometries/PCS2/ammonia.xyz"
        initial = np.array([[float(value) for value in line.split()[1:4]]
                            for line in source.read_text().splitlines()[2:6]])
        work = OPTIMIZED.parent
        work.mkdir(parents=True, exist_ok=True)
        lines = ["%chk=ammonia.chk", "%nprocshared=2", "%mem=2GB",
                 "#p B3LYP/6-31G(d) Opt=VeryTight Freq=NoRaman Int=UltraFine output=pickett",
                 "", "NH3 C3v tight reference", "", "0 1"]
        lines += [f"{atom} {x:.12f} {y:.12f} {z:.12f}"
                  for atom, (x, y, z) in zip(ATOMS, initial, strict=True)]
        (work / "ammonia.gjf").write_text("\n".join(lines) + "\n\n")
        subprocess.run((GDV, "ammonia.gjf"), cwd=work, check=True, timeout=600,
                       stdout=subprocess.DEVNULL)
        if "Normal termination of Gaussian" not in (work / "ammonia.log").read_text(errors="replace"):
            raise RuntimeError("NH3 geometry optimization did not terminate normally")
        subprocess.run((FORMCHK, "ammonia.chk", OPTIMIZED.name), cwd=work,
                       check=True, stdout=subprocess.DEVNULL)
    data = read_gaussian_fchk(OPTIMIZED)
    xyz = np.asarray(data.cartesian_coordinates_bohr).reshape(4, 3)
    nitrogen, hydrogens = xyz[0], xyz[1:]
    centroid = hydrogens.mean(axis=0)
    axis = (centroid - nitrogen) / np.linalg.norm(centroid - nitrogen)
    axial = np.mean((hydrogens - nitrogen) @ axis)
    transverse = hydrogens - nitrogen - ((hydrogens - nitrogen) @ axis)[:, None] * axis
    radial = np.mean(np.linalg.norm(transverse, axis=1))
    ex = transverse[0] / np.linalg.norm(transverse[0])
    ey = np.cross(axis, ex)
    ideal = xyz.copy()
    for index, phase in enumerate((0, 2 * np.pi / 3, 4 * np.pi / 3), start=1):
        ideal[index] = nitrogen + axial * axis + radial * (np.cos(phase) * ex + np.sin(phase) * ey)
    if min(np.linalg.norm(ideal[i] - xyz[i]) for i in (1, 2, 3)) > 1e-3:
        raise ValueError("NH3 optimized geometry cannot be projected to C3v")
    return ideal


def primitive(xyz: np.ndarray) -> np.ndarray:
    bonds = xyz[1:] - xyz[0]
    lengths = np.linalg.norm(bonds, axis=1)
    directions = bonds / lengths[:, None]
    angles = np.array([
        np.arccos(np.clip(directions[i] @ directions[j], -1, 1))
        for i, j in ((0, 1), (0, 2), (1, 2))
    ])
    return np.r_[lengths, angles]


def internal_chart(reference: np.ndarray):
    equilibrium = primitive(reference)
    reference_bonds = reference[1:] - reference[0]

    def geometry(s: np.ndarray) -> np.ndarray:
        values = equilibrium + TRANSFORM.T @ np.asarray(s, dtype=float)
        lengths, angles = values[:3], values[3:]
        gram = np.eye(3)
        for pair, theta in zip(((0, 1), (0, 2), (1, 2)), angles, strict=True):
            gram[pair] = gram[pair[::-1]] = np.cos(theta)
        vectors = np.linalg.cholesky(gram)
        u, _, vt = np.linalg.svd(vectors.T @ (reference_bonds / np.linalg.norm(reference_bonds, axis=1)[:, None]))
        rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
        xyz = np.vstack((np.zeros(3), lengths[:, None] * (vectors @ rotation))) + reference[0]
        return align_eckart(xyz, reference)

    def coordinates(xyz: np.ndarray) -> np.ndarray:
        return TRANSFORM @ (primitive(xyz) - equilibrium)

    h = 1e-5
    b = np.empty((6, 12))
    for index in range(12):
        delta = np.zeros((4, 3))
        delta.flat[index] = h
        b[:, index] = (coordinates(reference + delta) - coordinates(reference - delta)) / (2 * h)
    if np.max(abs(geometry(np.zeros(6)) - reference)) > 1e-8:
        raise ValueError("NH3 internal chart does not reproduce its C3v reference")
    return geometry, b


def _spatial_generators(reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = reference[1:].mean(axis=0) - reference[0]
    axis /= np.linalg.norm(axis)
    first = reference[1] - reference[0]
    first -= (first @ axis) * axis
    first /= np.linalg.norm(first)
    skew = np.array(((0, -axis[2], axis[1]),
                     (axis[2], 0, -axis[0]),
                     (-axis[1], axis[0], 0)))
    angle = 2 * np.pi / 3
    rotation = np.eye(3) * np.cos(angle) + (1 - np.cos(angle)) * np.outer(axis, axis) + np.sin(angle) * skew
    normal = np.cross(axis, first)
    reflection = np.eye(3) - 2 * np.outer(normal, normal)

    def cartesian_action(spatial: np.ndarray) -> np.ndarray:
        action = np.zeros((12, 12))
        shifted = reference - reference[0]
        for source in range(4):
            transformed = spatial @ shifted[source]
            target = int(np.argmin(np.linalg.norm(shifted - transformed, axis=1)))
            if np.linalg.norm(shifted[target] - transformed) > 1e-7:
                raise ValueError("NH3 reference is not an exact C3v geometry")
            action[3 * target:3 * target + 3, 3 * source:3 * source + 3] = spatial
        return action
    return cartesian_action(rotation), cartesian_action(reflection)


def _normal_generators(reference: np.ndarray, tangent: np.ndarray):
    cart_rotation, cart_reflection = _spatial_generators(reference)
    matrices = []
    diagnostics = []
    for cart in (cart_rotation, cart_reflection):
        action = np.linalg.lstsq(tangent, cart @ tangent, rcond=None)[0]
        diagnostics.append(float(np.max(abs(cart @ tangent - tangent @ action))))
        canonical = np.eye(6)
        for start in (1, 4):
            block = action[start:start + 2, start:start + 2]
            u, _, vt = np.linalg.svd(block)
            orthogonal = u @ vt
            if cart is cart_rotation:
                sense = np.sign(orthogonal[1, 0])
                angle = sense * 2 * np.pi / 3
                orthogonal = np.array(((np.cos(angle), -np.sin(angle)),
                                       (np.sin(angle), np.cos(angle))))
            canonical[start:start + 2, start:start + 2] = orthogonal
        matrices.append(canonical)
    return matrices[0], matrices[1], diagnostics


def _fock_action(mode_action: np.ndarray, states: tuple[tuple[int, ...], ...]) -> np.ndarray:
    indices = {state: index for index, state in enumerate(states)}
    output = np.zeros((len(states), len(states)))
    n = len(states[0])
    for column, source in enumerate(states):
        occupied = tuple(index for index, quanta in enumerate(source) for _ in range(quanta))
        source_norm = sqrt(np.prod([factorial(quanta) for quanta in source]))
        for targets in product(range(n), repeat=len(occupied)):
            target = tuple(targets.count(index) for index in range(n))
            row = indices.get(target)
            if row is None:
                continue
            coefficient = np.prod([mode_action[dst, src]
                                   for dst, src in zip(targets, occupied, strict=True)])
            coefficient *= sqrt(np.prod([factorial(quanta) for quanta in target])) / source_norm
            output[row, column] += coefficient
    return output


def _project_polyads(result, rotation: np.ndarray, reflection: np.ndarray):
    actions = tuple(_fock_action(action, result.states)
                    for action in (np.eye(6), rotation, rotation @ rotation,
                                   reflection, reflection @ rotation,
                                   reflection @ rotation @ rotation))
    blocks = []
    energies = np.asarray(result.energies_cm).copy()
    projected = np.asarray(result.deperturbed_cm).copy()
    closure = 0.0
    invariance = 0.0
    for block in result.blocks:
        members = np.asarray(block["indices"], dtype=int)
        outside = np.setdiff1d(np.arange(len(result.states)), members)
        closure = max(closure, *(float(np.max(abs(action[np.ix_(outside, members)]), initial=0))
                                 for action in actions))
        if closure > 1e-7:
            raise ValueError("NH3 resonance polyad is not symmetry closed")
        matrix = np.asarray(block["hamiltonian_cm"], dtype=float)
        invariant = sum(action[np.ix_(members, members)].T @ matrix
                        @ action[np.ix_(members, members)] for action in actions) / len(actions)
        invariant = (invariant + invariant.T) / 2
        invariance = max(invariance, *(float(np.max(abs(
            action[np.ix_(members, members)].T @ invariant
            @ action[np.ix_(members, members)] - invariant))) for action in actions))
        roots, vectors = np.linalg.eigh(invariant)
        offset = float(np.linalg.eigvalsh(matrix)[0] - np.asarray(block["eigenvalues_cm"])[0])
        projected[members] = np.diag(invariant) - offset
        for row, member in enumerate(members):
            assigned = int(np.argmax(abs(vectors[row]) ** 2))
            energies[member] = roots[assigned] - offset
        blocks.append(dict(block, hamiltonian_cm=invariant,
                           eigenvalues_cm=roots - offset, eigenvectors=vectors))
    fundamentals = energies[1:7].copy()
    return (replace(result, blocks=tuple(blocks), deperturbed_cm=projected,
                    energies_cm=energies, fundamentals_cm=fundamentals), closure,
            invariance)


class G16Points:
    def __init__(self, reference: np.ndarray):
        self.reference = reference * BOHR_TO_ANGSTROM
        self.cache = Path("/tmp/matrix-nh3-b3lyp-points")
        self.cache.mkdir(exist_ok=True)
        self.new_points = 0
        self.reference_gradient = None

    def point(self, geometry: np.ndarray) -> dict:
        xyz = np.asarray(geometry, dtype=float).reshape(4, 3)
        if np.max(abs(xyz - self.reference)) < 1e-10:
            xyz = self.reference
        key = hashlib.sha256(ROUTE.encode() + np.ascontiguousarray(xyz).tobytes()).hexdigest()
        target = self.cache / f"{key}.npz"
        if target.exists():
            with np.load(target) as saved:
                if np.max(abs(saved["xyz"] - xyz)) > 1e-12:
                    raise ValueError("NH3 cache key collision")
                return {name: saved[name] for name in ("energy", "gradient", "hessian", "dipole_jacobian")}
        work = self.cache / key
        work.mkdir(exist_ok=True)
        lines = ["%chk=point.chk", "%nprocshared=2", "%mem=2GB", ROUTE,
                 "", "NH3 C3v GVPT2 point", "", "0 1"]
        lines += [f"{atom} {x:.12f} {y:.12f} {z:.12f}"
                  for atom, (x, y, z) in zip(ATOMS, xyz, strict=True)]
        (work / "point.gjf").write_text("\n".join(lines) + "\n\n")
        subprocess.run((GDV, "point.gjf"), cwd=work, check=True, timeout=300,
                       stdout=subprocess.DEVNULL)
        if "Normal termination of Gaussian" not in (work / "point.log").read_text(errors="replace"):
            raise RuntimeError(f"G16 failed at {work}")
        subprocess.run((FORMCHK, "point.chk", "point.fchk"), cwd=work, check=True,
                       stdout=subprocess.DEVNULL)
        data = read_gaussian_fchk(work / "point.fchk")
        if tuple(data.atomic_numbers) != (7, 1, 1, 1):
            raise ValueError("G16 changed NH3 atom ordering")
        observed = np.asarray(data.cartesian_coordinates_bohr).reshape(4, 3) * BOHR_TO_ANGSTROM
        source, destination = xyz - xyz.mean(axis=0), observed - observed.mean(axis=0)
        u, _, vt = np.linalg.svd(source.T @ destination)
        rotation = u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt
        if np.max(abs(source @ rotation - destination)) > 2e-7:
            raise ValueError("G16 frame cannot be mapped to NH3 input")
        transform = np.kron(np.eye(4), rotation.T)
        gradient = transform.T @ np.asarray(data.cartesian_gradient_hartree_per_bohr)
        hessian = transform.T @ lower_to_symmetric(data.cartesian_hessian_lower) @ transform
        jacobian = np.asarray(data.dipole_derivatives_au_per_bohr).reshape(12, 3).T
        result = dict(energy=float(data.total_energy_hartree), gradient=gradient,
                      hessian=0.5 * (hessian + hessian.T),
                      dipole_jacobian=rotation @ jacobian @ transform)
        np.savez_compressed(target, xyz=xyz, **result)
        self.new_points += 1
        print(f"NH3 G16 point {self.new_points}", flush=True)
        return result

    def evaluate(self, xyz: np.ndarray) -> SimpleNamespace:
        item = self.point(xyz)
        return SimpleNamespace(
            gradient_hartree_per_bohr=item["gradient"] - self.reference_gradient,
            hessian_hartree_per_bohr2=item["hessian"],
            dipole_derivatives_au_per_bohr=item["dipole_jacobian"],
        )


def run() -> dict:
    reference = exact_c3v_reference()
    backend = G16Points(reference)
    origin = backend.point(backend.reference)
    backend.reference_gradient = np.asarray(origin["gradient"]).copy()
    internal, b = internal_chart(reference)
    i = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=internal, masses_amu=MASSES, evaluator=backend.evaluate,
        coordinate_count=6, step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        complete_quartic=False, fermi_only=True, single_mode_only=True,
        return_field=True,
    )
    mass = np.repeat(MASSES, 3)
    weighted = origin["hessian"] / np.sqrt(np.outer(mass, mass))
    eigenvalues, eigenvectors = np.linalg.eigh(weighted)
    if np.min(eigenvalues[-6:]) <= 0:
        raise ValueError("NH3 reference has a nonpositive vibrational mode")
    modes = eigenvectors[:, -6:] / np.sqrt(mass[:, None])

    def cartesian(s: np.ndarray) -> np.ndarray:
        return align_eckart(reference + (modes @ s).reshape(4, 3), reference)

    c = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=cartesian, masses_amu=MASSES, evaluator=backend.evaluate,
        coordinate_count=6, step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        complete_quartic=False, fermi_only=True, single_mode_only=True,
        return_field=True,
    )
    np.savez_compressed(
        Path(f"/tmp/matrix-nh3-fields-h{STEP:.3f}.npz"),
        **{f"{label}_{name}": np.asarray(getattr(acquired.field, name))
           for label, acquired in (("i", i), ("c", c))
           for name in ("harmonic_sonic", "cubic_sonic", "quartic_sonic",
                        "metric_sonic", "metric_first_sonic", "metric_second_sonic")},
    )
    degenerate_policy = dict(max_quanta=2, max_states=28, resonance_policy="auto",
                             fermi_window_cm=200.0, dd_window_cm=0.01,
                             dd_coupling_threshold_cm=0.0, numerical_zero_cm=0.0)
    gvpt_c = solve_sonic_gvpt2(c.field, **degenerate_policy)

    def modal_dipole(chart, displacement):
        def derivatives(s):
            h = 1e-4
            tangent = np.column_stack([
                ((chart(s + h * np.eye(6)[j]) - chart(s - h * np.eye(6)[j]))
                 / (2 * h)).reshape(-1) for j in range(6)
            ])
            return backend.point(chart(s) * BOHR_TO_ANGSTROM)["dipole_jacobian"] @ tangent
        return acquire_modal_property_derivatives_from_gradients(
            derivatives, np.asarray(displacement), component_count=3,
            step_dimensionless=STEP, single_mode_only=True,
        )

    print("NH3 I/C harmonic frequencies", flush=True)
    dip_i = modal_dipole(internal, i.acquisition["sonic_displacements_per_dimensionless_mode"])
    dip_c = modal_dipole(cartesian, c.acquisition["sonic_displacements_per_dimensionless_mode"])
    gvpt_i = solve_sonic_gvpt2(i.field, **degenerate_policy)
    print(gvpt_i.frequencies_cm, gvpt_c.frequencies_cm, flush=True)
    h = 1e-4
    def tangent(chart, displacement):
        base = np.zeros(6)
        matrix = np.column_stack([
            ((chart(base + h * np.eye(6)[j]) - chart(base - h * np.eye(6)[j]))
             / (2 * h)).reshape(-1) for j in range(6)
        ])
        return matrix @ np.asarray(displacement)
    ri, si, covariance_i = _normal_generators(
        reference, tangent(internal, i.acquisition["sonic_displacements_per_dimensionless_mode"]),
    )
    rc, sc, covariance_c = _normal_generators(
        reference, tangent(cartesian, c.acquisition["sonic_displacements_per_dimensionless_mode"]),
    )
    projected_i, closure_i, invariance_i = _project_polyads(gvpt_i, ri, si)
    projected_c, closure_c, invariance_c = _project_polyads(gvpt_c, rc, sc)
    spec_i = sonic_gvpt2_spectrum(gvpt_i, dipole=dip_i, field=i.field,
                                  transition_order="second")
    spec_c = sonic_gvpt2_spectrum(gvpt_c, dipole=dip_c, field=c.field,
                                  transition_order="second")
    projected_spec_i = sonic_gvpt2_spectrum(projected_i, dipole=dip_i, field=i.field,
                                            transition_order="second")
    projected_spec_c = sonic_gvpt2_spectrum(projected_c, dipole=dip_c, field=c.field,
                                            transition_order="second")
    i_to_c = quadratic_chart_connection(
        native_geometry_at_s=internal, reference_geometry_at_s=cartesian,
        native_displacement_per_q=np.asarray(
            i.acquisition["sonic_displacements_per_dimensionless_mode"]),
        reference_displacement_per_q=np.asarray(
            c.acquisition["sonic_displacements_per_dimensionless_mode"]),
        masses_amu=MASSES,
    )
    c_to_c = quadratic_chart_connection(
        native_geometry_at_s=cartesian, reference_geometry_at_s=cartesian,
        native_displacement_per_q=np.asarray(
            c.acquisition["sonic_displacements_per_dimensionless_mode"]),
        reference_displacement_per_q=np.asarray(
            c.acquisition["sonic_displacements_per_dimensionless_mode"]),
        masses_amu=MASSES,
    )
    def a1_fermi_pairs(result):
        return tuple((int(item["i"]), int(item["j"])) for item in result.resonances
                     if item["decision"] == "accepted" and item["kind"] == "1-2"
                     and int(item["i"]) == 4)
    pairs_i, pairs_c = a1_fermi_pairs(gvpt_i), a1_fermi_pairs(gvpt_c)
    if pairs_i != pairs_c or len(pairs_i) != 2:
        raise ValueError("NH3 A1 stretching Fermi subpolyad differs between charts")
    transported_i = transport_fermi_polyad(
        i.field, i_to_c, pairs=pairs_i, max_quanta=2, max_states=28,
    )
    transported_c = transport_fermi_polyad(
        c.field, c_to_c, pairs=pairs_c, max_quanta=2, max_states=28,
    )
    # Mixed G'' entries use only geometry and metric evaluations at pairs of
    # displacements. The electronic Hessians remain the same 25 single-mode
    # points, reused from the calculation above.
    full_metric_options = dict(
        masses_amu=MASSES, evaluator=backend.evaluate, coordinate_count=6,
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        complete_quartic=False, fermi_only=True, single_mode_only=False,
        return_field=True,
    )
    i_full = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=internal, **full_metric_options,
    )
    c_full = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=cartesian, **full_metric_options,
    )
    blocks = ((1, 2), (4, 5))
    full_i_to_c = quadratic_chart_connection(
        native_geometry_at_s=internal, reference_geometry_at_s=cartesian,
        native_displacement_per_q=np.asarray(
            i_full.acquisition["sonic_displacements_per_dimensionless_mode"]),
        reference_displacement_per_q=np.asarray(
            c_full.acquisition["sonic_displacements_per_dimensionless_mode"]),
        masses_amu=MASSES, degenerate_blocks=blocks, include_cubic=True,
    )
    full_c_to_c = quadratic_chart_connection(
        native_geometry_at_s=cartesian, reference_geometry_at_s=cartesian,
        native_displacement_per_q=np.asarray(
            c_full.acquisition["sonic_displacements_per_dimensionless_mode"]),
        reference_displacement_per_q=np.asarray(
            c_full.acquisition["sonic_displacements_per_dimensionless_mode"]),
        masses_amu=MASSES, degenerate_blocks=blocks,
    )
    full_states = tuple(gvpt_i.states[index] for index in (4, 5, 6, 13, 14, 18))
    group = (np.eye(6), rc, rc @ rc, sc, sc @ rc, sc @ rc @ rc)
    full_i = transport_resonance_polyad(
        i_full.field, full_i_to_c, polyad_states=full_states,
        symmetry_actions=group,
    )
    full_c = transport_resonance_polyad(
        c_full.field, full_c_to_c, polyad_states=full_states,
        symmetry_actions=group,
    )
    automatic_i = solve_sonic_gvpt2(
        i_full.field, **degenerate_policy,
        chart_connection=full_i_to_c, symmetry_actions=group,
    )
    automatic_c = solve_sonic_gvpt2(
        c_full.field, **degenerate_policy,
        chart_connection=full_c_to_c, symmetry_actions=group,
    )
    six_indices = (4, 5, 6, 13, 14, 18)
    for automatic, full in ((automatic_i, full_i), (automatic_c, full_c)):
        block = next((item for item in automatic.blocks
                      if tuple(item["indices"]) == six_indices), None)
        if block is None or np.max(abs(np.asarray(block["eigenvalues_cm"])
                                   - full.eigenvalues_cm)) > 1e-8:
            raise AssertionError("automatic PT2D six-state closure disagrees with direct transport")
    automatic_spec_i = sonic_gvpt2_spectrum(
        automatic_i, dipole=dip_i, field=i_full.field, transition_order="second",
    )
    automatic_spec_c = sonic_gvpt2_spectrum(
        automatic_c, dipole=dip_c, field=c_full.field, transition_order="second",
    )
    second_order_field = transport_sonic_field_second_order(
        i_full.field, full_i_to_c,
    )
    second_order_dipole = transport_sonic_property_second_order(
        dip_i, full_i_to_c,
    )
    second_order_result = solve_sonic_gvpt2(
        second_order_field, **degenerate_policy,
        chart_connection=full_c_to_c, symmetry_actions=group,
    )
    second_order_spectrum = sonic_gvpt2_spectrum(
        second_order_result, dipole=second_order_dipole,
        field=second_order_field, transition_order="second",
    )
    second_order_block = next(
        item for item in second_order_result.blocks
        if tuple(item["indices"]) == six_indices
    )
    second_order_roots = np.asarray(second_order_block["eigenvalues_cm"])
    second_order_ir = np.real_if_close(
        second_order_spectrum.ir_intensities_km_mol[list(six_indices)]
    ).astype(float)
    reference_ir = np.real_if_close(
        automatic_spec_c.ir_intensities_km_mol[list(six_indices)]
    ).astype(float)
    rovib_i = acquire_sonic_rovibrational_constants(
        i_full, geometry_at_s=internal, masses_amu=MASSES,
    )
    rovib_c = acquire_sonic_rovibrational_constants(
        c_full, geometry_at_s=cartesian, masses_amu=MASSES,
    )
    metric_step_controls = {}
    for metric_step in (0.01, 0.04):
        control_i = acquire_sonic_rovibrational_constants(
            i_full, geometry_at_s=internal, masses_amu=MASSES,
            derivative_step_dimensionless=metric_step,
        )
        control_c = acquire_sonic_rovibrational_constants(
            c_full, geometry_at_s=cartesian, masses_amu=MASSES,
            derivative_step_dimensionless=metric_step,
        )
        metric_step_controls[str(metric_step)] = dict(
            max_delta_b_change_cm_i=float(np.max(abs(
                control_i.delta_b_cm - rovib_i.delta_b_cm))),
            max_delta_b_change_cm_c=float(np.max(abs(
                control_c.delta_b_cm - rovib_c.delta_b_cm))),
            max_tau_change_cm_i=float(np.max(abs(control_i.tau_cm - rovib_i.tau_cm))),
            max_tau_change_cm_c=float(np.max(abs(control_c.tau_cm - rovib_c.tau_cm))),
        )
    def hot_closure(result, dipole, field):
        initial_states = (tuple(int(j == mode) for j in range(6)) for mode in (1, 2))
        hot = [sonic_gvpt2_spectrum(result, dipole=dipole, field=field,
                                   transition_order="second", initial_state=state)
               for state in initial_states]
        moments = np.stack([item.dipole_moments_au[[5, 6], :] for item in hot], axis=1)
        polar = np.array(((1, 1), (1j, -1j))) / sqrt(2)
        transformed = np.einsum("af,abc,bd->fdc", polar.conj(), moments, polar)
        return dict(
            intrinsic_ir_sum_km_mol=float(sum(
                np.real(np.asarray(item.ir_intensities_km_mol)[[5, 6]]).sum()
                for item in hot)),
            polar_strength_closure_au2=float(abs(np.sum(abs(moments)**2)
                                              - np.sum(abs(transformed)**2))),
            transition_cm=float(result.fundamentals_cm[4] - result.fundamentals_cm[1]),
        )
    def polar_energy_closure(result):
        block = next(item for item in result.blocks if 5 in item["indices"])
        if tuple(block["indices"]) != (4, 5, 6, 13, 14, 18):
            raise ValueError("NH3 stretching Fermi polyad has incomplete C3v partners")
        polar_one = np.array(((1, 1), (1j, -1j))) / sqrt(2)
        polar_two = np.array(((0.5, 1 / sqrt(2), 0.5),
                              (1j / sqrt(2), 0.0, -1j / sqrt(2)),
                              (-0.5, 1 / sqrt(2), -0.5)))
        transform = np.eye(6, dtype=complex)
        transform[1:3, 1:3] = polar_one
        transform[3:6, 3:6] = polar_two
        real = np.asarray(block["hamiltonian_cm"], dtype=float)
        standard = transform.conj().T @ real @ transform
        return float(np.max(abs(np.linalg.eigvalsh(real) - np.linalg.eigvalsh(standard))))
    def summary(result, spectrum, dipole):
        harmonic_ir = 0.5 * IR_TRANSITION_FACTOR * np.asarray(result.frequencies_cm) * np.sum(dipole.first**2, axis=0)
        return dict(harmonic_cm=np.asarray(result.frequencies_cm, dtype=float).tolist(),
                    harmonic_ir_km_mol=np.asarray(harmonic_ir, dtype=float).tolist(),
                    fundamentals_cm=np.asarray(result.fundamentals_cm, dtype=float).tolist(),
                    deperturbed_fundamentals_cm=np.asarray(result.deperturbed_cm[1:7], dtype=float).tolist(),
                    fundamental_ir_km_mol=np.asarray(
                        np.real_if_close(spectrum.ir_intensities_km_mol[1:7]), dtype=float,
                    ).tolist(),
                    accepted_resonances=sum(item["decision"] == "accepted"
                                            for item in result.resonances),
                    polyads=[dict(indices=list(block["indices"]),
                                  hamiltonian_cm=np.asarray(block["hamiltonian_cm"]).tolist(),
                                  energies_cm=np.asarray(block["eigenvalues_cm"]).tolist(),
                                  ir_km_mol=np.asarray(np.real_if_close(
                                      spectrum.ir_intensities_km_mol[list(block["indices"])]),
                                      dtype=float).tolist())
                             for block in result.blocks])
    report = dict(schema="matrix.trinity.nh3_nonabelian_control.v1",
                  method="B3LYP/6-31G*", backend="G16.C02", grid=GRID,
                  step_dimensionless=STEP,
                  geometry_angstrom=(reference * BOHR_TO_ANGSTROM).tolist(),
                  reference_gradient_max_hartree_per_bohr=float(np.max(abs(backend.reference_gradient))),
                  new_g16_points=backend.new_points,
                  mode_covariance_residual_i=covariance_i,
                  mode_covariance_residual_c=covariance_c,
                  polyad_closure_residual_i=closure_i,
                  polyad_closure_residual_c=closure_c,
                  projected_hamiltonian_invariance_residual_cm_i=invariance_i,
                  projected_hamiltonian_invariance_residual_cm_c=invariance_c,
                  esalci=summary(gvpt_i, spec_i, dip_i),
                  esalcc=summary(gvpt_c, spec_c, dip_c),
                  projected_esalci=summary(projected_i, projected_spec_i, dip_i),
                  projected_esalcc=summary(projected_c, projected_spec_c, dip_c),
                  a1_fermi_common_gauge=dict(
                      pairs=[list(pair) for pair in pairs_i],
                      reference="ESALC-C harmonic gauge",
                      scope="A1 Fermi subpolyad only; degenerate DD terms excluded",
                      esalci_roots_cm=np.asarray(transported_i.eigenvalues_cm).tolist(),
                      esalcc_roots_cm=np.asarray(transported_c.eigenvalues_cm).tolist(),
                      lowest_root_difference_cm=float(
                          transported_i.eigenvalues_cm[0]
                          - transported_c.eigenvalues_cm[0]),
                      esalci_transport_couplings_cm=[list(item)
                          for item in transported_i.pair_couplings_cm],
                  ),
                  full_six_state_common_gauge=dict(
                      scope="Fermi and degenerate-partner Darling-Dennison",
                      states=[list(state) for state in full_i.states],
                      esalci_roots_cm=full_i.eigenvalues_cm.tolist(),
                      esalcc_roots_cm=full_c.eigenvalues_cm.tolist(),
                      esalci_ir_km_mol=np.real_if_close(
                          automatic_spec_i.ir_intensities_km_mol[list(six_indices)]
                      ).astype(float).tolist(),
                      esalcc_ir_km_mol=np.real_if_close(
                          automatic_spec_c.ir_intensities_km_mol[list(six_indices)]
                      ).astype(float).tolist(),
                      max_root_difference_cm=float(np.max(abs(
                          full_i.eigenvalues_cm - full_c.eigenvalues_cm))),
                      esalci_hamiltonian_cm=full_i.hamiltonian_cm.tolist(),
                      esalcc_hamiltonian_cm=full_c.hamiltonian_cm.tolist(),
                      dd_partner_2e_coupling_cm_i=float(full_i.hamiltonian_cm[
                          full_i.states.index((0, 2, 0, 0, 0, 0)),
                          full_i.states.index((0, 0, 2, 0, 0, 0))]),
                      dd_partner_2e_coupling_cm_c=float(full_c.hamiltonian_cm[
                          full_c.states.index((0, 2, 0, 0, 0, 0)),
                          full_c.states.index((0, 0, 2, 0, 0, 0))]),
                      group_invariance_residual_cm_i=full_i.group_invariance_residual_cm,
                      group_invariance_residual_cm_c=full_c.group_invariance_residual_cm,
                      electronic_hessian_points_total=25,
                  ),
                  full_second_order_chart_transport=dict(
                      scope="cubic chart, F3/F4, G'/G'', D1/D2/D3 and full six-state PT2D",
                      esalci_to_esalcc_roots_cm=second_order_roots.tolist(),
                      esalci_to_esalcc_ir_km_mol=second_order_ir.tolist(),
                      esalcc_ir_km_mol=reference_ir.tolist(),
                      max_root_difference_cm=float(np.max(abs(
                          second_order_roots - full_c.eigenvalues_cm))),
                      max_ir_difference_km_mol=float(np.max(abs(
                          second_order_ir - reference_ir))),
                      cubic_chart_max_abs=float(np.max(abs(full_i_to_c.third))),
                  ),
                  rovibrational=dict(
                      delta_b_cm_i=rovib_i.delta_b_cm.tolist(),
                      delta_b_cm_c=rovib_c.delta_b_cm.tolist(),
                      beq_cm_i=rovib_i.equilibrium_b_cm.tolist(),
                      beq_cm_c=rovib_c.equilibrium_b_cm.tolist(),
                      tau_diagonal_cm_i=[float(rovib_i.tau_cm[a, a, a, a])
                                         for a in range(3)],
                      tau_diagonal_cm_c=[float(rovib_c.tau_cm[a, a, a, a])
                                         for a in range(3)],
                      tau_prime_cm_i=rovib_i.tau_prime_cm.tolist(),
                      tau_prime_cm_c=rovib_c.tau_prime_cm.tolist(),
                      max_delta_b_difference_cm=float(np.max(abs(
                          rovib_i.delta_b_cm - rovib_c.delta_b_cm))),
                      max_tau_diagonal_difference_cm=float(max(
                          abs(rovib_i.tau_cm[a, a, a, a]
                              - rovib_c.tau_cm[a, a, a, a]) for a in range(3))),
                      metric_step_controls=metric_step_controls,
                  ),
                  polar_energy_closure_cm_i=polar_energy_closure(projected_i),
                  polar_energy_closure_cm_c=polar_energy_closure(projected_c),
                  hot_esalci=hot_closure(projected_i, dip_i, i.field),
                  hot_esalcc=hot_closure(projected_c, dip_c, c.field))
    if np.max(abs(projected_i.frequencies_cm - projected_c.frequencies_cm)) > 1e-3:
        raise AssertionError("NH3 ESALC-I/C harmonic frequencies disagree")
    tau_diagonal_difference = max(abs(rovib_i.tau_cm[a, a, a, a]
                                      - rovib_c.tau_cm[a, a, a, a]) for a in range(3))
    if (np.max(abs(rovib_i.delta_b_cm - rovib_c.delta_b_cm)) > 1e-3
            or tau_diagonal_difference > 1e-5):
        raise AssertionError(
            "NH3 ESALC-I/C rovibrational constants disagree: "
            f"DeltaB={np.max(abs(rovib_i.delta_b_cm - rovib_c.delta_b_cm)):.6g}, "
            f"tau_diagonal={tau_diagonal_difference:.6g}"
        )
    if max(*covariance_i, *covariance_c, closure_i, closure_c,
           invariance_i, invariance_c) > 1e-7:
        raise AssertionError("NH3 real C3v polyads failed symmetry closure")
    for projected in (projected_i, projected_c):
        if (abs(projected.fundamentals_cm[1] - projected.fundamentals_cm[2]) > 1e-7
                or abs(projected.fundamentals_cm[4] - projected.fundamentals_cm[5]) > 1e-7):
            raise AssertionError("NH3 projected E fundamentals are not degenerate")
    if max(report["polar_energy_closure_cm_i"], report["polar_energy_closure_cm_c"],
           report["hot_esalci"]["polar_strength_closure_au2"],
           report["hot_esalcc"]["polar_strength_closure_au2"]) > 1e-8:
        raise AssertionError("NH3 real-to-circular transformation changed observables")
    if (GRID.lower() == "superfinegrid" and abs(STEP - 0.16) < 1e-12
            and report["full_six_state_common_gauge"]["max_root_difference_cm"] > 0.1):
        raise AssertionError("NH3 six-state common-gauge roots disagree")
    if (GRID.lower() == "superfinegrid" and abs(STEP - 0.16) < 1e-12
            and report["full_second_order_chart_transport"]["max_ir_difference_km_mol"] > 0.01):
        raise AssertionError("NH3 second-order property-gauge intensities disagree")
    grid_label = "" if GRID.lower() == "ultrafine" else f"{GRID.lower()}_"
    (ROOT / f"comparison_{grid_label}h{STEP:.3f}.json").write_text(
        json.dumps(report, indent=2) + "\n",
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
