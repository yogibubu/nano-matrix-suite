#!/usr/bin/env python3
"""Bounded native DVR qualification in certified cyclic translation sectors.

Uses ORACLE actions to derive translation orders and equivalent sector orbits.
Production FFT kinetic applications, contracted operators, compiled assembly,
and native asymmetric-top labels are reused. Observations never assign levels.
"""

from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source))
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from matrix_chem import PermutationInversionGridAction
from matrix_rovib import read_lam_rotation_surface
from matrix_rovib.lam_rotation import (
    LAMBasis,
    _apply_lam_hamiltonian,
    _contracted_lam_operators,
    _assemble_coupled_hamiltonian,
    _rotational_operators,
)
from matrix_rovib.native_rotor import _assign_asymmetric_top_block


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sectors(action, actions, shape):
    dimension = len(shape)
    orders = []
    for mu in range(dimension):
        translations = []
        for g, a in enumerate(actions):
            if not np.array_equal(a["linear"], np.eye(dimension, dtype=int)):
                continue
            b = np.array(a["grid_translation_radian"]) / (2 * np.pi)
            other = np.delete(b, mu)
            if np.max(abs(other), initial=0) > 1e-10 or b[mu] < 1e-10:
                continue
            if np.max(abs(action.compensating_rotations[g] - np.eye(3))) > 1e-10:
                continue
            translations.append(b[mu])
        order = round(1 / min(translations)) if translations else 1
        if shape[mu] % order:
            raise ValueError("cyclic translation incompatible with DVR grid")
        orders.append(order)
    remaining = set(itertools.product(*(range(o) for o in orders)))
    orbits = []
    while remaining:
        seed = min(remaining)
        orbit = {tuple(map(int, (np.array(a["linear"]) @ seed) % orders)) for a in actions}
        if not orbit <= remaining:
            raise ValueError("invalid orbit partition of cyclic sectors")
        orbits.append(sorted(orbit))
        remaining -= orbit
    return tuple(orders), orbits


def basis_sector(surface, sector, orders, count, output):
    name = "".join(map(str, sector))
    n = surface.grid_shape[0]
    path = output / f"grid{n}_sigma{name}_states{count}.npz"
    digest = hashlib.sha256()
    for array in (
        *surface.coordinates,
        surface.potential_MHz,
        surface.F_MHz,
        surface.R_MHz,
        surface.rho,
        surface.geometric_potential_MHz,
    ):
        digest.update(np.asarray(array, dtype="<f8").tobytes())
    digest.update((ROOT / "packages/matrix-rovib/src/matrix_rovib/lam_rotation.py").read_bytes())
    key = digest.hexdigest()
    if path.exists():
        info = json.loads(path.with_suffix(".json").read_text())
        if (
            info["surface_and_kernel_sha256"] != key
            or info["arrays_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError("cached input or kernel changed")
        with np.load(path) as data:
            return {k: data[k] for k in data.files}, info
    started = time.perf_counter()
    modes = [
        np.rint(np.fft.fftfreq(len(axis)) * len(axis)).astype(int) for axis in surface.coordinates
    ]
    local = [k[k % o == s] for k, o, s in zip(modes, orders, sector, strict=True)]
    wave = np.array(list(itertools.product(*local)))
    q = np.array(list(itertools.product(*surface.coordinates)))
    u = np.exp(1j * q @ wave.T) / np.sqrt(len(q))
    potential = (surface.potential_MHz + surface.geometric_potential_MHz).ravel()
    hu = _apply_lam_hamiltonian(surface, u, potential=potential)
    h = u.conj().T @ hu
    leakage = float(np.max(np.linalg.norm(hu - u @ h, axis=0)))
    herm = float(np.max(abs(h - h.conj().T)))
    if leakage > 1e-4 or herm > 1e-4:
        raise ValueError("primitive cyclic sector fails closure/Hermiticity")
    if count > len(wave):
        raise ValueError("contraction larger than primitive cyclic sector")
    energies, v = eigh(h, subset_by_index=(0, count - 1), driver="evr")
    vectors = u @ v
    basis = LAMBasis(energies, vectors, (), None, "scipy-sector")
    contracted = _contracted_lam_operators(surface, basis)
    arrays = {
        "energies": energies,
        "vectors": vectors,
        "linear": contracted["linear"],
        "quadratic": contracted["quadratic"],
    }
    np.savez_compressed(path, **arrays)
    info = {
        "surface_and_kernel_sha256": key,
        "arrays_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "primitive_sector_dimension": len(wave),
        "full_grid_dimension": len(q),
        "primitive_sector_leakage_MHz": leakage,
        "primitive_hermiticity_MHz": herm,
        "eigenpair_residual_MHz": float(
            np.max(np.linalg.norm(hu @ v - vectors * energies, axis=0))
        ),
        "seconds": time.perf_counter() - started,
    }
    write(path.with_suffix(".json"), info)
    return arrays, info


def coupled(surface, arrays, count, J, track_max_ka=None):
    rot = _rotational_operators(J, "Ir")
    nr = 2 * J + 1
    h, backend = _assemble_coupled_hamiltonian(
        arrays["energies"][:count],
        arrays["linear"][:, :count, :count],
        arrays["quadratic"][:, :, :count, :count],
        rot,
        None,
        backend="compiled",
    )
    energy, vectors = eigh(h, subset_by_index=(0, nr), driver="evr")
    gap = float(energy[nr] - energy[nr - 1])
    energy = energy[:nr]
    vectors = vectors[:, :nr]
    reference = surface.R_MHz.reshape((-1, 3, 3))[np.argmin(surface.potential_MHz)]
    _, axes = np.linalg.eigh(reference)
    axes = axes[:, ::-1]
    ja = sum(axes[b, 0] * rot[b] for b in range(3))
    jc = sum(axes[b, 2] * rot[b] for b in range(3))
    rigid = sum(
        reference[a, b] * (rot[a] @ rot[b] + rot[b] @ rot[a]) / 2
        for a in range(3)
        for b in range(3)
    )
    _, parents = eigh(rigid)
    labels = _assign_asymmetric_top_block(parents, J, ja @ ja, jc @ jc)
    overlap = abs(parents.conj().T @ vectors[:nr]) ** 2
    rows, cols = linear_sum_assignment(-overlap)
    tracking = None
    if track_max_ka is not None and min(overlap[rows, cols]) <= 0.8:
        cols, tracking = track_parents(
            h, arrays["energies"][:count], rigid, parents, labels, vectors, track_max_ka
        )
        rows = np.arange(nr)
    levels = []
    for r, c in zip(rows, cols, strict=True):
        ka, kc, _ = labels[r]
        levels.append(
            {
                "J": J,
                "Ka": ka,
                "Kc": kc,
                "energy_MHz": float(energy[c]),
                "ground_rigid_parent_overlap": float(overlap[r, c]),
                "native_eigenindex": int(c),
                "assignment_certified": bool(
                    (tracking is not None and ka <= track_max_ka and tracking["passed"])
                    or overlap[r, c] > 0.5
                ),
            }
        )
    diagnostics = {
        "assembler": backend,
        "dimension": len(h),
        "gap_above_ground_torsional_band_MHz": gap,
        "minimum_ground_rigid_parent_overlap": min(
            x["ground_rigid_parent_overlap"] for x in levels
        ),
        "eigenpair_residual_MHz": float(
            np.max(np.linalg.norm(h @ vectors - vectors * energy, axis=0))
        ),
    }
    # Endpoint correlation is only declared unique when each selected parent
    # accounts for more than half the state norm. Otherwise adiabatic tracking
    # is required; the calculation is retained, but the assignment is flagged.
    diagnostics["assignment_certified"] = all(x["assignment_certified"] for x in levels)
    diagnostics["adiabatic_tracking"] = tracking
    return levels, diagnostics


def track_parents(h, energies, rigid, parents, labels, endpoint, max_ka):
    """Adaptive overlap continuation from a separable rotor, without line data.

    Only requested parent labels control step size; unrequested high-K doublets
    can be unresolved at the reference limit. No observed energy enters this
    path or its one-to-one state matching.
    """
    nr = len(parents)
    h0 = np.diag(np.repeat(energies, nr)).astype(complex) + np.kron(np.eye(len(energies)), rigid)
    change = h - h0
    previous = np.zeros((len(h), nr), complex)
    previous[:nr] = parents
    requested = np.array([label[0] <= max_ka for label in labels])
    position = 0.0
    step = 0.125
    accepted = []
    rejected = 0
    while position < 1 - 1e-14:
        destination = min(1.0, position + step)
        _, vectors = eigh(h0 + destination * change, subset_by_index=(0, nr - 1), driver="evr")
        overlap = abs(previous.conj().T @ vectors) ** 2
        rows, cols = linear_sum_assignment(-overlap)
        minimum = float(np.min(overlap[rows[requested], cols[requested]]))
        if minimum < 0.8:
            step /= 2
            rejected += 1
            if step < 2**-35:
                raise ValueError("requested labels cannot be resolved along the adiabatic path")
            continue
        previous = vectors[:, cols]
        position = destination
        accepted.append({"lambda": position, "minimum_overlap": minimum})
        step = min(step * 1.5, 0.25)
    overlap = abs(previous.conj().T @ endpoint) ** 2
    rows, cols = linear_sum_assignment(-overlap)
    endpoint_min = float(np.min(overlap[rows[requested], cols[requested]]))
    return cols, {
        "passed": endpoint_min > 1 - 1e-7,
        "maximum_Ka": max_ka,
        "endpoint_minimum_overlap": endpoint_min,
        "accepted_steps": accepted,
        "rejected_steps": rejected,
        "observed_frequencies_used": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grids", type=int, nargs="+", default=[45, 51])
    parser.add_argument("--states", type=int, nargs="+", default=[49, 81])
    parser.add_argument("--jmax", type=int, default=7)
    parser.add_argument("--track-max-ka", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    actions = json.loads(args.audit.read_text())["operations"]
    report = {
        "schema": "matrix.lock.pi_sector_spectrum.v1",
        "experimental_data_used": False,
        "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runs": {},
    }
    started = time.perf_counter()
    for n in args.grids:
        surface = read_lam_rotation_surface(args.source / f"lock_surface_grid{n}.npz")
        action = PermutationInversionGridAction.from_dict(surface.metadata["oracle_pi_grid_action"])
        orders, orbits = sectors(action, actions, surface.grid_shape)
        report["translation_orders"] = orders
        report["sector_orbits"] = orbits
        for orbit in orbits:
            sigma = orbit[0]
            name = "".join(map(str, sigma))
            arrays, info = basis_sector(surface, sigma, orders, max(args.states), args.output)
            for count in args.states:
                key = f"grid{n}_sigma{name}_states{count}"
                run = {"LAM": info, "levels": [], "blocks": {}}
                for J in range(args.jmax + 1):
                    levels, diagnostics = coupled(surface, arrays, count, J, args.track_max_ka)
                    run["levels"] += levels
                    run["blocks"][str(J)] = diagnostics
                report["runs"][key] = run
                write(args.output / "report.json", report)
                print(
                    json.dumps(
                        {
                            "completed": key,
                            "seconds": time.perf_counter() - started,
                            "minimum_parent_overlap": min(
                                x["ground_rigid_parent_overlap"] for x in run["levels"]
                            ),
                        }
                    ),
                    flush=True,
                )
    report["seconds"] = time.perf_counter() - started
    write(args.output / "report.json", report)


if __name__ == "__main__":
    main()
