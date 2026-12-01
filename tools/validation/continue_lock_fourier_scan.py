#!/usr/bin/env python3
"""Resume numerical qualification of a Fourier-reconstructed QM scan.

The production matrix-free LAM solver and compiled coupled assembler are reused.
Each grid is solved once at the largest contraction, with smaller contractions
obtained by truncation of the same eigenbasis. Cached arrays are content checked.
No fitted coefficient, raw QM observation or molecular symmetry is altered.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import networkx as nx

from interpolate_lock_qm_scan import ROOT, design, rotate_geometry_chart, sha, write_json
from matrix_chem import (
    derive_permutation_inversion_grid_action,
    extend_permutation_inversion_from_scan,
    read_permutation_inversion_symmetry,
)
from matrix_dvr import lam_rotation_surface_from_cartesian_grid
from matrix_numerics import diagonalize_hermitian
from matrix_rovib import solve_lam_basis, write_lam_rotation_surface
from matrix_rovib.lam_rotation import (
    _apply_lam_hamiltonian,
    _assemble_coupled_hamiltonian,
    _contracted_lam_operators,
    _parent_assignments,
    _rotational_operators,
)


def surface_from_coefficients(source, n, coefficients=None):
    coefficients = coefficients or json.loads((source / "fourier_coefficients.json").read_text())
    original = np.load(source / "reconstruction.npz")
    masses = original["masses_amu"]
    dimension = len(original["grid_shape"])
    if dimension > 2:
        raise ValueError("bounded continuation currently supports at most two coordinates")
    grids = tuple(2 * np.pi * np.arange(n) / n for _ in range(dimension))
    q = np.array(list(itertools.product(*grids)))
    energy, geometry = coefficients["energy_cm1"], coefficients["geometry_angstrom"]
    potential = design(q, np.array(energy["modes"])) @ np.array(energy["coefficients"])
    xyz = design(q, np.array(geometry["modes"])) @ np.array(geometry["coefficients"])
    if geometry.get("chart", "cartesian") == "corotating":
        xyz = rotate_geometry_chart(xyz, q, geometry["axes"])
    xyz = xyz.reshape((-1, len(masses), 3))
    surface = lam_rotation_surface_from_cartesian_grid(
        grids,
        (potential * 29979.2458).reshape((n,) * dimension),
        masses,
        xyz.reshape((n,) * dimension + (len(masses), 3)),
        periodic=(True,) * dimension,
        align=False,
        metadata={
            "producer": "Fourier continuation",
            "reconstruction": str(source),
            "spectral_equivalence_asserted": False,
        },
    )
    return surface, xyz, masses


def surface_digest(surface, count):
    digest = hashlib.sha256(str(count).encode())
    for values in (
        *surface.coordinates,
        surface.potential_MHz,
        surface.F_MHz,
        surface.rho,
        surface.R_MHz,
        surface.geometric_potential_MHz,
    ):
        digest.update(np.asarray(values, dtype="<f8").tobytes())
    for filename in (
        "packages/matrix-rovib/src/matrix_rovib/lam_rotation.py",
        "packages/matrix-dvr/src/matrix_dvr/lam_metric.py",
    ):
        digest.update((ROOT / filename).read_bytes())
    return digest.hexdigest()


def contracted_cache(out, surface, count):
    n = surface.grid_shape[0]
    path = out / f"grid{n}_basis{count}.npz"
    info_path = path.with_suffix(".json")
    key = surface_digest(surface, count)
    if path.exists() and info_path.exists():
        info = json.loads(info_path.read_text())
        if info["surface_digest"] != key or sha(path) != info["arrays_sha256"]:
            raise ValueError("cached LAM calculation changed; use another output directory")
        with np.load(path) as arrays:
            return {k: arrays[k] for k in arrays.files}, info
    started = time.perf_counter()
    basis = solve_lam_basis(surface, state_count=count, diagonalizer_backend="arpack")
    print(
        json.dumps(
            {
                "grid": n,
                "basis": count,
                "stage": "LAM solved",
                "seconds": time.perf_counter() - started,
            }
        ),
        flush=True,
    )
    contracted = _contracted_lam_operators(surface, basis)
    potential = (surface.potential_MHz + surface.geometric_potential_MHz).reshape(-1)
    residual = (
        _apply_lam_hamiltonian(surface, basis.vectors, potential=potential)
        - basis.vectors * basis.energies_MHz
    )
    arrays = {
        "energies": basis.energies_MHz,
        "vectors": basis.vectors,
        "linear": contracted["linear"],
        "quadratic": contracted["quadratic"],
    }
    np.savez_compressed(path, **arrays)
    info = {
        "surface_digest": key,
        "arrays_sha256": sha(path),
        "seconds": time.perf_counter() - started,
        "backend": basis.diagonalizer_backend,
        "maximum_eigenpair_residual_MHz": float(np.max(np.linalg.norm(residual, axis=0))),
        "orthogonality_error": float(
            np.max(np.abs(basis.vectors.conj().T @ basis.vectors - np.eye(count)))
        ),
    }
    write_json(info_path, info)
    return arrays, info


def coupled_block(surface, arrays, count, J, keep):
    rot = _rotational_operators(J, "Ir")
    h, backend = _assemble_coupled_hamiltonian(
        arrays["energies"][:count],
        arrays["linear"][:, :count, :count],
        arrays["quadratic"][:, :, :count, :count],
        rot,
        None,
        backend="compiled",
    )
    keep = min(keep, len(h))
    solved = diagonalize_hermitian(h, backend="scipy", subset_by_index=(0, keep - 1))
    index = int(np.argmin(surface.potential_MHz))
    reference_R = surface.R_MHz.reshape((-1, 3, 3))[index]
    parents = _parent_assignments(J, solved.eigenvectors, rot, reference_R)
    residual = h @ solved.eigenvectors - solved.eigenvectors * solved.eigenvalues
    return (
        solved.eigenvalues,
        solved.eigenvectors,
        parents,
        {
            "assembler": backend,
            "maximum_eigenpair_residual_MHz": float(np.max(np.linalg.norm(residual, axis=0))),
            "hermiticity_error_MHz": float(np.max(np.abs(h - h.conj().T))),
        },
    )


def graph_extension(contract, xyz, masses, maximum=4096):
    """Certify full labelled-graph permutation/inversion candidates on the grid.

    This audit supplements bridge cycles with exchanges and starred operations;
    graph symmetry alone never admits a generator. All accepted generators must
    jointly pass the existing complete-grid and rotation-cocycle checks.
    """
    from matrix_chem.permutation_inversion import PermutationInversionOperation, _closure

    graph = nx.Graph()
    for i in range(len(masses)):
        graph.add_node(i, label=(contract.atoms[i], contract.nuclear_labels[i]))
    for a, b, label in contract.labelled_bonds:
        graph.add_edge(a, b, label=label)
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        graph,
        graph,
        node_match=lambda a, b: a["label"] == b["label"],
        edge_match=lambda a, b: a["label"] == b["label"],
    )
    candidate_count = 0
    for mapping in matcher.isomorphisms_iter():
        for inverted in (False, True):
            candidate_count += 1
            if candidate_count > maximum:
                raise ValueError("labelled graph candidate budget exhausted")
            op = PermutationInversionOperation(
                tuple(mapping[i] for i in range(len(masses))), inverted
            )
            if op in contract.operations:
                continue
            generators = (*contract.generators, op)
            operations, words = _closure(len(masses), generators, maximum)
            trial = replace(
                contract,
                generators=generators,
                operations=operations,
                words=words,
                generator_sources=(*contract.generator_sources, "SCAN_GRAPH_CERTIFIED"),
            )
            try:
                derive_permutation_inversion_grid_action(trial, xyz, masses)
            except ValueError:
                continue
            contract = trial
    return contract, candidate_count


def geometry_gate(source, output):
    """Use the original sampling density; interpolated points are not QM proof."""
    report = json.loads((source / "report.json").read_text())
    scan = Path(report["source_directory"])
    contract = read_permutation_inversion_symmetry(scan / "reference.xyzin")
    n = report["grid_shape"][0]
    surface, xyz, masses = surface_from_coefficients(source, n)
    result = {
        "scope": "kinematic/scalar gate on the reconstructed grid; not independent QM evidence",
        "reference_group_order": contract.order,
        "input_grid": list(surface.grid_shape),
        "geometry_tolerance_angstrom": 2e-4,
        "projected_or_symmetrized": False,
    }
    try:
        extended = extend_permutation_inversion_from_scan(
            contract, xyz, masses, grid_shape=surface.grid_shape
        )
        bridge_order = extended.order
        extended, candidates = graph_extension(extended, xyz, masses)
        action = derive_permutation_inversion_grid_action(extended, xyz, masses)
        write_json(output / "pi_action.json", action.to_dict())
        result.update(
            bridge_group_order=bridge_order,
            graph_candidates_examined=candidates,
            group_order=extended.order,
            certified_rotors=len(extended.rotors),
            geometry_rmsd_angstrom=action.maximum_rmsd_angstrom,
            diagnostics=list(extended.rotor_diagnostics),
        )
        scalar_error = action.validate_scalar_field(surface.potential_MHz)
        result["scalar_invariance_error_MHz"] = scalar_error
        result["status"] = (
            "PASSED" if len(extended.rotors) == surface.dimension else "INCOMPLETE_ROTOR_ACTION"
        )
    except ValueError as exc:
        result.update(status="REJECTED", diagnostic=str(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grids", type=int, nargs="+", default=[39, 45, 51])
    parser.add_argument("--states", type=int, nargs="+", default=[121, 169, 225])
    parser.add_argument("--tolerance-MHz", type=float, default=0.001)
    parser.add_argument("--lines", type=Path)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    if min(args.grids) < 5 or any(n % 2 == 0 for n in args.grids):
        raise ValueError("use odd DVR grids of at least five points")
    if min(args.states) < 9 or max(args.states) >= min(args.grids) ** 2 - 1:
        raise ValueError("invalid contraction sizes")
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "matrix.lock.fourier_continuation.v1",
        "source": str(source),
        "coefficient_sha256": sha(source / "fourier_coefficients.json"),
        "source_code_sha256": sha(Path(__file__)),
        "scope": "numerical qualification of a fixed QM interpolant, no refit",
        "tolerance_MHz": args.tolerance_MHz,
        "runs": {},
        "comparisons": [],
        "symmetry_gate": geometry_gate(source, out),
        "spectral_equivalence_asserted": False,
    }
    print(json.dumps(report["symmetry_gate"]), flush=True)
    all_spectra = {}
    for n in args.grids:
        surface, _, _ = surface_from_coefficients(source, n)
        arrays, info = contracted_cache(out, surface, max(args.states))
        counts = args.states if n == args.grids[-1] else [max(args.states)]
        for count in counts:
            key = f"grid{n}_states{count}"
            energies, _, _, diagnostics = coupled_block(surface, arrays, count, 1, 27)
            ground = arrays["energies"][0]
            spectra = {
                "0": (arrays["energies"][:9] - ground).tolist(),
                "1": (energies - ground).tolist(),
            }
            all_spectra[key] = spectra
            report["runs"][key] = {
                "LAM": info,
                "rotation": diagnostics,
                "relative_energies_MHz": spectra,
            }
            write_json(out / "report.json", report)
            print(json.dumps({"completed": key, **diagnostics}), flush=True)
        write_lam_rotation_surface(out / f"lock_surface_grid{n}.npz", surface)
    for left, right in itertools.pairwise(args.grids):
        a, b = f"grid{left}_states{max(args.states)}", f"grid{right}_states{max(args.states)}"
        report["comparisons"].append(compare(a, b, all_spectra, "grid"))
    for left, right in itertools.pairwise(args.states):
        a, b = f"grid{args.grids[-1]}_states{left}", f"grid{args.grids[-1]}_states{right}"
        report["comparisons"].append(compare(a, b, all_spectra, "contraction"))
    last_by_kind = {row["kind"]: row for row in report["comparisons"]}
    report["low_J_numerical_convergence_passed"] = bool(
        len(last_by_kind) == 2
        and all(
            max(row["maximum_difference_MHz"].values()) < args.tolerance_MHz
            for row in last_by_kind.values()
        )
    )
    if args.lines:
        with args.lines.open() as handle:
            lines = list(csv.DictReader(handle))
        included = [r for r in lines if r["included_in_published_fit"] == "true"]
        report["experimental_comparison"] = {
            "source": str(args.lines.resolve()),
            "sha256": sha(args.lines),
            "line_count": len(lines),
            "included_count": len(included),
            "J_required": sorted({int(r[key]) for r in included for key in ("upper_J", "lower_J")}),
            "status": "NOT_ASSIGNED",
            "reason": "Exact torsional/rovibrational species must be established before comparing assigned frequencies; J=0,1 convergence alone is insufficient.",
        }
    write_json(out / "report.json", report)
    print(
        json.dumps(
            {
                "convergence": report["low_J_numerical_convergence_passed"],
                "comparisons": report["comparisons"],
            },
            indent=2,
        ),
        flush=True,
    )


def compare(a, b, spectra, kind):
    return {
        "kind": kind,
        "left": a,
        "right": b,
        "maximum_difference_MHz": {
            j: float(np.max(np.abs(np.array(spectra[a][j]) - spectra[b][j]))) for j in ("0", "1")
        },
    }


if __name__ == "__main__":
    main()
