#!/usr/bin/env python3
"""Qualify independent LB94 construction using unchanged reference CO density."""

import argparse
import json
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source

add_sparks_source()

import numpy as np
from scipy.interpolate import BSpline
from matrix_sparks.continuum.lb94 import (
    AODensityGradient,
    LB94Potential,
    lb94_xc,
    lb94_gradient_correction,
)
from matrix_sparks.continuum.angular import RealSphericalChannels
from matrix_sparks.reference.tiresia.lb94_data import read_grid_state, read_projection, read_angular


def run(directory, operator_directory=None):
    tick = perf_counter()
    state = read_grid_state(directory / "eq-lb94-grid-r0000.bin", [8, 6])
    density = AODensityGradient(state)
    potential = LB94Potential(density)
    projection = read_projection(directory / "eq-lb94-projection.bin")
    directions, weighted, angular = read_angular(directory / "eq-lb94-angular-0001.bin")
    n = len(directions)
    nr = len(projection["radii"])
    points = np.concatenate(
        [
            np.fromfile(p, dtype="<f8").reshape(-1, 6)
            for p in sorted(directory.glob("eq-lb94-points-r*.bin"))
        ]
    )
    rho, grad = density(points[:, :3])
    computed = lb94_xc(rho, grad)
    formula = lb94_xc(points[:, 3], points[:, 4])
    from matrix_sparks.reference.tiresia.lb94_data import rounded_reference_xc

    legacy = rounded_reference_xc(points[:, 3], points[:, 4])
    callable_error = float(np.max(abs(potential(points[:17, :3]) - computed[:17])))
    report = dict(
        host=socket.getfqdn(),
        points=len(points),
        radial_nodes=nr,
        angular_nodes=n,
        callable_max_abs=callable_error,
        legacy_constants_xc_max_abs=float(np.max(abs(legacy - points[:, 5]))),
        libxc_vs_legacy_constants_max_abs=float(np.max(abs(formula - legacy))),
        electron_number=float(np.trace(state.density_ao() @ state.overlap_ao)),
        density_scaled_max=float(np.max(abs(rho - points[:, 3]) / (1 + abs(points[:, 3])))),
        gradient_scaled_max=float(np.max(abs(grad - points[:, 4]) / (1 + abs(points[:, 4])))),
        xc_formula_max_abs=float(np.max(abs(formula - points[:, 5]))),
        xc_independent_max_abs=float(np.max(abs(computed - points[:, 5]))),
    )
    if len(points) != nr * n:
        raise ValueError("Incomplete or inconsistent reference grid")
    covered = np.zeros(nr, dtype=bool)
    own = np.empty((nr, n))
    ref = np.empty((nr, n))
    for start in range(0, len(points), n):
        p = points[start : start + n]
        r = np.linalg.norm(p[0, :3])
        index = int(np.argmin(abs(projection["radii"] - r)))
        if abs(projection["radii"][index] - r) > 1e-10:
            raise ValueError("Exported points do not belong to the reference radial grid")
        if covered[index] or np.max(abs(p[:, :3] - r * directions)) > 1e-10:
            raise ValueError("Duplicate radial shell or inconsistent angular ordering")
        covered[index] = True
        own[index] = computed[start : start + n]
        ref[index] = p[:, 5]
    if not np.all(covered):
        raise ValueError("Missing reference radial shells")
    own_projection = weighted @ own.T
    fit_radius = float(projection["radii"][-1])
    own_monopole = float(own_projection[0, -1] / np.sqrt(4 * np.pi))
    ref_monopole = float(projection["xc"][0, -1] / np.sqrt(4 * np.pi))
    report["matching_shift_reference"] = -1 / ref_monopole - fit_radius
    report["matching_shift_independent"] = -1 / own_monopole - fit_radius
    report["xc_angular_projection_max_abs"] = float(np.max(abs(own_projection - projection["xc"])))
    report["exported_point_projection_max_abs"] = float(
        np.max(abs(weighted @ ref.T - projection["xc"]))
    )
    operator_vectors = None
    if operator_directory is not None:
        from matrix_sparks.reference.tiresia.operator_data import read_vector

        operator_vectors = [
            read_vector(operator_directory / f"eq-vector-{i:05d}.bin") for i in [1, 151, 301]
        ]
        projection["matrix_knots"] = operator_vectors[0].knots
    else:
        projection["matrix_knots"] = projection["knots"]
    radial = BSpline(
        projection["matrix_knots"],
        np.eye(len(projection["matrix_knots"]) - projection["degree"] - 1),
        projection["degree"],
    )
    basis = radial(projection["radii"])[:, 1:]
    weights = weighted[0] * np.sqrt(4 * np.pi)
    own_hartree = None
    reference_electronic = None
    if (directory / "fort.23").exists():
        from matrix_sparks.reference.tiresia.lb94_data import read_electronic_potential

        reference_electronic, stored_shift = read_electronic_potential(directory / "fort.23", projection)
        report["stored_matching_shift"] = stored_shift
        potential_channels = RealSphericalChannels([(int(l), 0) for l in angular])
        potential_y = potential_channels.evaluate(directions)
        reference_field = reference_electronic.T @ potential_y.T
    if operator_directory is not None:
        from matrix_sparks.continuum.molecular import AOHartreePotential

        tick_h = perf_counter()
        raw_hartree = AOHartreePotential(state)(points[:, :3])
        own_hartree = np.empty_like(own)
        for start in range(0, len(points), n):
            index = int(np.argmin(abs(projection["radii"] - np.linalg.norm(points[start, :3]))))
            own_hartree[index] = raw_hartree[start : start + n]
        report["hartree_point_seconds"] = perf_counter() - tick_h
        if reference_electronic is not None:
            exact_hartree_projection = weighted @ own_hartree.T
            report["hartree_multipole_difference_max_abs"] = float(
                np.max(abs(exact_hartree_projection - (reference_electronic - projection["xc"])))
            )
    blocks = []
    for m in [0, 1, 2]:
        channels = RealSphericalChannels([(l, m) for l in range(m, 13)])
        y = channels.evaluate(directions)
        if m:
            y = y / np.sqrt(2)  # exact phi average for this axisymmetric fixture
        delta = np.einsum(
            "ri,rj,ra,ac,ad,a,r->cidj",
            basis,
            basis,
            own - ref,
            y,
            y,
            weights,
            projection["weights"],
            optimize=True,
        )
        block_report = dict(m=m, xc_matrix_difference_max_abs=float(np.max(abs(delta))))
        if operator_directory is not None:
            from matrix_sparks.continuum.molecular import NuclearPotential
            from matrix_sparks.reference.tiresia.operator_data import read_operators

            ref_op = read_operators(operator_directory, m + 1)
            vector = operator_vectors[m]
            boundary, slope = vector.boundary_operators()
            ref_h = ref_op.strong_hamiltonian + 0.5 * boundary @ slope.T
            nr_basis = basis.shape[1]
            nc = len(channels.labels)
            # Same continuum basis, integrated on the exported Poisson radial
            # quadrature. Nuclear multipoles and the Hartree field are both
            # constructed independently, with the imported APOC density.
            dd = radial.derivative()(projection["radii"])[:, 1:]
            w = projection["weights"]
            kinetic = 0.5 * dd.T @ (w[:, None] * dd)
            centrifugal = basis.T @ ((w / projection["radii"] ** 2)[:, None] * basis)
            vn = NuclearPotential(channels, state.atomic_numbers, state.coordinates_bohr)(
                projection["radii"]
            )
            vel = np.einsum("ra,ac,ad,a->rcd", own_hartree + own, y, y, weights, optimize=True)
            hc = np.empty((nc, nr_basis, nc, nr_basis))
            for c, l in enumerate(channels.angular_momenta):
                for d in range(c + 1):
                    value = basis.T @ ((w * (vn[:, c, d] + vel[:, c, d]))[:, None] * basis)
                    if c == d:
                        value += kinetic + 0.5 * l * (l + 1) * centrifugal
                    hc[c, :, d, :] = value
                    hc[d, :, c, :] = value.T
            hc = hc.reshape(nc * nr_basis, nc * nr_basis)
            reference = ref_h[: len(hc), : len(hc)]
            electrostatic_residual = hc - delta.reshape(hc.shape) - reference
            if reference_electronic is not None:
                # Replacing only Hartree isolates the Poisson representation;
                # replacing XC as well tests assembly at identical input fields.
                reference_xc_field = projection["xc"].T @ potential_y.T
                hartree_difference = own_hartree - (reference_field - reference_xc_field)
                hartree_delta = np.einsum(
                    "ri,rj,ra,ac,ad,a,r->cidj", basis, basis,
                    hartree_difference, y, y, weights, w, optimize=True,
                ).reshape(hc.shape)
                matched_h = hc - delta.reshape(hc.shape) - hartree_delta
                block_report["matched_poisson_h_max_abs"] = float(np.max(abs(matched_h - reference)))
                block_report["hartree_representation_matrix_max_abs"] = float(np.max(abs(hartree_delta)))
            if m < 2:
                from scipy.linalg import eigh

                keep = np.arange(len(hc)).reshape(nc, nr_basis)[:, :-1].ravel()
                selection = np.ix_(keep, keep)
                count = 5 if m == 0 else 1
                bound_s = ref_op.overlap[: len(hc), : len(hc)][selection]
                own_bound = eigh(
                    hc[selection], bound_s, eigvals_only=True, subset_by_index=(0, count - 1)
                )
                reference_bound = eigh(
                    reference[selection], bound_s, eigvals_only=True, subset_by_index=(0, count - 1)
                )
                block_report["central_bound_energy_differences_cm1"] = (
                    (own_bound - reference_bound) * 219474.6313705
                ).tolist()
                if reference_electronic is not None:
                    matched_bound = eigh(
                        matched_h[selection], bound_s, eigvals_only=True,
                        subset_by_index=(0, count - 1),
                    )
                    block_report["matched_poisson_bound_energy_differences_cm1"] = (
                        (matched_bound - reference_bound) * 219474.6313705
                    ).tolist()
            block_report.update(
                electrostatic_matrix_residual_max_abs=float(np.max(abs(electrostatic_residual))),
                central_dimension=len(hc),
                total_h_max_abs=float(np.max(abs(hc - reference))),
                total_h_frobenius_relative=float(
                    np.linalg.norm(hc - reference) / np.linalg.norm(reference)
                ),
                overlap_max_abs=float(
                    np.max(
                        abs(
                            np.kron(np.eye(nc), basis.T @ (w[:, None] * basis))
                            - ref_op.overlap[: len(hc), : len(hc)]
                        )
                    )
                ),
            )
        blocks.append(block_report)
    report["xc_matrix_blocks"] = blocks
    if operator_directory is not None and reference_electronic is not None:
        report["matched_field_assembly_checks_passed"] = all(
            b["matched_poisson_h_max_abs"] < 1e-10 for b in blocks
        )
    # Exponential and Gaussian analytic tails, no new electronic points.
    r = np.array([10.0, 20.0, 40.0])
    rho = np.exp(-r)
    g = rho
    report["exponential_r_times_correction"] = (r * lb94_gradient_correction(rho, g)).tolist()
    r = np.array([5.0, 10.0, 20.0])
    rho = np.exp(-r * r)
    g = 2 * r * rho
    report["gaussian_r_times_correction"] = (r * lb94_gradient_correction(rho, g)).tolist()
    edge_rho = np.array([0.0, 1e-300, 1e-150, 1e-90, 1e-20, 1e-5, 1e2])
    edge_xc = lb94_xc(edge_rho, 20 * edge_rho)
    report["edge_density_values"] = edge_rho.tolist()
    report["edge_xc_values"] = edge_xc.tolist()
    report["edge_xc_all_finite"] = bool(np.all(np.isfinite(edge_xc)))
    report["lb94_component_checks_passed"] = (
        report["edge_xc_all_finite"]
        and abs(report["electron_number"] - 14) < 1e-7
        and report["density_scaled_max"] < 1e-12
        and report["gradient_scaled_max"] < 1e-12
        and report["legacy_constants_xc_max_abs"] < 1e-12
        and max(b["xc_matrix_difference_max_abs"] for b in blocks) < 2e-8
        and abs(report["matching_shift_reference"] - report["matching_shift_independent"]) < 1e-8
    )
    report["seconds"] = perf_counter() - tick
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--operator-directory", type=Path)
    a = p.parse_args()
    host = socket.getfqdn().lower()
    if "oracle" not in host and "mac.homenet" not in host:
        raise SystemExit(f"Unverified compute host: {host}")
    result = run(a.directory, a.operator_directory)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["lb94_component_checks_passed"]:
        raise SystemExit("LB94 component qualification failed; report retained")
