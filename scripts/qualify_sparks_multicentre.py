#!/usr/bin/env python3
"""Remote qualification of atomic B-spline enrichment and Lebedev integration."""

import argparse
import json
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source

add_sparks_source()

import numpy as np
from matrix_sparks.continuum import (
    AtomicSplineBlock,
    NuclearPotential,
    RadialBasis,
    RealSphericalChannels,
    SpectralRMatrixBackend,
    SphericalSplineFunctions,
    assemble_multicentre,
    assemble_radial,
    coulomb_boundary,
    propagate_boundary,
    solve_bound_state,
    solve_multicentre_bound_state,
    with_multicentre_dipole_sources,
)
from scipy.linalg import eigvalsh


def validate_primitives():
    report = {}
    channels = RealSphericalChannels([(1, 1), (1, -1), (1, 0)], quadrature="lebedev")
    vectors = np.r_[np.random.default_rng(261026).normal(size=(17, 3)), [[0, 0, 1], [0, 0, -1]]]
    y, gradient = channels.evaluate_with_gradient(vectors)
    r = np.linalg.norm(vectors, axis=1)
    factor = np.sqrt(3 / (4 * np.pi))
    target = factor * vectors / r[:, None]
    grad = factor * (
        np.eye(3)[None, :, :] / r[:, None, None]
        - vectors[:, :, None] * vectors[:, None, :] / r[:, None, None] ** 3
    )
    error = float(np.max(abs(gradient - grad)))
    assert error < 3e-14, error
    assert np.max(abs(y - target)) < 3e-14
    report["p_harmonic_cartesian_gradient_max_abs"] = error
    comparisons = []
    for lmax in (2, 4, 6):
        labels = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
        product = RealSphericalChannels(labels)
        lebedev = RealSphericalChannels(labels, quadrature="lebedev")
        pp = NuclearPotential(product, [1, 2], [[0.2, -0.3, 0.4], [-0.4, 0.1, -0.3]])
        lp = NuclearPotential(lebedev, [1, 2], [[0.2, -0.3, 0.4], [-0.4, 0.1, -0.3]])
        error = float(np.max(abs(pp(np.array([0.1, 0.8, 3.0])) - lp(np.array([0.1, 0.8, 3.0])))))
        assert error < 4e-12, error
        overlap = lebedev.values.T @ (lebedev.weights[:, None] * lebedev.values)
        assert np.max(abs(overlap - np.eye(len(labels)))) < 3e-13
        comparisons.append(
            dict(
                lmax=lmax,
                product_points=len(product.weights),
                lebedev_points=len(lebedev.weights),
                potential_max_abs=error,
            )
        )
    report["lebedev_vs_product"] = comparisons
    radial = RadialBasis(np.linspace(0, 2, 9), degree=5)
    functions = SphericalSplineFunctions(radial, channels)
    xyz = np.array([[0.1, 0.2, 0.3], [-0.3, 0.4, -0.2]])
    _, gradient = functions.evaluate(xyz, gradients=True)
    fd = []
    for axis in range(3):
        delta = np.eye(3)[axis] * 1e-5
        fd.append((functions.evaluate(xyz + delta) - functions.evaluate(xyz - delta)) / (2e-5))
    error = float(np.max(abs(gradient - np.stack(fd, axis=2))))
    assert error < 3e-7, error
    report["spherical_spline_gradient_fd_max_abs"] = error
    return report


def atom_blocks(m, parity, angular_rule, order, *, local_degree=5, local_steps=4):
    # Explicit H2+ benchmark symmetry only. The production assembler accepts a
    # general caller-provided full-rank atomic symmetry transform.
    labels = [(l, m) for l in range(m, 3)]
    kwargs = (
        dict(quadrature="lebedev", lebedev_order=order)
        if angular_rule == "lebedev"
        else dict(polar_order=(order + 3) // 2, azimuthal_order=order + 2)
    )
    local_channels = RealSphericalChannels(labels, **kwargs)
    atoms = [
        AtomicSplineBlock(
            [0, 0, z], np.linspace(0, 0.8, local_steps + 1), local_channels, degree=local_degree
        )
        for z in (1, -1)
    ]
    n = atoms[0].size
    transform = np.zeros((2 * n, n))
    transform[:n] = np.eye(n) / np.sqrt(2)
    transform[n:] = np.diag(parity * (-1.0) ** atoms[1].angular_labels[:, 0]) / np.sqrt(2)
    return atoms, transform


def h2plus(lmax, rule, order, energies, *, local_degree=5, local_steps=4):
    start = perf_counter()
    charges, positions = [1, 1], [[0, 0, 1], [0, 0, -1]]
    points = np.unique(np.r_[np.arange(0, 20, 0.4), 1.0, 20.0])
    initial = RealSphericalChannels([(l, 0) for l in range(0, lmax + 1, 2)], quadrature="lebedev")
    central = assemble_radial(
        points, initial.angular_momenta, NuclearPotential(initial, charges, positions)
    )
    bare = solve_bound_state(central)
    atoms, transform = atom_blocks(
        0, 1, rule, order, local_degree=local_degree, local_steps=local_steps
    )
    tick = perf_counter()
    enriched = assemble_multicentre(
        central, initial, atoms, charges, positions, local_transform=transform
    )
    ground = solve_multicentre_bound_state(enriched)
    min_overlap = float(eigvalsh(enriched.overlap, subset_by_index=(0, 0))[0])
    bound_seconds = perf_counter() - tick
    assert ground.energy <= bare.energy + 1e-10
    assert ground.energy > -1.102635, ground.energy
    rows = [dict(energy_hartree=e, dipole_strength=0.0, unitarity_max_abs=0.0) for e in energies]
    blocks = []
    for m, multiplicity in [(0, 1), (1, 2)]:
        tick = perf_counter()
        channels = RealSphericalChannels(
            [(l, m) for l in range(1, lmax + 1, 2)], quadrature="lebedev"
        )
        potential = NuclearPotential(channels, charges, positions)
        central = assemble_radial(points, channels.angular_momenta, potential)
        atoms, transform = atom_blocks(
            m, -1, rule, order, local_degree=local_degree, local_steps=local_steps
        )
        final = assemble_multicentre(
            central, channels, atoms, charges, positions, local_transform=transform
        )
        final = with_multicentre_dipole_sources(final, ground)
        solver = SpectralRMatrixBackend(
            final.hamiltonian, final.overlap, final.boundary, final.sources
        )
        prep_seconds = perf_counter() - tick
        for row in rows:
            e = row["energy_hartree"]
            waves = propagate_boundary(
                e,
                20,
                80,
                channels.angular_momenta,
                potential,
                coulomb_boundary(e, 80, channels.angular_momenta, 2),
            )
            result = solver.evaluate(e, waves)
            row["dipole_strength"] += multiplicity * float(np.sum(abs(result.amplitudes) ** 2))
            error = float(
                np.max(
                    abs(
                        result.scattering.conj().T @ result.scattering
                        - np.eye(len(channels.labels))
                    )
                )
            )
            row["unitarity_max_abs"] = max(row["unitarity_max_abs"], error)
            assert error < 2e-7
        blocks.append(
            dict(
                m=m,
                dimension=len(final.hamiltonian),
                central_dimension=len(central.hamiltonian),
                atomic_raw_functions=sum(a.size for a in atoms),
                atomic_symmetry_functions=transform.shape[1],
                preparation_seconds=prep_seconds,
                total_seconds=perf_counter() - tick,
            )
        )
    for row in rows:
        row["sigma_megabarn_per_electron"] = float(
            4
            * np.pi**2
            * 7.2973525693e-3
            / 3
            * (row["energy_hartree"] - ground.energy)
            * row["dipole_strength"]
            * 28.0028520539
        )
    return dict(
        lmax=lmax,
        local_rule=rule,
        local_angular_order=order,
        local_degree=local_degree,
        local_steps=local_steps,
        local_radius=0.8,
        radial_step=0.4,
        inner_radius=20,
        outer_radius=80,
        bound_central=bare.energy,
        bound_enriched=ground.energy,
        min_overlap_eigenvalue=min_overlap,
        bound_assembly_solve_seconds=bound_seconds,
        blocks=blocks,
        energies=rows,
        total_seconds=perf_counter() - start,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--h2plus", action="store_true")
    parser.add_argument("--lmax", type=int, default=6)
    parser.add_argument("--angular-order", type=int, default=41)
    parser.add_argument("--angular-rule", choices=["lebedev", "product"], default="lebedev")
    parser.add_argument("--local-degree", type=int, default=5)
    parser.add_argument("--local-steps", type=int, default=4)
    args = parser.parse_args()
    host = socket.getfqdn().lower()
    if "oracle" not in host and "mac.homenet" not in host and "mac-studio" not in host:
        raise RuntimeError("Run only on Oracle or MAC-STUDIO")
    report = dict(host=host, primitives=validate_primitives())
    if args.h2plus:
        report["h2plus"] = h2plus(
            args.lmax,
            args.angular_rule,
            args.angular_order,
            [0.2, 0.5, 1.0],
            local_degree=args.local_degree,
            local_steps=args.local_steps,
        )
    report["status"] = "passed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
