#!/usr/bin/env python3
"""Independent H2+ assembly in the unchanged TIRESIA finite trial space."""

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
    RealSphericalChannels,
    assemble_multicentre,
    assemble_radial,
    solve_multicentre_bound_state,
    with_multicentre_dipole_sources,
)
from matrix_sparks.reference.tiresia.operator_data import read_operators, read_vector
from matrix_sparks.reference.tiresia.continuum_data import read_continuum


def assemble(labels, parity, polar, quadrature):
    channels = RealSphericalChannels(labels)
    points = np.linspace(0, 25, 101)
    central = assemble_radial(
        points,
        channels.angular_momenta,
        NuclearPotential(channels, [1, 1], [[0, 0, 1], [0, 0, -1]]),
        degree=9,
        quadrature=40,
    )
    m = labels[0][1]
    local_labels = [(0, 0), (1, 0)] if m == 0 else [(1, m)]
    local_channels = RealSphericalChannels(local_labels, polar_order=polar, azimuthal_order=8)
    atoms = [
        AtomicSplineBlock(
            [0, 0, z],
            np.linspace(0, 1, 6),
            local_channels,
            degree=9,
            quadrature=quadrature,
            radial_indices=[np.arange(10) for _ in local_labels],
        )
        for z in [1, -1]
    ]
    n = atoms[0].size
    transform = np.vstack(
        (np.eye(n), np.diag(parity * (-1.0) ** atoms[1].angular_labels[:, 0]))
    ) / np.sqrt(2)
    return assemble_multicentre(
        central, channels, atoms, [1, 1], [[0, 0, 1], [0, 0, -1]], local_transform=transform
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--polar", type=int, default=120)
    p.add_argument("--quadrature", type=int, default=40)
    a = p.parse_args()
    host = socket.gethostname().lower()
    if "oracle" not in host and host != "mac.homenet.telecomitalia.it":
        raise SystemExit(f"Unverified compute host: {host}")
    tick = perf_counter()
    r = read_continuum(a.directory / "fort.20")
    initial = assemble([(l, 0) for l in [0, 2, 4, 6, 8]], 1, a.polar, a.quadrature)
    ground = solve_multicentre_bound_state(initial)
    rows = []
    for active, m, vector_index in [(1, 0, 1), (2, 1, 161)]:
        final = assemble([(l, m) for l in [1, 3, 5, 7]], -1, a.polar, a.quadrature)
        final = with_multicentre_dipole_sources(final, ground)
        ref = read_operators(a.directory, active)
        v = read_vector(a.directory / f"eq-vector-{vector_index:05d}.bin")
        b, c = v.boundary_operators()
        rh = ref.strong_hamiltonian + 0.5 * b @ c.T
        nc = 432
        # Matrix comparison is in the explicit analytic parity basis above.
        row = dict(
            m=m,
            dimension=len(final.hamiltonian),
            h_max_abs=float(np.max(abs(final.hamiltonian - rh))),
            s_max_abs=float(np.max(abs(final.overlap - ref.overlap))),
            h_central_max_abs=float(np.max(abs(final.hamiltonian[:nc, :nc] - rh[:nc, :nc]))),
            s_central_max_abs=float(np.max(abs(final.overlap[:nc, :nc] - ref.overlap[:nc, :nc]))),
            h_local_max_abs=float(np.max(abs(final.hamiltonian[nc:, nc:] - rh[nc:, nc:]))),
            s_local_max_abs=float(np.max(abs(final.overlap[nc:, nc:] - ref.overlap[nc:, nc:]))),
        )
        np.savez(
            a.output.with_suffix(f".m{m}.npz"),
            h=final.hamiltonian,
            s=final.overlap,
            boundary=final.boundary,
            sources=final.sources,
            energy=ground.energy,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = dict(
        host=host,
        polar_order=a.polar,
        radial_quadrature=a.quadrature,
        ground_energy=ground.energy,
        reference_ground_energy=float(r.bound_energies[0]),
        rows=rows,
        seconds=perf_counter() - tick,
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
