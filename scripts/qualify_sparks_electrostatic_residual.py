#!/usr/bin/env python3
"""Resolve the CO central-block residual by quadrature and Hartree controls.

Reuses the existing analytic density; performs no electronic calculation.
All production-sized work is restricted to the qualified remote compute hosts.
"""
import argparse
import json
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source

add_sparks_source()

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import roots_legendre
from pyscf.dft import gen_grid
from matrix_sparks.continuum.angular import RealSphericalChannels
from matrix_sparks.continuum.lb94 import AODensityGradient, lb94_xc
from matrix_sparks.continuum.molecular import AOHartreePotential, NuclearPotential
from matrix_sparks.reference.tiresia.lb94_data import read_grid_state, read_projection
from matrix_sparks.reference.tiresia.operator_data import read_operators, read_vector


def run(directory, operator_directory):
    state = read_grid_state(directory / "eq-lb94-grid-r0000.bin", [8, 6])
    projection = read_projection(directory / "eq-lb94-projection.bin")
    vector = read_vector(operator_directory / "eq-vector-00001.bin")
    operators = read_operators(operator_directory, 1)
    boundary, slope = vector.boundary_operators()
    reference = operators.strong_hamiltonian + 0.5 * boundary @ slope.T
    spline = BSpline(vector.knots, np.eye(len(vector.knots) - vector.degree - 1), vector.degree)
    edges = np.unique(projection["knots"])
    channels = RealSphericalChannels([(int(l), 0) for l in vector.angular_momenta])
    nc, nr = len(channels.labels), int(vector.radial_counts[0])
    reference = reference[:nc * nr, :nc * nr]
    nuclear = NuclearPotential(channels, state.atomic_numbers, state.coordinates_bohr)
    hartree, density = AOHartreePotential(state), AODensityGradient(state)
    report = dict(host=socket.getfqdn(), quadrature=[], hartree_energy=[])
    previous = None
    # The original CO fixture uses six polar panels and 40 nodes per panel.
    cos_edges = np.cos([0, .02, .2, np.pi / 2, np.pi - .2, np.pi - .02, np.pi])[::-1]
    for radial_order, angular_order in [(12, 40), (12, 80), (24, 80), (48, 80)]:
        tick = perf_counter()
        x, w = roots_legendre(radial_order)
        half = np.diff(edges) / 2
        r = (edges[:-1, None] + half[:, None] * (1 + x)).ravel()
        wr = (half[:, None] * w).ravel()
        x, w = roots_legendre(angular_order)
        half = np.diff(cos_edges) / 2
        z = (cos_edges[:-1, None] + half[:, None] * (1 + x)).ravel()
        wa = (half[:, None] * w).ravel() * 2 * np.pi
        directions = np.column_stack([np.sqrt(1 - z * z), np.zeros(len(z)), z])
        y = channels.evaluate(directions)
        points = (r[:, None, None] * directions[None, :, :]).reshape(-1, 3)
        rho, gradient = density(points)
        field = (lb94_xc(rho, gradient) + hartree(points)).reshape(len(r), -1)
        electronic = np.einsum("ra,ac,ad,a->rcd", field, y, y, wa, optimize=True)
        vn = nuclear(r)
        b, db = spline(r)[:, 1:], spline.derivative()(r)[:, 1:]
        kinetic = .5 * db.T @ (wr[:, None] * db)
        centrifugal = b.T @ ((wr / r**2)[:, None] * b)
        h = np.empty((nc, nr, nc, nr))
        for c, l in enumerate(channels.angular_momenta):
            for d in range(c + 1):
                value = b.T @ ((wr * (vn[:, c, d] + electronic[:, c, d]))[:, None] * b)
                if c == d:
                    value += kinetic + .5 * l * (l + 1) * centrifugal
                h[c, :, d, :], h[d, :, c, :] = value, value.T
        h = h.reshape(nc * nr, nc * nr)
        delta = h - reference
        index = np.unravel_index(abs(delta).argmax(), delta.shape)
        report["quadrature"].append(dict(
            radial_order=radial_order, angular_order=angular_order,
            reference_h_max_abs=float(abs(delta).max()), index=list(map(int, index)),
            previous_h_max_abs=None if previous is None else float(abs(h - previous).max()),
            seconds=perf_counter() - tick,
        ))
        previous = h
    dm = hartree.density
    exact = .5 * np.einsum("ijkl,ji,lk", hartree.molecule.intor("int2e"), dm, dm, optimize=True)
    report["eri_hartree_energy"] = float(exact)
    for level in [3, 5, 7]:
        tick = perf_counter()
        grid = gen_grid.Grids(hartree.molecule)
        grid.level = level
        grid.build()
        values = hartree(grid.coords)
        rho, _ = density(grid.coords)
        energy = .5 * np.dot(grid.weights, rho * values)
        report["hartree_energy"].append(dict(
            level=level, points=len(values), energy=float(energy),
            error=float(energy - exact), seconds=perf_counter() - tick,
        ))
    report["independent_hartree_checks_passed"] = (
        abs(report["hartree_energy"][-1]["error"]) < 2e-9
        and report["quadrature"][-1]["previous_h_max_abs"] < 1e-9
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--operator-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    host = socket.getfqdn().lower()
    if "oracle" not in host and "mac.homenet" not in host:
        raise SystemExit(f"Unverified compute host: {host}")
    result = run(args.directory, args.operator_directory)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["independent_hartree_checks_passed"]:
        raise SystemExit("Electrostatic control failed; report retained")
