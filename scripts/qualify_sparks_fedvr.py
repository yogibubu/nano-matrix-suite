#!/usr/bin/env python3
"""Compare radial FE-DVR and B-splines with unchanged Lebedev angular physics."""

import argparse
import json
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source

add_sparks_source()

import numpy as np
from matrix_sparks.continuum import (
    FiniteElementDVR,
    NuclearPotential,
    RealSphericalChannels,
    SpectralRMatrixBackend,
    assemble_fedvr,
    assemble_radial,
    bound_dipole_source,
    coulomb_boundary,
    propagate_boundary,
    solve_bound_state,
)


def hydrogen():
    rows = []
    for order in [6, 8, 10]:
        tick = perf_counter()
        op = assemble_fedvr(
            np.linspace(0, 30, 61),
            [1],
            lambda r: (-1 / r)[:, None, None],
            order=order,
            source=lambda r: (2 * r * r * np.exp(-r))[:, None, None],
        )
        solver = SpectralRMatrixBackend(op.hamiltonian, op.overlap, op.boundary, op.sources)
        errors = []
        for e in [0.03, 0.2, 0.7]:
            a = solver.evaluate(e, coulomb_boundary(e, 30, [1], 1)).amplitudes[0, 0]
            k = np.sqrt(2 * e)
            exact = (
                512
                * np.pi**2
                / 3
                * np.exp(-4 * np.arctan(k) / k)
                / ((1 + k * k) ** 4 * (-np.expm1(-2 * np.pi / k)))
            )
            errors.append(float(4 * np.pi**2 / 3 * (e + 0.5) * abs(a) ** 2 / exact - 1))
        rows.append(
            dict(
                order=order,
                dimension=len(op.hamiltonian),
                relative_cross_section_errors=errors,
                seconds=perf_counter() - tick,
            )
        )
    return rows


def molecular(method, step, order):
    tick = perf_counter()
    points = np.linspace(0, 25, round(25 / step) + 1)
    initial = RealSphericalChannels([(l, 0) for l in [0, 2, 4, 6, 8]], quadrature="lebedev")

    def build(channels, source=None):
        potential = NuclearPotential(channels, [1, 1], [[0, 0, 1], [0, 0, -1]])
        if method == "fedvr":
            return assemble_fedvr(
                points, channels.angular_momenta, potential, order=order, source=source
            )
        return assemble_radial(
            points,
            channels.angular_momenta,
            potential,
            degree=order - 1,
            quadrature=order + 4,
            source=source,
        )

    op = build(initial)
    bound = solve_bound_state(op)
    result = np.zeros(3)
    blocks = []
    for m, multiplicity in [(0, 1), (1, 2)]:
        start = perf_counter()
        final = RealSphericalChannels([(l, m) for l in [1, 3, 5, 7]], quadrature="lebedev")
        op = build(final, bound_dipole_source(initial, bound, final))
        solver = SpectralRMatrixBackend(op.hamiltonian, op.overlap, op.boundary, op.sources)
        preparation = perf_counter() - start
        potential = NuclearPotential(final, [1, 1], [[0, 0, 1], [0, 0, -1]])
        unitarity = 0.0
        for j, e in enumerate([0.2, 0.5, 1.0]):
            waves = propagate_boundary(
                e,
                25,
                80,
                final.angular_momenta,
                potential,
                coulomb_boundary(e, 80, final.angular_momenta, 2),
            )
            out = solver.evaluate(e, waves)
            result[j] += multiplicity * np.sum(abs(out.amplitudes) ** 2)
            unitarity = max(
                unitarity, float(np.max(abs(out.scattering.conj().T @ out.scattering - np.eye(4))))
            )
        blocks.append(
            dict(
                m=m,
                dimension=len(op.hamiltonian),
                preparation_seconds=preparation,
                unitarity_max_abs=unitarity,
                h_nonzero_fraction=float(np.count_nonzero(op.hamiltonian) / op.hamiltonian.size),
            )
        )
    sections = (
        4
        * np.pi**2
        * 7.2973525693e-3
        / 3
        * (np.array([0.2, 0.5, 1.0]) - bound.energy)
        * result
        * 28.0028520539
    )
    return dict(
        method=method,
        step=step,
        order=order,
        ground_energy=bound.energy,
        sigma_megabarn_per_electron=sections.tolist(),
        blocks=blocks,
        seconds=perf_counter() - tick,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--molecular", action="store_true")
    a = p.parse_args()
    host = socket.getfqdn().lower()
    if "oracle" not in host and "mac.homenet" not in host:
        raise SystemExit(f"Unverified compute host: {host}")
    tick = perf_counter()
    basis = FiniteElementDVR([0, 1, 2], order=6)
    cardinal = basis.evaluate(basis.nodes) * np.sqrt(basis.weights)[None, :]
    cardinal_error = float(np.max(abs(cardinal - np.eye(basis.size))))
    report = dict(host=host, cardinal_max_abs=cardinal_error, hydrogen=hydrogen())
    if a.molecular:
        report["h2plus"] = [
            molecular("bspline", 0.25, 10),
            molecular("bspline", 0.125, 10),
            molecular("bspline", 0.0625, 10),
            molecular("fedvr", 1.0, 6),
            molecular("fedvr", 1.0, 8),
            molecular("fedvr", 0.5, 8),
        ]
    assert cardinal_error < 1e-13, cardinal_error
    assert (
        max(
            abs(error)
            for row in report["hydrogen"]
            for error in row["relative_cross_section_errors"]
        )
        < 2e-8
    )
    if a.molecular:
        assert (
            max(block["unitarity_max_abs"] for row in report["h2plus"] for block in row["blocks"])
            < 2e-9
        )
        fine_bspline = next(
            row for row in report["h2plus"] if row["method"] == "bspline" and row["step"] == 0.0625
        )
        fine_dvr = report["h2plus"][-1]
        error = np.max(
            abs(
                np.array(fine_bspline["sigma_megabarn_per_electron"])
                / np.array(fine_dvr["sigma_megabarn_per_electron"])
                - 1
            )
        )
        report["fine_bspline_vs_fedvr_relative_max"] = float(error)
        assert error < 5e-6, error
    report["qualification_passed"] = True
    report["seconds"] = perf_counter() - tick
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
