#!/usr/bin/env python3
"""Benchmark shared MIFUNE/CYTHER kernels used after MC and MD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from types import SimpleNamespace
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_cypher.solvent import (  # noqa: E402
    solute_solvent_distance_descriptors,
    solute_solvent_hydrogen_bond_membership,
)
from matrix_mifune.rigid import (  # noqa: E402
    _body_forces_and_torques,
    quaternion_rotation_matrix,
)


def _timed(callback, repeats: int) -> float:
    callback()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        callback()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def _reference_body_force(state, gradient):
    forces = np.zeros_like(state.centers_bohr)
    torques = np.zeros_like(state.centers_bohr)
    offset = 0
    for index, (quaternion, body) in enumerate(
        zip(
            state.quaternions,
            state.topology.body_coordinates_bohr,
            strict=True,
        )
    ):
        count = len(body)
        atomic_force = -gradient[offset : offset + count]
        relative = body @ quaternion_rotation_matrix(quaternion).T
        forces[index] = np.sum(atomic_force, axis=0)
        torques[index] = np.sum(np.cross(relative, atomic_force), axis=0)
        offset += count
    return forces, torques


def _reference_distance_descriptors(solute, solvent, sites, neighbors):
    result = np.empty((len(solvent), len(sites) * neighbors))
    for frame_index, solvent_frame in enumerate(solvent):
        central = solvent_frame[:, 0, :]
        blocks = []
        for site in sites:
            distance = np.linalg.norm(central - solute[site], axis=1)
            nearest = np.partition(distance, neighbors - 1)[:neighbors]
            blocks.append(np.sort(nearest))
        result[frame_index] = np.concatenate(blocks)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=512)
    parser.add_argument("--waters", type=int, default=128)
    parser.add_argument("--bodies", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rng = np.random.default_rng(20260726)
    solute = rng.normal(0.0, 1.2, size=(12, 3))
    solvent = rng.normal(
        0.0,
        4.0,
        size=(args.frames, args.waters, 3, 3),
    )
    solvent[:, :, 1:, :] = (
        solvent[:, :, :1, :]
        + rng.normal(0.0, 0.6, size=(args.frames, args.waters, 2, 3))
    )
    descriptor_sites = (0, 2, 4, 6)
    descriptor_callback = lambda: solute_solvent_distance_descriptors(
        solute,
        solvent,
        solute_sites=descriptor_sites,
        neighbors_per_site=8,
    )
    reference_descriptor_callback = lambda: _reference_distance_descriptors(
        solute,
        solvent,
        descriptor_sites,
        8,
    )
    hbond_callback = lambda: solute_solvent_hydrogen_bond_membership(
        solute,
        solvent,
        solute_acceptor_sites=(0, 2, 4),
        solute_donor_pairs=((5, 6), (7, 8)),
    )

    body = np.asarray(
        ((0.0, 0.0, 0.1), (1.1, 0.0, -0.3), (-0.4, 0.9, -0.3))
    )
    quaternions = rng.normal(size=(args.bodies, 4))
    quaternions /= np.linalg.norm(quaternions, axis=1)[:, None]
    state = SimpleNamespace(
        centers_bohr=np.zeros((args.bodies, 3)),
        quaternions=quaternions,
        topology=SimpleNamespace(
            body_coordinates_bohr=tuple(body.copy() for _ in range(args.bodies))
        ),
    )
    gradient = rng.normal(size=(3 * args.bodies, 3))
    reference_force = _reference_body_force(state, gradient)
    vector_force = _body_forces_and_torques(state, gradient)
    maximum_force_error = max(
        float(np.max(np.abs(left - right)))
        for left, right in zip(reference_force, vector_force, strict=True)
    )
    reference_seconds = _timed(
        lambda: _reference_body_force(state, gradient),
        args.repeats,
    )
    vector_seconds = _timed(
        lambda: _body_forces_and_torques(state, gradient),
        args.repeats,
    )
    descriptor = descriptor_callback()
    reference_descriptor = reference_descriptor_callback()
    descriptor_seconds = _timed(descriptor_callback, args.repeats)
    reference_descriptor_seconds = _timed(
        reference_descriptor_callback,
        args.repeats,
    )
    print(
        json.dumps(
            {
                "schema": "matrix.sampling-analysis-benchmark.v1",
                "frames": args.frames,
                "waters": args.waters,
                "rigid_bodies": args.bodies,
                "cyther_descriptor_seconds": descriptor_seconds,
                "cyther_descriptor_reference_seconds": (
                    reference_descriptor_seconds
                ),
                "cyther_descriptor_speedup": (
                    reference_descriptor_seconds / descriptor_seconds
                ),
                "cyther_descriptor_maximum_absolute_error": float(
                    np.max(np.abs(descriptor - reference_descriptor))
                ),
                "cyther_hbond_seconds": _timed(
                    hbond_callback,
                    args.repeats,
                ),
                "mifune_body_force_seconds": vector_seconds,
                "mifune_reference_seconds": reference_seconds,
                "mifune_speedup": reference_seconds / vector_seconds,
                "mifune_maximum_absolute_error": maximum_force_error,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
