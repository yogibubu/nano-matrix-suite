#!/usr/bin/env python3
"""Profile ZAFF angle and torsion local-form execution layers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_chem import Primitive, eval_primitive, primitive_b_matrix  # noqa: E402
from matrix_zaff.bonded import (  # noqa: E402
    BondOrderDampedAnglePotential,
    BondOrderDampedTorsionPotential,
    BondOrderRadialFactor,
    UFFFourierTerm,
)
from matrix_zaff.seed_runtime import (  # noqa: E402
    _internal_term_hessian_vector_product,
)
from matrix_zaff.native_kernels import (  # noqa: E402
    local_valence_energy_gradient,
    local_valence_hessian_vector,
    native_zaff_build_info,
)


def _chain(atom_count: int) -> np.ndarray:
    index = np.arange(atom_count, dtype=float)
    return np.column_stack(
        (
            1.42 * index,
            0.42 * np.sin(1.7 * index),
            0.31 * np.cos(1.1 * index),
        )
    )


def _median(callback, repeats: int) -> float:
    callback()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        callback()
        samples.append(time.perf_counter() - start)
    return float(statistics.median(samples))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", type=int, default=384)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.atoms < 4:
        raise ValueError("--atoms must be at least four")

    xyz = _chain(args.atoms)
    angles = tuple(
        (
            (
                Primitive("bond", (index, index + 1)),
                Primitive("bond", (index + 1, index + 2)),
                Primitive("angle", (index, index + 1, index + 2)),
            ),
            BondOrderDampedAnglePotential(
                0.12,
                1.91,
                BondOrderRadialFactor(1.45, 1.52),
                BondOrderRadialFactor(1.45, 1.52),
            ),
        )
        for index in range(args.atoms - 2)
    )
    torsions = tuple(
        (
            (
                Primitive("bond", (index, index + 1)),
                Primitive("bond", (index + 1, index + 2)),
                Primitive("bond", (index + 2, index + 3)),
                Primitive("dihedral", (index, index + 1, index + 2, index + 3)),
            ),
            BondOrderDampedTorsionPotential(
                BondOrderRadialFactor(1.45, 1.52),
                BondOrderRadialFactor(1.45, 1.52),
                BondOrderRadialFactor(1.45, 1.52),
                (
                    UFFFourierTerm(0.0015, 1, 0.0),
                    UFFFourierTerm(0.0025, 3, np.pi),
                ),
            ),
        )
        for index in range(args.atoms - 3)
    )
    direction = np.linspace(-0.02, 0.02, xyz.size)
    angle_atoms = np.asarray(
        [primitives[-1].atoms for primitives, _potential in angles],
        dtype=np.intp,
    )
    angle_parameters = np.tile(
        np.asarray((0.12, 1.91, 1.45, 1.52, 1.45, 1.52)),
        (len(angles), 1),
    )
    torsion_atoms = np.asarray(
        [primitives[-1].atoms for primitives, _potential in torsions],
        dtype=np.intp,
    )
    torsion_parameters = np.tile(
        np.asarray((1.45, 1.52, 1.45, 1.52, 1.45, 1.52)),
        (len(torsions), 1),
    )
    term_offsets = 2 * np.arange(len(torsions) + 1, dtype=np.intp)
    terms = np.tile(
        np.asarray(((0.0015, 1.0, 0.0), (0.0025, 3.0, np.pi))),
        (len(torsions), 1),
    )
    native_arguments = (
        angle_atoms,
        angle_parameters,
        torsion_atoms,
        torsion_parameters,
        term_offsets,
        terms,
    )

    def angle_internal():
        return [
            potential.derivatives(*(eval_primitive(item, xyz) for item in primitives))
            for primitives, potential in angles
        ]

    def torsion_internal():
        return [
            potential.derivatives(*(eval_primitive(item, xyz) for item in primitives))
            for primitives, potential in torsions
        ]

    angle_values = angle_internal()
    torsion_values = torsion_internal()
    angle_primitives = tuple(
        primitive for primitives, _potential in angles for primitive in primitives
    )
    torsion_primitives = tuple(
        primitive for primitives, _potential in torsions for primitive in primitives
    )

    def angle_cartesian_gradient():
        gradients = np.concatenate([item.gradient for item in angle_values])
        return primitive_b_matrix(angle_primitives, xyz).T @ gradients

    def torsion_cartesian_gradient():
        gradients = np.concatenate([item.gradient for item in torsion_values])
        return primitive_b_matrix(torsion_primitives, xyz).T @ gradients

    def python_energy_gradient():
        angle_result = angle_internal()
        torsion_result = torsion_internal()
        gradients = np.concatenate(
            (
                *(item.gradient for item in angle_result),
                *(item.gradient for item in torsion_result),
            )
        )
        primitives = angle_primitives + torsion_primitives
        energy = sum(item.energy for item in angle_result + torsion_result)
        return energy, primitive_b_matrix(primitives, xyz).T @ gradients

    def angle_hessian_vector():
        product = np.zeros(xyz.size)
        for (primitives, _potential), internal in zip(
            angles, angle_values, strict=True
        ):
            product += _internal_term_hessian_vector_product(
                primitives,
                internal.gradient,
                internal.hessian,
                xyz,
                direction,
            )
        return product

    def torsion_hessian_vector():
        product = np.zeros(xyz.size)
        for (primitives, _potential), internal in zip(
            torsions, torsion_values, strict=True
        ):
            product += _internal_term_hessian_vector_product(
                primitives,
                internal.gradient,
                internal.hessian,
                xyz,
                direction,
            )
        return product

    def python_hessian_vector():
        return angle_hessian_vector() + torsion_hessian_vector()

    timings = {
        "angle_internal": _median(angle_internal, args.repeats),
        "angle_cartesian_gradient": _median(
            angle_cartesian_gradient, args.repeats
        ),
        "angle_hessian_vector": _median(angle_hessian_vector, args.repeats),
        "torsion_internal": _median(torsion_internal, args.repeats),
        "torsion_cartesian_gradient": _median(
            torsion_cartesian_gradient, args.repeats
        ),
        "torsion_hessian_vector": _median(
            torsion_hessian_vector, args.repeats
        ),
    }
    if native_zaff_build_info()["available"]:
        timings.update(
            {
                "python_combined_energy_gradient": _median(
                    python_energy_gradient, args.repeats
                ),
                "native_combined_energy_gradient": _median(
                    lambda: local_valence_energy_gradient(
                        xyz, *native_arguments
                    ),
                    args.repeats,
                ),
                "python_combined_hessian_vector": _median(
                    python_hessian_vector, args.repeats
                ),
                "native_combined_hessian_vector": _median(
                    lambda: local_valence_hessian_vector(
                        xyz,
                        *native_arguments,
                        direction.reshape(xyz.shape),
                    ),
                    args.repeats,
                ),
            }
        )
    print(
        json.dumps(
            {
                "schema": "matrix.zaff.local-term-profile.v1",
                "platform": platform.platform(),
                "python": platform.python_version(),
                "atoms": args.atoms,
                "angles": len(angles),
                "torsions": len(torsions),
                "seconds": timings,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
