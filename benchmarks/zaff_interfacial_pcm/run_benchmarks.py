"""Reproducible correctness and scaling audit for planar interfacial PCM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np

from matrix_zaff import InterfacialPCMReactionField, PlanarDielectricInterface


def _timed(callable_, repeats: int) -> tuple[float, object]:
    best = float("inf")
    result = None
    for _ in range(int(repeats)):
        start = time.perf_counter()
        candidate = callable_()
        best = min(best, time.perf_counter() - start)
        result = candidate
    return best, result


def _system(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    coordinates = np.empty((int(count), 3), dtype=float)
    coordinates[:, :2] = rng.normal(scale=8.0, size=(int(count), 2))
    coordinates[:, 2] = rng.uniform(1.5, 8.0, size=int(count))
    charges = rng.normal(scale=0.35, size=int(count))
    charges -= np.mean(charges)
    return coordinates, charges


def run(counts: tuple[int, ...], repeats: int, seed: int) -> dict[str, object]:
    field = InterfacialPCMReactionField(
        PlanarDielectricInterface(
            origin_bohr=np.zeros(3),
            normal=np.asarray((0.0, 0.0, 1.0)),
            substrate_dielectric=12.0,
            exclusion_gap_bohr=1.0,
        ),
        gaussian_widths_bohr=0.75,
    )
    records: list[dict[str, object]] = []
    for index, count in enumerate(counts):
        coordinates, charges = _system(count, seed + index)
        direct_seconds, direct = _timed(
            lambda: field.reaction_energy_gradient(
                coordinates, charges, backend="direct"
            ),
            repeats,
        )
        automatic_seconds, automatic = _timed(
            lambda: field.reaction_energy_gradient(
                coordinates, charges, backend="auto"
            ),
            repeats,
        )
        direct_energy, direct_gradient = direct
        automatic_energy, automatic_gradient = automatic
        direction = np.random.default_rng(seed + 1000 + index).normal(
            size=coordinates.shape
        )
        directions = np.random.default_rng(seed + 2000 + index).normal(
            size=(4, *coordinates.shape)
        )
        direct_hvp_seconds, direct_hvp = _timed(
            lambda: field.hessian_vector_product(
                coordinates, charges, direction, backend="direct"
            ),
            repeats,
        )
        spectral_hvp_seconds, spectral_hvp = _timed(
            lambda: field.hessian_vector_product(
                coordinates, charges, direction, backend="spectral"
            ),
            repeats,
        )
        sequential_hvps_seconds, sequential_hvps = _timed(
            lambda: np.stack(
                [
                    field.hessian_vector_product(
                        coordinates, charges, item, backend="spectral"
                    )
                    for item in directions
                ]
            ),
            repeats,
        )
        batched_hvps_seconds, batched_hvps = _timed(
            lambda: field.hessian_vector_products(
                coordinates, charges, directions, backend="spectral"
            ),
            repeats,
        )
        persistent = field.compile_persistent_operator(
            coordinates, backend="direct"
        )
        charge_vectors = np.random.default_rng(seed + 3000 + index).normal(
            scale=0.3, size=(4, count)
        )
        repeated_kernel_seconds, repeated_kernel = _timed(
            lambda: np.stack(
                [
                    field.kernel_product(
                        coordinates, vector, backend="direct"
                    )
                    for vector in charge_vectors
                ]
            ),
            repeats,
        )
        persistent_kernel_seconds, persistent_kernel = _timed(
            lambda: np.stack(
                [persistent.matrix_vector(vector) for vector in charge_vectors]
            ),
            repeats,
        )
        execution_telemetry = field.evaluate(
            coordinates, charges, backend="auto"
        ).telemetry
        _, batched_hvp_telemetry = field.hessian_vector_products_with_telemetry(
            coordinates, charges, directions, backend="spectral"
        )
        hierarchy_diagnostics = (
            persistent.hierarchy.diagnostics()
            if persistent.hierarchy is not None
            else None
        )
        hierarchical_kernel_diagnostics = (
            persistent.hierarchical_kernel.diagnostics()
            if persistent.hierarchical_kernel is not None
            else None
        )
        records.append(
            {
                "site_count": int(count),
                "direct_seconds": direct_seconds,
                "automatic_seconds": automatic_seconds,
                "energy_difference_hartree": float(
                    automatic_energy - direct_energy
                ),
                "gradient_max_abs_difference_hartree_per_bohr": float(
                    np.max(np.abs(automatic_gradient - direct_gradient))
                ),
                "direct_hvp_seconds": direct_hvp_seconds,
                "spectral_hvp_seconds": spectral_hvp_seconds,
                "hvp_max_abs_difference_hartree_per_bohr2": float(
                    np.max(np.abs(spectral_hvp - direct_hvp))
                ),
                "sequential_four_hvps_seconds": sequential_hvps_seconds,
                "batched_four_hvps_seconds": batched_hvps_seconds,
                "batched_hvp_max_abs_difference": float(
                    np.max(np.abs(batched_hvps - sequential_hvps))
                ),
                "repeated_four_kernel_products_seconds": repeated_kernel_seconds,
                "persistent_four_kernel_products_seconds": (
                    persistent_kernel_seconds
                ),
                "persistent_kernel_max_abs_difference": float(
                    np.max(np.abs(persistent_kernel - repeated_kernel))
                ),
                "persistent_backend": persistent.selected_backend,
                "persistent_hierarchy": hierarchy_diagnostics,
                "persistent_hmatrix": hierarchical_kernel_diagnostics,
                "execution_telemetry": dict(execution_telemetry),
                "batched_hvp_telemetry": dict(batched_hvp_telemetry),
                "operator_diagnostics": {
                    operation: field.spectral_diagnostics(
                        count,
                        backend="spectral",
                        operation=operation,
                    )
                    for operation in (
                        "energy_gradient",
                        "hvp",
                        "batched_hvp",
                        "charge_response",
                    )
                },
            }
        )

    coordinates, charges = _system(min(counts), seed + 991)
    rng = np.random.default_rng(seed + 992)
    direction = rng.normal(size=coordinates.shape)
    direction /= np.linalg.norm(direction)
    energy, gradient = field.reaction_energy_gradient(
        coordinates, charges, backend="direct"
    )
    del energy
    step = 2.0e-5
    plus_energy, plus_gradient = field.reaction_energy_gradient(
        coordinates + step * direction, charges, backend="direct"
    )
    minus_energy, minus_gradient = field.reaction_energy_gradient(
        coordinates - step * direction, charges, backend="direct"
    )
    analytic_hvp = field.hessian_vector_product(
        coordinates, charges, direction
    )
    geometries = coordinates[None, :, :] + np.random.default_rng(
        seed + 993
    ).normal(scale=0.01, size=(32, *coordinates.shape))
    independent_batch_seconds, independent_batch = _timed(
        lambda: np.asarray(
            [
                field.reaction_energy(geometry, charges, backend="direct")
                for geometry in geometries
            ]
        ),
        repeats,
    )
    vectorized_batch_seconds, vectorized_batch = _timed(
        lambda: field.reaction_batch_energies(
            geometries, charges, backend="direct"
        ),
        repeats,
    )
    return {
        "schema": "matrix.zaff.interfacial_pcm.benchmark.v4",
        "platform": {
            "python": platform.python_version(),
            "system": platform.platform(),
            "numpy": np.__version__,
        },
        "interface": {
            "explicit_dielectric": 1.0,
            "substrate_dielectric": 12.0,
            "exclusion_gap_bohr": 1.0,
        },
        "timings": records,
        "derivative_audit": {
            "site_count": int(len(coordinates)),
            "gradient_directional_error": float(
                abs(
                    np.dot(gradient.reshape(-1), direction.reshape(-1))
                    - (plus_energy - minus_energy) / (2.0 * step)
                )
            ),
            "hvp_max_abs_error": float(
                np.max(
                    np.abs(
                        analytic_hvp
                        - (plus_gradient - minus_gradient).reshape(-1)
                        / (2.0 * step)
                    )
                )
            ),
        },
        "geometry_batch": {
            "geometry_count": len(geometries),
            "independent_seconds": independent_batch_seconds,
            "vectorized_seconds": vectorized_batch_seconds,
            "max_abs_difference_hartree": float(
                np.max(np.abs(vectorized_batch - independent_batch))
            ),
        },
        "physical_diagnostics": field.physical_diagnostics(
            coordinates,
            strict=True,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/zaff_interfacial_pcm/results.json"),
    )
    parser.add_argument("--counts", type=int, nargs="+", default=(32, 128, 512))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=74219)
    args = parser.parse_args()
    payload = run(tuple(args.counts), args.repeats, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
