from __future__ import annotations

import numpy as np

from matrix_oracle import perceive_orbital_regions


def _water_lattice(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-density, disconnected H2O units for a topology scaling check."""
    side = int(np.ceil(count ** (1.0 / 3.0)))
    coordinates = np.empty((3 * count, 3), dtype=float)
    numbers = np.empty(3 * count, dtype=int)
    for water in range(count):
        ix = water % side
        iy = (water // side) % side
        iz = water // (side * side)
        origin = np.asarray((ix, iy, iz), dtype=float) * 5.0
        offset = 3 * water
        coordinates[offset] = origin
        coordinates[offset + 1] = origin + (0.96, 0.0, 0.0)
        coordinates[offset + 2] = origin + (-0.24, 0.93, 0.0)
        numbers[offset : offset + 3] = (8, 1, 1)
    return coordinates, numbers


def _graphene_patch(side: int) -> tuple[np.ndarray, np.ndarray]:
    a1 = np.asarray((2.46, 0.0, 0.0))
    a2 = np.asarray((1.23, 2.13, 0.0))
    basis = np.asarray((0.71, 1.23, 0.0))
    coordinates = []
    for i in range(side):
        for j in range(side):
            origin = i * a1 + j * a2
            coordinates.extend((origin, origin + basis))
    return np.asarray(coordinates), np.full(2 * side * side, 6, dtype=int)


def test_large_oracle_region_perception_uses_spatially_bounded_supports():
    small_xyz, small_z = _water_lattice(128)
    large_xyz, large_z = _water_lattice(1024)

    small = perceive_orbital_regions(small_xyz, small_z)
    large = perceive_orbital_regions(large_xyz, large_z)

    assert small.topology_backend == "spatial-regions-cpu"
    assert large.topology_backend == "spatial-regions-cpu"
    assert len(small.bonds) == 2 * 128
    assert len(large.bonds) == 2 * 1024
    assert len(small.regions) == 6 * 128
    assert len(large.regions) == 6 * 1024
    # Eight times as many atoms must not materialize the all-pairs N^2 set.
    assert large.topology_candidate_pairs <= 12 * small.topology_candidate_pairs
    assert large.topology_candidate_pairs < len(large.atomic_numbers) ** 2 // 100


def test_large_covalent_oracle_region_perception_keeps_cycle_support_sparse():
    small_xyz, small_z = _graphene_patch(20)
    large_xyz, large_z = _graphene_patch(40)

    small = perceive_orbital_regions(small_xyz, small_z)
    large = perceive_orbital_regions(large_xyz, large_z)

    assert small.topology_backend == "spatial-regions-cpu"
    assert large.topology_backend == "spatial-regions-cpu"
    assert len(large.bonds) > 4 * len(small.bonds)
    assert len(large.regions) <= 5 * len(small.regions)
    assert large.topology_candidate_pairs <= 5 * small.topology_candidate_pairs
