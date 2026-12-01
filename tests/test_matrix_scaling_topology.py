from __future__ import annotations

import numpy as np
import pytest

from matrix_zaff.nonbonded import (
    build_nonbonded_neighbor_list,
    electrostatic_energy_gradient,
    electrostatic_hessian_vector_product,
)
from matrix_chem import nonbonded_cartesian_hessian_components
from matrix_oracle import perceive_rings


class _Graph:
    def __init__(self, natoms: int, edges: list[tuple[int, int]]):
        self.natoms = natoms
        self.Z = [6] * natoms
        self.bonds = list(edges)
        self.adjacency = [set() for _ in range(natoms)]
        for left, right in edges:
            self.adjacency[left].add(right)
            self.adjacency[right].add(left)

    def neighbors(self, atom: int):
        return self.adjacency[atom]


def test_oracle_perceives_an_unlimited_128_member_macrocycle():
    count = 128
    graph = _Graph(count, [(atom, (atom + 1) % count) for atom in range(count)])
    result = perceive_rings(graph)
    assert result.rings == (tuple(range(count)),)
    assert result.diagnostics["algorithm"] == "HORTON_UNWEIGHTED_MCB"
    assert result.diagnostics["complete"]
    assert result.diagnostics["maximum_selected_size"] == count


def test_oracle_horton_basis_is_complete_for_cube():
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    result = perceive_rings(_Graph(8, edges))
    assert result.diagnostics["cycle_rank"] == 5
    assert result.diagnostics["selected_cycle_count"] == 5
    assert result.diagnostics["complete"]
    assert {len(ring) for ring in result.rings} == {4}


def test_oracle_reports_an_explicit_ring_size_truncation():
    count = 18
    graph = _Graph(count, [(atom, (atom + 1) % count) for atom in range(count)])
    result = perceive_rings(graph, maximum_size=16)
    assert result.rings == ()
    assert not result.diagnostics["complete"]
    assert result.diagnostics["cycle_rank"] == 1


def test_architect_electrostatic_hessian_vector_matches_dense_reference():
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.4, 0.1, 0.0], [2.7, -0.2, 0.3], [0.2, 2.1, -0.4]]
    )
    charges = np.asarray([0.35, -0.42, 0.18, -0.11])
    bonds = ((1, 2), (2, 3))
    direction = np.asarray(
        [[0.1, -0.2, 0.3], [-0.4, 0.2, 0.1], [0.2, 0.5, -0.1], [-0.2, 0.1, 0.4]]
    )
    dense = nonbonded_cartesian_hessian_components(
        coordinates,
        np.asarray([6, 6, 8, 1]),
        bonds,
        charges=charges,
        electrostatic=True,
        topology_scaling="discrete_graph",
        one_four_scale=0.5,
    ).electrostatic
    product = electrostatic_hessian_vector_product(
        coordinates,
        charges,
        direction,
        bonds,
        electrostatic_model="topology_scaled_point_charges",
        backend="direct",
        one_four_scale=0.5,
    )
    assert np.allclose(product, dense @ direction.reshape(-1), atol=2.0e-13)


def test_architect_direct_field_and_region_neighbor_list():
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.1, 0.0, 0.0], [4.9, 0.0, 0.0]]
    )
    result = electrostatic_energy_gradient(
        coordinates,
        np.asarray([0.2, -0.3, 0.4, -0.1]),
        atomic_numbers=np.asarray([6, 1, 8, 1]),
        backend="direct",
    )
    assert result.backend.startswith("DIRECT")
    assert np.isfinite(result.energy_hartree)
    assert np.all(np.isfinite(result.gradient_hartree_per_bohr))
    assert build_nonbonded_neighbor_list(coordinates, cutoff_bohr=1.2) == ((0, 1), (2, 3))


def test_zaff_large_mm_policy_activates_neighbor_lists_and_fmm(monkeypatch):
    import matrix_zaff.nonbonded as nonbonded

    monkeypatch.setattr(nonbonded, "_fmm_available", lambda: True)
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [5.0, 0.0, 0.0], [5.7, 0.0, 0.0]]
    )

    policy = nonbonded.select_mm_runtime_policy(
        coordinates,
        cutoff_angstrom=1.0,
        neighbor_list_minimum_atoms=4,
        fmm_minimum_atoms=4,
        fmm_precision=1.0e-9,
    )

    assert policy.short_range_backend == "spatial_neighbor_list"
    assert policy.electrostatic_backend == "fmm"
    assert policy.neighbor_pair_count == 2


def test_linear_scaling_policy_refuses_large_direct_fallback(monkeypatch):
    import matrix_zaff.nonbonded as nonbonded

    monkeypatch.setattr(nonbonded, "_fmm_available", lambda: False)
    coordinates = np.zeros((8, 3))
    with pytest.raises(RuntimeError, match="refusing the quadratic direct fallback"):
        nonbonded.select_mm_runtime_policy(
            coordinates,
            fmm_minimum_atoms=8,
            materialize_neighbor_pairs=False,
            require_linear_scaling=True,
        )

    bounded = nonbonded.select_mm_runtime_policy(
        coordinates[:-1],
        fmm_minimum_atoms=8,
        materialize_neighbor_pairs=False,
        require_linear_scaling=True,
    )
    assert bounded.electrostatic_backend == "direct"
    assert bounded.linear_scaling_certified


def test_architect_gaussian_all_pair_hessian_vector_matches_dense_reference():
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.4, 0.1, 0.0], [2.7, -0.2, 0.3], [0.2, 2.1, -0.4]]
    )
    atomic_numbers = np.asarray([6, 6, 8, 1])
    charges = np.asarray([0.35, -0.42, 0.18, -0.11])
    direction = np.asarray(
        [[0.1, -0.2, 0.3], [-0.4, 0.2, 0.1], [0.2, 0.5, -0.1], [-0.2, 0.1, 0.4]]
    )
    dense = nonbonded_cartesian_hessian_components(
        coordinates,
        atomic_numbers,
        (),
        charges=charges,
        electrostatic=True,
        uff_vdw=False,
        electrostatic_model="gaussian_erf_all_pairs",
    ).electrostatic
    product = electrostatic_hessian_vector_product(
        coordinates,
        charges,
        direction,
        atomic_numbers=atomic_numbers,
        backend="direct",
    )
    assert np.allclose(product, dense @ direction.reshape(-1), atol=2.0e-13)


def test_architect_fmm_field_and_hessian_vector_match_direct_reference():
    pytest.importorskip("fmm3dpy")
    rng = np.random.default_rng(1927)
    coordinates = rng.normal(size=(24, 3)) * 4.0
    charges = rng.normal(size=24)
    charges -= np.mean(charges)
    direction = rng.normal(size=(24, 3))
    atomic_numbers = np.asarray(([1, 6, 7, 8] * 6), dtype=int)

    direct = electrostatic_energy_gradient(
        coordinates,
        charges,
        atomic_numbers=atomic_numbers,
        backend="direct",
    )
    accelerated = electrostatic_energy_gradient(
        coordinates,
        charges,
        atomic_numbers=atomic_numbers,
        backend="fmm",
        fmm_precision=1.0e-12,
    )
    assert accelerated.backend.startswith("FMM")
    assert accelerated.energy_hartree == pytest.approx(
        direct.energy_hartree,
        abs=2.0e-12,
    )
    assert np.allclose(
        accelerated.gradient_hartree_per_bohr,
        direct.gradient_hartree_per_bohr,
        atol=2.0e-12,
    )

    direct_product = electrostatic_hessian_vector_product(
        coordinates,
        charges,
        direction,
        atomic_numbers=atomic_numbers,
        backend="direct",
    )
    accelerated_product = electrostatic_hessian_vector_product(
        coordinates,
        charges,
        direction,
        atomic_numbers=atomic_numbers,
        backend="fmm",
        fmm_precision=1.0e-12,
    )
    assert np.allclose(accelerated_product, direct_product, atol=2.0e-12)
