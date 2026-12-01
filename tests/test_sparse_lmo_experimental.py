"""Local Lewis seed and sparse orbital rotations, without a global eigensolve."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2.locality import LocalityPolicy, LocalizedOrbitalDomains
from matrix_gfn2.localized_solver import SparseSymmetricMatrix
from matrix_gfn2.sparse_lmo import (
    build_sparse_lewis_orbital_seed,
    oracle_carbonyl_pi_bonds,
    sparse_local_orbital_sweep,
    sparse_projector_from_local_orbitals,
)
from matrix_oracle import perceive_orbital_regions


def test_glycine_lewis_seed_is_local_orthogonal_and_has_exact_occupation():
    geometry = Path(__file__).parents[1] / (
        "benchmarks/matrix_gfn2_tblite_scaling/"
        "occupied_subspace_glycine8_geometry_20261001.json"
    )
    record = json.loads(geometry.read_text())
    xyz = np.asarray(record["coordinates_angstrom"], dtype=float)
    calculator = GFN2Calculator(record["symbols"], density_solver="sparse-sp2")
    model = calculator._model_sparse(
        xyz * ANGSTROM_TO_BOHR,
        locality_policy=LocalityPolicy(interaction_cutoff_bohr=30.0),
    )
    orthogonal_core, _ = model.orthogonalizer.congruence(
        model.core, model.domains, threshold=0.0,
    )
    plan = perceive_orbital_regions(xyz, calculator._atomic_number_array)
    electrons = int(sum(model.partition.reference_population))
    seed = build_sparse_lewis_orbital_seed(
        xyz, model.basis.spherical_atom, model.basis.spherical_shell,
        plan.bonds, orthogonal_core, electrons // 2,
        site_charges=plan.electronegativity_charges,
        atomic_numbers=calculator.atomic_numbers,
        pi_bonds=oracle_carbonyl_pi_bonds(plan, calculator.atomic_numbers),
    )
    assert seed.occupied == electrons // 2
    assert seed.fill_fraction < 0.1
    assert seed.orthogonality_error() < 1.0e-10
    projector, discarded = sparse_projector_from_local_orbitals(
        seed.coefficients, seed.occupied, model.domains,
    )
    assert discarded < 1.0e-10
    assert abs(np.trace(projector.to_dense()) - seed.occupied) < 1.0e-10


def test_local_orbital_rotation_lowers_fixed_fock_energy():
    fock = SparseSymmetricMatrix(
        4,
        np.asarray([0, 1, 2, 2, 3], dtype=np.int32),
        np.asarray([0, 1, 0, 2, 3], dtype=np.int32),
        np.asarray([-1.0, -0.8, 0.08, 0.3, 0.5]),
    )
    result = sparse_local_orbital_sweep(
        sparse.identity(4, format="csc"), fock, 2,
        coefficient_threshold=0.0,
    )
    assert result.selected_pairs == 1
    assert result.energy_after < result.energy_before
    assert result.maximum_residual_after < result.maximum_residual_before
    assert result.orthogonality_error < 1.0e-12


def test_local_projector_rejects_occupied_tail_outside_domain():
    angle = 0.1
    orbitals = sparse.csc_matrix(np.asarray([
        [np.cos(angle), 0.0, 0.0, -np.sin(angle)],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [np.sin(angle), 0.0, 0.0, np.cos(angle)],
    ]))
    domains = LocalizedOrbitalDomains(
        tuple((atom,) for atom in range(4)),
        tuple(range(4)),
        tuple((orbital, orbital) for orbital in range(4)),
    )
    with pytest.raises(ValueError, match="truncation budget"):
        sparse_projector_from_local_orbitals(orbitals, 1, domains)
