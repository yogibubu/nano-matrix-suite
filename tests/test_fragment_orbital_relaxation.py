"""Fragment MO assembly and Fock-diagonalization-free relaxation."""

from types import SimpleNamespace

import numpy as np
from matrix_switch.rdkit_fallback import rdkit_reference_modules
from threadpoolctl import threadpool_limits

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.external_dense_scf import prepare_native_dense_scf_function
from matrix_gfn2.fragment_orbital_assembly import assemble_fragment_orbitals
from matrix_gfn2.hybrid_orbital_rotations import solve_block_local_orbital_rotations
from matrix_gfn2.persistent_orbital_support import SupportPolicy


def test_assemble_disjoint_fragment_mos_without_global_fock_diagonalization():
    states = tuple(SimpleNamespace(
        global_orbitals=rows,
        coefficients_on_real_atoms=np.eye(2),
        alpha_occupations=np.asarray((1.0, 0.0)),
        beta_occupations=np.asarray((1.0, 0.0)),
    ) for rows in ((0, 1), (2, 3)))
    assembled = assemble_fragment_orbitals(states, np.eye(4), 4)
    np.testing.assert_allclose(assembled.coefficients.T @ assembled.coefficients,
                               np.eye(4), atol=1.0e-12)
    np.testing.assert_allclose(assembled.density, np.diag((2.0, 0.0, 2.0, 0.0)))
    assert assembled.occupied == 2


def test_block_rotations_preserve_overlap_and_reach_global_stationarity():
    hamiltonian = np.asarray(((-1.0, 0.0, 0.08, 0.0),
                              (0.0, -0.8, 0.0, 0.04),
                              (0.08, 0.0, 0.6, 0.0),
                              (0.0, 0.04, 0.0, 0.9)))

    def callback(density):
        return hamiltonian, float(np.sum(density * hamiltonian))

    result = solve_block_local_orbital_rotations(
        np.eye(4), np.eye(4), np.asarray((0, 1, 1, 0)),
        np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))),
        2, callback, radii_angstrom=(0.0, 2.0),
        max_macro_iterations_per_radius=30,
    )
    assert result.converged
    assert result.energy < -3.6
    assert result.stage_allowed_pairs[0] < result.stage_allowed_pairs[1]
    assert result.unique_active_pairs <= result.accepted_pair_rotations
    np.testing.assert_allclose(result.coefficients.T @ result.coefficients,
                               np.eye(4), atol=1.0e-12)


def test_block_rotations_reuse_sparse_support_for_fock_projection():
    hamiltonian = np.asarray(((-1.0, 0.0, 0.08, 0.0),
                              (0.0, -0.8, 0.0, 0.04),
                              (0.08, 0.0, 0.6, 0.0),
                              (0.0, 0.04, 0.0, 0.9)))

    def callback(density):
        return hamiltonian, float(np.sum(density * hamiltonian))

    kwargs = dict(
        radii_angstrom=(0.0, 2.0), max_macro_iterations_per_radius=30,
    )
    arguments = (
        np.eye(4), np.eye(4), np.asarray((0, 1, 1, 0)),
        np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))), 2, callback,
    )
    dense = solve_block_local_orbital_rotations(*arguments, **kwargs)
    sparse = solve_block_local_orbital_rotations(
        *arguments, orbital_atoms=np.arange(4),
        support_policy=SupportPolicy(atom_population_threshold=1.0e-16),
        **kwargs,
    )
    assert sparse.sparse_fock_projections > 0
    np.testing.assert_allclose(sparse.energy, dense.energy, atol=1.0e-10)
    np.testing.assert_allclose(sparse.density, dense.density, atol=1.0e-9)


def test_disjoint_pair_rotations_update_density_without_global_rotation():
    hamiltonian = np.asarray(((-1.0, 0.0, 0.08, 0.0),
                              (0.0, -0.8, 0.0, 0.04),
                              (0.08, 0.0, 0.6, 0.0),
                              (0.0, 0.04, 0.0, 0.9)))

    def callback(density):
        return hamiltonian, float(np.sum(density * hamiltonian))

    result = solve_block_local_orbital_rotations(
        np.eye(4), np.eye(4), np.asarray((0, 1, 1, 0)),
        np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))),
        2, callback, radii_angstrom=(0.0, 2.0),
        max_macro_iterations_per_radius=40,
        rotation_scheme="disjoint-pairs",
    )
    assert result.converged
    np.testing.assert_allclose(result.coefficients.T @ result.coefficients,
                               np.eye(4), atol=1.0e-12)
    np.testing.assert_allclose(
        result.density,
        2.0 * result.coefficients[:, :2] @ result.coefficients[:, :2].T,
        atol=1.0e-12,
    )


def test_external_native_scf_matches_reference_fixed_density_fock():
    Chem, AllChem, _ = rdkit_reference_modules()
    molecule = Chem.AddHs(Chem.MolFromSmiles("NCC(=O)" * 4 + "O"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=17) == 0
    positions = np.asarray(molecule.GetConformer().GetPositions())
    symbols = tuple(atom.GetSymbol() for atom in molecule.GetAtoms())
    with threadpool_limits(limits=1):
        local = GFN2Calculator(symbols, scf_convergence_mode="tblite")
        _, overlap, _, _, callback = prepare_native_dense_scf_function(
            local, positions,
        )
        reference = GFN2Calculator(symbols, scf_convergence_mode="tblite")
        result = reference.evaluate(
            positions, compute_bond_orders=False, collect_telemetry=False,
        )
        assert result.converged
        local_fock, local_energy = callback(np.asarray(result.density))
        reference_fock, reference_energy = (
            reference._active_native_context.scf_state_fock(np.asarray(result.density))
        )
    assert local_fock.shape == overlap.shape
    np.testing.assert_allclose(local_fock, reference_fock, atol=1.0e-10)
    np.testing.assert_allclose(local_energy, reference_energy, atol=1.0e-10)
