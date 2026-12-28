from __future__ import annotations

from dataclasses import replace
from math import exp
from types import SimpleNamespace

import numpy as np
import pytest
import matrix_gfn2.purification as purification_module
from matrix_gfn2.multipole import (
    anisotropic_fock_directional_sparse,
    prepare_cumulative_multipole_operators,
)

from matrix_gfn2 import (
    AtomParameters,
    AnisotropicParameters,
    ContractedGaussian,
    D4AtomModel,
    D4Parameters,
    D4ReferenceState,
    DifferentiableGFN2Model,
    ELEMENT_SYMBOLS,
    GaussianPrimitive,
    GFN2Calculator,
    GFN2EnergyGradientResult,
    FMMShellInteraction,
    HierarchicalShellInteraction,
    LocalityPolicy,
    LocalizedRestart,
    IncrementalCongruenceTransform,
    MolecularBasis,
    OrbitalParameters,
    PurificationResult,
    SparseSymmetricMatrix,
    ShellPartition,
    VariationalGradientTerms,
    atomic_multipole_integrals,
    atomic_multipole_integral_derivatives,
    anisotropic_energy_and_moment_potentials,
    anisotropic_fock,
    anisotropic_fock_sparse,
    assemble_variational_gradient,
    assemble_variational_gradient_sparse,
    atm_three_body_energy,
    atm_three_body_energy_gradient_dense,
    atm_three_body_energy_gradient_sparse,
    atm_three_body_energy_sparse,
    atm_three_body_gradient,
    atm_three_body_gradient_sparse,
    build_localized_domains,
    build_molecular_basis,
    batched_d4_coordination,
    batched_gfn2_coordination,
    contracted_overlap_gradient,
    coordination_numbers,
    coordination_number_jacobian,
    coordination_response_hessian_vector_product_sparse,
    cumulative_atomic_multipoles,
    cumulative_atomic_multipoles_sparse,
    d4_fock,
    d4_fock_sparse,
    d4_two_body,
    d4_two_body_sparse,
    extended_hueckel_hamiltonian,
    extended_hueckel_hamiltonian_sparse,
    energy_weighted_density,
    energy_weighted_density_from_fock,
    energy_weighted_density_from_fock_sparse,
    electronic_entropy_energy,
    fermi_occupations,
    overlap_matrix,
    frozen_d4_two_body_gradient,
    frozen_d4_two_body_hessian_vector_product_sparse,
    frozen_d4_two_body_gradient_sparse,
    frozen_charge_scc_gradient,
    frozen_charge_scc_hessian_vector_product,
    geometry_fingerprint,
    local_natural_orbitals,
    load_gfn2_parameters,
    load_d4_reference_models,
    repulsion_energy,
    repulsion_gradient,
    repulsion_hessian_vector_product_sparse,
    implicit_fixed_point_vjp,
    assert_rigid_motion_invariance,
    shell_charges,
    shell_charges_sparse,
    solve_generalized_symmetric,
    solve_monopole_scc,
    spin_fermi_occupations,
    mixed_precision_square,
    newton_schulz_inverse_sqrt,
    prepare_d4_geometry_sparse,
    prepare_anisotropic_geometry_sparse,
    gfn2_coordination_sparse,
    d4_coordination_sparse,
    slater_to_gaussians,
    sp2_purify,
    sp2_purify_sparse,
    sparse_atomic_multipole_integrals,
    sparse_closed_shell_density,
    sparse_newton_schulz_inverse_sqrt,
    prepare_sparse_cumulative_multipole_operators,
    truncate_symmetric_matrix,
)


def _orbital(center, angular=(0, 0, 0), *, atom_index=0, exponent=1.0, shell="1s"):
    return ContractedGaussian(
        center_bohr=tuple(center),
        angular=angular,
        primitives=(GaussianPrimitive(exponent, 1.0),),
        atom_index=atom_index,
        shell=shell,
        slater_exponent=exponent,
    )


def test_scf_diis_history_keeps_current_and_best_older_residuals() -> None:
    from matrix_gfn2.calculator import _retain_best_diis_history

    focks: list[np.ndarray] = []
    errors: list[np.ndarray] = []
    for value in (3.0, 1.0, 2.0, 4.0):
        _retain_best_diis_history(
            focks,
            errors,
            np.asarray([[value]]),
            np.asarray([[value]]),
            maximum_size=3,
        )
    assert [float(item[0, 0]) for item in focks] == [1.0, 2.0, 4.0]
    assert [float(item[0]) for item in errors] == [1.0, 2.0, 4.0]


def test_scf_temperature_annealing_reaches_requested_model_temperature() -> None:
    from matrix_gfn2.calculator import _annealed_scf_temperature

    assert [
        _annealed_scf_temperature(300.0, cycle, 1.0e-4)
        for cycle in (1, 5, 9, 13)
    ] == [
        2000.0,
        1000.0,
        500.0,
        300.0,
    ]
    assert _annealed_scf_temperature(2500.0, 1, 1.0e-4) == 2500.0
    for target in (0.0, 300.0, 2500.0):
        for cycle in (1, 5, 9, 13, 30):
            assert _annealed_scf_temperature(target, cycle, 2.0e-2) == target


def test_resident_library_interface_matches_direct_calculator() -> None:
    from matrix_gfn2.interface import Calculator

    coordinates_angstrom = np.asarray(
        ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239987, 0.927297, 0.0))
    )
    positions_bohr = coordinates_angstrom / 0.529177210903
    library = Calculator("GFN2-xTB", np.asarray((8, 1, 1)), positions_bohr)
    library.set("accuracy", 0.001)
    first = library.singlepoint()
    displaced = positions_bohr.copy()
    displaced[1, 2] += 1.0e-5
    library.update(positions=displaced)
    restarted = library.singlepoint(first)
    direct = GFN2Calculator(
        ("O", "H", "H"), scf_energy_tolerance_hartree=1.0e-9,
        scf_mixer_tolerance=2.0e-8,
    ).evaluate(
        displaced * 0.529177210903
    )

    assert library.api_version == (1, 2)
    np.testing.assert_allclose(restarted.get("energy"), direct.energy_hartree, atol=1.0e-12)
    np.testing.assert_allclose(
        restarted.get("gradient"), direct.gradient_hartree_per_bohr, atol=2.0e-8
    )
    np.testing.assert_allclose(restarted.get("charges"), direct.charges_electron, atol=5.0e-8)


def test_extreme_native_kernel_matches_general_energy_gradient_path() -> None:
    from matrix_gfn2.interface import Calculator

    positions_bohr = np.asarray(
        ((0.0, 0.0, 0.0), (1.808846, 0.0, 0.0), (-0.4534, 1.7523, 0.0))
    )
    library = Calculator("GFN2-xTB", np.asarray((8, 1, 1)), positions_bohr)
    library.set("accuracy", 0.001)
    library.set("bond-orders", False)
    state = library.singlepoint()
    displaced = positions_bohr.copy()
    displaced[1, 2] += 1.0e-5
    library.update(positions=displaced)
    extreme = library.singlepoint(state)
    general_calculator = GFN2Calculator(
        ("O", "H", "H"), scf_energy_tolerance_hartree=1.0e-9,
        scf_mixer_tolerance=2.0e-8,
    )
    general_calculator._single_point(
        positions_bohr,
        compute_bond_orders=False,
        collect_telemetry=True,
    )
    general = general_calculator._single_point(
        displaced,
        compute_bond_orders=False,
        collect_telemetry=True,
    )

    np.testing.assert_allclose(extreme.get("energy"), general.energy_hartree, atol=1.0e-12)
    np.testing.assert_allclose(
        extreme.get("gradient"), general.gradient_hartree_per_bohr, atol=2.0e-10
    )
    np.testing.assert_allclose(
        extreme.get("charges"), general.charges_electron, atol=2.0e-10
    )


def test_resident_library_can_retain_a_valid_canonical_orbital_state() -> None:
    from matrix_gfn2.interface import Calculator

    positions_bohr = np.asarray(
        ((0.0, 0.0, 0.0), (1.808846, 0.0, 0.0), (-0.4534, 1.7523, 0.0))
    )
    library = Calculator("MATRIX-GFN2", (8, 1, 1), positions_bohr)
    library.set("retain-orbitals", True)
    state = library.singlepoint().get("orbital-state")

    assert state.model_id == "MATRIX-GFN2.v1"
    assert state.reference_kind == "restricted-closed-shell"
    assert state.electron_count == pytest.approx(
        state.alpha_electrons + state.beta_electrons
    )
    np.testing.assert_allclose(
        state.coefficients.T @ state.overlap @ state.coefficients,
        np.eye(state.nmo),
        atol=2.0e-7,
    )
    assert not state.coefficients.flags.writeable


def test_sf_tda_scientific_contract_is_frozen_and_resident() -> None:
    from matrix_gfn2 import load_sf_tda_contract
    from matrix_gfn2.sf_tda_contract import EXPECTED_SF_TDA_CONTRACT_SHA256

    contract = load_sf_tda_contract()
    assert contract.model_id == "SF-TDA-MATRIX-GFN2-R.v1"
    assert contract.sha256 == EXPECTED_SF_TDA_CONTRACT_SHA256
    assert contract.reference["kind"] == "restricted-open-shell"
    assert contract.production_dependencies["external_xtb"] is False
    assert contract.production_dependencies["external_stda"] is False


def _synthetic_open_shell_orbital_state():
    from matrix_gfn2 import GFN2OrbitalBasis, GFN2OrbitalState

    return GFN2OrbitalState(
        model_id="MATRIX-GFN2.v1",
        atomic_numbers=(2,),
        coordinates_bohr=((0.0, 0.0, 0.0),),
        overlap=np.eye(4),
        fock=np.diag((-0.8, -0.3, 0.1, 0.5)),
        coefficients=np.eye(4),
        orbital_energies_hartree=(-0.8, -0.3, 0.1, 0.5),
        alpha_occupations=(1.0, 1.0, 0.0, 0.0),
        beta_occupations=(1.0, 0.0, 0.0, 0.0),
        ao_atom=(0, 0, 0, 0),
        ao_shell=("1s", "2s", "2p", "3s"),
        basis=GFN2OrbitalBasis(
            cartesian_atom=(0, 0, 0, 0),
            cartesian_type=(1, 1, 2, 1),
            primitive_offsets=(0, 1, 2, 3, 4),
            primitive_exponents=(1.0, 0.8, 0.6, 0.4),
            primitive_coefficients=(1.0, 1.0, 1.0, 1.0),
            spherical_to_cartesian=np.eye(4),
        ),
        total_energy_hartree=-1.0,
        electron_count=3,
        charge=-1,
        multiplicity=2,
    )


def test_spin_flip_space_uses_alpha_occupied_to_beta_virtual_channel() -> None:
    from matrix_gfn2 import SpinFlipExcitationSpace

    space = SpinFlipExcitationSpace.from_orbital_state(
        _synthetic_open_shell_orbital_state()
    )
    np.testing.assert_array_equal(space.occupied_alpha, (0, 1))
    np.testing.assert_array_equal(space.virtual_beta, (1, 2, 3))
    assert space.shape == (2, 3)
    np.testing.assert_allclose(
        space.orbital_gaps_hartree,
        ((0.5, 0.9, 1.3), (0.0, 0.4, 0.8)),
    )


def test_matrix_free_sf_tda_davidson_matches_dense_reference() -> None:
    from matrix_gfn2 import (
        SpinFlipExcitationSpace,
        SpinFlipTDAOperator,
        davidson_sf_tda,
    )

    space = SpinFlipExcitationSpace.from_orbital_state(
        _synthetic_open_shell_orbital_state()
    )
    rng = np.random.default_rng(7103)
    coupling = rng.normal(scale=0.015, size=(space.size, space.size))
    coupling = 0.5 * (coupling + coupling.T)
    operator = SpinFlipTDAOperator(space, lambda vector: coupling @ vector)
    result = davidson_sf_tda(
        operator, roots=3, tolerance_hartree=1.0e-11, maximum_subspace=12
    )
    dense = np.diag(space.diagonal_hartree) + coupling
    reference, _ = np.linalg.eigh(dense)

    assert result.converged
    np.testing.assert_allclose(result.excitation_energies_hartree, reference[:3], atol=2.0e-11)
    assert np.max(result.residual_norms) < 1.0e-11


def test_matrix_free_sf_tda_can_use_diaglib_block_backend() -> None:
    from matrix_numerics import diaglib_available

    if not diaglib_available():
        pytest.skip("vendored DiagLib has not been built")
    from matrix_gfn2 import SpinFlipExcitationSpace, SpinFlipTDAOperator, davidson_sf_tda

    occupied, virtual = 20, 15
    gaps = np.linspace(0.05, 1.5, occupied * virtual).reshape(occupied, virtual)
    space = SpinFlipExcitationSpace(np.arange(occupied), np.arange(virtual), gaps)
    factors = np.random.default_rng(511).normal(size=(space.size, 5)) / np.sqrt(space.size)

    def block(vectors: np.ndarray) -> np.ndarray:
        return -0.02 * factors @ (factors.T @ vectors)

    operator = SpinFlipTDAOperator(
        space,
        lambda vector: block(vector[:, None])[:, 0],
        block_response_kernel=block,
    )
    result = davidson_sf_tda(
        operator,
        roots=3,
        tolerance_hartree=1.0e-10,
        maximum_subspace=28,
        backend="diaglib-davidson",
    )
    dense = np.diag(space.diagonal_hartree) - 0.02 * factors @ factors.T
    reference = np.linalg.eigvalsh(dense)[:3]

    assert result.converged
    assert result.solver_backend == "diaglib-davidson"
    np.testing.assert_allclose(result.excitation_energies_hartree, reference, atol=2.0e-11)


def test_atomic_transition_charge_response_is_symmetric_and_factorized() -> None:
    from matrix_gfn2 import AtomicTransitionChargeResponse, SpinFlipExcitationSpace

    state = _synthetic_open_shell_orbital_state()
    space = SpinFlipExcitationSpace.from_orbital_state(state)
    response = AtomicTransitionChargeResponse(
        state,
        space,
        np.asarray((0.5,)),
        hardness_scale=1.4,
        distance_exponent=1.3,
    )
    dense = response.materialize_for_validation()
    rng = np.random.default_rng(91)
    vector = rng.normal(size=space.size)

    np.testing.assert_allclose(dense, dense.T, atol=2.0e-14)
    np.testing.assert_allclose(response.apply(vector), dense @ vector, atol=2.0e-14)


def test_atomic_transition_charge_response_block_matches_scalar_actions() -> None:
    from matrix_gfn2 import AtomicTransitionChargeResponse, SpinFlipExcitationSpace

    state = _synthetic_open_shell_orbital_state()
    space = SpinFlipExcitationSpace.from_orbital_state(state)
    response = AtomicTransitionChargeResponse(
        state,
        space,
        np.asarray((0.5,)),
        hardness_scale=1.4,
        distance_exponent=1.3,
    )
    vectors = np.random.default_rng(17).normal(size=(space.size, 4))
    scalar = np.column_stack(
        [response.apply(vectors[:, column]) for column in range(vectors.shape[1])]
    )

    np.testing.assert_allclose(response.apply_block(vectors), scalar, atol=2.0e-14)


def test_resident_open_shell_state_enters_spin_flip_space_without_files() -> None:
    from matrix_gfn2 import GFN2Calculator, SpinFlipExcitationSpace

    result = GFN2Calculator(
        ("H",), multiplicity=2, temperature_kelvin=0.0
    ).evaluate(np.zeros((1, 3)), retain_orbitals=True)
    space = SpinFlipExcitationSpace.from_orbital_state(result.orbital_state)

    assert space.shape == (1, 1)
    assert result.orbital_state.reference_kind == "restricted-open-shell"


def test_grimme_xtb_spin_flip_profile_reproduces_published_code_parameters() -> None:
    from matrix_gfn2 import (
        AtomicTransitionChargeResponse,
        GRIMME_XTB_SF_STDA,
        SpinFlipExcitationSpace,
        grimme_stda_atomic_hardnesses,
    )

    state = _synthetic_open_shell_orbital_state()
    space = SpinFlipExcitationSpace.from_orbital_state(state)
    response = AtomicTransitionChargeResponse.grimme_xtb_spin_flip(state, space)
    hardness = grimme_stda_atomic_hardnesses()

    assert GRIMME_XTB_SF_STDA.exact_exchange_fraction == pytest.approx(0.36)
    assert GRIMME_XTB_SF_STDA.hardness_scale == pytest.approx(0.504)
    assert GRIMME_XTB_SF_STDA.distance_exponent == pytest.approx(3.0)
    assert hardness[0] == pytest.approx(0.472592880)
    assert hardness[-1] == pytest.approx(0.223701390)
    assert response.gamma_hartree[0, 0] == pytest.approx(0.504 * hardness[1])


def test_wfn_xtb_export_has_fortran_records_and_spin_channels(tmp_path) -> None:
    from matrix_gfn2 import GFN2Calculator, inspect_wfn_xtb, write_wfn_xtb

    state = GFN2Calculator(
        ("H",), multiplicity=2, temperature_kelvin=0.0
    ).evaluate(np.zeros((1, 3)), retain_orbitals=True).orbital_state
    destination = tmp_path / "wfn.xtb"
    written = write_wfn_xtb(destination, state)
    inspected = inspect_wfn_xtb(destination)

    assert written == inspected
    assert inspected.spin_channels == 2
    assert inspected.atoms == 1
    assert inspected.aos == state.basis.ncartesian
    assert inspected.orbitals_per_spin == state.nmo
    assert inspected.primitives == state.basis.nprimitives
    assert destination.stat().st_size > 0


def test_restricted_wfn_xtb_roundtrip_preserves_closed_shell_tda(tmp_path) -> None:
    from matrix_gfn2 import (
        GFN2Calculator,
        grimme_xtb_stda,
        read_wfn_xtb,
        write_wfn_xtb,
    )

    coordinates = np.asarray(
        (
            (0.0000002, 0.0000003, -0.0000000),
            (-0.5889081, 0.9004925, -0.1876176),
            (-0.4808989, -0.8558214, -0.4787531),
            (0.0657480, -0.1743516, 1.0761868),
            (1.0040588, 0.1296801, -0.4098161),
        )
    )
    state = GFN2Calculator(
        ("C", "H", "H", "H", "H"), temperature_kelvin=0.0
    ).evaluate(coordinates, retain_orbitals=True).orbital_state
    destination = tmp_path / "wfn.xtb"
    write_wfn_xtb(destination, state)
    restored = read_wfn_xtb(destination, model_id=state.model_id)
    original = grimme_xtb_stda(state, roots=3, spectral_range_ev=20.0)
    roundtrip = grimme_xtb_stda(restored, roots=3, spectral_range_ev=20.0)

    assert not roundtrip.absolute_grimme_reference_compatible
    np.testing.assert_allclose(restored.overlap, state.overlap, atol=3.0e-13, rtol=0.0)
    np.testing.assert_allclose(
        roundtrip.excitation_energies_hartree,
        original.excitation_energies_hartree,
        atol=2.0e-11,
        rtol=0.0,
    )


def test_resident_grimme_spin_flip_kernel_matches_stda_ch3_roots() -> None:
    from matrix_gfn2 import GFN2Calculator, grimme_xtb_sf_tda

    radius = 1.079
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (radius, 0.0, 0.0),
            (-0.5 * radius, 0.866025403784 * radius, 0.0),
            (-0.5 * radius, -0.866025403784 * radius, 0.0),
        )
    )
    state = GFN2Calculator(
        ("C", "H", "H", "H"), multiplicity=2, temperature_kelvin=0.0
    ).evaluate(coordinates, retain_orbitals=True).orbital_state
    result = grimme_xtb_sf_tda(
        state,
        roots=4,
        tolerance_hartree=1.0e-11,
        maximum_subspace=20,
    )

    assert result.converged
    np.testing.assert_allclose(
        result.excitation_energies_hartree * 27.211386245988,
        (-5.78690609, -2.02407950, -2.02407950, 0.60011644),
        atol=2.0e-7,
    )
    assert len(result.transition_properties) == 4
    assert all(item.delta_ms == -1.0 for item in result.transition_properties)
    assert all(not item.electric_dipole_allowed for item in result.transition_properties)
    assert all(item.oscillator_strength == 0.0 for item in result.transition_properties)


def test_grimme_configuration_selection_reproduces_primary_pt2_algorithm() -> None:
    from matrix_gfn2 import (
        SFTDASelectionPolicy,
        SpinFlipExcitationSpace,
        select_grimme_spin_flip_configurations,
    )

    space = SpinFlipExcitationSpace(
        occupied_alpha=np.asarray((0,)),
        virtual_beta=np.asarray((1, 2, 3)),
        orbital_gaps_hartree=np.asarray(((0.10, 0.30, 0.40),)),
    )
    coupling = np.asarray(
        (
            (-0.01, -0.02, -0.001),
            (-0.02, -0.01, 0.0),
            (-0.001, 0.0, -0.01),
        )
    )

    class Response:
        def __init__(self):
            self.space = space
            self.diagonal_hartree = np.diag(coupling)

        def apply(self, vector):
            return coupling @ vector

    policy = SFTDASelectionPolicy(
        spectral_range_ev=0.20 * 27.211386245988,
        perturbative_threshold_hartree=1.0e-3,
    )
    selected = select_grimme_spin_flip_configurations(space, Response(), policy)

    np.testing.assert_array_equal(selected.parent_indices, (0, 1))
    assert selected.primary_count == 1
    assert selected.perturbative_count == 1
    expected_pt2 = 0.001**2 / ((0.40 - 0.01) - (0.10 - 0.01) + 1.0e-10)
    assert selected.diagonal_hartree[0] == pytest.approx(0.09 - expected_pt2)
    assert selected.diagonal_hartree[1] == pytest.approx(0.29)


def test_spin_flip_properties_supply_apoc_ready_transition_density_and_ntos() -> None:
    from matrix_gfn2 import SpinFlipExcitationSpace, spin_flip_transition_properties

    state = _synthetic_open_shell_orbital_state()
    space = SpinFlipExcitationSpace.from_orbital_state(state)
    amplitude = np.zeros(space.size)
    amplitude[1] = 0.6
    amplitude[4] = 0.8
    properties = spin_flip_transition_properties(state, space, amplitude)[0]

    assert properties.transition_density_ao.shape == (state.nao, state.nao)
    assert properties.difference_density_ao.shape == (state.nao, state.nao)
    assert properties.nto_singular_values[0] > 0.0
    assert properties.participation_ratio == pytest.approx(1.0 / (0.6**4 + 0.8**4))
    assert properties.dominant_configurations[0][2] == pytest.approx(0.8)
    assert properties.oscillator_strength == 0.0


def test_frozen_orbital_sf_tda_gradient_matches_fixed_contract_finite_difference() -> None:
    from matrix_gfn2 import (
        AtomicTransitionChargeResponse,
        FrozenOrbitalDerivativeInputs,
        GFN2Calculator,
        SFTDASelectionPolicy,
        SpinFlipExcitationSpace,
        frozen_orbital_selected_matrix,
        frozen_orbital_sf_tda_gradient,
        grimme_xtb_sf_tda,
        select_grimme_spin_flip_configurations,
    )

    radius = 1.079
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (radius, 0.0, 0.0),
            (-0.5 * radius, 0.866025403784 * radius, 0.0),
            (-0.5 * radius, -0.866025403784 * radius, 0.0),
        )
    )
    state = GFN2Calculator(
        ("C", "H", "H", "H"), multiplicity=2, temperature_kelvin=0.0
    ).evaluate(coordinates, retain_orbitals=True).orbital_state
    policy = SFTDASelectionPolicy()
    parent = SpinFlipExcitationSpace.from_grimme_window(state, policy)
    response = AtomicTransitionChargeResponse.grimme_xtb_spin_flip(state, parent)
    selected = select_grimme_spin_flip_configurations(parent, response, policy)
    result = grimme_xtb_sf_tda(
        state, roots=selected.size, tolerance_hartree=1.0e-12, maximum_subspace=20
    )

    rng = np.random.default_rng(6209)
    overlap_direction = rng.normal(scale=2.0e-3, size=(state.nao, state.nao))
    overlap_direction = 0.5 * (overlap_direction + overlap_direction.T)
    fock_direction = rng.normal(scale=3.0e-3, size=(state.nao, state.nao))
    fock_direction = 0.5 * (fock_direction + fock_direction.T)
    ds = np.zeros((len(state.atomic_numbers), 3, state.nao, state.nao))
    df = np.zeros_like(ds)
    ds[0, 0] = overlap_direction
    df[0, 0] = fock_direction
    analytic = frozen_orbital_sf_tda_gradient(
        state,
        result,
        FrozenOrbitalDerivativeInputs(ds, df),
        selection_policy=policy,
    )

    step = 2.0e-5
    coordinate_direction = np.zeros_like(state.coordinates_bohr)
    coordinate_direction[0, 0] = 1.0
    matrices = []
    for sign in (-1.0, 1.0):
        matrices.append(
            frozen_orbital_selected_matrix(
                state,
                selected,
                policy,
                coordinates_bohr=state.coordinates_bohr + sign * step * coordinate_direction,
                overlap=state.overlap + sign * step * overlap_direction,
                fock=state.fock + sign * step * fock_direction,
            )
        )
    finite_difference_matrix = (matrices[1] - matrices[0]) / (2.0 * step)
    np.testing.assert_allclose(
        analytic.matrix_derivative_hartree_per_bohr[0, 0],
        finite_difference_matrix,
        atol=2.0e-9,
        rtol=2.0e-8,
    )
    finite_difference_roots = (
        np.linalg.eigvalsh(matrices[1]) - np.linalg.eigvalsh(matrices[0])
    ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic.root_gradients_hartree_per_bohr[[0, 3, 4], 0, 0],
        finite_difference_roots[[0, 3, 4]],
        atol=3.0e-8,
        rtol=3.0e-7,
    )


def test_explicit_sf_tda_kernel_gradient_is_translationally_invariant() -> None:
    from matrix_gfn2 import (
        FrozenOrbitalDerivativeInputs,
        GFN2Calculator,
        frozen_orbital_sf_tda_gradient,
        grimme_xtb_sf_tda,
    )

    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.9697, 0.0, 0.0)))
    state = GFN2Calculator(
        ("O", "H"), multiplicity=2, temperature_kelvin=0.0
    ).evaluate(coordinates, retain_orbitals=True).orbital_state
    result = grimme_xtb_sf_tda(state, roots=4, tolerance_hartree=1.0e-12)
    zeros = np.zeros((2, 3, state.nao, state.nao))
    gradient = frozen_orbital_sf_tda_gradient(
        state, result, FrozenOrbitalDerivativeInputs(zeros, zeros)
    )

    np.testing.assert_allclose(
        np.sum(gradient.root_gradients_hartree_per_bohr, axis=1),
        0.0,
        atol=2.0e-13,
    )


def test_coupled_orbital_response_matches_generalized_eigenvector_derivative() -> None:
    from matrix_gfn2 import CoupledOrbitalDerivativeInputs, solve_coupled_orbital_response

    state = _synthetic_open_shell_orbital_state()
    rng = np.random.default_rng(881)
    ds_direction = rng.normal(scale=0.02, size=(state.nao, state.nao))
    ds_direction = 0.5 * (ds_direction + ds_direction.T)
    df_direction = rng.normal(scale=0.03, size=(state.nao, state.nao))
    df_direction = 0.5 * (df_direction + df_direction.T)
    ds = np.zeros((1, 3, state.nao, state.nao))
    df = np.zeros_like(ds)
    ds[0, 0] = ds_direction
    df[0, 0] = df_direction
    zero_kernel = lambda density: np.zeros_like(density)
    response = solve_coupled_orbital_response(
        state, CoupledOrbitalDerivativeInputs(ds, df, zero_kernel)
    )

    def generalized_vectors(sign: float, step: float) -> tuple[np.ndarray, np.ndarray]:
        overlap = state.overlap + sign * step * ds_direction
        fock = state.fock + sign * step * df_direction
        values, vectors = np.linalg.eigh(overlap)
        inverse_root = (vectors * (1.0 / np.sqrt(values))) @ vectors.T
        energies, orthogonal = np.linalg.eigh(inverse_root @ fock @ inverse_root)
        coefficients = inverse_root @ orthogonal
        phases = np.sign(np.diag(state.coefficients.T @ overlap @ coefficients))
        phases[phases == 0.0] = 1.0
        return energies, coefficients * phases

    step = 1.0e-5
    energies_minus, coefficients_minus = generalized_vectors(-1.0, step)
    energies_plus, coefficients_plus = generalized_vectors(1.0, step)
    np.testing.assert_allclose(
        response.coefficient_derivative[0, 0],
        (coefficients_plus - coefficients_minus) / (2.0 * step),
        atol=2.0e-8,
        rtol=2.0e-7,
    )
    np.testing.assert_allclose(
        response.orbital_energy_derivative[0, 0],
        (energies_plus - energies_minus) / (2.0 * step),
        atol=2.0e-9,
        rtol=2.0e-8,
    )
    assert response.residual_norms[0, 0] < 1.0e-13


def test_ground_state_cpscf_matches_resident_scf_density_derivative() -> None:
    from matrix_gfn2 import GFN2Calculator

    bohr_to_angstrom = 0.529177210903
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0)))
    calculator = GFN2Calculator(("H", "H"), temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    response = calculator.ground_state_coupled_response(state)

    step_bohr = 1.0e-5
    displaced = []
    for sign in (-1.0, 1.0):
        geometry = coordinates.copy()
        geometry[1, 0] += sign * step_bohr * bohr_to_angstrom
        trial = GFN2Calculator(("H", "H"), temperature_kelvin=0.0).evaluate(
            geometry, retain_orbitals=True, compute_bond_orders=False
        ).orbital_state
        occupations = trial.alpha_occupations + trial.beta_occupations
        density = (trial.coefficients * occupations) @ trial.coefficients.T
        weighted = (
            trial.coefficients
            * (occupations * trial.orbital_energies_hartree)
        ) @ trial.coefficients.T
        displaced.append((density, weighted))

    density_fd = (displaced[1][0] - displaced[0][0]) / (2.0 * step_bohr)
    weighted_fd = (displaced[1][1] - displaced[0][1]) / (2.0 * step_bohr)
    np.testing.assert_allclose(
        response.density_derivative[1, 0], density_fd, atol=2.0e-9, rtol=2.0e-8
    )
    np.testing.assert_allclose(
        response.weighted_density_derivative[1, 0],
        weighted_fd,
        atol=2.0e-9,
        rtol=2.0e-8,
    )
    assert np.max(response.residual_norms) < 1.0e-12


def test_ground_state_response_hessian_block_is_reciprocal() -> None:
    from matrix_gfn2 import GFN2Calculator

    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0)))
    calculator = GFN2Calculator(("H", "H"), temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    result = calculator.ground_state_response_hessian(state)

    assert result.response_hessian_hartree_per_bohr2.shape == (6, 6)
    assert result.maximum_cpscf_residual < 1.0e-12
    assert result.reciprocity_error_hartree_per_bohr2 < 1.0e-12
    blocks = result.response_hessian_hartree_per_bohr2.reshape(2, 3, 2, 3)
    np.testing.assert_allclose(np.sum(blocks, axis=2), 0.0, atol=2.0e-12)


def test_ground_state_explicit_pair_hvp_preserves_translation_null_space() -> None:
    from matrix_gfn2 import GFN2Calculator

    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0)))
    direction = np.asarray(((0.1, 0.2, 0.0), (-0.3, 0.1, 0.2)))
    calculator = GFN2Calculator(("H", "H"), temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    result = calculator.ground_state_explicit_pair_hvp(state, direction)

    assert np.max(np.abs(result.repulsion)) > 1.0e-3
    for contribution in (
        result.repulsion,
        result.frozen_scc,
        result.frozen_d4_radial,
        result.frozen_d4_coordination,
        result.total,
    ):
        np.testing.assert_allclose(np.sum(contribution, axis=0), 0.0, atol=2.0e-13)


def test_ground_state_hessian_matches_gradient_directional_derivative() -> None:
    from matrix_gfn2 import GFN2Calculator

    bohr_to_angstrom = 0.529177210903
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    direction = np.asarray(
        ((0.13, -0.07, 0.05), (-0.11, 0.09, -0.03), (0.04, -0.02, 0.08))
    )
    strict = {
        "temperature_kelvin": 0.0,
        "scf_energy_tolerance_hartree": 1.0e-10,
        "scf_mixer_tolerance": 2.0e-9,
    }
    calculator = GFN2Calculator(("O", "H", "H"), **strict)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    result = calculator.ground_state_hessian(state)
    step_bohr = 1.0e-3
    displaced_gradients = []
    for sign in (-1.0, 1.0):
        displaced = coordinates + sign * step_bohr * bohr_to_angstrom * direction
        displaced_gradients.append(
            GFN2Calculator(("O", "H", "H"), **strict)
            .evaluate(displaced, compute_bond_orders=False)
            .gradient_hartree_per_bohr
        )
    finite_difference = (
        displaced_gradients[1] - displaced_gradients[0]
    ) / (2.0 * step_bohr)
    analytic = (
        result.hessian_hartree_per_bohr2 @ direction.reshape(-1)
    ).reshape(3, 3)
    np.testing.assert_allclose(analytic, finite_difference, atol=2.0e-6, rtol=2.0e-5)
    assert result.reciprocity_error_hartree_per_bohr2 < 5.0e-8
    assert result.translational_residual_hartree_per_bohr2 < 2.0e-12
    assert result.maximum_cpscf_residual < 1.0e-11


def test_independent_scf_ignores_previous_geometry_and_retains_analytic_hessian() -> None:
    from matrix_gfn2 import GFN2Calculator

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    calculator = GFN2Calculator(("O", "H", "H"))
    reference = calculator.evaluate_independent(
        coordinates, compute_bond_orders=False
    )
    shifted = coordinates.copy()
    shifted[1, 0] += 0.02
    calculator.evaluate(shifted, compute_bond_orders=False)
    calculator.evaluate(coordinates, compute_bond_orders=False)
    repeated = calculator.evaluate_independent(
        coordinates, compute_bond_orders=False
    )
    with_hessian, hessian = calculator.evaluate_independent_hessian(coordinates)

    np.testing.assert_allclose(repeated.energy_hartree, reference.energy_hartree, atol=1e-12)
    np.testing.assert_allclose(repeated.gradient_hartree_per_bohr, reference.gradient_hartree_per_bohr, atol=1e-12)
    np.testing.assert_allclose(with_hessian.gradient_hartree_per_bohr, reference.gradient_hartree_per_bohr, atol=1e-12)
    assert np.all(np.isfinite(hessian.hessian_hartree_per_bohr2))


def test_single_worker_light_batch_uses_independent_scf_points() -> None:
    from matrix_gfn2 import GFN2Calculator

    xyz = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    shifted = xyz.copy()
    shifted[1, 0] += 0.02
    calculator = GFN2Calculator(("O", "H", "H"))
    calculator.evaluate(shifted, compute_bond_orders=False)
    rows = calculator.evaluate_batch(
        np.asarray((xyz, shifted, xyz)),
        workers=1,
        retain_electronic_state=False,
    )
    np.testing.assert_allclose(rows[0].gradient_hartree_per_bohr, rows[2].gradient_hartree_per_bohr, atol=0.0)
    fresh = GFN2Calculator(("O", "H", "H")).evaluate(
        xyz, compute_bond_orders=False
    )
    np.testing.assert_allclose(rows[0].gradient_hartree_per_bohr, fresh.gradient_hartree_per_bohr, atol=1e-12)


def test_matrix_free_ground_state_hessian_matches_dense_audit() -> None:
    from matrix_gfn2 import GFN2Calculator

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    direction = np.asarray(
        (0.13, -0.07, 0.05, -0.11, 0.09, -0.03, 0.04, -0.02, 0.08)
    )
    calculator = GFN2Calculator(("O", "H", "H"), temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    dense = calculator.ground_state_hessian(state).hessian_hartree_per_bohr2
    operator = calculator.ground_state_hessian_operator(state)

    np.testing.assert_allclose(
        operator.matvec(direction), dense @ direction, atol=2.0e-8, rtol=2.0e-7
    )
    translation = np.tile((1.0, 0.0, 0.0), 3)
    np.testing.assert_allclose(operator.matvec(translation), 0.0, atol=2.0e-12)


def test_directional_cpscf_ignores_integer_occupation_roundoff() -> None:
    from matrix_gfn2.ground_state_response import (
        solve_ground_state_directional_response,
    )

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    calculator = GFN2Calculator(("O", "H", "H"), temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False,
    ).orbital_state
    operator = calculator.ground_state_hessian_operator(state)
    direction = np.zeros_like(coordinates)
    direction[0, 0] = 1.0
    overlap, fock = calculator._ground_state_directional_derivative_matrices(
        state, direction, context=operator.context,
    )
    reference = solve_ground_state_directional_response(
        state, overlap, fock, operator.fock_density_response,
    )
    noisy_alpha = state.alpha_occupations + np.where(
        state.alpha_occupations > 0.5, -5.0e-12, 5.0e-12
    )
    noisy_state = replace(state, alpha_occupations=noisy_alpha)
    noisy = solve_ground_state_directional_response(
        noisy_state, overlap, fock, operator.fock_density_response,
    )
    np.testing.assert_allclose(
        noisy.density_derivative, reference.density_derivative,
        atol=1.0e-13, rtol=0.0,
    )
    np.testing.assert_allclose(
        noisy.weighted_density_derivative,
        reference.weighted_density_derivative,
        atol=1.0e-13, rtol=0.0,
    )


def test_formic_d4_radial_charge_response_matches_dense_cpscf() -> None:
    from matrix_gfn2.dispersion import (
        d4_charge_potential_geometry_direction_dense,
        d4_charge_potential_radial_direction,
    )

    atoms = ("H", "C", "O", "O", "H")
    coordinates = np.asarray((
        (0.02665923, 1.50672453, 0.0),
        (0.10628940, 0.40891669, 0.0),
        (1.13134628, -0.20069463, 0.0),
        (-1.10468000, -0.12212289, 0.0),
        (-1.05683891, -1.09359270, 0.0),
    ))
    calculator = GFN2Calculator(
        atoms, temperature_kelvin=0.0,
        scf_energy_tolerance_hartree=1.0e-10,
    )
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False,
    ).orbital_state
    context = calculator._prepare_density_response_gradient_context(state)
    kernel = context["kernel"]
    direction = np.zeros_like(coordinates)
    direction[0, 0] = 1.0
    radial = d4_charge_potential_radial_direction(
        state.coordinates_bohr, direction,
        kernel.reference_multipoles.charges,
        kernel.d4_prepared, kernel.d4_parameters,
    )
    dense_radial = d4_charge_potential_geometry_direction_dense(
        state.coordinates_bohr, direction,
        kernel.reference_multipoles.charges,
        kernel.d4_coordination,
        np.zeros(len(atoms)), calculator._d4_models,
        replace(kernel.d4_parameters, neutral_atm=True),
    )
    np.testing.assert_allclose(radial, dense_radial, atol=2.0e-16)

    dense_derivatives = calculator.ground_state_derivative_matrices(state)
    for coordinate in range(coordinates.size):
        direction.fill(0.0)
        direction.flat[coordinate] = 1.0
        _, directional_fock = (
            calculator._ground_state_directional_derivative_matrices(
                state, direction, context=context,
            )
        )
        np.testing.assert_allclose(
            directional_fock,
            dense_derivatives.fock_hartree_per_bohr.reshape(
                -1, state.nao, state.nao,
            )[coordinate],
            atol=3.0e-13, rtol=0.0,
        )
    dense_hessian = calculator.ground_state_hessian(state)
    matrix_free_hessian = calculator.ground_state_hessian_matrix_free(state)
    np.testing.assert_allclose(
        matrix_free_hessian.hessian_hartree_per_bohr2,
        dense_hessian.hessian_hartree_per_bohr2,
        atol=2.0e-8, rtol=0.0,
    )


def test_matrix_free_full_hessian_assembly_matches_dense_audit() -> None:
    from matrix_gfn2 import GFN2Calculator

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    calculator = GFN2Calculator(("O", "H", "H"), temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    dense = calculator.ground_state_hessian(state)
    matrix_free = calculator.ground_state_hessian_matrix_free(state)
    np.testing.assert_allclose(
        matrix_free.hessian_hartree_per_bohr2,
        dense.hessian_hartree_per_bohr2,
        atol=2.0e-8, rtol=2.0e-7,
    )
    np.testing.assert_allclose(
        matrix_free.explicit_hessian_hartree_per_bohr2,
        dense.explicit_hessian_hartree_per_bohr2,
        atol=2.0e-8, rtol=2.0e-7,
    )
    np.testing.assert_allclose(
        matrix_free.response_hessian_hartree_per_bohr2,
        dense.response_hessian_hartree_per_bohr2,
        atol=5.0e-8, rtol=2.0e-7,
    )


def test_parallel_analytic_hessian_matches_serial_water() -> None:
    from matrix_gfn2 import GFN2Calculator

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    calculator = GFN2Calculator(("O", "H", "H"))
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False,
    ).orbital_state
    serial = calculator.ground_state_hessian_matrix_free(state)
    _, parallel = calculator.evaluate_independent_hessian(coordinates, workers=2)
    np.testing.assert_allclose(
        parallel.hessian_hartree_per_bohr2,
        serial.hessian_hartree_per_bohr2,
        atol=1.0e-8,
    )
    assert parallel.maximum_cpscf_residual < 1.0e-8


def test_raw_formic_acid_hessian_is_reciprocal_with_d4_pair_response() -> None:
    from matrix_gfn2 import GFN2Calculator

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.2, 0.0, 0.0),
         (-0.62, 1.07, 0.0), (-0.75, -0.9, 0.0), (-1.6, 1.1, 0.0))
    )
    calculator = GFN2Calculator(("C", "O", "O", "H", "H"))
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False,
    ).orbital_state
    result = calculator.ground_state_hessian_matrix_free(state)
    assert result.reciprocity_error_hartree_per_bohr2 < 1.0e-9


def test_native_directional_multipole_fock_matches_python_reference(monkeypatch) -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_gfn2 import multipole as multipole_module

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    calculator = GFN2Calculator(("O", "H", "H"))
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False,
    ).orbital_state
    context = calculator.ground_state_hessian_operator(state).context
    integrals = context["integrals"]
    operators = context["sparse_operators"]
    rng = np.random.default_rng(20261012)
    n = len(coordinates)
    arguments = (
        integrals, operators, state.coordinates_bohr,
        rng.normal(size=(n, 3)),
        rng.normal(size=integrals.left_derivatives.shape),
        rng.normal(size=integrals.right_derivatives.shape),
        rng.normal(size=n), rng.normal(size=(n, 3)),
        rng.normal(size=(n, 3, 3)), rng.normal(size=n),
        rng.normal(size=(n, 3)), rng.normal(size=(n, 3, 3)),
    )
    native = multipole_module.anisotropic_fock_derivatives_directional_sparse(*arguments)
    monkeypatch.setattr(multipole_module, "_gfn2_native", None)
    reference = multipole_module.anisotropic_fock_derivatives_directional_sparse(*arguments)
    for actual, expected in zip(native, reference):
        np.testing.assert_allclose(actual, expected, atol=2.0e-12, rtol=2.0e-12)


def test_single_pass_cpscf_gmres_certifies_true_residual() -> None:
    from matrix_gfn2.sf_tda_gradient import _matrix_free_gmres

    rng = np.random.default_rng(20261013)
    matrix = np.eye(40) + 0.035 * rng.normal(size=(40, 40))
    rhs = rng.normal(size=40)
    solution, residual, _ = _matrix_free_gmres(
        lambda vector: matrix @ vector,
        rhs,
        tolerance=1.0e-11,
        maximum_iterations=80,
        single_pass=True,
    )
    actual_residual = np.linalg.norm(matrix @ solution - rhs)
    assert actual_residual <= 1.0e-11 * max(1.0, np.linalg.norm(rhs))
    np.testing.assert_allclose(residual, actual_residual, atol=1.0e-14)
    np.testing.assert_allclose(solution, np.linalg.solve(matrix, rhs), atol=1.0e-10)


def test_native_sparse_atm_hvp_matches_python_reference(monkeypatch) -> None:
    from matrix_gfn2 import gradients as gradient_module
    from matrix_gfn2.dispersion import (
        D4CoefficientDirection, SparseATMResult, SparseD4Result,
    )

    coordinates = np.asarray(((0.0, 0.0, 0.0), (3.1, 0.2, 0.0), (0.4, 2.7, 0.3)))
    direction = np.asarray(((0.1, -0.2, 0.03), (-0.04, 0.08, 0.02), (0.03, 0.01, -0.06)))
    rows = np.asarray((1, 2, 2), dtype=np.intp)
    columns = np.asarray((0, 0, 1), dtype=np.intp)
    c6 = np.asarray((12.0, 15.0, 13.0))
    d4 = SparseD4Result(
        0.0, np.zeros(3), np.zeros(3), rows, columns, c6,
        np.asarray((25.0, 31.0, 27.0)),
        np.asarray((0.3, 0.4, 0.5)),
        np.asarray((0.2, 0.6, 0.3)), 0.0,
    )
    coefficient = D4CoefficientDirection(
        rows, columns, np.asarray((0.04, -0.02, 0.01)), np.zeros(3),
        np.asarray((0.003, -0.002, 0.001)),
        np.asarray((-0.001, 0.004, 0.002)),
        np.zeros(3), np.zeros(3),
    )
    atm = SparseATMResult(
        0.0, np.asarray(((0, 1, 2),), dtype=np.intp), 0, 0.0,
        np.asarray(((0, 1, 2),), dtype=np.intp),
    )
    arguments = (
        coordinates, direction, d4, coefficient, atm,
        np.asarray((1.2, 1.3, 1.1)), np.asarray((2.5, 3.0, 2.8)),
    )
    native = gradient_module.atm_three_body_hessian_vector_product_sparse(*arguments)
    monkeypatch.setattr(gradient_module, "_gfn2_native", None)
    reference = gradient_module.atm_three_body_hessian_vector_product_sparse(*arguments)
    np.testing.assert_allclose(native, reference, atol=2.0e-12, rtol=2.0e-12)


def test_analytic_ir_raman_derivatives_match_displaced_state_oracle() -> None:
    from matrix_gfn2 import GFN2Calculator

    bohr_to_angstrom = 0.529177210903
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    direction = np.asarray(
        ((0.13, -0.07, 0.05), (-0.11, 0.09, -0.03), (0.04, -0.02, 0.08))
    )

    def properties(geometry: np.ndarray):
        calculator = GFN2Calculator(
            ("O", "H", "H"), temperature_kelvin=0.0,
            scf_energy_tolerance_hartree=1.0e-10,
            scf_mixer_tolerance=2.0e-9,
        )
        state = calculator.evaluate(
            geometry, retain_orbitals=True, compute_bond_orders=False
        ).orbital_state
        operator = calculator.ground_state_vibrational_property_operator(state)
        return operator.dipole_au(), operator.polarizability_au(), operator

    _dipole, _polarizability, operator = properties(coordinates)
    analytic = operator.directional(direction)
    step_bohr = 1.0e-3
    dipole_minus, polarizability_minus, _ = properties(
        coordinates - step_bohr * bohr_to_angstrom * direction
    )
    dipole_plus, polarizability_plus, _ = properties(
        coordinates + step_bohr * bohr_to_angstrom * direction
    )
    np.testing.assert_allclose(
        analytic.dipole_derivative_au,
        (dipole_plus - dipole_minus) / (2.0 * step_bohr),
        atol=6.0e-6,
        rtol=2.0e-5,
    )
    np.testing.assert_allclose(
        analytic.polarizability_derivative_au,
        (polarizability_plus - polarizability_minus) / (2.0 * step_bohr),
        atol=8.0e-6,
        rtol=2.0e-5,
    )
    assert analytic.cpscf_residual_norm < 1.0e-9


def test_ir_raman_vcd_normal_mode_properties_respect_water_symmetry() -> None:
    from matrix_gfn2 import GFN2Calculator, harmonic_analysis

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284), (-0.758602, 0.0, 0.504284))
    )
    masses = np.asarray((15.999, 1.008, 1.008))
    calculator = GFN2Calculator(("O", "H", "H"), temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    hessian = calculator.ground_state_hessian(state).hessian_hartree_per_bohr2
    harmonic = harmonic_analysis(hessian, coordinates, masses)
    result = calculator.ground_state_vibrational_property_operator(state).normal_modes(
        harmonic.mass_weighted_modes, masses
    )

    assert result.dipole_derivatives_au.shape == (3, 3)
    assert result.polarizability_derivatives_au.shape == (3, 3, 3)
    assert result.magnetic_dipole_derivatives_au.shape == (3, 3)
    assert np.all(result.ir_intensities_km_mol > 0.0)
    assert np.all(result.raman_activities_angstrom4_amu > 0.0)
    np.testing.assert_allclose(result.vcd_rotational_strengths_au, 0.0, atol=1.0e-12)


def test_vibrational_properties_are_mode_phase_and_magnetic_origin_invariant() -> None:
    from matrix_gfn2 import GFN2Calculator, harmonic_analysis

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.45, 0.0, 0.0), (-0.55, 0.90, 0.40),
         (2.00, -0.80, 0.50))
    )
    masses = np.asarray((15.999, 15.999, 1.008, 1.008))
    calculator = GFN2Calculator(("O", "O", "H", "H"), temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    hessian = calculator.ground_state_hessian(state).hessian_hartree_per_bohr2
    harmonic = harmonic_analysis(hessian, coordinates, masses)
    reference = calculator.ground_state_vibrational_property_operator(
        state, magnetic_origin_bohr=np.zeros(3)
    ).normal_modes(harmonic.mass_weighted_modes, masses)
    shifted = calculator.ground_state_vibrational_property_operator(
        state, magnetic_origin_bohr=np.asarray((2.0, -1.0, 0.5))
    ).normal_modes(harmonic.mass_weighted_modes, masses)
    reversed_modes = calculator.ground_state_vibrational_property_operator(
        state, magnetic_origin_bohr=np.zeros(3)
    ).normal_modes(-harmonic.mass_weighted_modes, masses)

    np.testing.assert_allclose(
        shifted.vcd_rotational_strengths_au,
        reference.vcd_rotational_strengths_au,
        atol=2.0e-13,
        rtol=2.0e-12,
    )
    np.testing.assert_allclose(
        reversed_modes.ir_intensities_km_mol,
        reference.ir_intensities_km_mol,
        atol=2.0e-12,
    )
    np.testing.assert_allclose(
        reversed_modes.raman_activities_angstrom4_amu,
        reference.raman_activities_angstrom4_amu,
        atol=2.0e-12,
    )
    np.testing.assert_allclose(
        reversed_modes.vcd_rotational_strengths_au,
        reference.vcd_rotational_strengths_au,
        atol=2.0e-13,
    )


def test_neutral_rigid_translation_has_no_ir_or_raman_derivative() -> None:
    from matrix_gfn2 import GFN2Calculator

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284),
         (-0.758602, 0.0, 0.504284))
    )
    calculator = GFN2Calculator(("O", "H", "H"), temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    operator = calculator.ground_state_vibrational_property_operator(state)
    for axis in range(3):
        translation = np.zeros_like(coordinates)
        translation[:, axis] = 1.0
        properties = operator.directional(translation)
        np.testing.assert_allclose(
            properties.dipole_derivative_au, 0.0, atol=8.0e-12
        )
        np.testing.assert_allclose(
            properties.polarizability_derivative_au, 0.0, atol=8.0e-12
        )


def test_ground_state_ao_derivatives_match_fixed_density_oracle() -> None:
    from matrix_gfn2 import GFN2Calculator

    bohr_to_angstrom = 0.529177210903
    coordinates_angstrom = np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0)))
    coordinates_bohr = coordinates_angstrom / bohr_to_angstrom
    calculator = GFN2Calculator(("H", "H"), temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates_angstrom, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    derivatives = calculator.ground_state_derivative_matrices(state)
    occupations = state.alpha_occupations + state.beta_occupations
    density = (state.coefficients * occupations) @ state.coefficients.T

    step = 1.0e-5
    displacement = np.zeros_like(coordinates_bohr)
    displacement[1, 0] = step
    fock_minus, overlap_minus = calculator._fixed_density_fock_for_validation(
        coordinates_bohr - displacement, density
    )
    fock_plus, overlap_plus = calculator._fixed_density_fock_for_validation(
        coordinates_bohr + displacement, density
    )
    np.testing.assert_allclose(
        derivatives.overlap_per_bohr[1, 0],
        (overlap_plus - overlap_minus) / (2.0 * step),
        atol=2.0e-9,
        rtol=2.0e-8,
    )
    np.testing.assert_allclose(
        derivatives.fock_hartree_per_bohr[1, 0],
        (fock_plus - fock_minus) / (2.0 * step),
        atol=2.0e-9,
        rtol=2.0e-8,
    )


@pytest.mark.parametrize(
    "atomic_numbers", ((1, 1), (6, 6), (12, 8), (26, 1), (26, 26))
)
def test_native_spherical_ao_directional_seconds_match_first_derivative_oracle(
    atomic_numbers: tuple[int, int],
) -> None:
    from matrix_gfn2.basis import prepare_native_integral_context

    coordinates = np.asarray(((0.0, 0.0, 0.0), (2.7, 0.2, -0.1)))
    atom_direction = np.asarray(((0.2, -0.1, 0.3), (-0.4, 0.2, 0.1)))
    basis = build_molecular_basis(
        atomic_numbers, coordinates, load_gfn2_parameters()
    )
    cartesian_size = len(basis.cartesian_orbitals)
    left, right = np.tril_indices(cartesian_size)
    order = np.lexsort((right, left))
    left = left[order].astype(np.int32)
    right = right[order].astype(np.int32)
    spherical_left, spherical_right = np.tril_indices(basis.norbitals)
    order = np.lexsort((spherical_right, spherical_left))
    spherical_left = spherical_left[order].astype(np.int64)
    spherical_right = spherical_right[order].astype(np.int64)
    context = prepare_native_integral_context(
        basis.cartesian_orbitals, left, right
    )
    context.configure_spherical(
        basis.spherical_cartesian_offsets,
        basis.spherical_cartesian_indices,
        basis.spherical_cartesian_coefficients,
        spherical_left,
        spherical_right,
    )
    centers = np.asarray(
        [orbital.center_bohr for orbital in basis.cartesian_orbitals]
    )
    center_direction = atom_direction[
        [orbital.atom_index for orbital in basis.cartesian_orbitals]
    ]
    analytic_left, analytic_right = context.spherical_directional_seconds(
        centers, np.zeros(3), center_direction, 1
    )
    batch_left, batch_right = context.spherical_directional_seconds(
        centers, np.zeros(3),
        np.stack((center_direction, -0.5 * center_direction)), 1,
    )
    np.testing.assert_allclose(batch_left[0], analytic_left, atol=1e-12)
    np.testing.assert_allclose(batch_right[0], analytic_right, atol=1e-12)
    np.testing.assert_allclose(batch_left[1], -0.5 * analytic_left, atol=1e-12)
    np.testing.assert_allclose(batch_right[1], -0.5 * analytic_right, atol=1e-12)
    step = 1.0e-5
    _, plus_left, plus_right = context.evaluate_spherical(
        centers + step * center_direction, np.zeros(3), 1
    )
    _, minus_left, minus_right = context.evaluate_spherical(
        centers - step * center_direction, np.zeros(3), 1
    )
    tolerance = 2.0e-9 if max(atomic_numbers) >= 12 else 3.0e-10
    np.testing.assert_allclose(
        analytic_left,
        (plus_left - minus_left) / (2.0 * step),
        atol=tolerance,
        rtol=2.0e-8,
    )
    np.testing.assert_allclose(
        analytic_right,
        (plus_right - minus_right) / (2.0 * step),
        atol=tolerance,
        rtol=2.0e-8,
    )
    sparse_atom_direction = np.asarray(((0.0, 0.0, 0.0), (0.0, 0.3, 0.0)))
    sparse_direction = sparse_atom_direction[
        [orbital.atom_index for orbital in basis.cartesian_orbitals]
    ]
    sparse_left, sparse_right = context.spherical_directional_seconds(
        centers, np.zeros(3), sparse_direction, 1,
    )
    _, plus_left, plus_right = context.evaluate_spherical(
        centers + step * sparse_direction, np.zeros(3), 1,
    )
    _, minus_left, minus_right = context.evaluate_spherical(
        centers - step * sparse_direction, np.zeros(3), 1,
    )
    np.testing.assert_allclose(
        sparse_left, (plus_left - minus_left) / (2.0 * step),
        atol=tolerance, rtol=2.0e-8,
    )
    np.testing.assert_allclose(
        sparse_right, (plus_right - minus_right) / (2.0 * step),
        atol=tolerance, rtol=2.0e-8,
    )


def test_relaxed_sf_tda_gradient_includes_canonical_orbital_response() -> None:
    from dataclasses import replace

    from matrix_gfn2 import (
        AtomicTransitionChargeResponse,
        CoupledOrbitalDerivativeInputs,
        SFTDASelectionPolicy,
        SpinFlipExcitationSpace,
        frozen_orbital_selected_matrix,
        grimme_xtb_sf_tda,
        relaxed_orbital_sf_tda_gradient,
        select_grimme_spin_flip_configurations,
    )

    state = _synthetic_open_shell_orbital_state()
    policy = SFTDASelectionPolicy(spectral_range_ev=30.0)
    parent = SpinFlipExcitationSpace.from_grimme_window(state, policy)
    kernel = AtomicTransitionChargeResponse.grimme_xtb_spin_flip(state, parent)
    selected = select_grimme_spin_flip_configurations(parent, kernel, policy)
    result = grimme_xtb_sf_tda(
        state,
        roots=selected.size,
        tolerance_hartree=1.0e-12,
        maximum_subspace=20,
        selection_policy=policy,
    )
    rng = np.random.default_rng(991)
    ds_direction = rng.normal(scale=0.01, size=(state.nao, state.nao))
    ds_direction = 0.5 * (ds_direction + ds_direction.T)
    df_direction = rng.normal(scale=0.02, size=(state.nao, state.nao))
    df_direction = 0.5 * (df_direction + df_direction.T)
    ds = np.zeros((1, 3, state.nao, state.nao))
    df = np.zeros_like(ds)
    ds[0, 0] = ds_direction
    df[0, 0] = df_direction
    relaxed = relaxed_orbital_sf_tda_gradient(
        state,
        result,
        CoupledOrbitalDerivativeInputs(ds, df, lambda density: np.zeros_like(density)),
        selection_policy=policy,
    )

    step = 1.0e-5
    matrices = []
    for sign in (-1.0, 1.0):
        overlap = state.overlap + sign * step * ds_direction
        fock = state.fock + sign * step * df_direction
        values, vectors = np.linalg.eigh(overlap)
        inverse_root = (vectors * (1.0 / np.sqrt(values))) @ vectors.T
        energies, orthogonal = np.linalg.eigh(inverse_root @ fock @ inverse_root)
        coefficients = inverse_root @ orthogonal
        displaced = replace(
            state,
            overlap=overlap,
            fock=fock,
            coefficients=coefficients,
            orbital_energies_hartree=energies,
        )
        matrices.append(
            frozen_orbital_selected_matrix(
                displaced,
                selected,
                policy,
                coordinates_bohr=state.coordinates_bohr,
                overlap=overlap,
                fock=fock,
            )
        )
    finite_difference = (matrices[1] - matrices[0]) / (2.0 * step)
    np.testing.assert_allclose(
        relaxed.matrix_derivative_hartree_per_bohr[0, 0],
        finite_difference,
        atol=2.0e-8,
        rtol=3.0e-7,
    )



def test_matrix_free_sf_tda_z_vector_reproduces_forward_relaxation() -> None:
    from matrix_gfn2 import (
        CoupledOrbitalDerivativeInputs,
        FrozenOrbitalDerivativeInputs,
        SFTDASelectionPolicy,
        frozen_orbital_sf_tda_gradient,
        grimme_xtb_sf_tda,
        matrix_free_sf_tda_z_vector,
        relaxed_orbital_sf_tda_gradient,
    )

    state = _synthetic_open_shell_orbital_state()
    policy = SFTDASelectionPolicy(spectral_range_ev=30.0)
    result = grimme_xtb_sf_tda(
        state,
        roots=4,
        tolerance_hartree=1.0e-12,
        maximum_subspace=20,
        selection_policy=policy,
    )
    rng = np.random.default_rng(2281)
    overlap_direction = rng.normal(scale=0.006, size=state.fock.shape)
    overlap_direction = 0.5 * (overlap_direction + overlap_direction.T)
    fock_direction = rng.normal(scale=0.012, size=state.fock.shape)
    fock_direction = 0.5 * (fock_direction + fock_direction.T)
    overlap_derivative = np.zeros((1, 3, state.nao, state.nao))
    fock_derivative = np.zeros_like(overlap_derivative)
    overlap_derivative[0, 2] = overlap_direction
    fock_derivative[0, 2] = fock_direction
    coupling = 0.017
    kernel = lambda density: coupling * np.asarray(density)

    frozen = frozen_orbital_sf_tda_gradient(
        state,
        result,
        FrozenOrbitalDerivativeInputs(overlap_derivative, fock_derivative),
        selection_policy=policy,
    )
    relaxed = relaxed_orbital_sf_tda_gradient(
        state,
        result,
        CoupledOrbitalDerivativeInputs(overlap_derivative, fock_derivative, kernel),
        selection_policy=policy,
    )
    adjoint = matrix_free_sf_tda_z_vector(
        state,
        result,
        kernel,
        selection_policy=policy,
        tolerance=1.0e-12,
    )
    correction = np.einsum(
        "rpq,pq->r", adjoint.response_density, fock_direction, optimize=True
    )
    correction -= np.einsum(
        "rpq,pq->r",
        adjoint.response_weighted_density,
        overlap_direction,
        optimize=True,
    )
    np.testing.assert_allclose(
        relaxed.excitation_gradients_hartree_per_bohr[:, 0, 2]
        - frozen.root_gradients_hartree_per_bohr[:, 0, 2],
        correction,
        atol=3.0e-9,
        rtol=3.0e-8,
    )
    assert np.max(adjoint.residual_norms) < 1.0e-11


def test_resident_matrix_free_z_vector_reproduces_dense_coupled_response() -> None:
    from matrix_gfn2 import (
        CoupledOrbitalDerivativeInputs,
        FrozenOrbitalDerivativeInputs,
        GFN2Calculator,
        SFTDASelectionPolicy,
        frozen_orbital_sf_tda_gradient,
        grimme_xtb_sf_tda,
        matrix_free_sf_tda_z_vector,
        relaxed_orbital_sf_tda_gradient,
    )

    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    calculator = GFN2Calculator(
        ("O", "H", "H"), charge=1, multiplicity=2, temperature_kelvin=0.0
    )
    state = calculator.evaluate(coordinates, retain_orbitals=True).orbital_state
    kernel = calculator.density_response_kernel(state)
    policy = SFTDASelectionPolicy()
    result = grimme_xtb_sf_tda(
        state, roots=3, tolerance_hartree=1.0e-11, selection_policy=policy
    )
    rng = np.random.default_rng(2282)
    overlap_direction = rng.normal(scale=1.0e-3, size=state.fock.shape)
    overlap_direction = 0.5 * (overlap_direction + overlap_direction.T)
    fock_direction = rng.normal(scale=2.0e-3, size=state.fock.shape)
    fock_direction = 0.5 * (fock_direction + fock_direction.T)
    overlap_derivative = np.zeros((3, 3, state.nao, state.nao))
    fock_derivative = np.zeros_like(overlap_derivative)
    overlap_derivative[1, 2] = overlap_direction
    fock_derivative[1, 2] = fock_direction
    frozen = frozen_orbital_sf_tda_gradient(
        state,
        result,
        FrozenOrbitalDerivativeInputs(overlap_derivative, fock_derivative),
        selection_policy=policy,
    )
    relaxed = relaxed_orbital_sf_tda_gradient(
        state,
        result,
        CoupledOrbitalDerivativeInputs(overlap_derivative, fock_derivative, kernel),
        selection_policy=policy,
    )
    adjoint = matrix_free_sf_tda_z_vector(
        state,
        result,
        kernel,
        selection_policy=policy,
        tolerance=1.0e-9,
    )
    correction = np.einsum(
        "rpq,pq->r", adjoint.response_density, fock_direction, optimize=True
    )
    correction -= np.einsum(
        "rpq,pq->r",
        adjoint.response_weighted_density,
        overlap_direction,
        optimize=True,
    )
    np.testing.assert_allclose(
        relaxed.excitation_gradients_hartree_per_bohr[:, 1, 2]
        - frozen.root_gradients_hartree_per_bohr[:, 1, 2],
        correction,
        atol=2.0e-10,
        rtol=2.0e-8,
    )
    assert np.max(np.abs(adjoint.orbital_source)) > 1.0e-3
    assert np.max(adjoint.residual_norms) < 1.0e-8
    resident_adjoint, resident_gradient = calculator.sf_tda_orbital_relaxation_gradient(
        state,
        result,
        selection_policy=policy,
        tolerance=1.0e-9,
    )
    np.testing.assert_allclose(
        resident_adjoint.orbital_z_vector,
        adjoint.orbital_z_vector,
        atol=2.0e-10,
        rtol=2.0e-8,
    )
    assert resident_gradient.shape == (3, 3, 3)
    np.testing.assert_allclose(np.sum(resident_gradient, axis=1), 0.0, atol=2.0e-10)


def test_frozen_sf_tda_lagrangian_reconstructs_materialized_derivative() -> None:
    from matrix_gfn2 import (
        FrozenOrbitalDerivativeInputs,
        SFTDASelectionPolicy,
        frozen_orbital_sf_tda_gradient,
        frozen_orbital_sf_tda_lagrangian,
        grimme_xtb_sf_tda,
    )

    state = _synthetic_open_shell_orbital_state()
    policy = SFTDASelectionPolicy(spectral_range_ev=30.0)
    result = grimme_xtb_sf_tda(
        state, roots=4, tolerance_hartree=1.0e-12, selection_policy=policy
    )
    rng = np.random.default_rng(2283)
    overlap = rng.normal(scale=0.004, size=state.fock.shape)
    overlap = 0.5 * (overlap + overlap.T)
    fock = rng.normal(scale=0.008, size=state.fock.shape)
    fock = 0.5 * (fock + fock.T)
    overlap_derivative = np.zeros((1, 3, state.nao, state.nao))
    fock_derivative = np.zeros_like(overlap_derivative)
    overlap_derivative[0, 1] = overlap
    fock_derivative[0, 1] = fock
    materialized = frozen_orbital_sf_tda_gradient(
        state,
        result,
        FrozenOrbitalDerivativeInputs(overlap_derivative, fock_derivative),
        selection_policy=policy,
    )
    lagrangian = frozen_orbital_sf_tda_lagrangian(
        state, result, selection_policy=policy
    )
    reconstructed = lagrangian.explicit_kernel_gradient_hartree_per_bohr[:, 0, 1]
    reconstructed = reconstructed + np.einsum(
        "rpq,pq->r", lagrangian.response_density, fock, optimize=True
    )
    reconstructed = reconstructed - np.einsum(
        "rpq,pq->r", lagrangian.response_weighted_density, overlap, optimize=True
    )
    np.testing.assert_allclose(
        reconstructed,
        materialized.root_gradients_hartree_per_bohr[:, 0, 1],
        atol=3.0e-10,
        rtol=3.0e-9,
    )


def test_complete_sf_tda_energy_gradient_matches_reconverged_finite_difference() -> None:
    from matrix_gfn2 import GFN2Calculator, grimme_xtb_sf_tda

    elements = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0))
    )
    calculator = GFN2Calculator(
        elements, charge=1, multiplicity=2, temperature_kelvin=0.0
    )
    analytic = calculator.evaluate_sf_tda(
        coordinates,
        roots=3,
        eigensolver_tolerance_hartree=1.0e-11,
        z_vector_tolerance=1.0e-9,
    )

    def total_energies(displaced: np.ndarray) -> np.ndarray:
        local = GFN2Calculator(
            elements, charge=1, multiplicity=2, temperature_kelvin=0.0
        )
        ground = local.evaluate(
            displaced, retain_orbitals=True, compute_bond_orders=False
        )
        excited = grimme_xtb_sf_tda(
            ground.orbital_state, roots=3, tolerance_hartree=1.0e-11
        )
        return ground.energy_hartree + excited.excitation_energies_hartree

    step_angstrom = 3.0e-5
    plus = coordinates.copy()
    minus = coordinates.copy()
    plus[1, 0] += step_angstrom
    minus[1, 0] -= step_angstrom
    step_bohr = step_angstrom / 0.529177210903
    numerical = (total_energies(plus) - total_energies(minus)) / (2.0 * step_bohr)
    np.testing.assert_allclose(
        analytic.total_gradients_hartree_per_bohr[:, 1, 0],
        numerical,
        atol=3.0e-8,
        rtol=2.0e-6,
    )
    np.testing.assert_allclose(
        np.sum(analytic.total_gradients_hartree_per_bohr, axis=1),
        0.0,
        atol=3.0e-10,
    )


def test_coupled_orbital_response_includes_linear_density_kernel() -> None:
    from matrix_gfn2 import CoupledOrbitalDerivativeInputs, solve_coupled_orbital_response

    state = _synthetic_open_shell_orbital_state()
    rng = np.random.default_rng(443)
    ds_direction = rng.normal(scale=0.01, size=(state.nao, state.nao))
    ds_direction = 0.5 * (ds_direction + ds_direction.T)
    df_direction = rng.normal(scale=0.02, size=(state.nao, state.nao))
    df_direction = 0.5 * (df_direction + df_direction.T)
    ds = np.zeros((1, 3, state.nao, state.nao))
    df = np.zeros_like(ds)
    ds[0, 1] = ds_direction
    df[0, 1] = df_direction
    coupling = 0.025
    kernel = lambda density: coupling * np.asarray(density)
    response = solve_coupled_orbital_response(
        state, CoupledOrbitalDerivativeInputs(ds, df, kernel)
    )
    occupations = state.alpha_occupations + state.beta_occupations
    reference_density = (state.coefficients * occupations) @ state.coefficients.T

    def scf(sign: float, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        overlap = state.overlap + sign * step * ds_direction
        explicit = state.fock + sign * step * df_direction
        density = reference_density.copy()
        for _ in range(200):
            fock = explicit + coupling * (density - reference_density)
            metric_values, metric_vectors = np.linalg.eigh(overlap)
            inverse_root = (
                metric_vectors * (1.0 / np.sqrt(metric_values))
            ) @ metric_vectors.T
            energies, orthogonal = np.linalg.eigh(inverse_root @ fock @ inverse_root)
            coefficients = inverse_root @ orthogonal
            updated = (coefficients * occupations) @ coefficients.T
            if np.linalg.norm(updated - density) < 1.0e-14:
                density = updated
                break
            density = 0.6 * updated + 0.4 * density
        phases = np.sign(np.diag(state.coefficients.T @ overlap @ coefficients))
        phases[phases == 0.0] = 1.0
        return energies, coefficients * phases, density

    step = 2.0e-5
    energies_minus, coefficients_minus, density_minus = scf(-1.0, step)
    energies_plus, coefficients_plus, density_plus = scf(1.0, step)
    np.testing.assert_allclose(
        response.coefficient_derivative[0, 1],
        (coefficients_plus - coefficients_minus) / (2.0 * step),
        atol=3.0e-8,
        rtol=3.0e-7,
    )
    np.testing.assert_allclose(
        response.density_derivative[0, 1],
        (density_plus - density_minus) / (2.0 * step),
        atol=3.0e-8,
        rtol=3.0e-7,
    )
    np.testing.assert_allclose(
        response.orbital_energy_derivative[0, 1],
        (energies_plus - energies_minus) / (2.0 * step),
        atol=3.0e-9,
        rtol=3.0e-8,
    )


def test_resident_gfn2_density_response_matches_nonlinear_fock_derivative() -> None:
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.9697, 0.0, 0.0)))
    calculator = GFN2Calculator(
        ("O", "H"), multiplicity=2, temperature_kelvin=0.0
    )
    state = calculator.evaluate(coordinates, retain_orbitals=True).orbital_state
    kernel = calculator.density_response_kernel(state)
    rng = np.random.default_rng(771)
    direction = rng.normal(scale=0.03, size=state.fock.shape)
    direction = 0.5 * (direction + direction.T)
    analytic = kernel(direction)
    step = 2.0e-5
    numerical = (
        kernel.density_dependent_fock(step * direction)
        - kernel.density_dependent_fock(-step * direction)
    ) / (2.0 * step)

    np.testing.assert_allclose(analytic, numerical, atol=3.0e-9, rtol=3.0e-8)
    np.testing.assert_allclose(analytic, analytic.T, atol=2.0e-14)


def test_resident_gfn2_kernel_drives_coupled_open_shell_response() -> None:
    from matrix_gfn2 import CoupledOrbitalDerivativeInputs, solve_coupled_orbital_response

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0))
    )
    calculator = GFN2Calculator(
        ("O", "H", "H"), charge=1, multiplicity=2, temperature_kelvin=0.0
    )
    state = calculator.evaluate(coordinates, retain_orbitals=True).orbital_state
    kernel = calculator.density_response_kernel(state)
    rng = np.random.default_rng(772)
    explicit = rng.normal(scale=1.0e-3, size=state.fock.shape)
    explicit = 0.5 * (explicit + explicit.T)
    ds = np.zeros((3, 3, state.nao, state.nao))
    df = np.zeros_like(ds)
    df[0, 0] = explicit
    response = solve_coupled_orbital_response(
        state, CoupledOrbitalDerivativeInputs(ds, df, kernel)
    )

    occupations = state.alpha_occupations + state.beta_occupations
    reference_density = (state.coefficients * occupations) @ state.coefficients.T
    reference_dependent_fock = kernel.density_dependent_fock(
        np.zeros_like(reference_density)
    )
    metric_values, metric_vectors = np.linalg.eigh(state.overlap)
    inverse_root = (
        metric_vectors * (1.0 / np.sqrt(metric_values))
    ) @ metric_vectors.T

    def perturbed_scf(displacement: float) -> tuple[np.ndarray, np.ndarray]:
        density = reference_density.copy()
        for _ in range(250):
            fock = (
                state.fock
                + displacement * explicit
                + kernel.density_dependent_fock(density - reference_density)
                - reference_dependent_fock
            )
            _energies, orthogonal = np.linalg.eigh(inverse_root @ fock @ inverse_root)
            coefficients = inverse_root @ orthogonal
            updated = (coefficients * occupations) @ coefficients.T
            if np.linalg.norm(updated - density) < 1.0e-13:
                density = updated
                break
            density = 0.5 * (density + updated)
        phases = np.sign(
            np.diag(state.coefficients.T @ state.overlap @ coefficients)
        )
        phases[phases == 0.0] = 1.0
        return coefficients * phases, density

    step = 1.0e-5
    coefficients_minus, density_minus = perturbed_scf(-step)
    coefficients_plus, density_plus = perturbed_scf(step)
    np.testing.assert_allclose(
        response.coefficient_derivative[0, 0],
        (coefficients_plus - coefficients_minus) / (2.0 * step),
        atol=3.0e-8,
        rtol=3.0e-7,
    )
    np.testing.assert_allclose(
        response.density_derivative[0, 0],
        (density_plus - density_minus) / (2.0 * step),
        atol=3.0e-8,
        rtol=3.0e-7,
    )
    assert np.max(response.residual_norms) < 1.0e-10



def test_pair_packed_density_response_coordinate_vjp_matches_fixed_density_fock() -> (
    None
):
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    calculator = GFN2Calculator(
        ("O", "H", "H"), charge=1, multiplicity=2, temperature_kelvin=0.0
    )
    state = calculator.evaluate(coordinates, retain_orbitals=True).orbital_state
    occupations = state.alpha_occupations + state.beta_occupations
    reference_density = (state.coefficients * occupations) @ state.coefficients.T
    rng = np.random.default_rng(773)
    response_density = rng.normal(scale=2.0e-3, size=state.fock.shape)
    response_density = 0.5 * (response_density + response_density.T)
    response_weighted = rng.normal(scale=2.0e-3, size=state.fock.shape)
    response_weighted = 0.5 * (response_weighted + response_weighted.T)
    analytic = calculator.density_response_coordinate_vjp(
        state, response_density, response_weighted
    )
    numerical = np.empty_like(coordinates)
    step = 2.0e-5
    for atom in range(len(coordinates)):
        for component in range(3):
            direction = np.zeros_like(state.coordinates_bohr)
            direction[atom, component] = step
            plus_fock, plus_overlap = calculator._fixed_density_fock_for_validation(
                state.coordinates_bohr + direction, reference_density
            )
            minus_fock, minus_overlap = calculator._fixed_density_fock_for_validation(
                state.coordinates_bohr - direction, reference_density
            )
            plus = np.sum(response_density * plus_fock) - np.sum(
                response_weighted * plus_overlap
            )
            minus = np.sum(response_density * minus_fock) - np.sum(
                response_weighted * minus_overlap
            )
            numerical[atom, component] = (plus - minus) / (2.0 * step)

    np.testing.assert_allclose(analytic, numerical, atol=2.0e-8, rtol=3.0e-7)
    np.testing.assert_allclose(np.sum(analytic, axis=0), 0.0, atol=3.0e-12)

def test_frontier_gap_uses_the_limiting_open_shell_spin_channel() -> None:
    from matrix_gfn2.density_solver import HybridDensitySolver

    solver = object.__new__(HybridDensitySolver)
    solver.electrons = 3
    solver.multiplicity = 2
    energies = np.asarray((-0.8, -0.3, -0.25, 0.4))
    assert solver._frontier_gap(energies) == pytest.approx(0.05)


def test_normalized_cartesian_gaussian_overlap_is_analytic_and_orthogonal() -> None:
    exponent = 1.2
    distance = 1.7
    left = _orbital((0.0, 0.0, 0.0), exponent=exponent)
    right = _orbital((distance, 0.0, 0.0), atom_index=1, exponent=exponent)
    px = _orbital((0.0, 0.0, 0.0), (1, 0, 0), shell="2p", exponent=exponent)

    overlap = overlap_matrix((left, right, px))

    np.testing.assert_allclose(
        overlap[0, 1], exp(-0.5 * exponent * distance**2), atol=2.0e-15
    )
    np.testing.assert_allclose(overlap[0, 2], 0.0, atol=2.0e-15)
    np.testing.assert_allclose(np.diag(overlap), 1.0, atol=2.0e-15)
    np.testing.assert_allclose(overlap, overlap.T, atol=0.0)


def test_published_parameter_tables_cover_hydrogen_through_radon() -> None:
    parameters = load_gfn2_parameters()
    assert len(ELEMENT_SYMBOLS) == len(parameters.elements) == 86
    assert sum(len(element.shells) for element in parameters.elements.values()) == 237
    assert parameters.elements[1].symbol == "H"
    assert parameters.elements[86].symbol == "Rn"
    np.testing.assert_allclose(parameters.elements[6].hubbard_hartree, 0.538015)
    np.testing.assert_allclose(parameters.elements[26].shells[0].slater_exponent, 1.911049)
    np.testing.assert_allclose(parameters.elements[53].quadrupole_xc, 0.0006966)


def test_sto_3g_4g_6g_expansions_are_internal_and_scaled_by_zeta_squared() -> None:
    sto3 = slater_to_gaussians(3, 1, 0, 1.23)
    sto4 = slater_to_gaussians(4, 2, 1, 2.0)
    sto6 = slater_to_gaussians(6, 6, 0, 1.5)
    assert (len(sto3), len(sto4), len(sto6)) == (3, 4, 6)
    np.testing.assert_allclose(sto3[0].exponent, 2.227660584 * 1.23**2)
    np.testing.assert_allclose(sto4[0].exponent, 1.798260992 * 2.0**2)
    np.testing.assert_allclose(sto6[0].coefficient, 4.554359511e-3)


def test_universal_d4_reference_database_is_complete_and_finite() -> None:
    models = load_d4_reference_models()
    assert len(models) == 118
    assert all(models[index].references for index in range(86))
    assert len(models[5].references[0].polarizabilities) == 23
    assert all(
        np.all(np.isfinite(reference.polarizabilities))
        for model in models[:86]
        for reference in model.references
    )


def test_parameterized_basis_uses_five_real_spherical_d_orbitals() -> None:
    parameters = load_gfn2_parameters()
    basis: MolecularBasis = build_molecular_basis(
        (26,), np.zeros((1, 3)), parameters
    )
    assert len(basis.cartesian_orbitals) == 10  # 6d + 1s + 3p
    assert basis.norbitals == 9  # 5d + 1s + 3p
    cartesian_overlap = overlap_matrix(basis.cartesian_orbitals)
    spherical_overlap = basis.transform_matrix(cartesian_overlap)
    np.testing.assert_allclose(spherical_overlap, np.eye(9), atol=3.0e-14)


def test_spin_fermi_entropy_is_consistent_with_total_occupations() -> None:
    energies = np.asarray((-0.5, -0.1, 0.2, 0.4))
    alpha, beta = spin_fermi_occupations(
        energies, 5, multiplicity=2, temperature_kelvin=300.0
    )
    np.testing.assert_allclose(alpha + beta, fermi_occupations(energies, 5, multiplicity=2))
    np.testing.assert_allclose(np.sum(alpha), 3.0, atol=2.0e-14)
    np.testing.assert_allclose(np.sum(beta), 2.0, atol=2.0e-14)
    assert electronic_entropy_energy(alpha, beta, 300.0) <= 0.0


def test_gaussian_multipole_integrals_recover_center_and_variance() -> None:
    exponent = 0.8
    center = np.asarray((1.2, -0.4, 0.7))
    orbital = _orbital(center, exponent=exponent)

    overlap, dipole, second = atomic_multipole_integrals((orbital,))

    np.testing.assert_allclose(overlap, ((1.0,),), atol=2.0e-15)
    np.testing.assert_allclose(dipole[:, 0, 0], center, atol=2.0e-15)
    expected = np.outer(center, center) + np.eye(3) / (4.0 * exponent)
    np.testing.assert_allclose(second[:, :, 0, 0], expected, atol=2.0e-15)


def test_multipole_integral_coordinate_derivatives_are_complete() -> None:
    orbitals = (
        _orbital((0.1, -0.2, 0.3), (1, 0, 0), atom_index=0, exponent=0.9, shell="2p"),
        _orbital((1.0, 0.4, -0.1), (0, 1, 0), atom_index=1, exponent=1.2, shell="2p"),
    )
    analytic = atomic_multipole_integral_derivatives(orbitals, origin_bohr=(0.2, -0.1, 0.4))
    step = 1.0e-5
    numerical = [np.zeros_like(item) for item in analytic]
    for atom in range(2):
        for axis in range(3):
            displaced = []
            for sign in (1.0, -1.0):
                changed = []
                for orbital in orbitals:
                    center = np.asarray(orbital.center_bohr).copy()
                    if orbital.atom_index == atom:
                        center[axis] += sign * step
                    changed.append(
                        _orbital(
                            center,
                            orbital.angular,
                            atom_index=orbital.atom_index,
                            exponent=orbital.slater_exponent,
                            shell=orbital.shell,
                        )
                    )
                displaced.append(
                    atomic_multipole_integrals(changed, origin_bohr=(0.2, -0.1, 0.4))
                )
            for target, plus, minus in zip(numerical, *displaced, strict=True):
                if target.ndim == 4:
                    target[atom, axis] = (plus - minus) / (2.0 * step)
                elif target.ndim == 5:
                    target[:, atom, axis] = (plus - minus) / (2.0 * step)
                else:
                    target[:, :, atom, axis] = (plus - minus) / (2.0 * step)
    for exact, finite_difference in zip(analytic, numerical, strict=True):
        np.testing.assert_allclose(exact, finite_difference, rtol=2.0e-9, atol=2.0e-10)


def test_overlap_gradient_matches_coordinate_finite_difference() -> None:
    left = _orbital((0.1, -0.2, 0.3), (1, 0, 0), exponent=0.9)
    right = _orbital((1.0, 0.4, -0.1), (0, 1, 0), atom_index=1, exponent=1.2)
    analytic, opposite = contracted_overlap_gradient(left, right)
    step = 1.0e-5
    numerical = np.zeros(3)
    for axis in range(3):
        delta = np.zeros(3)
        delta[axis] = step
        plus = _orbital(np.asarray(left.center_bohr) + delta, left.angular, exponent=0.9)
        minus = _orbital(np.asarray(left.center_bohr) - delta, left.angular, exponent=0.9)
        numerical[axis] = (
            overlap_matrix((plus, right))[0, 1]
            - overlap_matrix((minus, right))[0, 1]
        ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=3.0e-10, atol=3.0e-11)
    np.testing.assert_allclose(opposite, -analytic, atol=0.0)


def test_coordination_hamiltonian_and_repulsion_are_permutation_invariant() -> None:
    distance = 1.4
    coordinates = np.asarray(((0.0, 0.0, -distance / 2), (0.0, 0.0, distance / 2)))
    atom = AtomParameters(
        alpha=1.1,
        effective_nuclear_charge=1.0,
        covalent_radius_bohr=0.7,
        d4_covalent_radius_bohr=0.8,
        electronegativity=2.2,
    )
    atoms = {1: atom}
    orbitals = (
        _orbital(coordinates[0], atom_index=0, exponent=1.23),
        _orbital(coordinates[1], atom_index=1, exponent=1.23),
    )
    overlap = overlap_matrix(orbitals)
    orbital_parameters = {
        (1, "1s"): OrbitalParameters(
            level_hartree=-0.4,
            coordination_shift_hartree=-0.002,
            polynomial=-0.01,
        )
    }

    coordination = coordination_numbers((1, 1), coordinates, atoms)
    hamiltonian = extended_hueckel_hamiltonian(
        overlap,
        orbitals,
        (1, 1),
        coordinates,
        atoms,
        orbital_parameters,
    )
    repulsion = repulsion_energy((1, 1), coordinates, atoms)

    np.testing.assert_allclose(coordination[0], coordination[1], atol=0.0)
    np.testing.assert_allclose(hamiltonian, hamiltonian.T, atol=0.0)
    np.testing.assert_allclose(hamiltonian[0, 0], hamiltonian[1, 1], atol=0.0)
    np.testing.assert_allclose(
        repulsion,
        exp(-atom.alpha * distance) / distance,
        rtol=2.0e-15,
    )


def test_repulsion_gradient_is_exact_and_rigid_motion_invariant() -> None:
    coordinates = np.asarray(((0.1, -0.2, 0.0), (1.3, 0.4, -0.1), (-0.7, 1.1, 0.5)))
    atoms = {
        1: AtomParameters(1.1, 1.0, 0.7, 0.8, 2.2),
        6: AtomParameters(0.8, 4.0, 1.4, 1.5, 2.5),
    }
    numbers = (1, 6, 1)
    analytic = repulsion_gradient(numbers, coordinates, atoms)
    numerical = np.zeros_like(coordinates)
    step = 1.0e-5
    for atom in range(3):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            numerical[atom, axis] = (
                repulsion_energy(numbers, plus, atoms) - repulsion_energy(numbers, minus, atoms)
            ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=2.0e-9, atol=2.0e-10)
    assert_rigid_motion_invariance(coordinates, analytic)


def test_localized_domains_have_constant_fill_for_separated_fragments() -> None:
    fragments = 40
    coordinates = np.asarray(
        [(12.0 * fragment + offset, 0.0, 0.0) for fragment in range(fragments) for offset in (0.0, 1.0)]
    )
    domains = build_localized_domains(
        coordinates,
        tuple(range(len(coordinates))),
        LocalityPolicy(interaction_cutoff_bohr=2.0, buffer_hops=0),
    )

    assert all(len(items) == 2 for items in domains.atom_neighbors)
    assert len(domains.allowed_pairs) == 3 * fragments
    assert domains.fill_fraction < 0.04


def test_sparse_sp2_topology_caches_csr_intersections() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    )
    domains = build_localized_domains(
        coordinates,
        (0, 1, 2),
        LocalityPolicy(interaction_cutoff_bohr=1.1, buffer_hops=0),
    )

    topology = domains.native_sp2_topology()
    assert topology is not None
    assert domains.native_sp2_topology() is topology
    offsets, neighbors, pairs, common_offsets, common_left, common_right = topology
    assert offsets.shape == (domains.norbitals + 1,)
    assert common_offsets.shape == (len(domains.allowed_pairs) + 1,)
    assert neighbors.shape == pairs.shape
    assert common_left.shape == common_right.shape
    assert common_offsets[-1] == len(common_left)
    assert np.all(np.diff(offsets) >= 0)
    assert np.all(np.diff(common_offsets) >= 0)
    assert np.all((pairs >= 0) & (pairs < len(domains.allowed_pairs)))
    assert np.all((common_left >= 0) & (common_left < len(domains.allowed_pairs)))
    assert np.all((common_right >= 0) & (common_right < len(domains.allowed_pairs)))


def test_localized_truncation_reports_exact_discarded_norm() -> None:
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (20.0, 0.0, 0.0)))
    domains = build_localized_domains(
        coordinates,
        (0, 1, 2),
        LocalityPolicy(interaction_cutoff_bohr=2.0, buffer_hops=0),
    )
    matrix = np.asarray(((2.0, 0.2, 0.03), (0.2, 3.0, 0.04), (0.03, 0.04, 4.0)))

    truncated, error_bound = truncate_symmetric_matrix(matrix, domains, threshold=0.1)

    np.testing.assert_allclose(truncated, ((2.0, 0.2, 0.0), (0.2, 3.0, 0.0), (0.0, 0.0, 4.0)))
    np.testing.assert_allclose(error_bound, np.linalg.norm(matrix - truncated))


def test_sparse_local_matrix_and_natural_orbitals_preserve_local_content() -> None:
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (20.0, 0.0, 0.0)))
    domains = build_localized_domains(
        coordinates, (0, 1, 2), LocalityPolicy(interaction_cutoff_bohr=2.0, buffer_hops=0)
    )
    dense = np.asarray(((1.0, 0.2, 0.0), (0.2, 0.8, 0.0), (0.0, 0.0, 0.4)))
    sparse = SparseSymmetricMatrix.from_dense(dense, domains, threshold=1.0e-12)
    vector = np.asarray((0.3, -0.2, 0.7))
    np.testing.assert_allclose(sparse.matvec(vector), dense @ vector, atol=0.0)
    occupations, coefficients = local_natural_orbitals(dense, (0, 1), occupation_threshold=0.1)
    np.testing.assert_allclose(coefficients.T @ coefficients, np.eye(2), atol=2.0e-15)
    np.testing.assert_allclose(np.sum(occupations), np.trace(dense[:2, :2]), atol=2.0e-15)


def test_localized_restart_is_fingerprinted_and_round_trips(tmp_path) -> None:
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.4, 0.0, 0.0)))
    fingerprint = geometry_fingerprint((1, 1), coordinates, (0, 1))
    restart = LocalizedRestart(fingerprint, np.eye(2), np.zeros(2), 2, 1)
    target = tmp_path / "restart.npz"
    restart.save(target)
    loaded = LocalizedRestart.load(target)
    loaded.validate(fingerprint, 2)
    np.testing.assert_array_equal(loaded.density, restart.density)
    with np.testing.assert_raises_regex(ValueError, "fingerprint mismatch"):
        loaded.validate(geometry_fingerprint((1, 1), coordinates + 0.1, (0, 1)), 2)


def test_sp2_mixed_precision_recovers_occupied_projector() -> None:
    rng = np.random.default_rng(7)
    orthogonal, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    eigenvalues = np.asarray((-1.0, -0.7, -0.4, -0.2, 0.3, 0.6, 0.9, 1.4))
    fock = orthogonal @ np.diag(eigenvalues) @ orthogonal.T
    result: PurificationResult = sp2_purify(
        fock,
        4,
        tolerance=2.0e-6,
        mixed_precision=True,
        estimated_gap_hartree=0.5,
    )
    expected = orthogonal[:, :4] @ orthogonal[:, :4].T
    assert result.converged
    assert not result.used_dense_fallback
    np.testing.assert_allclose(result.projector, expected, atol=3.0e-6)
    np.testing.assert_allclose(np.trace(result.projector), 4.0, atol=2.0e-6)


def test_sp2_mixed_precision_polishes_large_projector_in_fp64() -> None:
    rng = np.random.default_rng(37)
    size = 128
    orthogonal, _ = np.linalg.qr(rng.normal(size=(size, size)))
    eigenvalues = np.concatenate(
        (
            np.linspace(-1.2, -0.2, size // 2),
            np.linspace(0.2, 1.3, size // 2),
        )
    )
    fock = orthogonal @ np.diag(eigenvalues) @ orthogonal.T

    result = sp2_purify(
        fock,
        size // 2,
        tolerance=2.0e-7,
        max_iterations=80,
        mixed_precision=True,
        estimated_gap_hartree=0.4,
        product_backend="numpy",
    )

    assert result.converged
    assert result.idempotency_error <= 2.0e-7
    np.testing.assert_allclose(np.trace(result.projector), size // 2, atol=2.0e-7)


def test_mixed_precision_product_keeps_fp64_diagonal_and_symmetry() -> None:
    rng = np.random.default_rng(41)
    matrix = rng.normal(size=(12, 12))
    matrix = 0.5 * (matrix + matrix.T)
    matrix[np.diag_indices_from(matrix)] *= 20.0

    product = mixed_precision_square(matrix)

    np.testing.assert_allclose(product, product.T, atol=0.0)
    np.testing.assert_allclose(product, matrix @ matrix, rtol=2.0e-7, atol=2.0e-6)


def test_requested_accelerator_failure_is_not_silently_hidden(monkeypatch) -> None:
    matrix = np.eye(3)

    def fail(_matrix: np.ndarray) -> np.ndarray:
        raise RuntimeError("synthetic accelerator failure")

    monkeypatch.setattr(
        purification_module,
        "_mixed_precision_square_torch_mps",
        fail,
    )
    with pytest.raises(RuntimeError, match="synthetic accelerator failure"):
        purification_module.mixed_precision_square(matrix, backend="torch-mps")


def test_mixed_precision_product_rejects_relative_asymmetry() -> None:
    matrix = np.asarray(((1.0e6, 2.0), (2.0 + 1.0e-6, 1.0e6)))
    with pytest.raises(ValueError, match="symmetric"):
        mixed_precision_square(matrix)


def test_mps_mixed_precision_product_and_incremental_transform() -> None:
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        pytest.skip("Apple MPS is not available")

    rng = np.random.default_rng(43)
    matrix = rng.normal(size=(16, 16))
    matrix = 0.5 * (matrix + matrix.T)
    matrix[np.diag_indices_from(matrix)] *= 20.0
    product = mixed_precision_square(matrix, backend="torch-mps")
    np.testing.assert_allclose(product, matrix @ matrix, rtol=3.0e-7, atol=4.0e-6)

    transformation = rng.normal(size=(16, 16))
    transform = IncrementalCongruenceTransform(
        transformation,
        mixed_precision=True,
        reset_interval=4,
        product_backend="torch-mps",
    )
    transform.apply(matrix)
    updated = matrix + np.eye(16) * 1.0e-3
    np.testing.assert_allclose(
        transform.apply(updated),
        transformation @ updated @ transformation.T,
        rtol=2.0e-7,
        atol=4.0e-6,
    )
    cached = transform._accelerator_transformation
    assert cached is not None
    transform.apply(updated + np.eye(16) * 1.0e-3)
    assert transform._accelerator_transformation is cached


def test_newton_schulz_inverse_sqrt_matches_spectral_reference() -> None:
    rng = np.random.default_rng(13)
    factor = rng.normal(size=(9, 9))
    overlap = factor @ factor.T + np.eye(9) * 0.5
    result = newton_schulz_inverse_sqrt(overlap)
    values, vectors = np.linalg.eigh(overlap)
    reference = (vectors / np.sqrt(values)) @ vectors.T

    assert result.converged
    assert result.residual <= 5.0e-13
    np.testing.assert_allclose(result.inverse_sqrt, reference, atol=2.0e-13)


def test_incremental_congruence_transform_is_exact_in_fp64_mode() -> None:
    rng = np.random.default_rng(19)
    transformation = rng.normal(size=(6, 6))
    transform = IncrementalCongruenceTransform(
        transformation, mixed_precision=False, reset_interval=4
    )
    matrix = rng.normal(size=(6, 6))
    matrix = 0.5 * (matrix + matrix.T)
    for _ in range(3):
        matrix += np.eye(6) * 0.01
        np.testing.assert_allclose(
            transform.apply(matrix),
            transformation @ matrix @ transformation.T,
            atol=2.0e-14,
        )


def test_energy_weighted_density_can_be_recovered_without_orbitals() -> None:
    overlap = np.asarray(((1.0, 0.12), (0.12, 1.0)))
    fock = np.asarray(((-0.6, -0.18), (-0.18, -0.25)))
    energies, coefficients = solve_generalized_symmetric(fock, overlap)
    occupations = np.asarray((2.0, 0.0))
    density = (coefficients * occupations) @ coefficients.T
    inverse_sqrt = newton_schulz_inverse_sqrt(overlap).inverse_sqrt

    orbital = energy_weighted_density(coefficients, occupations, energies)
    orbital_free = energy_weighted_density_from_fock(fock, density, inverse_sqrt)

    np.testing.assert_allclose(orbital_free, orbital, atol=2.0e-13)


def test_integrated_iscf_sp2_matches_diagonalization_and_falls_back_for_open_shell() -> None:
    coordinates = np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37)))
    diagonal = GFN2Calculator(("H", "H"), density_solver="diagonalization").evaluate(
        coordinates
    )
    purified = GFN2Calculator(
        ("H", "H"), density_solver="sp2", dense_sp2_min_orbitals=1
    ).evaluate(coordinates)
    open_shell = GFN2Calculator(
        ("H",), multiplicity=2, density_solver="sp2", dense_sp2_min_orbitals=1
    ).evaluate(np.zeros((1, 3)))

    assert purified.density_solver == "dense-sp2"
    assert open_shell.density_solver == "diagonalization"
    np.testing.assert_allclose(purified.energy_hartree, diagonal.energy_hartree, atol=2.0e-12)
    np.testing.assert_allclose(
        purified.gradient_hartree_per_bohr,
        diagonal.gradient_hartree_per_bohr,
        atol=2.0e-10,
    )


def test_batch_and_implicit_differentiation_interfaces_are_consistent() -> None:
    calculator = GFN2Calculator(("H", "H"))
    coordinates = np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37)))
    batch = calculator.evaluate_batch(np.stack((coordinates, coordinates)), workers=2)
    np.testing.assert_allclose(batch[0].energy_hartree, batch[1].energy_hartree, atol=0.0)
    compact = calculator.evaluate_batch(
        np.stack((coordinates, coordinates)),
        workers=2,
        retain_electronic_state=False,
    )
    assert all(isinstance(result, GFN2EnergyGradientResult) for result in compact)
    assert not hasattr(compact[0], "density")
    np.testing.assert_allclose(compact[0].energy_hartree, batch[0].energy_hartree)

    state_jacobian = np.asarray(((0.2, 0.1), (-0.1, 0.3)))
    parameter_jacobian = np.asarray(((1.0, 0.2), (0.4, -0.3)))
    cotangent = np.asarray((0.7, -0.2))
    result = implicit_fixed_point_vjp(
        state_jacobian, parameter_jacobian, cotangent
    )
    expected = parameter_jacobian.T @ np.linalg.solve(
        (np.eye(2) - state_jacobian).T, cotangent
    )
    np.testing.assert_allclose(result.parameter_cotangent, expected, atol=2.0e-15)
    assert result.residual <= 2.0e-15


def test_optional_torch_adapter_uses_the_analytic_coordinate_gradient() -> None:
    torch = __import__("pytest").importorskip("torch")
    calculator = GFN2Calculator(("H", "H"))
    model = DifferentiableGFN2Model(calculator)
    coordinates = torch.tensor(
        ((0.0, 0.0, -0.37), (0.0, 0.0, 0.37)),
        dtype=torch.float64,
        requires_grad=True,
    )
    energy = model.torch_energy(coordinates)
    energy.backward()
    reference = calculator.evaluate(coordinates.detach().numpy())

    np.testing.assert_allclose(
        coordinates.grad.detach().numpy(),
        reference.gradient_hartree_per_bohr / 0.529177210903,
        atol=2.0e-12,
    )


def test_sp2_small_gap_uses_explicit_dense_fallback() -> None:
    fock = np.diag((-0.5, -1.0e-5, 1.0e-5, 0.7))
    result = sp2_purify(
        fock, 2, estimated_gap_hartree=2.0e-5, minimum_gap_hartree=1.0e-3
    )
    assert result.converged
    assert result.used_dense_fallback
    np.testing.assert_allclose(result.projector, np.diag((1.0, 1.0, 0.0, 0.0)))


def test_sparse_sp2_matches_dense_projector_with_constant_fragment_fill(monkeypatch) -> None:
    import matrix_gfn2.locality as locality_module

    block = np.asarray(
        ((-0.8, 0.12, 0.05, 0.02), (0.12, -0.4, 0.03, -0.04),
         (0.05, 0.03, 0.3, -0.08), (0.02, -0.04, -0.08, 0.9))
    )
    fragments = 16
    fock = np.kron(np.eye(fragments), block)
    coordinates = np.asarray(
        [(20.0 * fragment, 0.0, 0.0) for fragment in range(fragments) for _ in range(4)]
    )
    domains = build_localized_domains(
        coordinates,
        tuple(range(4 * fragments)),
        LocalityPolicy(interaction_cutoff_bohr=1.0, buffer_hops=0),
    )
    sparse_fock = SparseSymmetricMatrix.from_dense(fock, domains, threshold=1.0e-14)
    eigenvalues = np.linalg.eigvalsh(fock)
    result = sp2_purify_sparse(
        sparse_fock,
        2 * fragments,
        domains,
        lower_bound_hartree=float(eigenvalues[0] - 0.1),
        upper_bound_hartree=float(eigenvalues[-1] + 0.1),
        tolerance=1.0e-9,
    )
    dense = sp2_purify(fock, 2 * fragments, tolerance=1.0e-9, mixed_precision=False)

    assert result.converged
    assert result.projector.nonzero_count <= 16 * fragments
    np.testing.assert_allclose(result.projector.to_dense(), dense.projector, atol=2.0e-9)

    direct_domains = build_localized_domains(
        coordinates,
        tuple(range(4 * fragments)),
        LocalityPolicy(interaction_cutoff_bohr=1.0, buffer_hops=0),
    )
    monkeypatch.setattr(
        locality_module, "_SPARSE_SP2_PRECOMPUTE_MAX_BYTES", 0
    )
    topology = direct_domains.native_sp2_topology()
    assert topology is not None and len(topology) == 3
    direct = sp2_purify_sparse(
        sparse_fock,
        2 * fragments,
        direct_domains,
        lower_bound_hartree=float(eigenvalues[0] - 0.1),
        upper_bound_hartree=float(eigenvalues[-1] + 0.1),
        tolerance=1.0e-9,
    )
    assert direct.converged
    np.testing.assert_allclose(direct.projector.to_dense(), dense.projector, atol=2.0e-9)
    object.__setattr__(direct_domains, "native_threads", 4)
    threaded_direct = sp2_purify_sparse(
        sparse_fock,
        2 * fragments,
        direct_domains,
        lower_bound_hartree=float(eigenvalues[0] - 0.1),
        upper_bound_hartree=float(eigenvalues[-1] + 0.1),
        tolerance=1.0e-9,
    )
    assert threaded_direct.converged
    np.testing.assert_allclose(
        threaded_direct.projector.to_dense(), direct.projector.to_dense(), atol=2.0e-12
    )


def test_sparse_inverse_sqrt_matches_dense_disconnected_fragments() -> None:
    block = np.asarray(((1.0, 0.12, 0.03), (0.12, 1.0, 0.08), (0.03, 0.08, 1.0)))
    fragments = 12
    overlap = np.kron(np.eye(fragments), block)
    coordinates = np.asarray(
        [(20.0 * fragment, 0.0, 0.0) for fragment in range(fragments) for _ in range(3)]
    )
    domains = build_localized_domains(
        coordinates,
        tuple(range(3 * fragments)),
        LocalityPolicy(interaction_cutoff_bohr=1.0, buffer_hops=0),
    )
    sparse_overlap = SparseSymmetricMatrix.from_dense(
        overlap, domains, threshold=0.0
    )
    result = sparse_newton_schulz_inverse_sqrt(
        sparse_overlap,
        domains,
        tolerance=1.0e-9,
        truncation_threshold=0.0,
    )

    assert result.converged
    assert result.inverse_sqrt.nonzero_count <= 9 * fragments
    np.testing.assert_allclose(
        result.inverse_sqrt.to_dense(),
        newton_schulz_inverse_sqrt(overlap).inverse_sqrt,
        atol=2.0e-10,
    )


def test_sparse_inverse_sqrt_iterations_remain_bounded_with_system_size() -> None:
    block = np.asarray(((1.0, 0.12, 0.03), (0.12, 1.0, 0.08), (0.03, 0.08, 1.0)))
    iteration_counts = []
    for fragments in (12, 120, 600):
        coordinates = np.asarray(
            [
                (20.0 * fragment, 0.0, 0.0)
                for fragment in range(fragments)
                for _ in range(3)
            ]
        )
        domains = build_localized_domains(
            coordinates,
            tuple(range(3 * fragments)),
            LocalityPolicy(interaction_cutoff_bohr=1.0, buffer_hops=0),
        )
        overlap = SparseSymmetricMatrix.from_dense(
            np.kron(np.eye(fragments), block), domains, threshold=0.0
        )
        result = sparse_newton_schulz_inverse_sqrt(
            overlap, domains, tolerance=1.0e-9, truncation_threshold=0.0
        )
        assert result.converged
        iteration_counts.append(result.iterations)

    assert max(iteration_counts) <= min(iteration_counts) + 1


def test_sparse_matrix_product_is_thread_count_invariant() -> None:
    coordinates = np.asarray(
        [(4.0 * atom, 0.0, 0.0) for atom in range(8)]
    )
    domains = build_localized_domains(
        coordinates,
        tuple(range(8)),
        LocalityPolicy(interaction_cutoff_bohr=9.0, buffer_hops=0),
    )
    generator = np.random.default_rng(841)
    left_dense = generator.normal(size=(8, 8))
    right_dense = generator.normal(size=(8, 8))
    left_dense = 0.5 * (left_dense + left_dense.T)
    right_dense = 0.5 * (right_dense + right_dense.T)
    left = SparseSymmetricMatrix.from_dense(left_dense, domains, threshold=0.0)
    right = SparseSymmetricMatrix.from_dense(right_dense, domains, threshold=0.0)

    object.__setattr__(domains, "native_threads", 1)
    serial, serial_discarded = left.product(right, domains, threshold=1.0e-8)
    object.__setattr__(domains, "native_threads", 4)
    parallel, parallel_discarded = left.product(right, domains, threshold=1.0e-8)

    np.testing.assert_array_equal(parallel.rows, serial.rows)
    np.testing.assert_array_equal(parallel.columns, serial.columns)
    np.testing.assert_allclose(parallel.values, serial.values, rtol=0.0, atol=1.0e-15)
    assert parallel_discarded == pytest.approx(serial_discarded, rel=1.0e-15)
    expected = 0.5 * (left.to_dense() @ right.to_dense() + right.to_dense() @ left.to_dense())
    expected_sparse = SparseSymmetricMatrix.from_dense(
        expected, domains, threshold=1.0e-8
    )
    np.testing.assert_allclose(parallel.to_dense(), expected_sparse.to_dense(), atol=1.0e-13)


def test_threaded_normalized_multipole_pairs_share_prepared_shell_tables() -> None:
    from matrix_gfn2 import _gfn2_native

    centers = np.repeat(
        np.asarray(((0.0, 0.0, 0.0), (1.2, 0.1, 0.0),
                    (2.4, 0.2, 0.1), (3.6, 0.0, 0.2))),
        2,
        axis=0,
    )
    angular = np.asarray(
        [(0, 0, 0), (1, 0, 0)] * 4, dtype=np.int64
    )
    exponents = np.ones((8, 1), dtype=float)
    coefficients = np.ones((8, 1), dtype=float)
    counts = np.ones(8, dtype=np.int64)
    left, right = np.tril_indices(8)
    left = left.astype(np.int32)
    right = right.astype(np.int32)
    norms = np.ones(8, dtype=float)
    origin = np.zeros(3, dtype=float)

    serial = _gfn2_native.multipole_pair_batch(
        centers, angular, exponents, coefficients, counts,
        left, right, norms, origin, 1, 1,
    )
    threaded = _gfn2_native.multipole_pair_batch(
        centers, angular, exponents, coefficients, counts,
        left, right, norms, origin, 4, 1,
    )

    for expected, actual in zip(serial, threaded, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-14)


def test_sparse_congruence_density_and_pulay_matrix_match_dense() -> None:
    block = np.asarray(
        ((-0.8, 0.12, 0.05, 0.02), (0.12, -0.4, 0.03, -0.04),
         (0.05, 0.03, 0.3, -0.08), (0.02, -0.04, -0.08, 0.9))
    )
    fragments = 10
    fock = np.kron(np.eye(fragments), block)
    overlap = np.eye(4 * fragments)
    coordinates = np.asarray(
        [(20.0 * fragment, 0.0, 0.0) for fragment in range(fragments) for _ in range(4)]
    )
    domains = build_localized_domains(
        coordinates,
        tuple(range(4 * fragments)),
        LocalityPolicy(interaction_cutoff_bohr=1.0, buffer_hops=0),
    )
    sparse_fock = SparseSymmetricMatrix.from_dense(fock, domains, threshold=0.0)
    sparse_identity = SparseSymmetricMatrix.from_dense(overlap, domains, threshold=0.0)
    result = sparse_closed_shell_density(
        sparse_fock,
        sparse_identity,
        domains,
        occupied_orbitals=2 * fragments,
        tolerance=1.0e-9,
        truncation_threshold=0.0,
    )
    dense = sp2_purify(fock, 2 * fragments, tolerance=1.0e-9, mixed_precision=False)
    assert result.converged
    np.testing.assert_allclose(result.density.to_dense(), 2.0 * dense.projector, atol=2.0e-9)
    weighted, bound = energy_weighted_density_from_fock_sparse(
        sparse_fock,
        result.orthogonal_projector,
        sparse_identity,
        domains,
        threshold=0.0,
    )
    reference = energy_weighted_density_from_fock(
        fock, result.density.to_dense(), overlap
    )
    assert bound == 0.0
    np.testing.assert_allclose(weighted.to_dense(), reference, atol=2.0e-9)


def test_incremental_sparse_projector_matches_complete_sp2() -> None:
    block = np.asarray(
        ((-0.9, 0.08, 0.02, 0.0), (0.08, -0.35, 0.03, 0.01),
         (0.02, 0.03, 0.4, -0.06), (0.0, 0.01, -0.06, 0.95))
    )
    fragments = 40
    fock = np.kron(np.eye(fragments), block)
    coordinates = np.asarray(
        [(20.0 * fragment, 0.0, 0.0)
         for fragment in range(fragments) for _ in range(4)]
    )
    domains = build_localized_domains(
        coordinates,
        tuple(range(4 * fragments)),
        LocalityPolicy(interaction_cutoff_bohr=1.0, buffer_hops=0),
    )
    identity = SparseSymmetricMatrix.from_dense(
        np.eye(4 * fragments), domains, threshold=0.0
    )
    initial = sparse_closed_shell_density(
        SparseSymmetricMatrix.from_dense(fock, domains, threshold=0.0),
        identity, domains, 2 * fragments,
        tolerance=1.0e-9, truncation_threshold=0.0,
    )
    perturbed = fock.copy()
    perturbed[0, 0] += 2.0e-5
    sparse_perturbed = SparseSymmetricMatrix.from_dense(
        perturbed, domains, threshold=0.0
    )
    incremental = sparse_closed_shell_density(
        sparse_perturbed, identity, domains, 2 * fragments,
        tolerance=1.0e-9, truncation_threshold=0.0,
        projector_state=initial.projector_state,
    )
    complete = sparse_closed_shell_density(
        sparse_perturbed, identity, domains, 2 * fragments,
        tolerance=1.0e-9, truncation_threshold=0.0,
    )
    assert incremental.used_incremental_projector
    assert not incremental.incremental_fallback
    np.testing.assert_allclose(
        incremental.density.to_dense(), complete.density.to_dense(), atol=2.0e-10
    )


def test_auto_sparse_route_rejects_dense_domains(monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(
        GFN2Calculator,
        "_single_point",
        lambda self, coordinates, compute_cm5=False, density_policy=None: SimpleNamespace(
            converged=True, route="diagonalization"
        ),
    )
    monkeypatch.setattr(
        GFN2Calculator,
        "_single_point_sparse",
        lambda self, coordinates, domains=None: SimpleNamespace(
            converged=True, route="sparse-sp2"
        ),
    )
    atoms = ("H",) * 20
    calculator = GFN2Calculator(
        atoms, sparse_sp2_min_orbitals=1,
        sparse_sp2_maximum_fill_fraction=0.25,
    )
    compact = calculator.evaluate(np.zeros((20, 3)))
    assert compact.route == "diagonalization"
    assert calculator._last_sparse_routing["fill_fraction"] == pytest.approx(1.0)
    extended = calculator.evaluate(
        np.column_stack((20.0 * np.arange(20), np.zeros((20, 2))))
    )
    assert extended.route == "sparse-sp2"
    assert calculator._last_sparse_routing["fill_fraction"] < 0.25


def test_sparse_variational_gradient_contraction_matches_dense_tensor() -> None:
    rng = np.random.default_rng(91)
    size, natoms = 8, 4
    coordinates = np.zeros((natoms, 3))
    assignment = np.repeat(np.arange(natoms), 2)
    domains = build_localized_domains(
        coordinates, assignment,
        LocalityPolicy(interaction_cutoff_bohr=1.0, buffer_hops=0),
    )
    rows, columns = domains.allowed_pair_arrays()
    dense_p = rng.normal(size=(size, size)); dense_p = 0.5 * (dense_p + dense_p.T)
    dense_w = rng.normal(size=(size, size)); dense_w = 0.5 * (dense_w + dense_w.T)
    density = SparseSymmetricMatrix.from_dense(dense_p, domains, threshold=0.0)
    weighted = SparseSymmetricMatrix.from_dense(dense_w, domains, threshold=0.0)
    dl_h = rng.normal(size=(len(rows), 3)); dr_h = rng.normal(size=(len(rows), 3))
    dl_s = rng.normal(size=(len(rows), 3)); dr_s = rng.normal(size=(len(rows), 3))
    left_atoms, right_atoms = assignment[rows], assignment[columns]
    dh = np.zeros((natoms, 3, size, size)); ds = np.zeros_like(dh)
    for pair, (left, right) in enumerate(zip(rows, columns, strict=True)):
        dh[left_atoms[pair], :, left, right] += dl_h[pair]
        dh[right_atoms[pair], :, left, right] += dr_h[pair]
        ds[left_atoms[pair], :, left, right] += dl_s[pair]
        ds[right_atoms[pair], :, left, right] += dr_s[pair]
        if left != right:
            dh[:, :, right, left] = dh[:, :, left, right]
            ds[:, :, right, left] = ds[:, :, left, right]
    explicit = rng.normal(size=(natoms, 3))
    reference = assemble_variational_gradient(
        dense_p, dense_w, VariationalGradientTerms(dh, ds, (explicit,))
    )
    sparse = assemble_variational_gradient_sparse(
        density, weighted, rows, columns, left_atoms, right_atoms,
        dl_h, dr_h, dl_s, dr_s, explicit,
    )
    threaded = assemble_variational_gradient_sparse(
        density, weighted, rows, columns, left_atoms, right_atoms,
        dl_h, dr_h, dl_s, dr_s, explicit, native_threads=2,
    )
    np.testing.assert_allclose(sparse, reference, atol=2.0e-13)
    np.testing.assert_allclose(threaded, reference, atol=2.0e-13)


def test_sparse_indices_and_threaded_congruence_are_compact_and_reproducible(
    monkeypatch,
) -> None:
    rng = np.random.default_rng(217)
    size = 24
    coordinates = np.column_stack((0.2 * np.arange(size), np.zeros((size, 2))))
    domains = build_localized_domains(
        coordinates, tuple(range(size)),
        LocalityPolicy(interaction_cutoff_bohr=10.0, buffer_hops=0),
    )
    assert domains.allowed_pair_arrays()[0].dtype == np.int32
    dense_x = rng.normal(size=(size, size)); dense_x = dense_x @ dense_x.T
    values, vectors = np.linalg.eigh(dense_x)
    dense_x = (vectors * (1.0 / np.sqrt(values))) @ vectors.T
    dense_a = rng.normal(size=(size, size)); dense_a = 0.5 * (dense_a + dense_a.T)
    transform = SparseSymmetricMatrix.from_dense(dense_x, domains, threshold=0.0)
    matrix = SparseSymmetricMatrix.from_dense(dense_a, domains, threshold=0.0)
    assert transform.rows.dtype == np.int32
    object.__setattr__(domains, "native_threads", 1)
    monkeypatch.setenv("MATRIX_GFN2_CONGRUENCE_BLOCK", "8")
    serial, _ = transform.congruence(matrix, domains)
    object.__setattr__(domains, "native_threads", 2)
    threaded, _ = transform.congruence(matrix, domains)
    assert threaded.rows.dtype == np.int32
    np.testing.assert_allclose(threaded.to_dense(), serial.to_dense(), atol=2.0e-13)


def test_sparse_extended_hueckel_matches_dense_pair_pattern() -> None:
    orbitals = (
        _orbital((0.0, 0.0, 0.0), atom_index=0, exponent=1.1),
        _orbital((2.0, 0.1, 0.0), atom_index=1, exponent=1.2),
    )
    coordinates = np.asarray([item.center_bohr for item in orbitals])
    domains = build_localized_domains(
        coordinates, (0, 1),
        LocalityPolicy(interaction_cutoff_bohr=10.0, buffer_hops=0),
    )
    overlap = atomic_multipole_integrals(orbitals)[0]
    sparse_overlap = SparseSymmetricMatrix.from_dense(overlap, domains, threshold=0.0)
    atom_parameters = {
        1: AtomParameters(1.2, 1.0, 1.0, 1.2, 2.2),
        6: AtomParameters(1.5, 4.0, 1.4, 1.6, 2.5),
    }
    orbital_parameters = {
        (1, "1s"): OrbitalParameters(-0.5, 0.02, 0.1),
        (6, "1s"): OrbitalParameters(-0.7, 0.03, 0.2),
    }
    dense = extended_hueckel_hamiltonian(
        overlap, orbitals, (1, 6), coordinates,
        atom_parameters, orbital_parameters,
    )
    sparse = extended_hueckel_hamiltonian_sparse(
        sparse_overlap, orbitals, (1, 6), coordinates,
        atom_parameters, orbital_parameters,
    )
    np.testing.assert_allclose(sparse.to_dense(), dense, atol=1.0e-14)


def test_sparse_atomic_coordination_and_anisotropic_geometry_match_full_pairs() -> None:
    from matrix_gfn2.multipole import prepare_anisotropic_geometry

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (2.0, 0.1, 0.0), (0.2, 3.0, 0.1), (1.0, 0.4, 4.0))
    )
    radii = np.asarray((1.1, 1.3, 1.2, 1.4))
    en = np.asarray((2.2, 2.5, 3.0, 2.0))
    sparse_gfn, gfn_bound = gfn2_coordination_sparse(
        coordinates, radii, cutoff_bohr=20.0
    )
    sparse_d4, d4_bound = d4_coordination_sparse(
        coordinates, radii, en, cutoff_bohr=20.0
    )
    np.testing.assert_allclose(
        sparse_gfn, batched_gfn2_coordination(coordinates, radii), atol=1.0e-15
    )
    np.testing.assert_allclose(
        sparse_d4, batched_d4_coordination(coordinates, radii, en), atol=1.0e-15
    )
    assert gfn_bound == 0.0
    assert d4_bound == 0.0
    parameters = AnisotropicParameters(
        damping_radius_bohr=np.asarray((2.0, 2.1, 2.2, 2.3)),
        dipole_xc=np.ones(4),
        quadrupole_xc=np.ones(4),
    )
    dense = prepare_anisotropic_geometry(coordinates, parameters)
    sparse = prepare_anisotropic_geometry_sparse(
        coordinates, parameters, cutoff_bohr=20.0
    )
    np.testing.assert_array_equal(sparse.left, dense.left)
    np.testing.assert_array_equal(sparse.right, dense.right)
    np.testing.assert_allclose(sparse.displacement, dense.displacement)
    np.testing.assert_allclose(sparse.f3, dense.f3)
    np.testing.assert_allclose(sparse.f5, dense.f5)


def test_hierarchical_scc_exact_limit_and_conservative_energy_bound() -> None:
    from matrix_gfn2.scc import shell_interaction_matrix

    rng = np.random.default_rng(101)
    natoms = 40
    coordinates = rng.normal(size=(natoms, 3)) * 8.0
    hardness = tuple(float(value) for value in rng.choice((0.4, 0.6, 0.8), natoms))
    partition = ShellPartition(
        orbital_shell=tuple(range(natoms)),
        shell_atom=tuple(range(natoms)),
        reference_population=tuple(np.ones(natoms)),
        hardness_hartree=hardness,
        third_order_hartree=tuple(np.zeros(natoms)),
    )
    charges = rng.normal(size=natoms)
    dense = shell_interaction_matrix(coordinates, partition)
    exact = HierarchicalShellInteraction(
        coordinates, partition.shell_atom, hardness,
        opening_angle=0.0, leaf_size=5,
    ).evaluate(charges)
    np.testing.assert_allclose(exact.potential, dense @ charges, atol=2.0e-14)
    assert exact.energy_hartree == pytest.approx(
        0.5 * float(charges @ dense @ charges), abs=2.0e-13
    )
    np.testing.assert_allclose(np.sum(exact.gradient_hartree_per_bohr, axis=0), 0.0, atol=2.0e-14)

    approximate = HierarchicalShellInteraction(
        coordinates, partition.shell_atom, hardness,
        opening_angle=0.45, leaf_size=4,
    ).evaluate(charges)
    error = abs(approximate.energy_hartree - exact.energy_hartree)
    assert approximate.accepted_cluster_pairs > 0
    assert error <= approximate.energy_error_bound_hartree + 1.0e-13
    np.testing.assert_allclose(
        np.sum(approximate.gradient_hartree_per_bohr, axis=0), 0.0, atol=2.0e-14
    )


def test_hierarchical_scc_hessian_vector_matches_gradient_derivative() -> None:
    rng = np.random.default_rng(1101)
    coordinates = rng.normal(size=(12, 3)) * 3.0
    direction = rng.normal(size=coordinates.shape)
    charges = rng.normal(size=12) * 0.1
    hardness = tuple(float(value) for value in rng.choice((0.4, 0.7), 12))
    shell_atom = tuple(range(12))
    operator = HierarchicalShellInteraction(
        coordinates, shell_atom, hardness, opening_angle=0.0, leaf_size=4
    )
    analytic = operator.hessian_vector_product(charges, direction)
    step = 1.0e-5
    plus = HierarchicalShellInteraction(
        coordinates + step * direction,
        shell_atom,
        hardness,
        opening_angle=0.0,
        leaf_size=4,
    ).evaluate(charges).gradient_hartree_per_bohr
    minus = HierarchicalShellInteraction(
        coordinates - step * direction,
        shell_atom,
        hardness,
        opening_angle=0.0,
        leaf_size=4,
    ).evaluate(charges).gradient_hartree_per_bohr
    np.testing.assert_allclose(
        analytic, (plus - minus) / (2.0 * step), atol=3.0e-10, rtol=3.0e-9
    )
    np.testing.assert_allclose(np.sum(analytic, axis=0), 0.0, atol=2.0e-14)


def test_hierarchical_scc_potential_direction_matches_energy_kernel() -> None:
    rng = np.random.default_rng(1102)
    coordinates = rng.normal(size=(16, 3)) * 3.0
    direction = rng.normal(size=coordinates.shape)
    charges = rng.normal(size=16) * 0.1
    charge_direction = rng.normal(size=16) * 0.03
    hardness = tuple(float(value) for value in rng.choice((0.4, 0.7), 16))
    shell_atom = tuple(range(16))
    operator = HierarchicalShellInteraction(
        coordinates, shell_atom, hardness, opening_angle=0.0, leaf_size=4
    )
    analytic = operator.potential_direction(charges, charge_direction, direction)
    step = 1.0e-5
    displaced = []
    for sign in (-1.0, 1.0):
        displaced.append(
            HierarchicalShellInteraction(
                coordinates + sign * step * direction,
                shell_atom,
                hardness,
                opening_angle=0.0,
                leaf_size=4,
            ).evaluate(
                charges + sign * step * charge_direction,
                compute_gradient=False,
            ).potential
        )
    np.testing.assert_allclose(
        analytic,
        (displaced[1] - displaced[0]) / (2.0 * step),
        atol=2.0e-11,
        rtol=2.0e-10,
    )


def test_fmm_softened_scc_matches_dense_with_complete_correction_domain() -> None:
    pytest.importorskip("fmm3dpy")
    from matrix_gfn2.gradients import frozen_charge_scc_gradient
    from matrix_gfn2.scc import shell_interaction_matrix

    rng = np.random.default_rng(111)
    coordinates = rng.normal(size=(24, 3)) * 5.0
    # Two coincident shell sources per atom exercise the grouped-source path.
    shell_atom = tuple(np.repeat(np.arange(24), 2))
    hardness = tuple(float(value) for value in rng.choice((0.4, 0.7), 48))
    partition = ShellPartition(
        orbital_shell=tuple(range(48)), shell_atom=shell_atom,
        reference_population=tuple(np.ones(48)), hardness_hartree=hardness,
        third_order_hartree=tuple(np.zeros(48)),
    )
    charges = rng.normal(size=48) * 0.1
    dense = shell_interaction_matrix(coordinates, partition)
    fmm = FMMShellInteraction(
        coordinates, shell_atom, hardness,
        precision=1.0e-12, correction_cutoff_bohr=100.0,
    ).evaluate(charges)
    np.testing.assert_allclose(fmm.potential, dense @ charges, atol=2.0e-11)
    assert fmm.energy_hartree == pytest.approx(
        0.5 * float(charges @ dense @ charges), abs=2.0e-11
    )
    np.testing.assert_allclose(
        np.sum(fmm.gradient_hartree_per_bohr, axis=0), 0.0, atol=2.0e-12
    )
    np.testing.assert_allclose(
        fmm.gradient_hartree_per_bohr,
        frozen_charge_scc_gradient(coordinates, charges, partition),
        atol=2.0e-11,
    )


def test_fmm_softened_scc_far_field_is_not_truncated_and_is_translation_invariant() -> None:
    pytest.importorskip("fmm3dpy")
    rng = np.random.default_rng(112)
    coordinates = rng.normal(size=(96, 3)) * 12.0
    shell_atom = tuple(range(len(coordinates)))
    hardness = tuple(float(value) for value in rng.choice((0.4, 0.7), 96))
    charges = rng.normal(size=96) * 0.05
    charges -= np.mean(charges)
    options = dict(
        precision=1.0e-12,
        correction_cutoff_bohr=0.0,
        correction_opening_angle=0.45,
        correction_leaf_size=4,
    )
    reference = FMMShellInteraction(
        coordinates, shell_atom, hardness, **options
    ).evaluate(charges)
    displaced = FMMShellInteraction(
        coordinates + np.asarray((7.2, -3.1, 4.6)), shell_atom, hardness, **options
    ).evaluate(charges)

    assert reference.accepted_cluster_pairs > 1
    np.testing.assert_allclose(displaced.potential, reference.potential, atol=2.0e-11)
    assert displaced.energy_hartree == pytest.approx(reference.energy_hartree, abs=2.0e-12)
    np.testing.assert_allclose(
        displaced.gradient_hartree_per_bohr,
        reference.gradient_hartree_per_bohr,
        atol=2.0e-11,
    )
    np.testing.assert_allclose(
        np.sum(reference.gradient_hartree_per_bohr, axis=0), 0.0, atol=2.0e-12
    )


def test_fmm_reuses_exact_linear_charge_span_without_freezing_potential() -> None:
    pytest.importorskip("fmm3dpy")
    rng = np.random.default_rng(113)
    coordinates = rng.normal(size=(32, 3)) * 4.0
    shell_atom = tuple(range(len(coordinates)))
    hardness = tuple(float(value) for value in rng.choice((0.4, 0.7), 32))
    operator = FMMShellInteraction(
        coordinates, shell_atom, hardness,
        precision=1.0e-12, correction_cutoff_bohr=100.0,
    )
    first = rng.normal(size=32) * 0.05
    second = rng.normal(size=32) * 0.05
    first_result = operator.evaluate(first, compute_gradient=False)
    second_result = operator.evaluate(second, compute_gradient=False)
    combined = 0.37 * first - 1.21 * second
    reused = operator.evaluate(combined, compute_gradient=False)
    np.testing.assert_allclose(
        reused.potential,
        0.37 * first_result.potential - 1.21 * second_result.potential,
        atol=2.0e-12,
    )
    assert reused.accepted_cluster_pairs == 0
    exact = operator.evaluate(combined, compute_gradient=True)
    np.testing.assert_allclose(exact.potential, reused.potential, atol=2.0e-11)


def test_sparse_diis_matches_dense_affine_extrapolation() -> None:
    from matrix_gfn2 import SparseDIIS, SparseSymmetricMatrix

    domains = build_localized_domains(
        np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))),
        (0, 1),
        LocalityPolicy(interaction_cutoff_bohr=5.0),
    )
    diis = SparseDIIS(maximum_size=3)
    for scale in (1.0, 0.5, 0.25, 0.125):
        fock = np.asarray(((scale, 0.2 * scale), (0.2 * scale, -scale)))
        residual = np.asarray(((0.1 * scale, scale), (scale, -0.1 * scale)))
        diis.append(
            SparseSymmetricMatrix.from_dense(fock, domains, threshold=0.0),
            SparseSymmetricMatrix.from_dense(residual, domains, threshold=0.0),
        )
    extrapolated = diis.extrapolate()

    assert len(diis.focks) == 3
    assert extrapolated.shape == (2, 2)
    np.testing.assert_allclose(np.asarray(extrapolated), np.asarray(extrapolated).T)
    assert extrapolated.frobenius_norm() < diis.focks[-2].frobenius_norm()


def test_sparse_diis_compacts_and_interns_large_history_storage() -> None:
    from matrix_gfn2 import SparseDIIS, SparseSymmetricMatrix

    domains = build_localized_domains(
        np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))),
        (0, 1),
        LocalityPolicy(interaction_cutoff_bohr=5.0),
    )
    matrix = SparseSymmetricMatrix.from_dense(
        np.asarray(((1.0, 0.2), (0.2, -1.0))), domains, threshold=0.0
    )
    residual = SparseSymmetricMatrix.from_dense(
        np.asarray(((0.1, 0.3), (0.3, -0.1))), domains, threshold=0.0
    )
    diis = SparseDIIS(
        maximum_size=3, store_residual_float32=True, compact_indices=True
    )
    diis.append(matrix, residual)
    diis.append(matrix, residual)

    assert diis.focks[0].rows.dtype == np.int32
    assert diis.residuals[0].values.dtype == np.float32
    assert diis.focks[0].rows is diis.focks[1].rows
    assert diis.focks[0].rows is diis.residuals[0].rows
    assert diis.focks[0]._native_topology is diis.focks[1]._native_topology
    assert np.isfinite(diis.extrapolate().frobenius_norm())


def test_sparse_lazy_mayer_bond_orders_match_dense_reference() -> None:
    from matrix_gfn2 import SparseSymmetricMatrix, sparse_mayer_bond_orders
    from matrix_gfn2.calculator import _bond_orders

    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    domains = build_localized_domains(
        coordinates, (0, 0, 1, 1),
        LocalityPolicy(interaction_cutoff_bohr=5.0),
    )
    overlap = np.asarray(
        ((1.0, 0.1, 0.2, 0.05), (0.1, 1.0, 0.03, 0.18),
         (0.2, 0.03, 1.0, 0.12), (0.05, 0.18, 0.12, 1.0))
    )
    density = np.asarray(
        ((0.8, 0.1, 0.3, 0.02), (0.1, 0.7, 0.04, 0.2),
         (0.3, 0.04, 0.6, 0.09), (0.02, 0.2, 0.09, 0.9))
    )
    sparse = sparse_mayer_bond_orders(
        SparseSymmetricMatrix.from_dense(density, domains, threshold=0.0),
        SparseSymmetricMatrix.from_dense(overlap, domains, threshold=0.0),
        (0, 0, 1, 1),
    )

    assert sparse.shape == (2, 2)
    np.testing.assert_allclose(
        np.asarray(sparse), _bond_orders(density, overlap, (0, 0, 1, 1)), atol=1.0e-14
    )


def test_calculator_sparse_route_returns_lazy_observables_with_dense_parity(monkeypatch) -> None:
    from matrix_gfn2 import LazyAtomicPairMatrix

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.0, 0.757, 0.586), (0.0, -0.757, 0.586))
    )
    dense = GFN2Calculator(
        ("O", "H", "H"), density_solver="diagonalization"
    ).evaluate(coordinates)
    sparse_calculator = GFN2Calculator(
        ("O", "H", "H"),
        density_solver="sparse-sp2",
        sparse_sp2_min_orbitals=1,
    )
    monkeypatch.setattr(
        sparse_calculator,
        "_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("dense model constructor entered")
        ),
    )
    sparse = sparse_calculator.evaluate(coordinates)

    assert isinstance(sparse.density, SparseSymmetricMatrix)
    assert isinstance(sparse.bond_orders, LazyAtomicPairMatrix)
    # TBLite's shared stopping test terminates at a finite multipole residual;
    # the independent SP2 and eigensolver paths need not agree to roundoff.
    assert sparse.energy_hartree == pytest.approx(dense.energy_hartree, abs=1.0e-9)
    assert sparse_calculator._last_scf_trace[-1]["convergence_metric"] == "tblite"
    assert sparse_calculator._last_scf_trace[-1]["convergence_residual"] < 2.0e-5
    assert sparse_calculator._last_scf_trace[-1]["energy_residual_hartree"] < 1.0e-6
    np.testing.assert_allclose(np.asarray(sparse.density), dense.density, atol=3.0e-5)
    np.testing.assert_allclose(
        np.asarray(sparse.bond_orders), dense.bond_orders, atol=2.0e-5
    )


def test_sparse_route_can_retain_pair_packed_projector_state() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.0, 0.757, 0.586), (0.0, -0.757, 0.586))
    )
    result = GFN2Calculator(
        ("O", "H", "H"),
        density_solver="sparse-sp2",
        sparse_sp2_min_orbitals=1,
    ).evaluate(
        coordinates,
        compute_bond_orders=False,
        retain_local_projectors=True,
    )
    state = result.sparse_projector_state
    assert state is not None
    assert state.size == len(state.ao_atom)
    assert len(state.projector_values) <= len(state.domain_rows)
    assert len(state.fock_values) <= len(state.domain_rows)
    assert state.truncation_bound >= 0.0


def test_closed_shell_defaults_to_tblite_scf_thresholds_and_allows_overrides() -> None:
    from matrix_gfn2.interface import Calculator

    positions = np.asarray(((0.0, 0.0, 0.0), (0.0, 1.4, 0.0)))
    library = Calculator("GFN2-xTB", (1, 1), positions)
    assert library._calculator.scf_convergence_mode == "tblite"
    assert library._calculator.scf_energy_tolerance_hartree == pytest.approx(1.0e-6)
    assert library._calculator.scf_mixer_tolerance == pytest.approx(2.0e-5)
    assert library._calculator.maximum_scf_iterations == 250
    library.set("scf-energy-tolerance", 3.0e-7)
    library.set("scf-mixer-tolerance", 4.0e-6)
    library.set("max-iter", 175)
    assert library._calculator.scf_energy_tolerance_hartree == pytest.approx(3.0e-7)
    assert library._calculator.scf_mixer_tolerance == pytest.approx(4.0e-6)
    assert library._calculator.maximum_scf_iterations == 175


def test_explicit_sparse_route_fails_closed_for_embedding() -> None:
    calculator = GFN2Calculator(
        ("H", "H"), density_solver="sparse-sp2",
        point_charges_electron=(0.1,),
        point_charge_coordinates_angstrom=np.asarray(((4.0, 0.0, 0.0),)),
    )
    with pytest.raises(ValueError, match="end-to-end sparse-sp2"):
        calculator.evaluate(np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37))))


def test_pair_packed_camm_derivatives_match_dense_contraction() -> None:
    from matrix_gfn2.gradients import atomic_multipole_derivatives
    from matrix_gfn2.multipole import anisotropic_fock_derivatives_sparse

    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.4, 0.2, -0.1)))
    basis = build_molecular_basis((6, 8), coordinates, load_gfn2_parameters())
    domains = build_localized_domains(
        coordinates, basis.spherical_atom,
        LocalityPolicy(interaction_cutoff_bohr=100.0),
    )
    cart_domains = build_localized_domains(
        coordinates, tuple(item.atom_index for item in basis.cartesian_orbitals),
        LocalityPolicy(interaction_cutoff_bohr=100.0),
    )
    cart = sparse_atomic_multipole_integrals(
        basis.cartesian_orbitals, *cart_domains.allowed_pair_arrays()
    )
    cart_threaded = sparse_atomic_multipole_integrals(
        basis.cartesian_orbitals,
        *cart_domains.allowed_pair_arrays(),
        native_threads=2,
    )
    np.testing.assert_array_equal(cart_threaded.rows, cart.rows)
    np.testing.assert_allclose(cart_threaded.overlap, cart.overlap, atol=0.0)
    np.testing.assert_allclose(cart_threaded.dipole, cart.dipole, atol=0.0)
    np.testing.assert_allclose(
        cart_threaded.left_derivatives, cart.left_derivatives, atol=0.0
    )
    integrals = basis.transform_sparse_multipoles(cart, domains)
    operators = prepare_sparse_cumulative_multipole_operators(
        integrals, coordinates, basis.spherical_atom
    )
    rng = np.random.default_rng(177)
    qpot = rng.normal(size=2); mupot = rng.normal(size=(2, 3)); tpot = rng.normal(size=(2, 3, 3))
    left, right = anisotropic_fock_derivatives_sparse(
        integrals, operators, coordinates, qpot, mupot, tpot
    )
    density = rng.normal(size=(basis.norbitals, basis.norbitals)); density = 0.5 * (density + density.T)
    values = density[integrals.rows, integrals.columns]
    factor = np.where(integrals.rows == integrals.columns, 1.0, 2.0)
    sparse_gradient = np.zeros_like(coordinates)
    np.add.at(sparse_gradient, operators.left_atom, factor[:, None] * values[:, None] * left)
    np.add.at(sparse_gradient, operators.right_atom, factor[:, None] * values[:, None] * right)

    overlap, dipole, second = atomic_multipole_integrals(basis.cartesian_orbitals)
    overlap = basis.transform_matrix(overlap)
    transform = basis.cartesian_to_spherical
    dipole = transform.T @ dipole @ transform; second = transform.T @ second @ transform
    cds, cdd, cd2 = atomic_multipole_integral_derivatives(basis.cartesian_orbitals)
    ds = transform.T @ cds @ transform; dd = transform.T @ cdd @ transform; d2 = transform.T @ cd2 @ transform
    dq, dmu, dtheta = atomic_multipole_derivatives(
        density, overlap, ds, dipole, dd, second, d2, coordinates, basis.spherical_atom
    )
    dense_gradient = np.einsum("a,axk->xk", qpot, dq)
    dense_gradient += np.einsum("ac,acxk->xk", mupot, dmu)
    dense_gradient += np.einsum("abc,abcxk->xk", tpot, dtheta)
    np.testing.assert_allclose(sparse_gradient, dense_gradient, atol=2.0e-11)


def test_pair_packed_extended_hueckel_derivatives_match_dense_tensor() -> None:
    from matrix_gfn2.calculator import _OrbitalMetadata, _covalent_radii
    from matrix_gfn2.hamiltonian import extended_hueckel_hamiltonian_derivative, extended_hueckel_hamiltonian_derivatives_sparse

    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.5, 0.1, 0.2)))
    numbers = (6, 8); parameters = load_gfn2_parameters()
    basis = build_molecular_basis(numbers, coordinates, parameters)
    domains = build_localized_domains(coordinates, basis.spherical_atom, LocalityPolicy(interaction_cutoff_bohr=100.0))
    cart_domains = build_localized_domains(coordinates, tuple(item.atom_index for item in basis.cartesian_orbitals), LocalityPolicy(interaction_cutoff_bohr=100.0))
    cart = sparse_atomic_multipole_integrals(basis.cartesian_orbitals, *cart_domains.allowed_pair_arrays())
    integrals = basis.transform_sparse_multipoles(cart, domains)
    atom_parameters = {z: AtomParameters(parameters.elements[z].repulsion_exponent, parameters.elements[z].effective_nuclear_charge, _covalent_radii()[z - 1], 2.0, parameters.elements[z].electronegativity) for z in numbers}
    orbital_parameters = {}
    metadata = []
    for atom, shell in zip(basis.spherical_atom, basis.spherical_shell, strict=True):
        item = next(value for value in parameters.elements[numbers[atom]].shells if value.label == shell)
        metadata.append(_OrbitalMetadata(atom, shell, item.slater_exponent))
        orbital_parameters[(numbers[atom], shell)] = OrbitalParameters(item.level_hartree, item.coordination_shift_hartree, item.polynomial)
    cn = coordination_numbers(numbers, coordinates, atom_parameters)
    jacobian = coordination_number_jacobian(numbers, coordinates, atom_parameters)
    sparse = extended_hueckel_hamiltonian_derivatives_sparse(integrals, metadata, numbers, coordinates, atom_parameters, orbital_parameters, cn)
    assembled = np.zeros((2, 3, basis.norbitals, basis.norbitals))
    for pair, (row, column) in enumerate(zip(integrals.rows, integrals.columns, strict=True)):
        value = np.zeros((2, 3)); la = basis.spherical_atom[row]; ra = basis.spherical_atom[column]
        value[la] += sparse.left[pair]; value[ra] += sparse.right[pair]
        value += sparse.coordination_left[pair] * jacobian[la]
        value += sparse.coordination_right[pair] * jacobian[ra]
        assembled[:, :, row, column] = value
        assembled[:, :, column, row] = value
    transform = basis.cartesian_to_spherical
    overlap, _, _ = atomic_multipole_integrals(basis.cartesian_orbitals); overlap = basis.transform_matrix(overlap)
    ds, _, _ = atomic_multipole_integral_derivatives(basis.cartesian_orbitals); ds = transform.T @ ds @ transform
    dense = extended_hueckel_hamiltonian_derivative(overlap, ds, metadata, numbers, coordinates, atom_parameters, orbital_parameters, jacobian)
    np.testing.assert_allclose(assembled, dense, atol=2.0e-11)


def test_sparse_ao_integrals_evaluate_only_domain_pairs() -> None:
    orbitals = tuple(
        _orbital((20.0 * fragment + offset, 0.0, 0.0), atom_index=2 * fragment + index)
        for fragment in range(8)
        for index, offset in enumerate((0.0, 0.7))
    )
    coordinates = np.asarray([orbital.center_bohr for orbital in orbitals])
    domains = build_localized_domains(
        coordinates,
        tuple(range(len(orbitals))),
        LocalityPolicy(interaction_cutoff_bohr=1.0, buffer_hops=0),
    )
    rows, columns = domains.allowed_pair_arrays()
    result = sparse_atomic_multipole_integrals(orbitals, rows, columns)

    assert len(result.overlap) == 3 * 8
    assert len(result.overlap) < len(orbitals) * (len(orbitals) + 1) // 2
    assert not result.domain_complete
    reference = atomic_multipole_integrals(orbitals)[0]
    np.testing.assert_allclose(
        result.sparse_overlap().to_dense(),
        np.where(domains.dense_mask(), reference, 0.0),
        atol=1.0e-14,
    )


def test_sparse_spherical_camm_and_fock_contractions_match_dense() -> None:
    from matrix_gfn2.calculator import _shell_partition
    from matrix_gfn2.scc import monopole_fock, monopole_fock_sparse

    numbers = (6, 8)
    coordinates = np.asarray(((0.0, 0.0, 0.0), (2.2, 0.1, -0.2)))
    parameters = load_gfn2_parameters()
    basis = build_molecular_basis(numbers, coordinates, parameters)
    cartesian_domains = build_localized_domains(
        coordinates,
        tuple(item.atom_index for item in basis.cartesian_orbitals),
        LocalityPolicy(interaction_cutoff_bohr=10.0, buffer_hops=0),
    )
    spherical_domains = build_localized_domains(
        coordinates,
        basis.spherical_atom,
        LocalityPolicy(interaction_cutoff_bohr=10.0, buffer_hops=0),
    )
    cart_rows, cart_columns = cartesian_domains.allowed_pair_arrays()
    cartesian = sparse_atomic_multipole_integrals(
        basis.cartesian_orbitals, cart_rows, cart_columns
    )
    spherical = basis.transform_sparse_multipoles(cartesian, spherical_domains)
    overlap_cart, dipole_cart, second_cart = atomic_multipole_integrals(
        basis.cartesian_orbitals
    )
    overlap = basis.transform_matrix(overlap_cart)
    transform = basis.cartesian_to_spherical
    dipole = transform.T @ dipole_cart @ transform
    second = transform.T @ second_cart @ transform
    rng = np.random.default_rng(41)
    density = rng.normal(size=(basis.norbitals, basis.norbitals))
    density = 0.5 * (density + density.T)
    sparse_density = SparseSymmetricMatrix.from_dense(
        density, spherical_domains, threshold=0.0
    )
    operators = prepare_sparse_cumulative_multipole_operators(
        spherical, coordinates, basis.spherical_atom
    )
    valence = (4.0, 6.0)
    dense_multipoles = cumulative_atomic_multipoles(
        density, overlap, dipole, second, coordinates, basis.spherical_atom, valence
    )
    sparse_multipoles = cumulative_atomic_multipoles_sparse(
        sparse_density, operators, valence
    )
    np.testing.assert_allclose(sparse_multipoles.charges, dense_multipoles.charges)
    np.testing.assert_allclose(sparse_multipoles.dipoles_bohr, dense_multipoles.dipoles_bohr)
    np.testing.assert_allclose(
        sparse_multipoles.quadrupoles_bohr2, dense_multipoles.quadrupoles_bohr2
    )

    qpot = rng.normal(size=2)
    mupot = rng.normal(size=(2, 3))
    thetapot = rng.normal(size=(2, 3, 3))
    dense_fock = anisotropic_fock(
        overlap, dipole, second, coordinates, basis.spherical_atom,
        qpot, mupot, thetapot,
    )
    sparse_fock = anisotropic_fock_sparse(
        operators, qpot, mupot, thetapot, size=basis.norbitals
    )
    np.testing.assert_allclose(sparse_fock.to_dense(), dense_fock, atol=2.0e-14)
    compact_operators = prepare_sparse_cumulative_multipole_operators(
        spherical, coordinates, basis.spherical_atom, compact=True
    )
    compact_fock = anisotropic_fock_sparse(
        compact_operators, qpot, mupot, thetapot, size=basis.norbitals
    )
    np.testing.assert_allclose(compact_fock.to_dense(), dense_fock, atol=2.0e-14)

    partition = _shell_partition(basis, numbers, parameters)
    sparse_overlap = spherical.sparse_overlap()
    np.testing.assert_allclose(
        shell_charges_sparse(sparse_density, sparse_overlap, partition),
        shell_charges(density, overlap, partition),
    )
    shell_q = rng.normal(size=partition.nshells)
    interaction = rng.normal(size=(partition.nshells, partition.nshells))
    interaction = 0.5 * (interaction + interaction.T)
    np.testing.assert_allclose(
        monopole_fock_sparse(sparse_overlap, shell_q, interaction, partition).to_dense(),
        monopole_fock(overlap, shell_q, interaction, partition),
    )
    d4_derivative = rng.normal(size=2)
    np.testing.assert_allclose(
        d4_fock_sparse(sparse_overlap, basis.spherical_atom, d4_derivative).to_dense(),
        d4_fock(overlap, basis.spherical_atom, d4_derivative),
    )


def test_sparse_d4_matches_dense_when_cell_list_contains_all_pairs() -> None:
    model = D4AtomModel(
        effective_nuclear_charge=4.0,
        hardness=0.2,
        r2r4=1.1,
        references=(D4ReferenceState(1.0, 0.0, (1.0, 2.0)),),
    )
    coordinates = np.asarray(((0.0, 0.0, 0.0), (3.0, 0.0, 0.0), (0.0, 4.0, 0.0)))
    charges = np.asarray((0.1, -0.1, 0.0))
    coordination = np.ones(3)
    parameters = D4Parameters((0.5, 0.5))
    dense = d4_two_body(
        coordinates, charges, coordination, (model,) * 3, parameters
    )
    prepared = prepare_d4_geometry_sparse(
        coordinates, coordination, (model,) * 3, parameters, cutoff_bohr=10.0
    )
    sparse = d4_two_body_sparse(charges, prepared, parameters)

    assert sparse.omitted_energy_bound_hartree == 0.0
    assert sparse.energy_hartree == pytest.approx(dense.energy_hartree, abs=1.0e-15)
    np.testing.assert_allclose(
        sparse.charge_derivative_hartree,
        dense.charge_derivative_hartree,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        sparse.coordination_derivative_hartree,
        dense.coordination_derivative_hartree,
        atol=1.0e-14,
    )
    sparse_atm = atm_three_body_energy_sparse(coordinates, sparse)
    assert sparse_atm.omitted_triples == 0
    assert sparse_atm.energy_hartree == pytest.approx(
        atm_three_body_energy(coordinates, dense.c6, dense.c8), abs=1.0e-15
    )
    np.testing.assert_allclose(
        frozen_d4_two_body_gradient_sparse(coordinates, sparse),
        frozen_d4_two_body_gradient(coordinates, dense.c6, dense.c8),
        atol=1.0e-14,
    )
    rng = np.random.default_rng(12)
    cn_jacobian = rng.normal(size=(3, 3, 3))
    np.testing.assert_allclose(
        atm_three_body_gradient_sparse(
            coordinates, sparse, sparse_atm, cn_jacobian
        ),
        atm_three_body_gradient(
            coordinates, dense.c6, dense.c8,
            dense.c6_coordination_derivative, cn_jacobian,
        ),
        atol=2.0e-13,
    )
    fused_atm = atm_three_body_energy_gradient_sparse(coordinates, sparse)
    assert fused_atm.included_triples == 1
    assert fused_atm.omitted_triples == 0
    cutoff_atm = atm_three_body_energy_gradient_sparse(
        coordinates, sparse, cutoff_bohr=4.0
    )
    assert cutoff_atm.included_triples == 0
    assert cutoff_atm.omitted_triples == 1
    assert cutoff_atm.energy_hartree == 0.0
    np.testing.assert_array_equal(
        cutoff_atm.explicit_gradient_hartree_per_bohr, np.zeros((3, 3))
    )
    complete_atm = atm_three_body_energy_gradient_sparse(
        coordinates, sparse, cutoff_bohr=5.1
    )
    assert complete_atm.energy_hartree == pytest.approx(
        fused_atm.energy_hartree, abs=1.0e-15
    )
    assert fused_atm.energy_hartree == pytest.approx(
        sparse_atm.energy_hartree, abs=1.0e-15
    )
    np.testing.assert_allclose(
        atm_three_body_gradient_sparse(coordinates, sparse, fused_atm, cn_jacobian),
        atm_three_body_gradient(
            coordinates, dense.c6, dense.c8,
            dense.c6_coordination_derivative, cn_jacobian,
        ),
        atol=2.0e-13,
    )
    dense_fused_atm = atm_three_body_energy_gradient_dense(
        coordinates, dense, cn_jacobian
    )
    assert dense_fused_atm.energy_hartree == pytest.approx(
        atm_three_body_energy(coordinates, dense.c6, dense.c8), abs=1.0e-15
    )
    np.testing.assert_allclose(
        dense_fused_atm.explicit_gradient_hartree_per_bohr,
        atm_three_body_gradient(
            coordinates, dense.c6, dense.c8,
            dense.c6_coordination_derivative, cn_jacobian,
        ),
        atol=2.0e-13,
    )

    direction = np.asarray(((0.2, -0.1, 0.3), (-0.4, 0.2, 0.1), (0.1, 0.3, -0.2)))
    analytic_hvp = frozen_d4_two_body_hessian_vector_product_sparse(
        coordinates, direction, sparse
    )
    step = 1.0e-5
    numerical_hvp = (
        frozen_d4_two_body_gradient_sparse(coordinates + step * direction, sparse)
        - frozen_d4_two_body_gradient_sparse(coordinates - step * direction, sparse)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic_hvp, numerical_hvp, atol=2.0e-11, rtol=2.0e-9
    )


def test_sparse_d4_tail_bound_encloses_omitted_pair_energy() -> None:
    model = D4AtomModel(
        effective_nuclear_charge=4.0,
        hardness=0.2,
        r2r4=1.1,
        references=(D4ReferenceState(1.0, 0.0, (1.0, 2.0)),),
    )
    coordinates = np.column_stack((np.arange(12, dtype=float) * 3.0, np.zeros((12, 2))))
    charges = np.zeros(12)
    coordination = np.ones(12)
    parameters = D4Parameters((0.5, 0.5))
    dense = d4_two_body(
        coordinates, charges, coordination, (model,) * 12, parameters
    )
    prepared = prepare_d4_geometry_sparse(
        coordinates, coordination, (model,) * 12, parameters, cutoff_bohr=7.0
    )
    sparse = d4_two_body_sparse(charges, prepared, parameters)
    omitted = abs(dense.energy_hartree - sparse.energy_hartree)

    assert len(sparse.c6) <= 2 * len(coordinates)
    assert omitted <= sparse.omitted_energy_bound_hartree


def test_parallel_hessian_is_identical_to_serial_hessian() -> None:
    from matrix_gfn2 import GFN2Calculator, numerical_hessian

    coordinates = np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37)))
    calculator = GFN2Calculator(("H", "H"))
    serial = numerical_hessian(calculator, coordinates, workers=1)
    parallel = numerical_hessian(calculator, coordinates, workers=2)

    np.testing.assert_allclose(parallel, serial, atol=1.0e-12)


def test_node_partitioned_hessian_checkpoint_resumes(tmp_path) -> None:
    from matrix_gfn2 import GFN2Calculator, numerical_hessian

    coordinates = np.asarray(((0.0, 0.0, -0.37), (0.0, 0.0, 0.37)))
    calculator = GFN2Calculator(("H", "H"))
    first = numerical_hessian(
        calculator,
        coordinates,
        workers=1,
        node_index=0,
        node_count=2,
        checkpoint_path=tmp_path / "node0.npz",
    )
    numerical_hessian(
        calculator,
        coordinates,
        workers=1,
        node_index=1,
        node_count=2,
        checkpoint_path=tmp_path / "node1.npz",
    )
    assert np.all(np.load(tmp_path / "node0.npz")["completed"][::2])
    assert np.all(np.load(tmp_path / "node1.npz")["completed"][1::2])
    resumed = numerical_hessian(
        calculator,
        coordinates,
        workers=1,
        node_index=0,
        node_count=2,
        checkpoint_path=tmp_path / "node0.npz",
    )
    np.testing.assert_allclose(resumed, first, atol=1.0e-12)


def test_shell_mulliken_charges_conserve_requested_total_charge() -> None:
    overlap = np.asarray(((1.0, 0.2), (0.2, 1.0)))
    density = np.asarray(((0.8, 0.5), (0.5, 0.8)))
    partition = ShellPartition(
        orbital_shell=(0, 1),
        shell_atom=(0, 1),
        reference_population=(1.0, 1.0),
        hardness_hartree=(0.5, 0.5),
        third_order_hartree=(0.0, 0.0),
    )

    charges = shell_charges(density, overlap, partition)

    np.testing.assert_allclose(np.sum(charges), 2.0 - np.sum(density * overlap))
    np.testing.assert_allclose(charges[0], charges[1])


def test_finite_temperature_occupations_preserve_electron_and_spin_counts() -> None:
    energies = np.asarray((-0.5, -0.1, -0.0999, 0.4))

    closed = fermi_occupations(energies, 4, temperature_kelvin=300.0)
    doublet = fermi_occupations(energies, 3, multiplicity=2, temperature_kelvin=300.0)

    np.testing.assert_allclose(np.sum(closed), 4.0, atol=2.0e-13)
    np.testing.assert_allclose(np.sum(doublet), 3.0, atol=2.0e-13)
    assert 0.0 < closed[2] < 2.0


def test_generalized_eigensolver_satisfies_roothaan_hall_equation() -> None:
    overlap = np.asarray(((1.0, 0.15), (0.15, 1.0)))
    fock = np.asarray(((-0.5, -0.2), (-0.2, -0.3)))

    energies, coefficients = solve_generalized_symmetric(fock, overlap)

    np.testing.assert_allclose(coefficients.T @ overlap @ coefficients, np.eye(2), atol=2.0e-14)
    np.testing.assert_allclose(
        fock @ coefficients,
        overlap @ coefficients @ np.diag(energies),
        atol=2.0e-14,
    )


def test_monopole_scc_converges_without_charge_symmetry_breaking() -> None:
    overlap = np.asarray(((1.0, 0.2), (0.2, 1.0)))
    core = np.asarray(((-0.5, -0.3), (-0.3, -0.5)))
    coordinates = np.asarray(((0.0, 0.0, -0.7), (0.0, 0.0, 0.7)))
    partition = ShellPartition(
        orbital_shell=(0, 1),
        shell_atom=(0, 1),
        reference_population=(1.0, 1.0),
        hardness_hartree=(0.5, 0.5),
        third_order_hartree=(-0.02, -0.02),
    )

    result = solve_monopole_scc(
        core,
        overlap,
        coordinates,
        partition,
        electrons=2,
    )

    assert result.converged
    np.testing.assert_allclose(result.shell_charges, 0.0, atol=2.0e-9)
    np.testing.assert_allclose(np.sum(result.density * overlap), 2.0, atol=2.0e-13)


def _anisotropic_energy(orbitals, density, coordinates):
    overlap, dipole, second = atomic_multipole_integrals(orbitals)
    multipoles = cumulative_atomic_multipoles(
        density,
        overlap,
        dipole,
        second,
        coordinates,
        tuple(orbital.atom_index for orbital in orbitals),
        (1.0, 1.0),
    )
    parameters = AnisotropicParameters(
        damping_radius_bohr=np.asarray((2.0, 2.0)),
        dipole_xc=np.asarray((0.03, 0.04)),
        quadrupole_xc=np.asarray((0.01, 0.02)),
    )
    energy, q_potential, mu_potential, theta_potential = (
        anisotropic_energy_and_moment_potentials(multipoles, coordinates, parameters)
    )
    fock = anisotropic_fock(
        overlap,
        dipole,
        second,
        coordinates,
        tuple(orbital.atom_index for orbital in orbitals),
        q_potential,
        mu_potential,
        theta_potential,
    )
    return energy, fock, multipoles


def test_camm_is_origin_independent_and_preserves_neutral_atomic_moments() -> None:
    center = np.asarray((2.0, -1.0, 0.5))
    orbital = _orbital(center, atom_index=0, exponent=1.3)
    overlap, dipole, second = atomic_multipole_integrals((orbital,))

    moments = cumulative_atomic_multipoles(
        np.ones((1, 1)),
        overlap,
        dipole,
        second,
        center.reshape(1, 3),
        (0,),
        (1.0,),
    )

    np.testing.assert_allclose(moments.charges, 0.0, atol=2.0e-15)
    np.testing.assert_allclose(moments.dipoles_bohr, 0.0, atol=2.0e-15)
    np.testing.assert_allclose(moments.quadrupoles_bohr2, 0.0, atol=2.0e-15)


def test_dense_camm_operators_remain_pair_packed() -> None:
    coordinates = np.asarray(((0.0, 0.0, -1.0), (0.2, 0.1, 1.0)))
    orbitals = (
        _orbital(coordinates[0], atom_index=0, exponent=1.1),
        _orbital(coordinates[1], atom_index=1, exponent=1.3),
    )
    overlap, dipole, second = atomic_multipole_integrals(orbitals)

    operators = prepare_cumulative_multipole_operators(
        overlap, dipole, second, coordinates, (0, 1)
    )

    assert operators.pair_overlap.shape == (3,)
    assert operators.pair_dipole.shape == (3, 3)
    assert operators.pair_second.shape == (3, 3, 3)
    assert not hasattr(operators, "raw_theta")
    assert not hasattr(operators, "dquadrupole")


def test_anisotropic_fock_is_exact_density_derivative() -> None:
    coordinates = np.asarray(((0.0, 0.0, -1.0), (0.2, 0.1, 1.0)))
    orbitals = (
        _orbital(coordinates[0], atom_index=0, exponent=1.1),
        _orbital(coordinates[1], atom_index=1, exponent=1.3),
    )
    density = np.asarray(((0.9, 0.12), (0.12, 0.8)))
    direction = np.asarray(((0.2, -0.07), (-0.07, -0.1)))
    energy, fock, _ = _anisotropic_energy(orbitals, density, coordinates)
    step = 1.0e-5
    plus, _, _ = _anisotropic_energy(orbitals, density + step * direction, coordinates)
    minus, _, _ = _anisotropic_energy(orbitals, density - step * direction, coordinates)

    assert np.isfinite(energy)
    np.testing.assert_allclose(
        (plus - minus) / (2.0 * step),
        np.sum(fock * direction),
        rtol=2.0e-8,
        atol=2.0e-10,
    )


def _d4_model(reference_charge=0.0):
    return D4AtomModel(
        effective_nuclear_charge=4.0,
        hardness=0.4,
        r2r4=2.0,
        references=(
            D4ReferenceState(
                coordination=1.0,
                charge=reference_charge,
                polarizabilities=(1.2, 0.8, 0.3),
            ),
        ),
    )


def test_self_consistent_d4_charge_derivative_and_fock_are_variational() -> None:
    coordinates = np.asarray(((0.0, 0.0, -2.0), (0.0, 0.0, 2.0)))
    charges = np.asarray((0.15, -0.12))
    models = (_d4_model(), _d4_model())
    parameters = D4Parameters(frequency_weights=(0.2, 0.3, 0.5))
    result = d4_two_body(coordinates, charges, (1.0, 1.0), models, parameters)
    step = 1.0e-5
    direction = np.asarray((0.3, -0.2))
    plus = d4_two_body(
        coordinates, charges + step * direction, (1.0, 1.0), models, parameters
    ).energy_hartree
    minus = d4_two_body(
        coordinates, charges - step * direction, (1.0, 1.0), models, parameters
    ).energy_hartree

    np.testing.assert_allclose(
        (plus - minus) / (2.0 * step),
        result.charge_derivative_hartree @ direction,
        rtol=2.0e-8,
        atol=2.0e-11,
    )

    overlap = np.asarray(((1.0, 0.2), (0.2, 1.0)))
    density_direction = np.asarray(((0.1, -0.04), (-0.04, -0.03)))
    fock = d4_fock(overlap, (0, 1), result.charge_derivative_hartree)
    induced_charge_direction = np.asarray(
        (-np.sum(density_direction[0] * overlap[0]), -np.sum(density_direction[1] * overlap[1]))
    )
    np.testing.assert_allclose(
        np.sum(fock * density_direction),
        result.charge_derivative_hartree @ induced_charge_direction,
        atol=2.0e-14,
    )


def test_d4_charge_hessian_matches_charge_gradient_derivative() -> None:
    from matrix_gfn2 import d4_charge_hessian
    from matrix_gfn2.dispersion import prepare_d4_geometry

    coordinates = np.asarray(((0.0, 0.0, -2.0), (0.0, 0.0, 2.0)))
    charges = np.asarray((0.15, -0.12))
    models = (_d4_model(), _d4_model(0.2))
    parameters = D4Parameters(frequency_weights=(0.2, 0.3, 0.5))
    prepared = prepare_d4_geometry(coordinates, (1.0, 1.0), models, parameters)
    analytic = d4_charge_hessian(charges, prepared)
    step = 1.0e-5
    numerical = np.empty_like(analytic)
    for atom in range(2):
        direction = np.zeros(2)
        direction[atom] = step
        plus = d4_two_body(
            coordinates, charges + direction, (1.0, 1.0), models, parameters
        ).charge_derivative_hartree
        minus = d4_two_body(
            coordinates, charges - direction, (1.0, 1.0), models, parameters
        ).charge_derivative_hartree
        numerical[:, atom] = (plus - minus) / (2.0 * step)

    np.testing.assert_allclose(analytic, numerical, atol=2.0e-10, rtol=2.0e-8)
    np.testing.assert_allclose(analytic, analytic.T, atol=2.0e-14)


def test_d4_coordination_derivative_is_variational() -> None:
    references = (
        D4ReferenceState(0.5, 0.0, (1.0, 0.7, 0.2)),
        D4ReferenceState(2.0, 0.0, (1.8, 1.1, 0.4)),
    )
    model = D4AtomModel(4.0, 0.4, 2.0, references)
    coordinates = np.asarray(((0.0, 0.0, -2.0), (0.0, 0.0, 2.0)))
    coordination = np.asarray((0.9, 1.3))
    parameters = D4Parameters(frequency_weights=(0.2, 0.3, 0.5))
    result = d4_two_body(coordinates, (0.1, -0.1), coordination, (model, model), parameters)
    step = 1.0e-5
    numerical = np.zeros(2)
    for atom in range(2):
        plus = coordination.copy()
        minus = coordination.copy()
        plus[atom] += step
        minus[atom] -= step
        numerical[atom] = (
            d4_two_body(coordinates, (0.1, -0.1), plus, (model, model), parameters).energy_hartree
            - d4_two_body(coordinates, (0.1, -0.1), minus, (model, model), parameters).energy_hartree
        ) / (2.0 * step)
    np.testing.assert_allclose(
        result.coordination_derivative_hartree, numerical, rtol=3.0e-9, atol=3.0e-11
    )


def test_frozen_d4_radial_gradient_matches_two_body_energy() -> None:
    coordinates = np.asarray(((0.0, 0.1, -2.0), (0.3, -0.2, 2.0)))
    charges = np.asarray((0.15, -0.12))
    models = (_d4_model(), _d4_model())
    parameters = D4Parameters(frequency_weights=(0.2, 0.3, 0.5))
    result = d4_two_body(coordinates, charges, (1.0, 1.0), models, parameters)
    analytic = frozen_d4_two_body_gradient(
        coordinates,
        result.c6,
        result.c8,
        s6=parameters.s6,
        s8=parameters.s8,
        a1=parameters.a1,
        a2=parameters.a2,
    )
    numerical = np.zeros_like(coordinates)
    step = 1.0e-5
    for atom in range(2):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            numerical[atom, axis] = (
                d4_two_body(plus, charges, (1.0, 1.0), models, parameters).energy_hartree
                - d4_two_body(minus, charges, (1.0, 1.0), models, parameters).energy_hartree
            ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=2.0e-9, atol=2.0e-11)
    assert_rigid_motion_invariance(coordinates, analytic)


def test_compiled_atm_geometry_gradient_matches_energy_finite_difference() -> None:
    coordinates = np.asarray(
        (
            (0.1, -0.2, 0.0),
            (2.3, 0.4, -0.1),
            (-0.7, 2.1, 0.5),
            (1.2, -1.4, 2.2),
        )
    )
    c6 = np.asarray(
        (
            (1.0, 2.1, 1.7, 2.4),
            (2.1, 1.0, 2.5, 1.8),
            (1.7, 2.5, 1.0, 2.2),
            (2.4, 1.8, 2.2, 1.0),
        )
    )
    c8 = 2.7 * c6
    analytic = atm_three_body_gradient(
        coordinates,
        c6,
        c8,
        np.zeros((4, 4, 4)),
        np.zeros((4, 4, 3)),
    )
    numerical = np.zeros_like(coordinates)
    step = 1.0e-5
    for atom in range(4):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            numerical[atom, axis] = (
                atm_three_body_energy(plus, c6, c8)
                - atm_three_body_energy(minus, c6, c8)
            ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=2.0e-7, atol=2.0e-10)
    assert_rigid_motion_invariance(coordinates, analytic)


def test_coordination_jacobian_matches_finite_difference() -> None:
    coordinates = np.asarray(((0.1, -0.2, 0.0), (1.3, 0.4, -0.1), (-0.7, 1.1, 0.5)))
    atoms = {
        1: AtomParameters(1.1, 1.0, 0.7, 0.8, 2.2),
        6: AtomParameters(0.8, 4.0, 1.4, 1.5, 2.5),
    }
    numbers = (1, 6, 1)
    analytic = coordination_number_jacobian(numbers, coordinates, atoms)
    numerical = np.zeros_like(analytic)
    step = 1.0e-5
    for atom in range(3):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            numerical[:, atom, axis] = (
                coordination_numbers(numbers, plus, atoms)
                - coordination_numbers(numbers, minus, atoms)
            ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=2.0e-9, atol=2.0e-10)


def test_variational_gradient_contains_exact_pulay_term() -> None:
    coordinate = 0.17
    h0 = np.asarray(((-0.7, -0.2), (-0.2, -0.1)))
    dh = np.asarray(((0.2, 0.07), (0.07, -0.1)))
    s0 = np.asarray(((1.0, 0.08), (0.08, 1.0)))
    ds = np.asarray(((0.0, 0.03), (0.03, 0.0)))
    hamiltonian = h0 + coordinate * dh
    overlap = s0 + coordinate * ds
    energies, coefficients = solve_generalized_symmetric(hamiltonian, overlap)
    occupations = np.asarray((2.0, 0.0))
    density = (coefficients * occupations) @ coefficients.T
    weighted = energy_weighted_density(coefficients, occupations, energies)
    tensor_h = np.zeros((1, 3, 2, 2))
    tensor_s = np.zeros_like(tensor_h)
    tensor_h[0, 0] = dh
    tensor_s[0, 0] = ds
    analytic = assemble_variational_gradient(
        density, weighted, VariationalGradientTerms(tensor_h, tensor_s)
    )[0, 0]
    step = 1.0e-5
    plus = solve_generalized_symmetric(
        h0 + (coordinate + step) * dh, s0 + (coordinate + step) * ds
    )[0]
    minus = solve_generalized_symmetric(
        h0 + (coordinate - step) * dh, s0 + (coordinate - step) * ds
    )[0]
    numerical = (2.0 * plus[0] - 2.0 * minus[0]) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=2.0e-10, atol=2.0e-11)
    with np.testing.assert_raises_regex(ValueError, "not stationary"):
        assemble_variational_gradient(
            density,
            weighted,
            VariationalGradientTerms(tensor_h, tensor_s, scc_stationarity_residual=1.0e-3),
        )


def test_frozen_charge_scc_gradient_matches_explicit_energy_derivative() -> None:
    from matrix_gfn2.scc import monopole_energy, shell_interaction_matrix

    coordinates = np.asarray(((0.0, 0.0, -0.8), (0.2, 0.0, 0.8)))
    partition = ShellPartition(
        (0, 1), (0, 1), (1.0, 1.0), (0.5, 0.7), (0.1, -0.1)
    )
    charges = np.asarray((0.2, -0.2))
    analytic = frozen_charge_scc_gradient(coordinates, charges, partition)
    numerical = np.zeros_like(coordinates)
    step = 1.0e-5
    for atom in range(2):
        for axis in range(3):
            plus = coordinates.copy()
            minus = coordinates.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            numerical[atom, axis] = (
                monopole_energy(
                    charges, shell_interaction_matrix(plus, partition), partition
                )
                - monopole_energy(
                    charges, shell_interaction_matrix(minus, partition), partition
                )
            ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=2.0e-9, atol=2.0e-11)


def test_frozen_charge_scc_hessian_vector_matches_gradient_derivative() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, -0.8), (0.2, 0.1, 0.8), (-0.7, 0.4, 0.3))
    )
    direction = np.asarray(
        ((0.2, -0.1, 0.3), (-0.4, 0.2, 0.1), (0.1, 0.3, -0.2))
    )
    partition = ShellPartition(
        (0, 1, 2),
        (0, 1, 2),
        (1.0, 1.0, 1.0),
        (0.5, 0.7, 0.6),
        (0.0, 0.0, 0.0),
    )
    charges = np.asarray((0.2, -0.1, -0.1))
    analytic = frozen_charge_scc_hessian_vector_product(
        coordinates, direction, charges, partition
    )
    step = 1.0e-5
    numerical = (
        frozen_charge_scc_gradient(coordinates + step * direction, charges, partition)
        - frozen_charge_scc_gradient(coordinates - step * direction, charges, partition)
    ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, atol=3.0e-11, rtol=3.0e-9)
    np.testing.assert_allclose(np.sum(analytic, axis=0), 0.0, atol=2.0e-14)


def test_repulsion_hessian_vector_matches_gradient_derivative() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.4, 0.1, 0.0), (-0.3, 1.8, 0.2))
    )
    direction = np.asarray(
        ((0.2, -0.1, 0.3), (-0.4, 0.2, 0.1), (0.1, 0.3, -0.2))
    )
    numbers = (1, 6, 8)
    parameters = {
        1: AtomParameters(1.1, 1.0, 0.7, 1.2, 2.2),
        6: AtomParameters(1.4, 4.0, 1.2, 1.8, 2.5),
        8: AtomParameters(1.7, 6.0, 1.1, 1.6, 3.4),
    }
    analytic = repulsion_hessian_vector_product_sparse(
        numbers, coordinates, direction, parameters
    )
    step = 1.0e-5
    numerical = (
        repulsion_gradient(numbers, coordinates + step * direction, parameters)
        - repulsion_gradient(numbers, coordinates - step * direction, parameters)
    ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, atol=2.0e-9, rtol=3.0e-9)
    np.testing.assert_allclose(np.sum(analytic, axis=0), 0.0, atol=2.0e-13)


def test_sparse_directional_fock_quadrupole_contraction_matches_full_tensors():
    rng = np.random.default_rng(20261012)
    rows = np.asarray((0, 1, 1), dtype=np.intp)
    columns = np.asarray((0, 0, 1), dtype=np.intp)
    integrals = SimpleNamespace(
        size=2,
        rows=rows,
        columns=columns,
        overlap=rng.normal(size=3),
        dipole=rng.normal(size=(3, 3)),
        second=rng.normal(size=(3, 3, 3)),
        left_derivatives=rng.normal(size=(3, 13, 3)),
        right_derivatives=rng.normal(size=(3, 13, 3)),
    )
    operators = SimpleNamespace(left_atom=rows, right_atom=columns)
    coordinates = rng.normal(size=(2, 3))
    direction = rng.normal(size=(2, 3))
    potentials = (rng.normal(size=2), rng.normal(size=(2, 3)),
                  rng.normal(size=(2, 3, 3)))
    potential_directions = (rng.normal(size=2), rng.normal(size=(2, 3)),
                            rng.normal(size=(2, 3, 3)))
    actual = anisotropic_fock_directional_sparse(
        integrals, operators, coordinates, direction,
        *potentials, *potential_directions,
    ).values
    left_direction = direction[rows]
    right_direction = direction[columns]
    overlap_dot = np.einsum(
        "pk,pk->p", integrals.left_derivatives[:, 0], left_direction,
    ) + np.einsum(
        "pk,pk->p", integrals.right_derivatives[:, 0], right_direction,
    )
    dipole_dot = np.einsum(
        "pck,pk->pc", integrals.left_derivatives[:, 1:4], left_direction,
    ) + np.einsum(
        "pck,pk->pc", integrals.right_derivatives[:, 1:4], right_direction,
    )
    second_dot = np.einsum(
        "pck,pk->pc", integrals.left_derivatives[:, 4:], left_direction,
    ).reshape(3, 3, 3) + np.einsum(
        "pck,pk->pc", integrals.right_derivatives[:, 4:], right_direction,
    ).reshape(3, 3, 3)

    def full_endpoint(atom):
        center = coordinates[atom]
        moving = direction[atom]
        raw = (
            integrals.dipole[:, :, None] * center[:, None, :]
            + center[:, :, None] * integrals.dipole[:, None, :]
            - integrals.overlap[:, None, None]
            * center[:, :, None] * center[:, None, :]
            - integrals.second
        )
        raw_dot = (
            dipole_dot[:, :, None] * center[:, None, :]
            + integrals.dipole[:, :, None] * moving[:, None, :]
            + moving[:, :, None] * integrals.dipole[:, None, :]
            + center[:, :, None] * dipole_dot[:, None, :]
            - overlap_dot[:, None, None]
            * center[:, :, None] * center[:, None, :]
            - integrals.overlap[:, None, None]
            * (moving[:, :, None] * center[:, None, :]
               + center[:, :, None] * moving[:, None, :])
            - second_dot
        )
        quad = 1.5 * raw - 0.5 * np.trace(
            raw, axis1=1, axis2=2,
        )[:, None, None] * np.eye(3)
        quad_dot = 1.5 * raw_dot - 0.5 * np.trace(
            raw_dot, axis1=1, axis2=2,
        )[:, None, None] * np.eye(3)
        dmu = center * integrals.overlap[:, None] - integrals.dipole
        dmu_dot = (moving * integrals.overlap[:, None]
                    + center * overlap_dot[:, None] - dipole_dot)
        return (
            -potential_directions[0][atom] * integrals.overlap
            - potentials[0][atom] * overlap_dot
            + np.einsum("pi,pi->p", potential_directions[1][atom], dmu)
            + np.einsum("pi,pi->p", potentials[1][atom], dmu_dot)
            + np.einsum("pij,pij->p", potential_directions[2][atom], quad)
            + np.einsum("pij,pij->p", potentials[2][atom], quad_dot)
        )

    left = full_endpoint(rows)
    right = full_endpoint(columns)
    expected = 0.5 * (left + right)
    expected[rows == columns] = left[rows == columns]
    np.testing.assert_allclose(actual, expected, atol=2.0e-13, rtol=2.0e-13)


@pytest.mark.parametrize("d4_weighted", (False, True))
def test_coordination_response_hessian_vector_matches_gradient_derivative(
    d4_weighted: bool,
) -> None:
    from matrix_gfn2.gradients import coordination_response_gradient_sparse

    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.4, 0.1, 0.0), (-0.3, 1.8, 0.2))
    )
    direction = np.asarray(
        ((0.2, -0.1, 0.3), (-0.4, 0.2, 0.1), (0.1, 0.3, -0.2))
    )
    coefficients = np.asarray((0.7, -0.2, 0.4))
    radii = np.asarray((0.7, 1.2, 1.1))
    electronegativities = (
        np.asarray((2.2, 2.5, 3.4)) if d4_weighted else None
    )
    analytic = coordination_response_hessian_vector_product_sparse(
        coefficients,
        coordinates,
        direction,
        radii,
        electronegativities=electronegativities,
    )
    step = 1.0e-5
    numerical = (
        coordination_response_gradient_sparse(
            coefficients,
            coordinates + step * direction,
            radii,
            electronegativities=electronegativities,
        )
        - coordination_response_gradient_sparse(
            coefficients,
            coordinates - step * direction,
            radii,
            electronegativities=electronegativities,
        )
    ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, atol=3.0e-9, rtol=3.0e-8)
    np.testing.assert_allclose(np.sum(analytic, axis=0), 0.0, atol=2.0e-13)
