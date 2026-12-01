import numpy as np


def _explicit_configuration_dipole(occupied, virtual, dipole_mo):
    size = len(occupied)
    result = np.zeros((3, size, size))
    for row, (i, a) in enumerate(zip(occupied, virtual, strict=True)):
        for column, (j, b) in enumerate(zip(occupied, virtual, strict=True)):
            if i == j:
                result[:, row, column] += dipole_mo[:, a, b]
            if a == b:
                result[:, row, column] -= dipole_mo[:, j, i]
    # std2 spin-adapted TDA convention: excited--excited moments carry 1/2,
    # while ground--excited singlet moments carry sqrt(2).
    return 0.5 * result


def test_matrix_free_two_photon_response_matches_dense_resolvent() -> None:
    from matrix_gfn2 import sparse_configuration_dipole, tda_two_photon_response

    occupied = np.asarray((0, 0, 1, 1))
    virtual = np.asarray((2, 3, 2, 4))
    rng = np.random.default_rng(42)
    dipole_mo = rng.normal(size=(3, 5, 5))
    dipole_mo = 0.5 * (dipole_mo + dipole_mo.swapaxes(1, 2))
    dipole = sparse_configuration_dipole(occupied, virtual, dipole_mo)
    hamiltonian = np.asarray(
        (
            (0.31, 0.02, -0.01, 0.00),
            (0.02, 0.46, 0.01, -0.02),
            (-0.01, 0.01, 0.58, 0.03),
            (0.00, -0.02, 0.03, 0.73),
        )
    )
    energies, amplitudes = np.linalg.eigh(hamiltonian)
    target_state = 2
    photon = 0.5 * energies[target_state]
    result = tda_two_photon_response(
        lambda vector: hamiltonian @ vector,
        dipole,
        amplitudes[:, target_state],
        energies[target_state],
        hamiltonian_diagonal_hartree=np.diag(hamiltonian),
        target_state=target_state,
    )

    explicit_dipole = _explicit_configuration_dipole(
        occupied, virtual, dipole_mo
    )
    ground = np.sqrt(2.0) * dipole_mo[:, occupied, virtual]
    inverse = np.linalg.inv(hamiltonian - photon * np.eye(4))
    reference = np.empty((3, 3))
    target = amplitudes[:, target_state]
    for first in range(3):
        for second in range(3):
            reference[first, second] = target @ (
                explicit_dipole[first] @ inverse @ ground[second]
                + explicit_dipole[second] @ inverse @ ground[first]
            )
    np.testing.assert_allclose(result.transition_tensor_au, reference, atol=2.0e-10)
    assert np.max(result.response_residual_norms) < 1.0e-10
    assert np.max(result.response_iterations) <= 4
    assert result.isotropic_strength_au > 0.0


def test_two_photon_directional_derivative_matches_finite_difference() -> None:
    from matrix_gfn2 import (
        sparse_configuration_dipole,
        tda_two_photon_directional_derivative,
        tda_two_photon_response,
    )

    occupied = np.asarray((0, 0, 1, 1))
    virtual = np.asarray((2, 3, 2, 4))
    rng = np.random.default_rng(314)
    dipole_mo = rng.normal(size=(3, 5, 5))
    dipole_mo = 0.5 * (dipole_mo + dipole_mo.swapaxes(1, 2))
    dipole_mo_derivative = 0.05 * rng.normal(size=(3, 5, 5))
    dipole_mo_derivative = 0.5 * (
        dipole_mo_derivative + dipole_mo_derivative.swapaxes(1, 2)
    )
    dipole = sparse_configuration_dipole(occupied, virtual, dipole_mo)
    dipole_derivative = sparse_configuration_dipole(
        occupied, virtual, dipole_mo_derivative
    )
    hamiltonian = np.asarray(
        (
            (0.31, 0.02, -0.01, 0.00),
            (0.02, 0.46, 0.01, -0.02),
            (-0.01, 0.01, 0.58, 0.03),
            (0.00, -0.02, 0.03, 0.73),
        )
    )
    trial = rng.normal(size=(4, 4))
    hamiltonian_derivative = 0.015 * (trial + trial.T)
    target_state = 2
    energies, amplitudes = np.linalg.eigh(hamiltonian)
    target = amplitudes[:, target_state]
    analytic = tda_two_photon_directional_derivative(
        lambda vector: hamiltonian @ vector,
        lambda vector: hamiltonian_derivative @ vector,
        dipole,
        dipole_derivative,
        target,
        energies[target_state],
        hamiltonian_diagonal_hartree=np.diag(hamiltonian),
        target_state=target_state,
    )

    def evaluate(displacement: float):
        displaced_hamiltonian = hamiltonian + displacement * hamiltonian_derivative
        displaced_dipole = sparse_configuration_dipole(
            occupied,
            virtual,
            dipole_mo + displacement * dipole_mo_derivative,
        )
        displaced_energies, displaced_amplitudes = np.linalg.eigh(
            displaced_hamiltonian
        )
        displaced_target = displaced_amplitudes[:, target_state]
        if displaced_target @ target < 0.0:
            displaced_target = -displaced_target
        return tda_two_photon_response(
            lambda vector: displaced_hamiltonian @ vector,
            displaced_dipole,
            displaced_target,
            displaced_energies[target_state],
            hamiltonian_diagonal_hartree=np.diag(displaced_hamiltonian),
            target_state=target_state,
        )

    step = 2.0e-5
    plus = evaluate(step)
    minus = evaluate(-step)
    tensor_reference = (
        plus.transition_tensor_au - minus.transition_tensor_au
    ) / (2.0 * step)
    strength_reference = (
        plus.isotropic_strength_au - minus.isotropic_strength_au
    ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic.transition_tensor_derivative_au,
        tensor_reference,
        atol=2.0e-7,
        rtol=2.0e-7,
    )
    np.testing.assert_allclose(
        analytic.isotropic_strength_derivative_au,
        strength_reference,
        atol=2.0e-7,
        rtol=2.0e-7,
    )
    assert analytic.target_response_residual < 1.0e-9
    assert np.max(analytic.response_derivative_residual_norms) < 1.0e-9


def test_molecular_two_photon_gradient_matches_reconverged_difference() -> None:
    from matrix_gfn2 import (
        GFN2Calculator,
        grimme_xtb_stda,
        molecular_dipole_mo,
        sparse_configuration_dipole,
        tda_two_photon_response,
    )

    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
    )
    derivative_scf = dict(
        scf_mixer_tolerance=1.0e-9,
        scf_energy_tolerance_hartree=1.0e-10,
    )
    calculator = GFN2Calculator(atoms, temperature_kelvin=0.0, **derivative_scf)
    analytic = calculator.evaluate_tda_two_photon_gradient(
        coordinates,
        target_state=0,
        spectral_range_ev=20.0,
    )

    def response_at(displacement_bohr: float) -> tuple[np.ndarray, float]:
        displaced = coordinates.copy()
        displaced[1, 2] += displacement_bohr * 0.529177210903
        worker = GFN2Calculator(atoms, temperature_kelvin=0.0, **derivative_scf)
        displaced_state = worker.evaluate(
            displaced,
            retain_orbitals=True,
            compute_cm5=False,
            compute_bond_orders=False,
        ).orbital_state
        displaced_excited = grimme_xtb_stda(
            displaced_state, roots=100, spectral_range_ev=20.0
        )
        matrix = displaced_excited.amplitudes.T @ (
            displaced_excited.excitation_energies_hartree[:, None]
            * displaced_excited.amplitudes
        )
        dipole = sparse_configuration_dipole(
            displaced_excited.occupied_orbitals,
            displaced_excited.virtual_orbitals,
            molecular_dipole_mo(displaced_state),
        )
        response = tda_two_photon_response(
            lambda vector: matrix @ vector,
            dipole,
            displaced_excited.amplitudes[0],
            displaced_excited.excitation_energies_hartree[0],
            hamiltonian_diagonal_hartree=np.diag(matrix),
        )
        tensor = response.transition_tensor_au
        if np.vdot(tensor, analytic.response.transition_tensor_au).real < 0.0:
            tensor = -tensor
        return tensor, response.isotropic_strength_au

    step = 1.0e-4
    plus_tensor, plus_strength = response_at(step)
    minus_tensor, minus_strength = response_at(-step)
    tensor_reference = (plus_tensor - minus_tensor) / (2.0 * step)
    strength_reference = (plus_strength - minus_strength) / (2.0 * step)
    np.testing.assert_allclose(
        analytic.tensor_gradient_au_per_bohr[1, 2],
        tensor_reference,
        atol=5.0e-6,
        rtol=5.0e-5,
    )
    np.testing.assert_allclose(
        analytic.strength_gradient_au_per_bohr[1, 2],
        strength_reference,
        atol=1.0e-8,
        rtol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.sum(analytic.strength_gradient_au_per_bohr, axis=0),
        0.0,
        atol=1.0e-10,
    )
    assert analytic.maximum_response_residual < 1.0e-8
    assert analytic.maximum_cpscf_residual < 1.0e-8


def test_molecular_two_photon_gradient_uses_fixed_adjoint_solve_count(
    monkeypatch,
) -> None:
    import matrix_gfn2.tda_two_photon as two_photon
    from matrix_gfn2 import GFN2Calculator

    original = two_photon._gmres
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(two_photon, "_gmres", counted)
    GFN2Calculator(("O", "H", "H"), temperature_kelvin=0.0).evaluate_tda_two_photon_gradient(
        np.asarray(
            ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043))
        ),
        target_state=0,
        spectral_range_ev=20.0,
    )

    # Three physical responses, three shifted adjoints, and the six
    # independent symmetric tensor-component root adjoints.  The count does
    # not depend on the number of Cartesian nuclear directions.
    assert calls == 12


def test_configuration_dipole_is_origin_invariant_and_sparse_for_local_pairs() -> None:
    from matrix_gfn2 import sparse_configuration_dipole

    size = 40
    occupied = np.arange(size)
    virtual = np.arange(size) + size
    rng = np.random.default_rng(7)
    dipole_mo = rng.normal(size=(3, 2 * size, 2 * size))
    dipole_mo = 0.5 * (dipole_mo + dipole_mo.swapaxes(1, 2))
    original = sparse_configuration_dipole(occupied, virtual, dipole_mo)
    shifted = dipole_mo.copy()
    for component, displacement in enumerate((2.3, -1.7, 0.4)):
        shifted[component] += displacement * np.eye(2 * size)
    translated = sparse_configuration_dipole(occupied, virtual, shifted)
    np.testing.assert_allclose(translated.ground_vectors, original.ground_vectors)
    np.testing.assert_allclose(translated.values, original.values)
    assert original.nonzero_count == size


def test_configuration_dipole_uses_std2_spin_adapted_normalization() -> None:
    from matrix_gfn2 import sparse_configuration_dipole

    occupied = np.asarray((0, 0))
    virtual = np.asarray((1, 2))
    dipole_mo = np.zeros((3, 3, 3))
    dipole_mo[0, 1, 2] = dipole_mo[0, 2, 1] = 6.0
    dipole_mo[1, 0, 1] = dipole_mo[1, 1, 0] = 4.0
    dipole = sparse_configuration_dipole(occupied, virtual, dipole_mo)

    # Ground--singlet moments contain sqrt(2), while the selected-space
    # excited--excited contraction is half the raw Slater--Condon adjacency.
    assert dipole.ground_vectors[1, 0] == 4.0 * np.sqrt(2.0)
    applied = dipole.apply(0, np.asarray((0.0, 1.0)))
    np.testing.assert_allclose(applied, np.asarray((3.0, 0.0)))


def test_resident_mo_dipole_integrals_are_symmetric() -> None:
    from matrix_gfn2 import GFN2Calculator, molecular_dipole_mo

    state = GFN2Calculator(
        ("H", "H"), temperature_kelvin=0.0
    ).evaluate(
        np.asarray(((-0.37, 0.0, 0.0), (0.37, 0.0, 0.0))),
        retain_orbitals=True,
    ).orbital_state
    dipole = molecular_dipole_mo(state)
    assert dipole.shape == (3, state.nmo, state.nmo)
    np.testing.assert_allclose(dipole, dipole.swapaxes(1, 2), atol=2.0e-12)


def test_two_photon_response_rejects_an_intermediate_resonance() -> None:
    import pytest

    from matrix_gfn2 import sparse_configuration_dipole, tda_two_photon_response

    occupied = np.asarray((0, 0))
    virtual = np.asarray((1, 2))
    dipole = sparse_configuration_dipole(
        occupied, virtual, np.ones((3, 3, 3))
    )
    with pytest.raises(ValueError, match="resonant"):
        tda_two_photon_response(
            lambda vector: np.asarray((0.2, 0.5)) * vector,
            dipole,
            np.asarray((0.0, 1.0)),
            0.4,
            photon_energy_hartree=0.2,
            hamiltonian_diagonal_hartree=np.asarray((0.2, 0.5)),
        )


def test_damped_two_photon_response_matches_complex_dense_resolvent() -> None:
    from matrix_gfn2 import sparse_configuration_dipole, tda_two_photon_response

    occupied = np.asarray((0, 0, 1, 1))
    virtual = np.asarray((2, 3, 2, 4))
    rng = np.random.default_rng(71)
    dipole_mo = rng.normal(size=(3, 5, 5))
    dipole_mo = 0.5 * (dipole_mo + dipole_mo.swapaxes(1, 2))
    dipole = sparse_configuration_dipole(occupied, virtual, dipole_mo)
    hamiltonian = np.asarray(
        (
            (0.20, 0.01, 0.00, 0.00),
            (0.01, 0.43, -0.02, 0.00),
            (0.00, -0.02, 0.61, 0.03),
            (0.00, 0.00, 0.03, 0.79),
        )
    )
    energies, amplitudes = np.linalg.eigh(hamiltonian)
    target_state = 2
    photon = float(hamiltonian[0, 0])
    damping = 0.012
    result = tda_two_photon_response(
        lambda vector: hamiltonian @ vector,
        dipole,
        amplitudes[:, target_state],
        energies[target_state],
        photon_energy_hartree=photon,
        hamiltonian_diagonal_hartree=np.diag(hamiltonian),
        damping_hartree=damping,
        target_state=target_state,
    )

    explicit_dipole = _explicit_configuration_dipole(
        occupied, virtual, dipole_mo
    )
    ground = np.sqrt(2.0) * dipole_mo[:, occupied, virtual]
    inverse = np.linalg.inv(
        hamiltonian - (photon + 1j * damping) * np.eye(4)
    )
    reference = np.empty((3, 3), dtype=complex)
    target = amplitudes[:, target_state]
    for first in range(3):
        for second in range(3):
            reference[first, second] = target @ (
                explicit_dipole[first] @ inverse @ ground[second]
                + explicit_dipole[second] @ inverse @ ground[first]
            )
    np.testing.assert_allclose(result.transition_tensor_au, reference, atol=2.0e-10)
    assert np.max(result.response_residual_norms) < 1.0e-10
    assert result.damping_hartree == damping
    assert result.linewidth_fwhm_hartree == 2.0 * damping
    assert result.resonance_margin_hartree >= damping


def test_damping_regularizes_an_exact_intermediate_resonance() -> None:
    from matrix_gfn2 import sparse_configuration_dipole, tda_two_photon_response

    occupied = np.asarray((0, 0))
    virtual = np.asarray((1, 2))
    dipole = sparse_configuration_dipole(
        occupied, virtual, np.ones((3, 3, 3))
    )
    result = tda_two_photon_response(
        lambda vector: np.asarray((0.2, 0.5)) * vector,
        dipole,
        np.asarray((0.0, 1.0)),
        0.4,
        photon_energy_hartree=0.2,
        hamiltonian_diagonal_hartree=np.asarray((0.2, 0.5)),
        damping_hartree=0.01,
    )
    assert result.resonance_margin_hartree == 0.01
    assert np.all(np.isfinite(result.transition_tensor_au))


def test_pair_packed_linear_scaling_two_photon_path() -> None:
    from types import SimpleNamespace

    from matrix_gfn2 import (
        GFN2SparseProjectorState,
        LocalProjectedOrbitals,
        PairPackedSTDAOperator,
        SparseExcitationBasis,
        SparseExcitationSpace,
        linear_scaling_tda_two_photon,
    )

    coordinates = np.asarray(
        ((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 1.0, 0.0))
    )
    state = GFN2SparseProjectorState(
        4,
        2,
        np.arange(4),
        np.arange(4),
        np.asarray((0.5, 0.5, 0.5, 0.5)),
        np.arange(4),
        np.arange(4),
        np.asarray((-0.4, -0.3, 0.2, 0.4)),
        np.arange(4),
        np.arange(4),
        np.arange(4),
        np.ones(4, dtype=int),
        coordinates,
        0.0,
    )
    scale = 1.0 / np.sqrt(2.0)
    occupied = LocalProjectedOrbitals(
        4,
        np.asarray((0, 2, 4)),
        np.asarray((0, 2, 1, 3)),
        np.asarray((scale, scale, scale, scale)),
        np.zeros((2, 3)),
        np.asarray(((0.5, 0.0, 0.5, 0.0), (0.0, 0.5, 0.0, 0.5))),
        0.0,
    )
    virtual = LocalProjectedOrbitals(
        4,
        np.asarray((0, 2, 4)),
        np.asarray((0, 2, 1, 3)),
        np.asarray((scale, -scale, scale, -scale)),
        np.zeros((2, 3)),
        np.asarray(((0.5, 0.0, 0.5, 0.0), (0.0, 0.5, 0.0, 0.5))),
        0.0,
    )
    basis = SparseExcitationBasis(occupied, virtual, 0.0)
    space = SparseExcitationSpace(
        np.asarray((0, 1)),
        np.asarray((0, 1)),
        np.asarray((0.25, 0.70)),
        np.zeros((2, 3)),
        np.asarray((0, 1)),
        0,
    )
    operator = PairPackedSTDAOperator(
        np.asarray((0.25, 0.70)),
        np.asarray((1,), dtype=np.int64),
        np.asarray((0,), dtype=np.int64),
        np.asarray((0.02,)),
        0.0,
    )
    energies, vectors = np.linalg.eigh(operator.apply(np.eye(2)))
    result = SimpleNamespace(
        excitation_energies_hartree=energies,
        amplitudes=vectors.T,
    )
    response = linear_scaling_tda_two_photon(
        state, basis, space, operator, result, 1
    )
    assert response.isotropic_strength_au >= 0.0
    assert np.max(response.response_residual_norms) < 1.0e-10
    damped = linear_scaling_tda_two_photon(
        state, basis, space, operator, result, 1, damping_hartree=0.01
    )
    assert np.iscomplexobj(damped.transition_tensor_au)
    assert np.max(damped.response_residual_norms) < 1.0e-10
