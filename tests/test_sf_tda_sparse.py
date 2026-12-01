import numpy as np

from matrix_gfn2 import (
    AtomicTransitionChargeResponse,
    d4_charge_hessian,
    d4_charge_hessian_matvec,
    GFN2Calculator,
    LocalizedSFTDAPolicy,
    build_localized_rotation_space,
    certify_localized_z_vector,
    LocalizedOrbitalDomains,
    SFTDASelectionPolicy,
    SparseOrbitalCoefficients,
    SparseOrbitalMetricBatch,
    SparseSymmetricMatrix,
    SpinFlipExcitationSpace,
    build_localized_spin_flip_space,
    build_extensive_localized_spin_flip_space,
    build_sparse_sf_tda_operator,
    matrix_free_sparse_z_vector,
    sparse_ao_from_mo,
    sparse_mo_from_ao,
    sparse_sf_tda_operator_adjoint,
    sparse_square_root_adjoint,
)


def _oh_state():
    calculator = GFN2Calculator(("O", "H"), charge=0, multiplicity=2, temperature_kelvin=0.0)
    result = calculator.evaluate(
        np.asarray(((0.0, 0.0, 0.0), (0.97, 0.0, 0.0))),
        retain_orbitals=True,
        compute_bond_orders=False,
    )
    return calculator, result.orbital_state


def test_sparse_ao_mo_congruences_match_dense_algebra():
    rng = np.random.default_rng(91)
    coefficients = rng.normal(size=(7, 3))
    matrix_mo = rng.normal(size=(2, 3, 3))
    matrix_mo = 0.5 * (matrix_mo + matrix_mo.swapaxes(-1, -2))
    rows, columns = np.tril_indices(7)
    packed = sparse_ao_from_mo(coefficients, matrix_mo, rows, columns)
    for root in range(2):
        dense = coefficients @ matrix_mo[root] @ coefficients.T
        assert np.allclose(packed.values[root], dense[rows, columns])
        recovered = sparse_mo_from_ao(packed.root(root), coefficients)
        assert np.allclose(recovered, coefficients.T @ dense @ coefficients)


def test_sparse_lowdin_adjoint_matches_dense_sylvester_solution():
    rng = np.random.default_rng(719)
    size = 6
    raw = rng.normal(scale=0.05, size=(size, size))
    overlap_dense = np.eye(size) + raw @ raw.T
    values, vectors = np.linalg.eigh(overlap_dense)
    inverse_dense = (vectors * values**-0.5) @ vectors.T
    root_dense = (vectors * values**0.5) @ vectors.T
    source_dense = rng.normal(scale=0.02, size=(size, size))
    source_dense = 0.5 * (source_dense + source_dense.T)
    rows, columns = np.tril_indices(size)
    allowed = tuple((int(row), int(column)) for row, column in zip(rows, columns))
    domains = LocalizedOrbitalDomains(
        tuple(tuple(range(size)) for _ in range(size)),
        tuple(range(size)),
        allowed,
    )
    overlap = SparseSymmetricMatrix(size, rows, columns, overlap_dense[rows, columns])
    inverse = SparseSymmetricMatrix(size, rows, columns, inverse_dense[rows, columns])
    source = SparseSymmetricMatrix(size, rows, columns, source_dense[rows, columns])
    result = sparse_square_root_adjoint(overlap, inverse, domains, source, tolerance=1.0e-12)
    transformed = vectors.T @ source_dense @ vectors
    expected = (
        vectors @ (transformed / (np.sqrt(values)[:, None] + np.sqrt(values)[None, :])) @ vectors.T
    )
    assert result.converged
    assert result.residual_norm < 1.0e-11
    assert np.allclose(result.solution.to_dense(), expected, atol=2.0e-11)
    assert np.allclose(
        root_dense @ result.solution.to_dense() + result.solution.to_dense() @ root_dense,
        source_dense,
        atol=2.0e-11,
    )


def test_sparse_gfn2_density_response_matches_dense_on_pair_domain():
    calculator, state = _oh_state()
    context = calculator._prepare_density_response_gradient_context(state)
    dense_kernel = context["kernel"]
    sparse_kernel = calculator.sparse_density_response_kernel(state, _context=context)
    domains = context["domains"]
    rng = np.random.default_rng(817)
    dense = rng.normal(scale=0.03, size=state.fock.shape)
    dense = 0.5 * (dense + dense.T)
    perturbation = SparseSymmetricMatrix.from_dense(dense, domains, threshold=0.0)
    dense_local = perturbation.to_dense()
    expected = dense_kernel(dense_local)
    observed = sparse_kernel(perturbation)
    assert np.allclose(
        observed.values,
        expected[observed.rows, observed.columns],
        atol=3.0e-12,
        rtol=2.0e-11,
    )
    direction = rng.normal(scale=0.02, size=len(state.atomic_numbers))
    assert np.allclose(
        d4_charge_hessian(
            dense_kernel.reference_multipoles.charges,
            dense_kernel.d4_prepared,
        )
        @ direction,
        d4_charge_hessian_matvec(
            dense_kernel.reference_multipoles.charges,
            direction,
            dense_kernel.d4_prepared,
        ),
        atol=2.0e-13,
        rtol=2.0e-12,
    )


def test_full_domain_localized_operator_reproduces_parent_matrix():
    _, state = _oh_state()
    selection = SFTDASelectionPolicy(spectral_range_ev=30.0)
    parent = SpinFlipExcitationSpace.from_grimme_window(state, selection)
    response = AtomicTransitionChargeResponse.grimme_xtb_spin_flip(state, parent)
    policy = LocalizedSFTDAPolicy(
        configuration_population_threshold=0.0,
        support_tail_tolerance=0.0,
        center_cutoff_bohr=1.0e6,
        maximum_configurations_per_atom=parent.size,
        truncation_error_tolerance_hartree=1.0e-10,
    )
    space = build_localized_spin_flip_space(state, parent, policy)
    operator = build_sparse_sf_tda_operator(state, space, policy)
    observed = np.diag(operator.diagonal_hartree.copy())
    observed[operator.rows, operator.columns] = operator.values_hartree
    observed[operator.columns, operator.rows] = operator.values_hartree
    full = np.diag(parent.diagonal_hartree) + response.materialize_for_validation()
    expected = full[np.ix_(space.parent_indices, space.parent_indices)]
    assert np.allclose(observed, expected, atol=2.0e-12, rtol=2.0e-11)
    assert operator.omitted_coupling_bound_hartree < 1.0e-14


def test_sparse_operator_adjoint_matches_finite_difference():
    _, state = _oh_state()
    parent = SpinFlipExcitationSpace.from_grimme_window(
        state, SFTDASelectionPolicy(spectral_range_ev=30.0)
    )
    policy = LocalizedSFTDAPolicy(
        configuration_population_threshold=0.0,
        support_tail_tolerance=0.0,
        center_cutoff_bohr=1.0e6,
        maximum_configurations_per_atom=parent.size,
    )
    operator = build_sparse_sf_tda_operator(
        state, build_localized_spin_flip_space(state, parent, policy), policy
    )
    matrix = np.diag(operator.diagonal_hartree.copy())
    matrix[operator.rows, operator.columns] = operator.values_hartree
    matrix[operator.columns, operator.rows] = operator.values_hartree
    _, vectors = np.linalg.eigh(matrix)
    amplitudes = vectors[:, :2].T
    adjoint = sparse_sf_tda_operator_adjoint(operator, amplitudes)
    step = 1.0e-6
    pair = 0
    plus = matrix.copy()
    minus = matrix.copy()
    row, column = operator.rows[pair], operator.columns[pair]
    plus[row, column] += step
    plus[column, row] += step
    minus[row, column] -= step
    minus[column, row] -= step
    numerical = (np.linalg.eigvalsh(plus)[:2] - np.linalg.eigvalsh(minus)[:2]) / (2.0 * step)
    assert np.allclose(adjoint.pair_values[:, pair], numerical, atol=2.0e-9)


def test_sparse_z_vector_keeps_ao_response_pair_packed():
    rng = np.random.default_rng(52)
    size = 6
    orbitals = 4
    coefficients, _ = np.linalg.qr(rng.normal(size=(size, orbitals)))
    energies = np.asarray((-0.8, -0.3, 0.2, 0.7))
    occupations = np.asarray((2.0, 1.0, 0.0, 0.0))
    left, right = np.triu_indices(orbitals, 1)
    source = rng.normal(scale=0.02, size=(2, len(left)))
    metric = rng.normal(scale=0.01, size=(2, orbitals, orbitals))
    metric = 0.5 * (metric + metric.swapaxes(-1, -2))
    ao_rows, ao_columns = np.tril_indices(size)

    def zero_kernel(matrix):
        return SparseSymmetricMatrix(
            matrix.size, matrix.rows, matrix.columns, np.zeros_like(matrix.values)
        )

    result = matrix_free_sparse_z_vector(
        coefficients,
        energies,
        occupations,
        source,
        metric,
        ao_rows,
        ao_columns,
        zero_kernel,
        tolerance=1.0e-12,
    )
    assert np.allclose(result.orbital_z_vector, source)
    assert result.response_density.values.shape == (2, len(ao_rows))
    assert result.response_weighted_density.values.shape == (2, len(ao_rows))
    assert np.all(result.iterations == 1)

    sparse_coefficients = SparseOrbitalCoefficients.from_dense(coefficients)
    sparse_metric = SparseOrbitalMetricBatch(
        metric[:, left, right], np.diagonal(metric, axis1=1, axis2=2)
    )
    sparse_result = matrix_free_sparse_z_vector(
        sparse_coefficients,
        energies,
        occupations,
        source,
        sparse_metric,
        ao_rows,
        ao_columns,
        zero_kernel,
        tolerance=1.0e-12,
    )
    assert sparse_result.coefficient_backend == "csr-native"
    np.testing.assert_allclose(
        sparse_result.orbital_z_vector, result.orbital_z_vector, atol=2.0e-13
    )
    np.testing.assert_allclose(
        sparse_result.response_density.values,
        result.response_density.values,
        atol=2.0e-13,
    )
    np.testing.assert_allclose(
        sparse_result.response_weighted_density.values,
        result.response_weighted_density.values,
        atol=2.0e-13,
    )


def test_localized_rotation_graph_is_extensive_at_fixed_environment():
    counts = []
    for size in (32, 64, 128):
        coefficients = np.eye(size)
        coordinates = np.column_stack((1.5 * np.arange(size), np.zeros((size, 2))))
        space = build_localized_rotation_space(
            coefficients,
            np.arange(size),
            coordinates,
            cutoff_bohr=1.6,
            tail_tolerance=0.0,
        )
        counts.append(space.size)
    assert counts == [31, 63, 127]


def test_direct_local_space_never_builds_a_parent_rectangle():
    _, state = _oh_state()
    policy = LocalizedSFTDAPolicy(
        configuration_population_threshold=0.0,
        support_tail_tolerance=0.0,
        support_radius_bohr=1.0e5,
        center_cutoff_bohr=1.0e6,
        maximum_configurations_per_atom=1000,
    )
    space = build_extensive_localized_spin_flip_space(
        state, SFTDASelectionPolicy(spectral_range_ev=30.0), policy
    )
    assert space.parent is None
    assert np.all(space.parent_indices == -1)
    assert space.orbital_gaps_hartree.shape == (space.size,)


def test_localized_sparse_complete_gradient_matches_reconverged_difference():
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    policy = LocalizedSFTDAPolicy(
        configuration_population_threshold=0.0,
        support_tail_tolerance=0.0,
        support_radius_bohr=1.0e5,
        center_cutoff_bohr=1.0e6,
        maximum_configurations_per_atom=1000,
        truncation_error_tolerance_hartree=1.0e-8,
    )

    def evaluate(displaced):
        return GFN2Calculator(
            ("O", "H", "H"), charge=1, multiplicity=2, temperature_kelvin=0.0
        ).evaluate_sf_tda_localized(
            displaced,
            roots=3,
            locality_policy=policy,
            eigensolver_tolerance_hartree=1.0e-11,
            z_vector_tolerance=1.0e-9,
        )

    analytic = evaluate(coordinates)
    step_angstrom = 3.0e-5
    plus = coordinates.copy()
    minus = coordinates.copy()
    plus[1, 0] += step_angstrom
    minus[1, 0] -= step_angstrom
    numerical = (evaluate(plus).total_energies_hartree - evaluate(minus).total_energies_hartree) / (
        2.0 * step_angstrom / 0.529177210903
    )
    assert np.allclose(
        analytic.total_gradients_hartree_per_bohr[:, 1, 0],
        numerical,
        atol=3.0e-8,
        rtol=3.0e-6,
    )
    assert all(
        isinstance(analytic.z_vector_result.response_density.root(root), SparseSymmetricMatrix)
        for root in range(3)
    )


def test_external_rotation_certificate_is_fail_closed_for_omitted_source():
    coefficients = np.eye(4)
    energies = np.asarray((-1.0, -0.4, 0.3, 0.9))
    occupations = np.asarray((2.0, 2.0, 0.0, 0.0))
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (40.0, 0.0, 0.0), (60.0, 0.0, 0.0))
    )
    space = build_localized_rotation_space(
        coefficients,
        np.arange(4),
        coordinates,
        cutoff_bohr=2.0,
        tail_tolerance=0.0,
    )
    assert not space.complete
    rows, columns = np.tril_indices(4)

    def zero_kernel(matrix):
        return SparseSymmetricMatrix(
            matrix.size, matrix.rows, matrix.columns, np.zeros_like(matrix.values)
        )

    full_source = np.zeros((1, 6))
    full_source[0, 0] = 2.0e-4
    result = matrix_free_sparse_z_vector(
        coefficients,
        energies,
        occupations,
        full_source[:, :0],
        np.zeros((1, 4, 4)),
        rows,
        columns,
        zero_kernel,
        rotation_space=space,
    )
    certificate = certify_localized_z_vector(
        coefficients,
        energies,
        occupations,
        full_source,
        result,
        rows,
        columns,
        zero_kernel,
        error_tolerance=1.0e-6,
    )[0]
    assert not certificate.qualified
    assert np.isclose(certificate.omitted_residual_norm, 2.0e-4)
    assert np.isclose(certificate.z_error_bound, 2.0e-4)
