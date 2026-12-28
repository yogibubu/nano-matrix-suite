"""Independent checks of cached integrals and symmetric resident SCF algebra."""
import numpy as np
import pytest

from matrix_gfn2 import GFN2Calculator, build_molecular_basis, load_gfn2_parameters
import matrix_gfn2.basis as basis_module


@pytest.mark.parametrize('numbers', [(1, 6, 8), (26, 30, 8), (12, 26, 35)])
@pytest.mark.parametrize('threads', [1, 4])
def test_normalized_shell_cache_matches_uncached_primitive_recurrence(numbers, threads):
    xyz = np.array(((0., 0., 0.), (2.7, .2, -.1), (-1.2, 1.7, .4)))
    basis = build_molecular_basis(numbers, xyz, load_gfn2_parameters())
    orbitals = basis.cartesian_orbitals
    signature = tuple((item.angular, item.primitives) for item in orbitals)
    angular, exponents, coefficients, counts = basis_module._compiled_multipole_basis_static(signature)
    _, _, normalized, _ = basis_module._compiled_multipole_basis_native_static(signature)
    norms = basis_module._compiled_multipole_basis_norms(signature)
    left, right = np.tril_indices(len(orbitals))
    left, right = left.astype(np.int32), right.astype(np.int32)
    centers = np.array([orbital.center_bohr for orbital in orbitals])
    origin = np.array((.3, -.5, .2))
    kernel = basis_module._gfn2_native.multipole_pair_batch
    reference = kernel(centers, angular, exponents, coefficients, counts,
        left, right, norms, origin, threads, 0)
    cached = kernel(centers, angular, exponents, normalized, counts,
        left, right, norms, origin, threads, 1)
    for actual, expected in zip(cached, reference):
        np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=3e-12)
    # Reuse the thread-local workspace for another geometry and origin.
    shifted = centers + np.array((11., -7., 4.))
    shifted_origin = origin + np.array((11., -7., 4.))
    repeated = kernel(shifted, angular, exponents, normalized, counts,
        left, right, norms, shifted_origin, threads, 1)
    for actual, expected in zip(repeated, reference):
        np.testing.assert_allclose(actual, expected, atol=3e-11, rtol=3e-12)


@pytest.mark.parametrize('symbols,electrons,multiplicity,temperature', [
    (('O','H','H'), 0, 1, 0.),
    (('O','H','H'), 8, 1, 0.),
    (('O','H','H'), 7, 2, 300.),
    (('O','H','H'), 8, 1, 70000.),
    (('He',), 2, 1, 0.),
])
def test_resident_syrk_density_matches_complete_orbital_product(symbols, electrons, multiplicity, temperature):
    xyz = np.array(((0., 0., 0.), (.9572, .1, .08), (-.239987, .927297, -.03)))[:len(symbols)]
    calc = GFN2Calculator(symbols)
    ref = calc.evaluate(xyz, retain_orbitals=True)
    context = calc._active_native_context
    state = ref.orbital_state
    n = len(state.orbital_energies_hartree)
    initial = (state.coefficients * (state.alpha_occupations + state.beta_occupations)) @ state.coefficients.T
    for method in ('resident_iscf', 'resident_diis'):
        options = dict(electrons=electrons, multiplicity=multiplicity,
            temperature_kelvin=temperature, wavefunction_tolerance=1e-12,
            energy_tolerance=1e-12)
        if method == 'resident_diis':
            options['maximum_cycles'] = 1
        result = getattr(context, method)(initial, **options)
        _, density, energies, coefficients, occupations = result[:5]
        expected = (coefficients * occupations) @ coefficients.T
        np.testing.assert_allclose(density, expected, atol=5e-14, rtol=5e-14)
        np.testing.assert_array_equal(density, density.T)
        assert float(np.sum(occupations)) == pytest.approx(electrons, abs=1e-12)
        assert coefficients.shape == (n, n)
        assert np.trace(density @ ref.orbital_state.overlap) == pytest.approx(electrons, abs=2e-12)
        if electrons == 0:
            np.testing.assert_array_equal(density, 0.)


def test_resident_cholesky_factor_survives_repeated_generalized_solves():
    from scipy.linalg import eigh
    calc = GFN2Calculator(('O','H','H'))
    state = calc.evaluate(np.array(((0.,0.,0.),(.9572,.1,.08),(-.239987,.927297,-.03))),
        retain_orbitals=True).orbital_state
    context = calc._active_native_context
    rng = np.random.default_rng(108)
    for _ in range(12):
        matrix = rng.normal(size=state.overlap.shape)
        matrix = matrix+matrix.T
        values, vectors = context.generalized_eigh(matrix)
        expected = eigh(matrix,state.overlap,eigvals_only=True,check_finite=False)
        np.testing.assert_allclose(values,expected,atol=2e-13,rtol=2e-13)
        np.testing.assert_allclose(vectors.T @ state.overlap @ vectors,np.eye(len(values)),atol=2e-14)
        np.testing.assert_allclose(matrix @ vectors,
            (state.overlap @ vectors) * values,atol=2e-13,rtol=2e-13)
