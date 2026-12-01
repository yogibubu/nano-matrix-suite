from types import SimpleNamespace
import itertools

import numpy as np
import pytest

from matrix_trinity.vibronic_spectator_rates import _SpectatorOverlapKernel


def kernel_fixture(initial_dimensions, final_dimensions):
    rng = np.random.default_rng(761)
    kernel = object.__new__(_SpectatorOverlapKernel)
    initial = np.array(list(itertools.product(*(range(n) for n in initial_dimensions))))
    # A sparse initial support and a non-Cartesian, permuted final support.
    initial = initial[initial.sum(axis=1) <= 3]
    final = np.array(list(itertools.product(*(range(n) for n in final_dimensions))))
    final = final[rng.permutation(len(final))][::2]
    kernel.initial, kernel.final = initial, final
    kernel.ground = .73
    kernel.diagnostics = dict(component_cache_hits=0, component_cache_bytes=0,
        maximum_component_cache_bytes=1024**2, maximum_component_cache_entries=4096)
    from collections import OrderedDict
    kernel.component_cache = OrderedDict()
    kernel.components = []
    for axis, (ni, nf) in enumerate(zip(initial_dimensions, final_dimensions)):
        table = rng.normal(size=(nf, ni))
        component = SimpleNamespace(initial=np.zeros((ni, 1)), final=np.zeros((nf, 1)))
        component._evaluate_direct = lambda modes, occupations, table=table: table*(1+.01*np.sum(occupations))
        kernel.components.append((component, initial[:, axis], final[:, axis], {axis}))
    return kernel


@pytest.mark.parametrize('complex_coefficients', [False, True])
@pytest.mark.parametrize('dimensions', [((4, 3, 2), (3, 2, 4)), ((1, 3, 1), (7, 2, 1))])
def test_exact_factorized_contraction(complex_coefficients, dimensions):
    kernel = kernel_fixture(*dimensions)
    rng = np.random.default_rng(981)
    coefficients = rng.normal(size=len(kernel.initial))
    if complex_coefficients:
        coefficients = coefficients+1j*rng.normal(size=len(coefficients))
    vacuum = int(np.flatnonzero(np.all(kernel.initial == 0, axis=1))[0])
    contraction = kernel.prepare_contraction(coefficients, vacuum)
    assert contraction.tensor is not None
    for occupations in ([0, 1, 2], [2, 1, 0]):
        modes = np.arange(len(occupations))
        overlap = kernel.evaluate(modes, occupations)
        packet, harmonic = contraction(modes, occupations)
        np.testing.assert_allclose(packet, overlap @ coefficients, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(harmonic, overlap[:, vacuum], rtol=1e-14, atol=1e-14)
    assert kernel.diagnostics['contraction_coefficient_pruning_used'] is False


def test_memory_guard_preserves_original_contraction():
    kernel = kernel_fixture((3, 2), (2, 4))
    coefficients = np.arange(len(kernel.initial), dtype=float)
    contraction = kernel.prepare_contraction(coefficients, 0, maximum_workspace_bytes=1)
    assert contraction.tensor is None
    overlap = kernel.evaluate([0, 1], [1, 2])
    packet, harmonic = contraction([0, 1], [1, 2])
    np.testing.assert_allclose(packet, overlap @ coefficients)
    np.testing.assert_array_equal(harmonic, overlap[:, 0])


def test_connected_generator_preserves_original_contraction():
    kernel = kernel_fixture((3,), (4,))
    kernel.components = []
    table = np.arange(len(kernel.final)*len(kernel.initial)).reshape(len(kernel.final), -1)
    kernel._evaluate_direct = lambda modes, occupations: table
    coefficients = np.arange(len(kernel.initial), dtype=float)
    contraction = kernel.prepare_contraction(coefficients, 0)
    packet, harmonic = contraction([], [])
    np.testing.assert_allclose(packet, table @ coefficients)
    np.testing.assert_array_equal(harmonic, table[:, 0])
