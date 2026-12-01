from decimal import Decimal, localcontext
import numpy as np
import pytest
from matrix_kinetics.master_equation.precision import PrecisionRateGraph
from matrix_kinetics.master_equation.precision_modes import reversible_precision_modes


@pytest.mark.parametrize("bits", [53, 113, 237])
def test_original_precision_two_state_decay_modes_preserve_tiny_loss(bits):
    graph = PrecisionRateGraph(2, ((0, 1, "1e60"), (1, 0, "1e60")), dict(P=("1", "2")))
    result = reversible_precision_modes(graph, ["1", "1"], count=2, precision_bits=bits)
    with localcontext() as ctx:
        ctx.prec = 200
        f = Decimal("1e60")
        slow = (2 * f + 3 - (4 * f * f + 1).sqrt()) / 2
        assert abs(Decimal(result.decay_rates_s1[0]) - slow) < Decimal(2) ** (-bits + 8)
        assert max(map(Decimal, result.relative_residuals)) < Decimal(2) ** (-bits + 8)
    assert result.stored_rate_pairs == 1


@pytest.mark.parametrize("n", [128, 512])
def test_sparse_extended_modes_match_independent_finite_chain_spectrum(n):
    frequency = 100
    edges = tuple(
        edge
        for i in range(n - 1)
        for edge in ((i, i + 1, str(frequency)), (i + 1, i, str(frequency)))
    )
    graph = PrecisionRateGraph(n, edges, dict(P=("1",) * n))
    result = reversible_precision_modes(
        graph, ["1"] * n, count=2, precision_bits=53, maximum_outer_iterations=50
    )
    expected = 1 + 2 * frequency * (1 - np.cos(np.arange(2) * np.pi / n))
    np.testing.assert_allclose(
        [float(x) for x in result.decay_rates_s1], expected, rtol=1e-12, atol=1e-13
    )
    assert result.subspace_size == 6 and result.stored_rate_pairs == n - 1


def test_precision_modes_reject_nonreversible_and_excessive_budget():
    graph = PrecisionRateGraph(2, ((0, 1, "1"),), dict(P=("1", "1")))
    with pytest.raises(ValueError, match="detailed balance"):
        reversible_precision_modes(graph, ["1", "1"])
    with pytest.raises(ValueError, match="resource budgets"):
        reversible_precision_modes(graph, ["1", "1"], maximum_states=1)
