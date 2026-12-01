"""Check derivative information against an independently specified potential."""

import numpy as np
import pytest

from matrix_architect.fit_stencil import paired_residual_blocks


def test_cubic_and_quartic_information_from_acquired_hessians():
    # V = k q²/2 + a q³/6 + b q⁴/24. The known k is subtracted first.
    # Check different displacements, including a small fourth-order signal.
    steps = np.array([0.02, 0.16])
    q = np.array([0.0, steps[0], -steps[0], steps[1], -steps[1]])
    cubic, quartic = -2.3, 0.017
    design = np.stack((q, q**2 / 2), axis=-1)[:, None, :]
    target = (cubic * q + quartic * q**2 / 2)[:, None]
    saved = target.copy()
    blocks = paired_residual_blocks(
        design, target, center=0, pairs=np.array([[1, 2], [3, 4]]),
        half_steps=steps,
    )
    np.testing.assert_allclose(blocks.odd_target[:, 0], cubic, atol=1e-12)
    np.testing.assert_allclose(blocks.even_target[:, 0], quartic, atol=1e-12)
    matrix = np.vstack((blocks.odd_design[:, 0], blocks.even_design[:, 0]))
    rhs = np.r_[blocks.odd_target[:, 0], blocks.even_target[:, 0]]
    np.testing.assert_allclose(np.linalg.lstsq(matrix, rhs, rcond=None)[0],
                               [cubic, quartic], atol=1e-12)
    np.testing.assert_array_equal(target, saved)


def test_tensor_observations_preserve_components_and_common_offset():
    rng = np.random.default_rng(8)
    base, odd, even = rng.normal(size=(3, 2, 2, 4))
    h = 0.12
    a = np.array([base, base + h * odd + h*h*even/2,
                  base - h * odd + h*h*even/2])
    c = rng.normal(size=4)
    blocks = paired_residual_blocks(a, a @ c, center=0,
                                   pairs=np.array([[1, 2]]), half_steps=np.array([h]))
    np.testing.assert_allclose(blocks.odd_design[0], odd, atol=1e-12)
    np.testing.assert_allclose(blocks.even_design[0], even, atol=1e-12)
    np.testing.assert_allclose(blocks.even_target[0], even @ c, atol=1e-12)


def test_independently_known_central_limit_preserves_raw_hessians():
    # A synthetic quartic potential, observed with two distinct backend
    # central limits. The offsets are known independently, not fitted.
    h = np.array([0.08, 0.16])
    q = np.array([0.0, h[0], -h[0], h[1], -h[1]])
    cubic, quartic = 0.7, -0.2
    design = np.column_stack((q, q*q/2))
    raw = design @ np.array([cubic, quartic])
    offsets = np.array([0.002, -0.001])
    raw[1:3] += offsets[0]
    raw[3:5] += offsets[1]
    saved = raw.copy()
    result = paired_residual_blocks(
        design, raw, center=0, pairs=np.array([[1, 2], [3, 4]]),
        half_steps=h, target_center_offsets=offsets,
    )
    np.testing.assert_allclose(result.odd_target, cubic, atol=1e-12)
    np.testing.assert_allclose(result.even_target, quartic, atol=1e-12)
    np.testing.assert_allclose(result.even_design, [[0, 1], [0, 1]], atol=1e-12)
    np.testing.assert_array_equal(raw, saved)


@pytest.mark.parametrize("offsets", [np.array([np.nan]), np.ones((1, 1)), np.ones(2)])
def test_invalid_central_limits_are_rejected(offsets):
    with pytest.raises(ValueError, match="central target offsets"):
        paired_residual_blocks(
            np.ones((3, 2)), np.ones(3), center=0,
            pairs=np.array([[1, 2]]), half_steps=np.array([0.1]),
            target_center_offsets=offsets,
        )


@pytest.mark.parametrize("pairs,steps", [
    ([[1, 1]], [0.1]), ([[0, 1]], [0.1]), ([[1, 3]], [0.1]),
    ([[1.0, 2.0]], [0.1]), ([[1, 2]], [0.0]), ([[1, 2]], [np.nan]),
])
def test_invalid_stencils_are_rejected(pairs, steps):
    with pytest.raises(ValueError):
        paired_residual_blocks(np.ones((3, 2)), np.ones(3), center=0,
                               pairs=np.array(pairs), half_steps=np.array(steps))
