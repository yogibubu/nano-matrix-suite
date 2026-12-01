"""Complete response derivatives along a declared physical coordinate path."""

from __future__ import annotations

import numpy as np


def directional_response_jet(
    first,
    second,
    tangent,
    *,
    acceleration=None,
    second_representation="complete",
):
    """Contract response derivatives, including the nonlinear path term.

    The leading axes label the original coordinates. A second derivative
    supplied only on their diagonal cannot determine a general mixed
    direction. Such data require a direct displacement along the requested
    path, or the complete mixed second-derivative tensor.
    """
    first = np.asarray(first)
    second = np.asarray(second)
    tangent = np.asarray(tangent, dtype=float)
    if tangent.ndim != 1 or first.shape[:1] != tangent.shape:
        raise ValueError("Response derivatives and coordinate tangent differ")
    if not all(np.isfinite(x).all() for x in (first, second, tangent)):
        raise ValueError("Finite directional-response inputs required")
    n = len(tangent)
    if second_representation == "complete":
        if second.shape != (n, *first.shape):
            raise ValueError("Complete mixed response tensor required")
        curvature = np.einsum("i,j,ij...->...", tangent, tangent, second)
    elif second_representation == "diagonal":
        if second.shape != first.shape:
            raise ValueError("Diagonal response data have the wrong shape")
        active = np.count_nonzero(abs(tangent) > 1e-12 * max(1.0, np.max(abs(tangent))))
        if active > 1:
            raise ValueError(
                "Diagonal second response derivatives cannot be projected "
                "onto a mixed local direction; acquire the direct local "
                "response stencil or supply all mixed derivatives"
            )
        curvature = np.einsum("i,i...->...", tangent**2, second)
    else:
        raise ValueError("Declare complete or diagonal second-derivative data")
    if acceleration is not None:
        acceleration = np.asarray(acceleration, dtype=float)
        if acceleration.shape != tangent.shape or not np.isfinite(acceleration).all():
            raise ValueError("Coordinate acceleration has the wrong shape")
        curvature = curvature + np.einsum("i,i...->...", acceleration, first)
    return np.einsum("i,i...->...", tangent, first), curvature
