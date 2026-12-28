"""Shared geometry of a sphere mapped onto an ellipsoidal surface."""

import numpy as np


def affine_surface_geometry(unit_nodes, center, affine, array_module=np):
    """Return Cartesian surface points and area Jacobians per unit solid angle."""
    inverse = array_module.linalg.inv(affine)
    determinant = array_module.linalg.det(affine)
    points = center[None, :] + array_module.dot(unit_nodes, affine.T)
    jacobian = determinant * array_module.sqrt(
        array_module.sum(array_module.dot(unit_nodes, inverse) ** 2, axis=1)
    )
    return points, jacobian
