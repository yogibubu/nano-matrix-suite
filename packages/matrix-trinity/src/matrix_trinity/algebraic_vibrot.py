"""Molecular algebraic vibration-rotation coefficients shared with LOCK.

TRINITY and LOCK use the same coefficient owner, and mode/frame conventions. The operator contact in normal_rovib remains an independent
reference; it is not called by the algebraic production formula.
"""
from matrix_rovib.algebraic_h31 import (
    AlgebraicH31Coefficients,
    rectilinear_h31_algebraic,
)

__all__ = ["AlgebraicH31Coefficients", "rectilinear_h31_algebraic"]

from .algebraic_hw import AlgebraicHWDipoleOrders, algebraic_hw_dipole_orders
__all__ += ["AlgebraicHWDipoleOrders", "algebraic_hw_dipole_orders"]
