"""Expose the standalone LOCK Herman–Wallis algebra to TRINITY callers."""

from dataclasses import fields

from matrix_rovib.algebraic_hw import AlgebraicHWDipoleOrders
from matrix_rovib.algebraic_hw import algebraic_hw_dipole_orders as _lock_dipole_orders
from matrix_rovib.normal_rovib import NormalRovibOperators as LOCKNormalOperators

from .normal_rovib import NormalRovibOperators


def algebraic_hw_dipole_orders(operators, lower, upper, **options):
    """Use the same molecular coefficients with TRINITY's Taylor operators."""
    if isinstance(operators, NormalRovibOperators):
        operators = LOCKNormalOperators(**{
            field.name: getattr(operators, field.name) for field in fields(LOCKNormalOperators)
        })
    return _lock_dipole_orders(operators, lower, upper, **options)


__all__ = ["AlgebraicHWDipoleOrders", "algebraic_hw_dipole_orders"]
