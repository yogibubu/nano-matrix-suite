"""Compatibility imports for the isotope acquisition service owned by TRINITY."""

from matrix_trinity.isotope_acquisition import (
    BOHR, METHODS, PROTOCOL_ID, RESULT_SCHEMA,
    acquire_isotope_deltabvib, choose_isotope_acquisition_method,
)

__all__ = [
    "BOHR", "METHODS", "PROTOCOL_ID", "RESULT_SCHEMA",
    "acquire_isotope_deltabvib", "choose_isotope_acquisition_method",
]
