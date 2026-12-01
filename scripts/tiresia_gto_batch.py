"""Compatibility command for the TIRESIA reference harness.

Independent continuum operators live in matrix_sparks.continuum.
"""

from _sparks_cli import add_sparks_source

add_sparks_source()

from matrix_sparks.reference.tiresia.overlays.gto_batch import (  # noqa: E402,F401
    DECLARATIONS,
    ROUTINES,
    prepare_gto_batch,
)
