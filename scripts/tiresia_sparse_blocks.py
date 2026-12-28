"""Compatibility command for the TIRESIA reference harness.

Independent continuum operators live in matrix_sparks.continuum.
"""

from _sparks_cli import add_sparks_source

add_sparks_source()

from matrix_sparks.reference.tiresia.overlays.sparse_blocks import (
    prepare_sparse_blocks,  # noqa: E402,F401
)
