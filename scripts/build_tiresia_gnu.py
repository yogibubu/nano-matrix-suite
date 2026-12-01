"""Compatibility command for the TIRESIA reference harness.

Independent continuum operators live in matrix_sparks.continuum.
"""

from _sparks_cli import add_sparks_source

add_sparks_source()

from matrix_sparks.reference.tiresia.build import (  # noqa: E402,F401
    UNIT_NAME,
    main,
    portable_source,
    write_changed,
)

if __name__ == "__main__":
    main()
