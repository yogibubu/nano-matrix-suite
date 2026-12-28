"""Compatibility command for the TIRESIA reference harness.

Independent continuum operators live in matrix_sparks.continuum.
"""

from _sparks_cli import add_sparks_source

add_sparks_source()

from matrix_sparks.reference.tiresia.benchmarks.continuum import (  # noqa: E402,F401
    digest,
    execute,
    main,
)

if __name__ == "__main__":
    main()
