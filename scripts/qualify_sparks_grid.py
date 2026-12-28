"""Compatibility command for the TIRESIA reference harness.

Production continuum calculations are implemented in SPARKS.
"""

from _sparks_cli import add_sparks_source

add_sparks_source()

from matrix_sparks.reference.tiresia.qualification.grid import main  # noqa: E402,F401

if __name__ == "__main__":
    main()
