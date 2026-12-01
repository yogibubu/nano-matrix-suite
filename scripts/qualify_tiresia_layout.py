"""Compatibility entry point for the TIRESIA reference layout qualification."""

from _sparks_cli import add_sparks_source

add_sparks_source()

from matrix_sparks.reference.tiresia.qualification.layout import main  # noqa: E402

if __name__ == "__main__":
    main()
