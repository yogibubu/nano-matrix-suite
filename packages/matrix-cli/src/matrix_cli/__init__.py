"""Top-level MATRIX command aggregation with a lightweight import surface."""

from __future__ import annotations


def main(argv=None, **kwargs):
    from .cli import main as run

    return run(argv, **kwargs)


def matrix_main(argv=None):
    from .cli import matrix_main as run

    return run(argv)


def link_main(argv=None):
    from .cli import link_main as run

    return run(argv)


def smith_main(argv=None):
    from .cli import smith_main as run

    return run(argv)


__all__ = [
    "link_main",
    "main",
    "matrix_main",
    "smith_main",
]
