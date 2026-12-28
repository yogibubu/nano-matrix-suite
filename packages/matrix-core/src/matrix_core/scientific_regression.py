"""Compatibility CLI for the KEYMAKER orchestration owner in matrix-gui.

Core retains the public entry point and generic scientific records; calculation
orchestration is provided by the optional KEYMAKER integration package.
"""
from importlib import import_module


def _owner():
    return import_module("matrix_gui.keymaker_scientific_regression")


def run_regressions(directory, *, previous_report=None, maximum_time_ratio=3., maximum_memory_ratio=2.):
    return _owner().run_regressions(directory, previous_report=previous_report,
        maximum_time_ratio=maximum_time_ratio, maximum_memory_ratio=maximum_memory_ratio)


def main(argv=None):
    return _owner().main(argv)


def __getattr__(name):
    if name.startswith('__'):
        raise AttributeError(name)
    return getattr(_owner(), name)


def __dir__():
    return sorted(set(globals()) | set(dir(_owner())))


if __name__ == '__main__':
    raise SystemExit(main())
