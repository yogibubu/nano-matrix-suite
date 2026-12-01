"""Small, stable public API for application and library consumers."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {'SemiexperimentalFitRequest': ('.contracts', 'SemiexperimentalFitRequest'), 'SemiexperimentalFitResult': ('.models', 'SemiexperimentalFitResult'), 'fit_semiexperimental_geometry': ('.fit', 'fit_semiexperimental_geometry'), 'fit_semiexperimental_with_trinity': ('.trinity_deltabvib', 'fit_semiexperimental_with_trinity'), 'read_observations': ('.io', 'read_observations'), 'write_observations_csv': ('.io', 'write_observations_csv')}

__all__ = list(_EXPORTS)

_EXPORTS['fit_bounded_semiexperimental_geometry'] = (
    '.bounded_refinement', 'fit_bounded_semiexperimental_geometry')
__all__.append('fit_bounded_semiexperimental_geometry')

def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    module = import_module(module_name, 'matrix_morpheus') if module_name.startswith(".") else import_module(module_name)
    value = getattr(module, attribute)
    globals()[name] = value
    return value
