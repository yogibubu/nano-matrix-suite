"""Compatibility adapter for commands owned by :mod:`matrix_morpheus`."""

from matrix_morpheus.cli_commands import dispatch as _dispatch
from matrix_morpheus.cli_support import UNHANDLED as MORPHEUS_UNHANDLED

from ..command_helpers import UNHANDLED


def dispatch(args, parser, root):
    result = _dispatch(args, parser, root)
    return UNHANDLED if result is MORPHEUS_UNHANDLED else result


__all__ = ["dispatch"]
