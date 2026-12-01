"""Ordered parser-family registry."""

from .core import add_commands as add_core_commands
from .acquisition import add_commands as add_acquisition_commands
from .backends import add_commands as add_backends_commands
from .fragments import add_commands as add_fragments_commands
from .spectroscopy import add_commands as add_spectroscopy_commands
try:
    from .morpheus import add_commands as add_morpheus_commands
except ModuleNotFoundError:
    # Optional host-specific parser; keep core commands usable on minimal nodes.
    add_morpheus_commands = None
from .link import add_commands as add_link_commands
from .trinity import add_commands as add_trinity_commands
from .references import add_commands as add_references_commands
from .smith import add_commands as add_smith_commands
from .dynamics import add_commands as add_dynamics_commands
from .rama import add_commands as add_rama_commands

PARSER_BUILDERS = (
    add_core_commands,
    add_acquisition_commands,
    add_backends_commands,
    add_fragments_commands,
    add_spectroscopy_commands,
    *(() if add_morpheus_commands is None else (add_morpheus_commands,)),
    add_link_commands,
    add_trinity_commands,
    add_references_commands,
    add_smith_commands,
    add_dynamics_commands,
    add_rama_commands,
)

__all__ = ["PARSER_BUILDERS"]
