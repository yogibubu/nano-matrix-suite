"""Ordered lazy command-family dispatch registry."""

from __future__ import annotations

from importlib import import_module

from ..command_helpers import UNHANDLED


def _lazy_dispatch(module_name: str):
    """Return a stable dispatcher that imports its command family on demand."""

    def dispatch(args, parser, root):
        module = import_module(f".{module_name}", __name__)
        return module.dispatch(args, parser, root)

    dispatch.__name__ = f"dispatch_{module_name}"
    dispatch.__qualname__ = dispatch.__name__
    return dispatch

_COMMAND_FAMILIES = (
    (
        "core",
        frozenset(
            {
                "init",
                "provenance",
                "oracle",
                "apoc",
                "gui",
                "validate",
                "topology",
                "contracts",
                "help",
                "manuals",
                "properties",
                "qm",
            }
        ),
    ),
    ("acquisition", frozenset({"link", "sentinel", "babel"})),
    (
        "backends",
        frozenset(
            {
                "gaussian",
                "molpro",
                "orca",
                "nwchem",
                "mrcc",
                "cfour",
                "xtb",
                "pyscf",
                "et",
                "lcb25",
            }
        ),
    ),
    ("fragments", frozenset({"fragments"})),
    (
        "spectroscopy",
        frozenset(
            {"bane", "rovib", "lock", "thermo", "kinetics", "gf", "vpt2-vci", "hybrid-vibrations", "dvr"}
        ),
    ),
    (
        "morpheus",
        frozenset(
            {
                "semiexp",
                "semiexp-ensemble",
                "semiexp-ensemble-paper",
                "semiexp-ensemble-prior-scan",
                "semiexp-ensemble-synthon-scan",
                "semiexp-benchmark",
            }
        ),
    ),
    ("link", frozenset({"link"})),
    ("trinity", frozenset({"trinity", "sati"})),
    (
        "references",
        frozenset(
            {"multistructure-reference-search", "multistructure-build-reference-geometry"}
        ),
    ),
    ("smith", frozenset({"gicforge", "smith", "SMITH"})),
    ("dynamics", frozenset({"dynamics"})),
    ("rama", frozenset({"rama"})),
)

COMMAND_DISPATCHERS = tuple(_lazy_dispatch(name) for name, _commands in _COMMAND_FAMILIES)


def command_dispatchers(command: str | None):
    """Return only command families that can own ``command``.

    Some top-level commands deliberately span more than one family (notably
    LINK acquisition and optimization).  Routing by the already-parsed
    command preserves that ordered fall-through while avoiding imports of
    unrelated scientific packages on every CLI invocation.
    """

    if command is None:
        return COMMAND_DISPATCHERS
    selected = tuple(
        dispatcher
        for dispatcher, (_name, commands) in zip(COMMAND_DISPATCHERS, _COMMAND_FAMILIES)
        if command in commands
    )
    return selected or COMMAND_DISPATCHERS

__all__ = ["COMMAND_DISPATCHERS", "UNHANDLED", "command_dispatchers"]
