"""Installed, byte-pinned copy of the existing TS exploration protocol."""

from hashlib import sha256
from importlib import resources
from pathlib import Path


TS_EXPLORATION_PROTOCOL_SHA256 = "ddf11936f72c269884619c80a9b84da05a360601a40f891864563f3b9ee251fc"
TS_EXPLORATION_PROTOCOL_FILENAME = "TS_PRELIMINARY_EXPLORATION_PROTOCOL.md"


def ts_exploration_protocol_path() -> Path:
    """Return the installed resource, never an inferred private checkout path."""
    resource = resources.files("matrix_gui").joinpath("data", TS_EXPLORATION_PROTOCOL_FILENAME)
    path = Path(str(resource))
    if not path.is_file():
        raise RuntimeError("Installed TS exploration protocol is missing")
    if sha256(path.read_bytes()).hexdigest() != TS_EXPLORATION_PROTOCOL_SHA256:
        raise RuntimeError("Installed TS exploration protocol changed in place")
    return path
