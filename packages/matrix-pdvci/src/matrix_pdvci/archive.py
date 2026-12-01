"""Versioned persistence for contracted one-mode integrals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .basis import ContractedModeBasis


MODE_ARCHIVE_SCHEMA = "matrix.pdvci.mode-integrals.v1"


def _qualify_xh_metadata(metadata):
    if metadata.get("coordinate_role") != "XH":
        return
    from matrix_zaff.radial_from_jet import require_variational_xh_profile
    radial = require_variational_xh_profile(metadata.get("radial_profile", {}))
    fingerprint = hashlib.sha256(json.dumps(radial.to_dict(), sort_keys=True).encode()).hexdigest()
    if metadata.get("radial_profile_sha256") != fingerprint:
        raise ValueError("XH modal archive differs from its certified radial profile")


def _array_digest(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def save_mode_archive(path: str | Path, mode: ContractedModeBasis) -> Path:
    """Write one atomic compressed archive containing metadata and integrals."""
    destination = Path(path)
    _qualify_xh_metadata(mode.metadata)
    arrays = {"energies_cm": mode.energies_cm, **dict(mode.operators)}
    metadata = {
        "schema": MODE_ARCHIVE_SCHEMA,
        "label": mode.label,
        "basis_kind": mode.basis_kind,
        "active_size": mode.active_size,
        "virtual_size": mode.virtual_size,
        "primitive_dimension": mode.primitive_dimension,
        "metadata": dict(mode.metadata),
        "array_sha256": _array_digest(arrays),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp.npz")
    np.savez_compressed(temporary, metadata=np.asarray(json.dumps(metadata)), **arrays)
    temporary.replace(destination)
    return destination


def load_mode_archive(path: str | Path) -> ContractedModeBasis:
    """Load and verify a contracted one-mode archive."""
    with np.load(Path(path), allow_pickle=False) as stored:
        metadata = json.loads(str(stored["metadata"]))
        if metadata.get("schema") != MODE_ARCHIVE_SCHEMA:
            raise ValueError("unknown PDVCI one-mode archive schema")
        arrays = {name: np.array(stored[name]) for name in stored.files if name != "metadata"}
    if _array_digest(arrays) != metadata.get("array_sha256"):
        raise ValueError("one-mode integral archive checksum mismatch")
    _qualify_xh_metadata(metadata.get("metadata", {}))
    energies = arrays.pop("energies_cm")
    return ContractedModeBasis(
        label=metadata["label"],
        basis_kind=metadata["basis_kind"],
        energies_cm=energies,
        active_size=int(metadata["active_size"]),
        virtual_size=int(metadata["virtual_size"]),
        primitive_dimension=int(metadata["primitive_dimension"]),
        operators=arrays,
        metadata=metadata.get("metadata", {}),
    )
