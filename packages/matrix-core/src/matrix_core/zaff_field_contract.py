"""One immutable operational contract shared by all ZAFF consumers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ZAFF_OPERATIONAL_FIELD_SCHEMA = "matrix.architect.zaff_operational_field.v1"
ZAFF_CONSUMERS = ("LINK", "TRINITY", "SENTINEL", "KINETICS")


@dataclass(frozen=True)
class ZaffOperationalFieldContract:
    field_id: str
    level: str
    atoms: tuple[str, ...]
    reference_geometry_angstrom: tuple[tuple[float, float, float], ...]
    esalci_definition_sha256: str
    esalci_basis_sha256: str
    gaussian_charges: tuple[Mapping[str, Any], ...]
    bond_orders: tuple[Mapping[str, Any], ...]
    bonded_terms: tuple[Mapping[str, Any], ...]
    nonbonded_terms: tuple[Mapping[str, Any], ...]
    switch_functions: tuple[Mapping[str, Any], ...]
    electronic_provenance: Mapping[str, Any]
    fit_policy: Mapping[str, Any]
    pruning_policy: Mapping[str, Any]
    certificates: tuple[Mapping[str, Any], ...]
    runtime_payload: Mapping[str, Any]
    consumers: tuple[str, ...] = ZAFF_CONSUMERS
    parent_sha256: str = ""
    schema: str = ZAFF_OPERATIONAL_FIELD_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != ZAFF_OPERATIONAL_FIELD_SCHEMA:
            raise ValueError(f"unsupported ZAFF operational field schema: {self.schema}")
        level = getattr(self.level, "value", self.level)
        level = str(level).strip().upper()
        if level not in {f"ZAFF{index}" for index in range(5)}:
            raise ValueError("ZAFF operational field level must be ZAFF0--ZAFF4")
        object.__setattr__(self, "level", level)
        if not self.field_id.strip() or not self.atoms:
            raise ValueError("ZAFF operational field requires identifier and atoms")
        geometry = np.asarray(self.reference_geometry_angstrom, dtype=float)
        if geometry.shape != (len(self.atoms), 3) or np.any(~np.isfinite(geometry)):
            raise ValueError("ZAFF operational reference geometry is inconsistent")
        for digest in (self.esalci_definition_sha256, self.esalci_basis_sha256):
            if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
                raise ValueError("ZAFF operational ESALC-I hashes must be lowercase SHA-256")
        if tuple(self.consumers) != ZAFF_CONSUMERS:
            raise ValueError("ZAFF operational consumers are the fixed LINK/TRINITY/SENTINEL/KINETICS chain")
        if not self.gaussian_charges or not self.bonded_terms or not self.nonbonded_terms:
            raise ValueError("ZAFF operational field requires electrostatic, bonded and nonbonded coverage")
        if not self.electronic_provenance or not self.fit_policy or not self.pruning_policy:
            raise ValueError("ZAFF operational field requires provenance and fit/pruning policies")
        if not self.certificates or any(item.get("passed") is not True for item in self.certificates):
            raise ValueError("ZAFF operational field requires passed certificates")
        if not self.runtime_payload:
            raise ValueError("ZAFF operational field requires a runtime payload")
        _jsonable(self.to_dict(include_sha256=False))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.to_dict(include_sha256=False), sort_keys=True, separators=(",", ":")
        ).encode()

    def to_dict(self, *, include_sha256: bool = True) -> dict[str, Any]:
        record = {
            "schema": self.schema,
            "field_id": self.field_id,
            "level": self.level,
            "atoms": list(self.atoms),
            "reference_geometry_angstrom": [list(row) for row in self.reference_geometry_angstrom],
            "esalci_definition_sha256": self.esalci_definition_sha256,
            "esalci_basis_sha256": self.esalci_basis_sha256,
            "gaussian_charges": [dict(item) for item in self.gaussian_charges],
            "bond_orders": [dict(item) for item in self.bond_orders],
            "bonded_terms": [dict(item) for item in self.bonded_terms],
            "nonbonded_terms": [dict(item) for item in self.nonbonded_terms],
            "switch_functions": [dict(item) for item in self.switch_functions],
            "electronic_provenance": dict(self.electronic_provenance),
            "fit_policy": dict(self.fit_policy),
            "pruning_policy": dict(self.pruning_policy),
            "certificates": [dict(item) for item in self.certificates],
            "runtime_payload": dict(self.runtime_payload),
            "consumers": list(self.consumers),
            "parent_sha256": self.parent_sha256,
        }
        if include_sha256:
            record["sha256"] = self.sha256
        return record

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "ZaffOperationalFieldContract":
        observed = str(record.get("sha256", ""))
        result = cls(
            field_id=str(record["field_id"]),
            level=str(record["level"]),
            atoms=tuple(str(value) for value in record["atoms"]),
            reference_geometry_angstrom=tuple(tuple(float(value) for value in row) for row in record["reference_geometry_angstrom"]),
            esalci_definition_sha256=str(record["esalci_definition_sha256"]),
            esalci_basis_sha256=str(record["esalci_basis_sha256"]),
            gaussian_charges=tuple(dict(item) for item in record["gaussian_charges"]),
            bond_orders=tuple(dict(item) for item in record.get("bond_orders", ())),
            bonded_terms=tuple(dict(item) for item in record["bonded_terms"]),
            nonbonded_terms=tuple(dict(item) for item in record["nonbonded_terms"]),
            switch_functions=tuple(dict(item) for item in record.get("switch_functions", ())),
            electronic_provenance=dict(record["electronic_provenance"]),
            fit_policy=dict(record["fit_policy"]),
            pruning_policy=dict(record["pruning_policy"]),
            certificates=tuple(dict(item) for item in record["certificates"]),
            runtime_payload=dict(record["runtime_payload"]),
            consumers=tuple(str(value) for value in record.get("consumers", ZAFF_CONSUMERS)),
            parent_sha256=str(record.get("parent_sha256", "")),
        )
        if observed and observed != result.sha256:
            raise ValueError("ZAFF operational field fingerprint mismatch")
        return result


def write_zaff_operational_field(path: str | Path, field: ZaffOperationalFieldContract) -> None:
    target = Path(path)
    target.write_text(json.dumps(field.to_dict(), indent=2, sort_keys=True) + "\n")


def load_zaff_operational_field(path: str | Path) -> ZaffOperationalFieldContract:
    record = json.loads(Path(path).read_text())
    if not isinstance(record, Mapping):
        raise ValueError("ZAFF operational field root must be an object")
    return ZaffOperationalFieldContract.from_dict(record)


def require_zaff_consumer(
    field: ZaffOperationalFieldContract, consumer: str
) -> ZaffOperationalFieldContract:
    """Validate the common immutable field at a downstream tool boundary."""

    requested = str(consumer).strip().upper()
    if requested not in ZAFF_CONSUMERS or requested not in field.consumers:
        raise ValueError(f"unsupported ZAFF operational consumer: {consumer!r}")
    verified = ZaffOperationalFieldContract.from_dict(field.to_dict())
    if verified.sha256 != field.sha256:
        raise ValueError("ZAFF operational field changed across consumer boundary")
    return verified


def _jsonable(value) -> None:
    try:
        json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("ZAFF operational field must be finite JSON data") from exc


__all__ = [
    "ZAFF_CONSUMERS",
    "ZAFF_OPERATIONAL_FIELD_SCHEMA",
    "ZaffOperationalFieldContract",
    "load_zaff_operational_field",
    "require_zaff_consumer",
    "write_zaff_operational_field",
]
