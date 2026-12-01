"""Machine-readable ownership of qualified MATRIX releases."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile


SCHEMA = "matrix.release-index.v1"
QUALIFIED = "QUALIFIED"
REJECTED = "REJECTED"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_registry(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"schema": SCHEMA, "releases": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA or not isinstance(payload.get("releases"), dict):
        raise RuntimeError(f"invalid release registry: {path}")
    return payload


def write_registry(path: Path, payload: dict[str, object]) -> Path:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    return path


def register_qualified_report(report: Path, registry: Path) -> dict[str, object]:
    report = report.expanduser().resolve()
    gate = json.loads(report.read_text(encoding="utf-8"))
    tag = gate.get("tag", {})
    if gate.get("status") != "PASS":
        raise RuntimeError("only a PASS release gate can enter the release registry")
    if tag.get("verification") != "CRYPTOGRAPHICALLY_VERIFIED":
        raise RuntimeError("release registry requires a cryptographically verified tag")
    payload = load_registry(registry)
    payload["releases"][tag["tag"]] = {
        "status": QUALIFIED,
        "commit": tag["commit"],
        "tag_object": tag["tag_object"],
        "report": str(report),
        "report_sha256": _sha256(report),
        "qualified_at_utc": gate["generated_at_utc"],
    }
    write_registry(registry, payload)
    return payload


def require_qualified(path: Path, tag: str) -> dict[str, str]:
    record = load_registry(path)["releases"].get(tag)
    if not isinstance(record, dict) or record.get("status") != QUALIFIED:
        raise RuntimeError(f"release is not qualified for deployment: {tag}")
    return {str(key): str(value) for key, value in record.items()}
