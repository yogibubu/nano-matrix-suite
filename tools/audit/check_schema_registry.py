"""Check that MATRIX version identifiers have an explicit schema status."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys


PATTERN = re.compile(r"^matrix\.(?:architect|trinity|morpheus|lock|neo)\..+\.v\d+$")


def declared_identifiers(root: Path) -> set[str]:
    identifiers: set[str] = set()
    for package in ("matrix-architect", "matrix-trinity", "matrix-morpheus", "matrix-rovib", "matrix-neo"):
        for path in (root / "packages" / package / "src").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and PATTERN.match(node.value):
                    identifiers.add(node.value)
    return identifiers


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    schema_dir = root / "docs" / "schemas"
    registry_path = schema_dir / "matrix.schema-registry.v1.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    exceptions = {row["identifier"] for row in registry["internal_contract_tags"]}
    classified = registry.get("classified_contracts", [])
    classified_ids = {row["identifier"] for row in classified}
    errors = []
    if len(classified_ids) != len(classified):
        errors.append("duplicate classified contract")
    for row in classified:
        if row.get("classification") not in {
            "numerical-result", "checkpoint", "serialized-model", "request",
            "binary-grid", "workflow-artifact",
        }:
            errors.append(f"invalid classification: {row['identifier']}")
        if row.get("validation_status") not in {
            "producer-only", "owner-validates", "json-schema-and-owner",
        } or not row.get("reason") or not row.get("evidence"):
            errors.append(f"incomplete evidence: {row['identifier']}")
        for evidence in row.get("evidence", []):
            path = root / evidence["path"]
            if not path.is_file() or row["identifier"] not in path.read_text():
                errors.append(f"stale source evidence: {row['identifier']}")
            if evidence["path"].split("/")[1] != row["owner_package"]:
                errors.append(f"owner mismatch: {row['identifier']}")
        validator = row.get("validator")
        if row.get("validation_status") != "producer-only" and not validator:
            errors.append(f"missing owner validator: {row['identifier']}")
        if validator:
            path = root / validator["path"]
            tree = ast.parse(path.read_text())
            nodes = tree.body
            for part in validator["symbol"].split("."):
                found = next((node for node in nodes if getattr(node, "name", None) == part), None)
                if found is None:
                    errors.append(f"missing validator symbol: {row['identifier']}: {part}")
                    break
                nodes = getattr(found, "body", [])
    schemas = {
        path.name[:-5]
        for path in schema_dir.glob("matrix.*.v*.json")
        if path.name != registry_path.name
    }
    declared = declared_identifiers(root)
    missing = sorted(declared - schemas - exceptions - classified_ids)
    stale = sorted((exceptions | classified_ids) - declared)
    overlap = sorted(exceptions & schemas)
    if missing or stale or overlap or errors:
        print(json.dumps({"missing": missing, "stale": stale, "overlap": overlap, "errors": errors}, indent=2))
        return 1
    print(json.dumps({
        "declared": len(declared), "json_schemas": len(declared & schemas),
        "internal_tags": len(exceptions), "classified_contracts": len(classified_ids),
        "producer_only_contracts": sum(row["validation_status"] == "producer-only" for row in classified),
        "missing": missing, "stale": stale, "overlap": overlap, "errors": errors,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
