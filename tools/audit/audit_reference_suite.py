"""Audit every source package and the single installed KEYMAKER catalog."""

from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import tomllib

from matrix_core import keymaker_protocol_catalog
from matrix_core.operation_registry import operation_contracts, operation_registry_issues
from matrix_core.package_registry import PACKAGE_CAPABILITIES, package_registry_issues
from tools.audit.check_keymaker_boundary import violations
from tools.audit.check_package_dependencies import _audit as dependency_audit


ROOT = Path(__file__).resolve().parents[2]


def _resolve_api(name: str) -> object:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        try:
            value = import_module(".".join(parts[:end]))
        except ModuleNotFoundError as exc:
            if exc.name and ".".join(parts[:end]).startswith(exc.name):
                continue
            raise
        for attribute in parts[end:]:
            value = getattr(value, attribute)
        return value
    raise ImportError(f"registered API does not resolve: {name}")


def audit_reference_suite() -> dict[str, object]:
    issues: list[str] = []
    registry = {record.package: record for record in PACKAGE_CAPABILITIES}
    operations = operation_contracts()
    packages: list[dict[str, object]] = []
    release: list[str] = []
    for path in sorted((ROOT / "packages").glob("*/pyproject.toml")):
        metadata = tomllib.loads(path.read_text(encoding="utf-8"))
        project = metadata["project"]
        name = project["name"]
        released = metadata.get("tool", {}).get("matrix", {}).get("release") is not False
        if released:
            release.append(name)
        record = registry.get(name)
        row = {
            "package": name,
            "release": released,
            "role": record.role if record else "experimental",
            "owners": [item.to_dict() for item in operations if item.owner_package == name],
            "dependencies": project.get("dependencies", []),
            "optional_dependencies": project.get("optional-dependencies", {}),
            "capabilities": list(record.capabilities) if record else [],
            "apis": [],
        }
        import_roots = tuple(
            directory.name for directory in sorted((path.parent / "src").glob("matrix_*"))
            if (directory / "__init__.py").is_file()
        )
        apis = tuple(dict.fromkeys((*import_roots, *(record.python_apis if record else ()))))
        for api in apis:
            try:
                _resolve_api(api)
                row["apis"].append({"api": api, "available": True})
            except (ImportError, AttributeError, OSError) as exc:
                row["apis"].append({"api": api, "available": False, "error": str(exc)})
                issues.append(f"{name}: {api}: {exc}")
        if released and not row["owners"]:
            issues.append(f"{name}: no canonical operation owner")
        packages.append(row)
    issues.extend(package_registry_issues(release))
    issues.extend(operation_registry_issues())
    issues.extend(violations(ROOT / "packages/matrix-gui/src/matrix_gui/keymaker_runtime"))
    dependencies = dependency_audit()
    for key in ("undeclared_edges", "declared_cycles", "import_cycles"):
        if dependencies[key]:
            issues.append(f"dependency {key}: {dependencies[key]}")
    catalog = keymaker_protocol_catalog(verify_implementations=True)
    issues.extend(catalog["issues"])
    if not catalog["coverage_complete"]:
        issues.append("some calculation atlas routes have no exact protocol manifest")
    external_modules = []
    import sys

    for name, module in sorted(sys.modules.items()):
        if not name.startswith("matrix_") or not getattr(module, "__file__", None):
            continue
        if not Path(module.__file__).resolve().is_relative_to(ROOT.resolve()):
            external_modules.append({"module": name, "path": module.__file__})
    if external_modules:
        issues.append("MATRIX modules were imported from another source tree")
    return {
        "schema": "matrix.reference_suite_audit.v1",
        "scope": "all source packages, ownership, registered APIs, dependency graph and KEYMAKER contracts",
        "contract_checks_passed": not issues,
        "package_count": len(packages),
        "release_package_count": len(release),
        "experimental_package_count": len(packages) - len(release),
        "protocol_count": catalog["protocol_count"],
        "route_count": catalog["registered_route_count"],
        "issues": issues,
        "external_matrix_modules": external_modules,
        "packages": packages,
        "dependency_audit": dependencies,
        "protocol_catalog": catalog,
        "scientific_qualification": "See separately recorded numerical test and schema reports; contract validity alone does not qualify a release.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_reference_suite()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {"packages", "dependency_audit", "protocol_catalog"}}, indent=2))
    return 0 if result["contract_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
