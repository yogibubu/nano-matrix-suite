"""Verify the explicit API union and relocated modules of both pinned sources."""
from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/audit/reference"


def audit_feature_recovery():
    inventory = json.loads((EVIDENCE / "public-api-source-inventory.json").read_text())
    aliases = json.loads((EVIDENCE / "recovered-module-aliases.json").read_text())
    issues, checked, distinct = [], 0, set()
    for row in inventory:
        try:
            module = import_module(row["module"])
        except Exception as exc:
            issues.append(f"{row['module']}: {exc!r}")
            continue
        for name in row["exports"]:
            checked += 1
            distinct.add((row["module"], name))
            try:
                getattr(module, name)
            except Exception as exc:
                issues.append(f"{row['module']}.{name}: {exc!r}")
    for name, (target, package) in aliases.items():
        if name.endswith(".__main__"):
            # Never execute a command while auditing import compatibility.
            continue
        try:
            alias, owner = import_module(name), import_module(target)
            for symbol in getattr(alias, "__all__", ()):
                if getattr(alias, symbol) is not getattr(owner, symbol):
                    issues.append(f"{name}.{symbol}: duplicate implementation")
            if package:
                from importlib.resources import files
                if not files(alias).is_dir():
                    issues.append(f"{name}: inaccessible package resources")
        except Exception as exc:
            issues.append(f"{name} -> {target}: {exc!r}")
    distribution = json.loads((EVIDENCE / "distribution-source-inventory.json").read_text())
    for row in distribution:
        project = tomllib.loads((ROOT / row["path"]).read_text())["project"]
        missing = set(row["optional_groups"]) - set(project.get("optional-dependencies", {}))
        if missing:
            issues.append(f"{row['path']}: missing optional groups {sorted(missing)}")
        for key, field in (("scripts", "scripts"), ("gui_scripts", "gui-scripts")):
            for command in row[key]:
                if command not in project.get(field, {}):
                    issues.append(f"{row['path']}: missing command {command}")
    return {
        "source_export_checks": checked,
        "distinct_public_exports": len(distinct),
        "source_packages": len(list((ROOT / "packages").glob("*/pyproject.toml"))),
        "public_namespaces": len({row["module"] for row in inventory}),
        "compatibility_modules": len(aliases),
        "issues": issues,
        "scope": "Declared root APIs and relocated modules; numerical qualification is separate.",
    }


if __name__ == "__main__":
    report = audit_feature_recovery()
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report["issues"]))
