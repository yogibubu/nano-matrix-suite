#!/usr/bin/env python3
"""Audit declared and imported dependencies between MATRIX packages."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import tomllib


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "tools" / "matrix_dependency_baseline.json"


def _requirement_name(requirement: str) -> str:
    return re.split(r"[<>=!~;\[]", requirement.strip(), maxsplit=1)[0].strip()


def _projects() -> dict[str, dict[str, object]]:
    projects: dict[str, dict[str, object]] = {}
    for pyproject in sorted((ROOT / "packages").glob("*/pyproject.toml")):
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        source = pyproject.parent / "src"
        roots = tuple(
            sorted(
                path.name
                for path in source.iterdir()
                if path.is_dir()
                and path.name.startswith("matrix_")
                and (path / "__init__.py").is_file()
            )
        )
        groups = {
            "dependencies": project.get("dependencies", ()),
            **project.get("optional-dependencies", {}),
        }
        required = {
            _requirement_name(str(requirement))
            for requirement in project.get("dependencies", ())
            if str(requirement).startswith("matrix-")
        }
        declared = {
            _requirement_name(str(requirement))
            for requirements in groups.values()
            for requirement in requirements
            if str(requirement).startswith("matrix-")
        }
        projects[str(project["name"])] = {
            "directory": pyproject.parent,
            "roots": roots,
            "required": required,
            "declared": declared,
        }
    return projects


def _import_graph(
    projects: dict[str, dict[str, object]],
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[tuple[str, str], list[str]],
]:
    root_owner = {
        root: package
        for package, metadata in projects.items()
        for root in metadata["roots"]
    }
    graph = {package: set() for package in projects}
    eager_graph = {package: set() for package in projects}
    locations: dict[tuple[str, str], list[str]] = {}
    for package, metadata in projects.items():
        directory = Path(metadata["directory"])
        for root in metadata["roots"]:
            for path in sorted((directory / "src" / root).rglob("*.py")):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                eager_nodes = set(_eager_import_nodes(tree))
                for node in ast.walk(tree):
                    modules: tuple[str, ...]
                    if isinstance(node, ast.Import):
                        modules = tuple(alias.name for alias in node.names)
                    elif (
                        isinstance(node, ast.ImportFrom)
                        and node.level == 0
                        and node.module is not None
                    ):
                        modules = (node.module,)
                    else:
                        continue
                    for module in modules:
                        dependency = root_owner.get(module.split(".", 1)[0])
                        if dependency is None or dependency == package:
                            continue
                        graph[package].add(dependency)
                        if node in eager_nodes:
                            eager_graph[package].add(dependency)
                        key = (package, dependency)
                        locations.setdefault(key, []).append(
                            f"{path.relative_to(ROOT)}:{node.lineno}"
                        )
    return graph, eager_graph, locations


def _eager_import_nodes(tree: ast.AST) -> tuple[ast.Import | ast.ImportFrom, ...]:
    """Return imports executed while a module is initialized.

    Function-local imports are still dependency edges, but they cannot create
    Python module-initialization cycles. TYPE_CHECKING blocks are also excluded
    because Python does not execute them at runtime.
    """

    nodes: list[ast.Import | ast.ImportFrom] = []

    class Visitor(ast.NodeVisitor):
        def visit_Import(self, node: ast.Import) -> None:
            nodes.append(node)

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            nodes.append(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            return

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            return

        def visit_Lambda(self, node: ast.Lambda) -> None:
            return

        def visit_If(self, node: ast.If) -> None:
            if (
                isinstance(node.test, ast.Name)
                and node.test.id == "TYPE_CHECKING"
            ):
                for statement in node.orelse:
                    self.visit(statement)
                return
            self.generic_visit(node)

    Visitor().visit(tree)
    return tuple(nodes)


def _dependency_graph(
    projects: dict[str, dict[str, object]], group: str
) -> dict[str, set[str]]:
    known = set(projects)
    return {
        package: set(metadata[group]) & known
        for package, metadata in projects.items()
    }


def _cyclic_components(graph: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    indices: dict[str, int] = {}
    lowlinks: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    def visit(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlinks[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for target in sorted(graph[node]):
            if target not in indices:
                visit(target)
                lowlinks[node] = min(lowlinks[node], lowlinks[target])
            elif target in on_stack:
                lowlinks[node] = min(lowlinks[node], indices[target])
        if lowlinks[node] != indices[node]:
            return
        component: list[str] = []
        while True:
            target = stack.pop()
            on_stack.remove(target)
            component.append(target)
            if target == node:
                break
        if len(component) > 1 or node in graph[node]:
            components.append(sorted(component))

    for node in sorted(graph):
        if node not in indices:
            visit(node)
    return sorted(components)


def _audit() -> dict[str, object]:
    projects = _projects()
    imported, eager_imported, locations = _import_graph(projects)
    required = _dependency_graph(projects, "required")
    declared = _dependency_graph(projects, "declared")
    undeclared = sorted(
        f"{source} -> {target}"
        for source, targets in imported.items()
        for target in targets - declared[source]
        if not (source == "matrix-cli" and target == "matrix-gui")
    )
    return {
        "schema": "matrix.dependency-baseline.v2",
        "packages": sorted(projects),
        "package_count": len(projects),
        "required_edge_count": sum(map(len, required.values())),
        "declared_edge_count": sum(map(len, declared.values())),
        "import_edge_count": sum(map(len, imported.values())),
        "eager_import_edge_count": sum(map(len, eager_imported.values())),
        "lazy_import_edge_count": sum(
            len(imported[package] - eager_imported[package]) for package in imported
        ),
        "undeclared_edges": undeclared,
        "declared_cycles": _cyclic_components(required),
        "import_cycles": _cyclic_components(eager_imported),
        "locations": {
            f"{source} -> {target}": sorted(set(values))
            for (source, target), values in sorted(locations.items())
            if target not in declared[source]
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write-baseline", action="store_true")
    mode.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)

    audit = _audit()
    if args.report:
        print(json.dumps(audit, indent=2))
        return 0
    if args.write_baseline:
        BASELINE.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(BASELINE.relative_to(ROOT))
        return 0

    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    comparable = ("packages", "undeclared_edges", "declared_cycles", "import_cycles")
    differences = {
        key: {"expected": baseline.get(key), "actual": audit.get(key)}
        for key in comparable
        if baseline.get(key) != audit.get(key)
    }
    if audit["declared_cycles"]:
        differences["declared_cycles_must_be_empty"] = audit["declared_cycles"]
    if audit["undeclared_edges"]:
        differences["undeclared_edges_must_be_empty"] = audit["undeclared_edges"]
    if audit["import_cycles"]:
        differences["eager_import_cycles_must_be_empty"] = audit["import_cycles"]
    if differences:
        print(json.dumps(differences, indent=2))
        return 1
    print(
        f"MATRIX dependency audit passed: {audit['package_count']} packages, "
        f"{audit['declared_edge_count']} declared edges, "
        f"{len(audit['undeclared_edges'])} undeclared edges, "
        f"{len(audit['import_cycles'])} eager import cycles"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
