"""Fast repository hygiene checks for CI and release audits."""

from __future__ import annotations

from collections import Counter
import re
from pathlib import Path
import subprocess
import tomllib

try:
    from tools.audit.check_rdkit_boundary import violations as rdkit_boundary_violations
except ModuleNotFoundError:  # direct execution from tools/audit
    from check_rdkit_boundary import violations as rdkit_boundary_violations


ROOT = Path(__file__).resolve().parents[2]
REMOVED_MARKERS = (
    "matrix_morpheus.legacy",
    "docs/architecture/MATRIX_LEGACY_GAP_REVIEW_2026-06-26.md",
    "docs/architecture/MATRIX_LEGACY_REPO_AUDIT_2026-06-28.md",
    "packages/matrix-trinity/examples/link_sentinel",
    "Documents/git/software/MATRIX",
    "Documents/Git/software/MATRIX",
    '"$HOME/MATRIX"',
    "matrix trinity prepare",
    "matrix_trinity.optimizer",
    "matrix_trinity.scan",
    "oracle-shard.json",
    "oracle-frequency-shard.json",
)
GENERATED_PATH_PARTS = frozenset(
    {"jobs", "scratch", "state", "__pycache__", ".pytest_cache", ".ruff_cache"}
)
CANONICAL_STRUCTURE_STACK = (
    "matrix-switch",
    "matrix-apoc",
    "matrix-oracle",
    "matrix-smith",
    "matrix-architect",
    "matrix-link",
    "matrix-xtb",
)


def _text_files() -> list[Path]:
    return [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and ".git" not in path.parts
        and ".runs" not in path.parts
        and path.suffix
        in {
            ".py",
            ".toml",
            ".md",
            ".sh",
            ".json",
            ".yml",
            ".yaml",
            ".swift",
            ".tex",
            ".txt",
            ".xyz",
            ".xyzin",
        }
    ]


def check_removed_markers() -> list[str]:
    errors: list[str] = []
    for path in _text_files():
        if path == Path(__file__).resolve():
            continue
        # Source snapshots and cutover inventories intentionally retain historical
        # paths as non-executable provenance, never as runtime configuration.
        if path.is_relative_to(ROOT / "docs/audit/reference") and path.suffix in {".json", ".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for marker in REMOVED_MARKERS:
            if marker not in text:
                continue
            # Historical SMITH reference charts embed the producer's absolute
            # PATH in their provenance header.  That metadata is deliberately
            # retained for reproducibility and is not an executable reference.
            if "benchmarks/smith/baker_ts/gdv_sonic_reference/charts" in str(path):
                offending = [
                    line for line in text.splitlines()
                    if marker in line and not line.lstrip().startswith("PATH ")
                ]
                if not offending:
                    continue
            errors.append(f"{path.relative_to(ROOT)} contains removed marker {marker!r}")
    return errors


def check_cli_dependencies() -> list[str]:
    projects = {
        str(data["project"]["name"]): data["project"]
        for path in sorted((ROOT / "packages").glob("*/pyproject.toml"))
        for data in (tomllib.loads(path.read_text(encoding="utf-8")),)
        if data.get("tool", {}).get("matrix", {}).get("release", True)
    }
    cli = projects["matrix-cli"]
    internal = {
        match.group(1)
        for requirement in cli["dependencies"]
        if (match := re.fullmatch(r"([a-z0-9-]+)(?:\[[^]]+\])?==.*", str(requirement)))
    }
    # GUI is intentionally an optional dependency: headless CI and standalone
    # CLI installs must not pull Qt, while the GUI extras install it explicitly.
    missing = sorted(set(projects) - {"matrix-cli", "matrix-gui"} - internal)
    return [f"matrix-cli is missing internal dependency {name}" for name in missing]


def check_canonical_structure_stack_versions() -> list[str]:
    """Keep the KeyMaker structure-refinement stack on one release identity."""

    projects = {
        str(data["project"]["name"]): str(data["project"]["version"])
        for path in sorted((ROOT / "packages").glob("*/pyproject.toml"))
        for data in (tomllib.loads(path.read_text(encoding="utf-8")),)
    }
    missing = [name for name in CANONICAL_STRUCTURE_STACK if name not in projects]
    if missing:
        return [f"canonical structure stack is missing package {name}" for name in missing]
    versions = {projects[name] for name in CANONICAL_STRUCTURE_STACK}
    if len(versions) != 1:
        detail = ", ".join(f"{name}={projects[name]}" for name in CANONICAL_STRUCTURE_STACK)
        return [f"canonical structure stack has divergent versions: {detail}"]
    return []


def check_resident_calculator_boundary() -> list[str]:
    """Prevent production callers from bypassing LINK's single registry."""

    allowed = ROOT / "packages/matrix-link/src/matrix_link/resident_calculators.py"
    roots = (
        ROOT / "packages/matrix-link/src/matrix_link",
        ROOT / "packages/matrix-gui/src/matrix_gui",
        ROOT / "packages/matrix-cli/src/matrix_cli",
    )
    patterns = (
        re.compile(r"from\s+matrix_xtb\s+import[^\n]*(?:TbliteSession|GfnffSession)"),
        re.compile(r"from\s+matrix_zaff\.gfnff_session\s+import[^\n]*NativeGFNFFSession"),
    )
    errors: list[str] = []
    for root in roots:
        for path in root.rglob("*.py"):
            if path == allowed:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if any(pattern.search(text) for pattern in patterns):
                errors.append(
                    f"{path.relative_to(ROOT)} bypasses the resident calculator registry"
                )
    return errors


def tracked_artifact_error(path: str) -> str | None:
    parts = Path(path).parts
    generated = sorted(GENERATED_PATH_PARTS.intersection(parts))
    if generated:
        return f"tracked generated path {path!r} contains {generated[0]!r}"
    if any(part.endswith(".egg-info") for part in parts):
        return f"tracked generated package metadata: {path}"
    if path.endswith((".pyc", ".pyo")):
        return f"tracked Python bytecode: {path}"
    return None


def check_tracked_artifacts() -> list[str]:
    completed = subprocess.run(
        ("git", "ls-files", "-z"),
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    paths = completed.stdout.decode("utf-8").split("\0")
    return [error for path in paths if path and (error := tracked_artifact_error(path))]


def check_package_metadata() -> list[str]:
    """Require every source package directory to be independently installable."""

    errors = []
    for directory in sorted((ROOT / "packages").glob("matrix-*")):
        source = directory / "src"
        if not source.is_dir() or not any(source.glob("matrix_*/__init__.py")):
            continue
        if not (directory / "pyproject.toml").is_file():
            errors.append(f"source package lacks pyproject.toml: {directory.relative_to(ROOT)}")
    return errors


def check_readme_package_inventory() -> list[str]:
    """Keep the public package list synchronized with installable projects."""

    projects = {
        str(tomllib.loads(path.read_text(encoding="utf-8"))["project"]["name"])
        for path in (ROOT / "packages").glob("*/pyproject.toml")
    }
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    names = re.findall(r"^- `(matrix-[a-z0-9-]+)`:", readme, flags=re.MULTILINE)
    documented = set(names)
    errors = [f"README package list is missing {name}" for name in sorted(projects - documented)]
    errors.extend(
        f"README package list contains unknown project {name}"
        for name in sorted(documented - projects)
    )
    errors.extend(
        f"README package list contains duplicate {name}"
        for name, count in sorted(Counter(names).items())
        if count > 1
    )
    return errors


def check_tool_layout() -> list[str]:
    """Use the shared catalog audit for tool layout, syntax and documentation."""
    try:
        from tools.audit.check_tool_registry import check_registry
    except ModuleNotFoundError:  # direct execution from tools/audit
        from check_tool_registry import check_registry
    return check_registry(ROOT)


def main() -> int:
    errors = (
        check_removed_markers()
        + check_tracked_artifacts()
        + check_package_metadata()
        + check_readme_package_inventory()
        + check_tool_layout()
        + check_cli_dependencies()
        + check_canonical_structure_stack_versions()
        + check_resident_calculator_boundary()
        + rdkit_boundary_violations(ROOT)
    )
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print("repository hygiene: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
