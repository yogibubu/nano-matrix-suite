"""Report internal imports that still cross a retained compatibility boundary."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOUNDARIES = (
    "matrix_morpheus.msr_legacy",
    "matrix_gui.one_cli",
)

# These references are deliberate contract tests.  Any new consumer must be
# reviewed and added here explicitly instead of silently spreading a legacy
# import through the operational packages.
ALLOWED_CONSUMERS = {
    (Path("tests/test_matrix_morpheus.py"), "matrix_morpheus.msr_legacy"),
}


def main() -> int:
    hits: list[tuple[Path, str]] = []
    for path in ROOT.rglob("*.py"):
        if ".git" in path.parts or path.name in {Path(__file__).name}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for marker in BOUNDARIES:
            if marker in text:
                hits.append((path.relative_to(ROOT), marker))
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("from oracle_") or stripped.startswith("import oracle_"):
                hits.append((path.relative_to(ROOT), stripped.split()[1]))
    unique_hits = set(hits)
    for path, marker in sorted(unique_hits):
        print(f"{path}: {marker}")
    unexpected = unique_hits - ALLOWED_CONSUMERS
    if unexpected:
        print("unexpected compatibility consumers:")
        for path, marker in sorted(unexpected):
            print(f"  {path}: {marker}")
        return 1
    print(f"compatibility consumer references: {len(unique_hits)} (all allowlisted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
