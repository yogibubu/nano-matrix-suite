"""Compare MATRIX host snapshots and emit a compact orchestration report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def compare(paths: list[Path]) -> dict[str, object]:
    snapshots = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    commits = sorted({str(item.get("matrix_commit", "")) for item in snapshots})
    packages = sorted({str(item.get("package_count", 0)) for item in snapshots})
    return {
        "schema": "matrix.host-capability-comparison.v1",
        "hosts": [
            {
                "name": item.get("name"),
                "os": item.get("operating_system"),
                "architecture": item.get("architecture"),
                "commit": item.get("matrix_commit"),
                "package_count": item.get("package_count"),
                "gpu_count": item.get("limits", {}).get("gpu_count", 0),
                "neural_engine_count": item.get("limits", {}).get("neural_engine_count", 0),
                "capabilities": item.get("capabilities", []),
                "package_errors": item.get("package_errors", []),
            }
            for item in snapshots
        ],
        "same_commit": len(commits) <= 1,
        "same_package_count": len(packages) <= 1,
        "commit_values": commits,
        "package_count_values": packages,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare(args.snapshots)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0 if report["same_commit"] and report["same_package_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
