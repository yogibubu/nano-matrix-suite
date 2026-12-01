"""Compare two MATRIX runtime manifests without changing either environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def compare(left: dict, right: dict) -> dict[str, object]:
    lp, rp = left.get("packages", {}), right.get("packages", {})
    names = sorted(set(lp) | set(rp), key=str.casefold)
    mismatches = {
        name: {"left": lp.get(name), "right": rp.get(name)}
        for name in names if lp.get(name) != rp.get(name)
    }
    qualifications = {
        "left": bool(left.get("qualified", False)),
        "right": bool(right.get("qualified", False)),
    }
    qualification_mismatch = qualifications["left"] != qualifications["right"]
    return {
        "schema": "matrix.runtime-parity.v1",
        "python": {"left": left.get("python"), "right": right.get("python")},
        "architecture": {"left": left.get("architecture"), "right": right.get("architecture")},
        "package_mismatches": mismatches,
        "qualified": qualifications,
        "status": (
            "PASS"
            if not mismatches and not qualification_mismatch
            else "MISMATCH"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    payload = compare(json.loads(args.left.read_text()), json.loads(args.right.read_text()))
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
