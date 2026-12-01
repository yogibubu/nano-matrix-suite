"""Merge n-mode pair artifacts, replacing duplicate pairs from left to right."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surfaces", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    components = {}
    sources = []
    for path in args.surfaces:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != "matrix.lock.nmode_interaction_path_surface.v1":
            raise ValueError("unsupported n-mode pair surface schema")
        sources.append(str(path))
        for component in record["components"]:
            key = tuple(sorted(component["active_transverse_modes_one_based"]))
            components[key] = component
    ordered = [components[key] for key in sorted(components)]
    result = {
        "schema": "matrix.lock.nmode_interaction_path_surface.v1",
        "sources": sources,
        "replacement_policy": "rightmost artifact replaces an identical mode pair",
        "components": ordered,
        "maximum_fit_rms_cm-1": max(
            max(component["fit_rms_cm-1"]) for component in ordered
        ),
        "maximum_fit_error_cm-1": max(
            max(component["fit_maximum_error_cm-1"]) for component in ordered
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "pairs_one_based": [
            component["active_transverse_modes_one_based"]
            for component in ordered
        ],
        "maximum_fit_rms_cm-1": result["maximum_fit_rms_cm-1"],
        "maximum_fit_error_cm-1": result["maximum_fit_error_cm-1"],
    }, indent=2))


if __name__ == "__main__":
    main()
