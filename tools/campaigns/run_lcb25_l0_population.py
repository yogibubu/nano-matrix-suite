#!/usr/bin/env python3
"""Low-priority four-way L0 CM5/Mayer enrichment for the LCB25 library.

This reuses the audited LCB26 population implementation and only adapts the
library labels/manifest.  Raw CM5 values remain untouched; depuration is still
performed by ARCHITECT at field-build/use time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

if __package__:
    from . import run_lcb26_l0_population as base
else:
    import run_lcb26_l0_population as base

SCHEMA = "matrix.lcb25.electronic_enrichment.v1"
PROTOCOL_SCHEMA = base.PROTOCOL_SCHEMA


def identifier(path: Path, root: Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    return "LCB25:" + ":".join(re.sub(r"[^A-Za-z0-9_.-]+", "_", part) for part in relative.parts)


def relabel(path: Path, root: Path, output: Path) -> dict[str, str]:
    target = base._output_path(path, root, output)
    data = json.loads(target.read_text(encoding="utf-8"))
    data.update({
        "schema": SCHEMA,
        "protocol_schema": PROTOCOL_SCHEMA,
        "protocol_stage": "LCB25_ELECTRONIC_ENRICHMENT_L0",
        "geometry_source": "LCB25",
        "identifier": identifier(path, root),
        "source_library": "LCB25",
        "source_dataset": path.relative_to(root).parts[0],
        "source_geometry": str(path),
    })
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"identifier": identifier(path, root), "status": "DONE"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.workers != 1 or args.shards < 1 or not 0 <= args.shard_index < args.shards:
        raise SystemExit("LCB25 production shards require --workers 1 and a valid shard index")
    root, output = args.root.resolve(), args.output.resolve()
    geometries = tuple(sorted(root.rglob("*.xyz")))
    if not geometries:
        raise SystemExit(f"no LCB25 XYZ geometries found under {root}")
    geometries = geometries[args.shard_index :: args.shards]
    base.SCHEMA = SCHEMA
    base._identifier = identifier
    records: list[dict[str, str]] = []

    def run_one(path: Path) -> dict[str, str]:
        workflow = base.OracleElectronicPopulationWorkflow(
            base.PySCFOraclePopulationBackend(threads=args.threads),
            cache_directory=output / ".oracle-cache" / str(path.stem),
        )
        try:
            base.calculate_one(path, root, output, workflow)
            return relabel(path, root, output)
        except Exception as exc:
            return {"identifier": identifier(path, root), "status": "FAILED", "error": str(exc)}

    for path in geometries:
        record = run_one(path); records.append(record)
        print(f"{record['status']} {record['identifier']}", flush=True)
    records.sort(key=lambda item: item["identifier"])
    manifest = {
        "schema": "oracle.lcb25.enrichment_manifest.v1",
        "protocol_schema": PROTOCOL_SCHEMA,
        "library": "LCB25",
        "protocol_stage": "LCB25_ELECTRONIC_ENRICHMENT_L0",
        "raw_cm5_preserved": True,
        "hbond_depuration": "deferred_to_use_time",
        "workers": args.workers,
        "threads_per_worker": args.threads,
        "records": records,
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest["shards"] = args.shards
    manifest_path = output / ("manifest.json" if args.shards == 1 else f"manifest.shard-{args.shard_index}.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if not any(r["status"] == "FAILED" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
