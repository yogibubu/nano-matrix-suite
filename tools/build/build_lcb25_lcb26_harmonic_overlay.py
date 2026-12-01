#!/usr/bin/env python3
"""Build a tracked LCB25-to-LCB26 harmonic-record overlay.

LCB25 is an immutable upstream geometry cache and is intentionally ignored by
Git.  This tool verifies exact atom ordering and Cartesian identity against a
local LCB25 cache, then stores only portable provenance and links to the
tracked LCB26 harmonic records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


SCHEMA = "matrix.lcb25_lcb26.harmonic_overlay.v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _xyz(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    count = int(lines[0].strip())
    rows = [line.split() for line in lines[2 : 2 + count]]
    if len(rows) != count or any(len(row) < 4 for row in rows):
        raise ValueError(f"invalid XYZ record: {path}")
    return (
        tuple(row[0] for row in rows),
        np.asarray([[float(value) for value in row[1:4]] for row in rows]),
    )


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def build_overlay(
    *, lcb25_root: Path, lcb26_root: Path, campaign_path: Path
) -> dict:
    repository_root = lcb26_root.parent.parent
    lcb25_manifest_path = lcb25_root / "manifest.json"
    manifest = _load(lcb25_manifest_path)
    datasets = {
        str(item["label"]): item for item in manifest.get("datasets", ())
        if isinstance(item, dict)
    }
    pcs2 = datasets.get("PCS2")
    if pcs2 is None:
        raise ValueError("LCB25 cache has no PCS2 dataset")
    paths = [lcb25_root / str(value) for value in pcs2.get("xyz_files", ())]
    by_name: dict[str, list[Path]] = {}
    for path in paths:
        by_name.setdefault(_key(path.stem), []).append(path)

    campaign = _load(campaign_path)
    index = _load(lcb26_root / "enriched" / "index.json")
    index_rows = {
        str(row["identifier"]): row for row in index.get("records", ())
        if isinstance(row, dict) and row.get("identifier")
    }
    records: list[dict] = []
    for case in campaign.get("cases", ()):
        if case.get("status") != "COMPLETE" or ":PCS2:" not in str(
            case.get("lcb26_identifier", "")
        ):
            continue
        case_id = str(case["id"])
        row = index_rows[str(case["lcb26_identifier"])]
        lcb26_geometry = lcb26_root / str(row["geometry_path"])
        atoms26, coordinates26 = _xyz(lcb26_geometry)
        legacy_name = str(case["lcb26_identifier"]).rsplit(":", 1)[-1]
        candidates = tuple(
            dict.fromkeys(
                (*by_name.get(_key(case_id), ()), *by_name.get(_key(legacy_name), ()))
            )
        )
        exact = []
        for candidate in candidates:
            candidate_atoms, candidate_coordinates = _xyz(candidate)
            if candidate_atoms == atoms26:
                error = float(
                    np.max(
                        np.abs(candidate_coordinates - coordinates26), initial=0.0
                    )
                )
                if error <= 1.0e-7:
                    exact.append((candidate, error))
        if len(exact) != 1:
            raise ValueError(
                f"expected one Cartesian-identical LCB25 PCS2 match for {case_id!r}, "
                f"found {len(exact)} among {len(candidates)} normalized candidates"
            )
        lcb25_geometry, maximum_error = exact[0]
        harmonic = repository_root / str(case["harmonic_record"])
        if not harmonic.is_file():
            raise ValueError(f"missing harmonic record for {case_id}: {harmonic}")
        parent = _load(lcb26_root / str(row["record_path"]))
        links = [
            item for item in parent.get("vibro_rotational_records", ())
            if str(item.get("path", item.get("record_path", "")))
            == str(Path(case["harmonic_record"]).relative_to("data/lcb26"))
        ]
        if len(links) != 1:
            raise ValueError(f"LCB26 parent link is missing or ambiguous for {case_id}")
        records.append(
            {
                "case_id": case_id,
                "lcb25": {
                    "dataset": "PCS2",
                    "archive_member": str(lcb25_geometry.relative_to(lcb25_root)),
                    "geometry_sha256": _sha256(lcb25_geometry),
                },
                "lcb26": {
                    "identifier": str(case["lcb26_identifier"]),
                    "geometry_path": str(row["geometry_path"]),
                    "geometry_sha256": _sha256(lcb26_geometry),
                    "harmonic_record": str(
                        Path(case["harmonic_record"]).relative_to("data/lcb26")
                    ),
                    "harmonic_record_sha256": _sha256(harmonic),
                },
                "identity": {
                    "atom_order": "CERTIFIED_IDENTITY",
                    "cartesian_frame": "EXACT",
                    "maximum_abs_coordinate_error_angstrom": maximum_error,
                },
            }
        )
    return {
        "schema": SCHEMA,
        "status": "CERTIFIED",
        "purpose": "portable harmonic-record overlay for immutable LCB25 PCS2 geometries",
        "lcb25_source": {
            "manifest_sha256": _sha256(lcb25_manifest_path),
            "dataset": "PCS2",
            "archive_sha256": str(pcs2["archive_sha256"]),
            "url": str(pcs2["url"]),
        },
        "lcb26_campaign": str(campaign_path.relative_to(repository_root)),
        "record_count": len(records),
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lcb25-root", type=Path, required=True)
    parser.add_argument("--lcb26-root", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build_overlay(
        lcb25_root=args.lcb25_root.expanduser().resolve(),
        lcb26_root=args.lcb26_root.expanduser().resolve(),
        campaign_path=args.campaign.expanduser().resolve(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "records": payload["record_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
