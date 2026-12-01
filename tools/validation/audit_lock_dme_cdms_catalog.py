#!/usr/bin/env python3
"""Audit the public CDMS dimethyl-ether calculated catalog for LOCK."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "docs/reports/lock_dme_cdms_catalog_audit_20261018.json"
SOURCE_URL = "https://cdms.astro.uni-koeln.de/classic/entries/c046514.cat"
EXPECTED_SHA256 = "881a84ae582d442b6ea6f5083a3327a6f7dd19bf2249c7f680c8b132b2b51b7b"
SPECIES = {0: "AA", 1: "EE", 3: "EA", 5: "AE"}


def _integer(field: str) -> int:
    """Decode one two-character Pickett quantum-number field."""
    value = field.strip()
    if not value:
        raise ValueError("blank required quantum-number field")
    return int(value)


def _parse(line: str) -> dict[str, object]:
    if len(line) < 75:
        raise ValueError(f"catalog line is too short: {len(line)}")
    # Pickett catalogs reserve six two-character fields for each state.  This
    # entry uses the first four as J, Ka, Kc, and the CDMS torsional-species
    # designation; the two unused upper fields occupy columns 64--67.
    upper = tuple(_integer(line[start : start + 2]) for start in (55, 57, 59, 61))
    lower = tuple(_integer(line[start : start + 2]) for start in (67, 69, 71, 73))
    return {
        "frequency_MHz": float(line[0:13]),
        "uncertainty_MHz": float(line[13:21]),
        "tag": int(line[44:51]),
        "qn_format": int(line[51:55]),
        "upper": upper,
        "lower": lower,
    }


def build_report(source: Path) -> dict[str, object]:
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    records = [_parse(raw.decode("ascii")) for raw in data.splitlines()]
    designations = Counter(
        int(state[-1])
        for record in records
        for state in (record["upper"], record["lower"])
    )
    maximum_j = max(
        int(state[0])
        for record in records
        for state in (record["upper"], record["lower"])
    )
    checks = {
        "official_file_sha256": digest == EXPECTED_SHA256,
        "published_line_count": len(records) == 45_654,
        "published_J_limit": maximum_j == 80,
        "four_torsional_species": set(designations) == set(SPECIES),
        "catalog_tag": {int(record["tag"]) for record in records} == {46_514},
        "quantum_number_format": {int(record["qn_format"]) for record in records}
        == {1404},
    }
    return {
        "schema": "matrix.lock.dme_cdms_catalog_audit.v1",
        "source": {
            "url": SOURCE_URL,
            "local_file": source.name,
            "sha256": digest,
            "record_kind": "calculated CDMS catalog frequencies",
        },
        "record_count": len(records),
        "frequency_range_MHz": [
            min(float(record["frequency_MHz"]) for record in records),
            max(float(record["frequency_MHz"]) for record in records),
        ],
        "uncertainty_range_MHz": [
            min(float(record["uncertainty_MHz"]) for record in records),
            max(float(record["uncertainty_MHz"]) for record in records),
        ],
        "maximum_J": maximum_j,
        "torsional_species": {
            SPECIES[designation]: count
            for designation, count in sorted(designations.items())
        },
        "checks": checks,
        "passed": all(checks.values()),
        "scientific_boundary": (
            "This catalog qualifies public prediction coverage and the AA/EE/EA/AE "
            "label domain. It contains calculated frequencies and therefore cannot "
            "replace the observed assigned transitions needed for an independent fit."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_report(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": report["checks"]}, indent=2))
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
