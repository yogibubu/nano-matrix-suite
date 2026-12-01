#!/usr/bin/env python3
"""Normalize the public Endres et al. DME assigned-line table."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SPECIES = {0: "AA", 1: "EE", 11: "AE", 12: "EA"}
FIELDS = (
    "source_row", "feature_id", "role", "torsional_species",
    "upper_J", "upper_Ka", "upper_Kc", "lower_J", "lower_Ka", "lower_Kc",
    "observed_MHz", "uncertainty_MHz", "published_calculated_MHz",
    "published_residual_MHz", "source",
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _role(row: dict[str, str]) -> str:
    label = ",".join(
        row[name]
        for name in ("J'", "K'a", "K'c", 'J"', 'K"a', 'K"c')
    )
    bucket = int(hashlib.sha256(label.encode()).hexdigest()[:8], 16) % 20
    return "test" if bucket < 3 else "validation" if bucket < 6 else "training"


def _read_vizier(path: Path) -> tuple[bytes, bytes, list[dict[str, str]]]:
    data = path.read_bytes()
    lines = data.decode("utf-8").splitlines()
    header = next(index for index, line in enumerate(lines) if line.startswith("recno\t"))
    table = [lines[header], *lines[header + 3 :]]
    rows = [row for row in csv.DictReader(table, delimiter="\t") if row.get("recno", "").strip()]
    canonical_table = ("\n".join(table) + "\n").encode("utf-8")
    return data, canonical_table, rows


def build(source: Path, output: Path, report_path: Path) -> dict[str, object]:
    data, canonical_table, rows = _read_vizier(source)
    feature_numbers: dict[tuple[str, str], int] = {}
    normalized: list[dict[str, object]] = []
    for source_row, row in enumerate(rows, 1):
        designation = int(row["t"])
        if designation not in SPECIES:
            raise ValueError(f"unknown DME torsional designation {designation}")
        feature_key = (row["Freq"].strip(), row["Source"].strip())
        feature = feature_numbers.setdefault(feature_key, len(feature_numbers) + 1)
        observed = float(row["Freq"])
        residual = float(row["O-C"])
        normalized.append({
            "source_row": source_row,
            "feature_id": f"DME-{feature:05d}",
            "role": _role(row),
            "torsional_species": SPECIES[designation],
            "upper_J": int(row["J'"]),
            "upper_Ka": int(row["K'a"]),
            "upper_Kc": int(row["K'c"]),
            "lower_J": int(row['J"']),
            "lower_Ka": int(row['K"a']),
            "lower_Kc": int(row['K"c']),
            "observed_MHz": observed,
            "uncertainty_MHz": float(row["e_Freq"]),
            "published_calculated_MHz": observed - residual,
            "published_residual_MHz": residual,
            "source": row["Source"].strip(),
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(normalized)

    residuals = [float(row["published_residual_MHz"]) for row in normalized]
    normalized_residuals = [
        float(row["published_residual_MHz"]) / float(row["uncertainty_MHz"])
        for row in normalized
    ]
    roles = Counter(str(row["role"]) for row in normalized)
    species = Counter(str(row["torsional_species"]) for row in normalized)
    role_metrics = {}
    for role in ("training", "validation", "test"):
        selected = [
            float(row["published_residual_MHz"])
            for row in normalized if row["role"] == role
        ]
        role_metrics[role] = {
            "count": len(selected),
            "published_ERHAM_rms_MHz": math.sqrt(sum(x * x for x in selected) / len(selected)),
        }
    checks = {
        "published_component_count": len(normalized) == 6830,
        "published_J_limit": max(
            max(int(row["upper_J"]), int(row["lower_J"])) for row in normalized
        ) == 70,
        "all_G36_species": set(species) == set(SPECIES.values()),
        "positive_uncertainties": min(float(row["uncertainty_MHz"]) for row in normalized) > 0,
        "disjoint_nonempty_split": set(roles) == {"training", "validation", "test"},
    }
    report = {
        "schema": "matrix.lock.dme_g36_observations.v1",
        "source": {
            "dataset": "J/A+A/504/635/tablea1",
            "dataset_doi": "10.26093/cds/vizier.35040635",
            "article_doi": "10.1051/0004-6361/200912409",
            "response_sha256": _digest(data),
            "table_sha256": _digest(canonical_table),
            "record_kind": "observed assigned transition components",
        },
        "component_count": len(normalized),
        "feature_count": len(feature_numbers),
        "maximum_J": 70,
        "species_counts": dict(sorted(species.items())),
        "split_counts": dict(sorted(roles.items())),
        "split_policy": "SHA-256 of the six rotational quantum numbers; all torsional components share a role",
        "published_ERHAM": {
            "rms_MHz": math.sqrt(sum(x * x for x in residuals) / len(residuals)),
            "weighted_rms": math.sqrt(
                sum(x * x for x in normalized_residuals) / len(normalized_residuals)
            ),
            "coverage": {
                f"within_{sigma}_sigma": sum(abs(x) <= sigma for x in normalized_residuals) / len(normalized_residuals)
                for sigma in (1, 2, 3)
            },
            "split_metrics": role_metrics,
            "scope": "published all-data ERHAM residuals; the frozen split is prospective LOCK validation",
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "observations.csv.gz")
    parser.add_argument("--report", type=Path, default=ROOT / "import_report.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build(args.source, args.out, args.report)
    print(json.dumps({"passed": report["passed"], "checks": report["checks"]}, indent=2))
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
