#!/usr/bin/env python3
"""Normalize the public 2019 CH3SH RAM36 fit data, preserving blends."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCES = {
    "MW": ROOT / "source/MWdata.txt",
    "FIR": ROOT / "source/FTFIRdata.txt",
}
FIELDS = (
    "frequency_id",
    "component_index",
    "component_count",
    "dataset",
    "symmetry_upper",
    "m_upper",
    "vt_upper",
    "J_upper",
    "Ka_upper",
    "Kc_upper",
    "symmetry_lower",
    "m_lower",
    "vt_lower",
    "J_lower",
    "Ka_lower",
    "Kc_lower",
    "observed_MHz",
    "uncertainty_MHz",
    "published_calculated_MHz",
    "published_residual_MHz",
    "comment",
)


def _vt(symmetry: str, m: int) -> int:
    mapping = {("A", 0): 0, ("A", -3): 1, ("A", 3): 2, ("E", 1): 0, ("E", -2): 1, ("E", 4): 2}
    species = "A" if symmetry.startswith("A") else symmetry
    try:
        return mapping[(species, m)]
    except KeyError as exc:
        raise ValueError(f"unsupported CH3SH torsional label: {symmetry}, m={m}") from exc


def _parse_line(dataset: str, line: str) -> dict[str, object]:
    upper_symmetry, lower_symmetry = line[0:2].strip(), line[21:23].strip()
    upper = [int(line[start:end]) for start, end in ((2, 5), (5, 9), (9, 13), (13, 17))]
    lower = [int(line[start:end]) for start, end in ((23, 26), (26, 30), (30, 34), (34, 38))]
    if dataset == "MW":
        observed = float(line[38:51])
        uncertainty = float(line[51:59])
        residual = float(line[59:69])
        comment = line[69:75].strip()
        scale = 1.0
    else:
        observed = float(line[38:49])
        uncertainty = float(line[49:58])
        residual = float(line[58:68])
        comment = ""
        scale = 29_979.2458
    return {
        "dataset": dataset,
        "symmetry_upper": upper_symmetry,
        "m_upper": upper[0],
        "vt_upper": _vt(upper_symmetry, upper[0]),
        "J_upper": upper[1],
        "Ka_upper": upper[2],
        "Kc_upper": upper[3],
        "symmetry_lower": lower_symmetry,
        "m_lower": lower[0],
        "vt_lower": _vt(lower_symmetry, lower[0]),
        "J_lower": lower[1],
        "Ka_lower": lower[2],
        "Kc_lower": lower[3],
        "observed_MHz": observed * scale,
        "uncertainty_MHz": uncertainty * scale,
        "published_calculated_MHz": (observed - residual) * scale,
        "published_residual_MHz": residual * scale,
        "comment": comment,
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "components.csv.gz")
    parser.add_argument("--report", type=Path, default=ROOT / "import_report.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    frequencies: list[dict[str, object]] = []
    counts: dict[str, dict[str, int]] = {}
    for dataset, path in SOURCES.items():
        parsed = [_parse_line(dataset, line) for line in path.read_text().splitlines() if line.strip()]
        groups = []
        for observed, members in groupby(parsed, key=lambda item: item["observed_MHz"]):
            members = list(members)
            frequency_id = f"{dataset}-{len(groups) + 1:05d}"
            for component_index, member in enumerate(members, 1):
                member.update(
                    frequency_id=frequency_id,
                    component_index=component_index,
                    component_count=len(members),
                )
                rows.append(member)
            frequencies.append(
                {
                    "frequency_id": frequency_id,
                    "dataset": dataset,
                    "observed_MHz": observed,
                    "uncertainty_MHz": members[0]["uncertainty_MHz"],
                    "component_count": len(members),
                    "equal_weight_residual_MHz": sum(
                        float(item["published_residual_MHz"]) for item in members
                    )
                    / len(members),
                }
            )
            groups.append(members)
        counts[dataset] = {"components": len(parsed), "frequencies": len(groups)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    normalized = [
        float(item["equal_weight_residual_MHz"]) / float(item["uncertainty_MHz"])
        for item in frequencies
    ]
    acceptance = {
        "published_MW_frequency_count": counts["MW"]["frequencies"] == 6965,
        "published_FIR_frequency_count": counts["FIR"]["frequencies"] == 16345,
        "published_component_counts": counts["MW"]["components"] == 7813
        and counts["FIR"]["components"] == 19466,
        "three_torsional_states": {int(row["vt_upper"]) for row in rows}
        | {int(row["vt_lower"]) for row in rows}
        == {0, 1, 2},
        "published_quantum_limits": max(
            max(int(row["J_upper"]), int(row["J_lower"])) for row in rows
        )
        == 61
        and max(max(abs(int(row["Ka_upper"])), abs(int(row["Ka_lower"]))) for row in rows)
        == 18,
    }
    report = {
        "schema": "matrix.lock.ch3sh_ram36_2019_import.v1",
        "source": "Zakharenko et al. 2019, A&A 629 A73; CDMS supplementary files",
        "doi": "10.1051/0004-6361/201935759",
        "source_sha256": {path.name: _digest(path) for path in SOURCES.values()},
        "counts": counts,
        "frequency_count": len(frequencies),
        "component_count": len(rows),
        "equal_weight_blend_weighted_rms": math.sqrt(
            sum(value * value for value in normalized) / len(normalized)
        ),
        "published_weighted_rms": 0.72,
        "blend_weighting_note": (
            "The public assignment tables identify blend components but omit their fitted "
            "intensity weights; the reported diagnostic uses equal component weights."
        ),
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"CH3SH 2019 import: {len(frequencies)} frequencies, {len(rows)} components; "
        f"{sum(acceptance.values())}/{len(acceptance)} gates passed"
    )
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
