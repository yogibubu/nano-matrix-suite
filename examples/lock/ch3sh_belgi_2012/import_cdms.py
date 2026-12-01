#!/usr/bin/env python3
"""Normalize the public CDMS CH3SH BELGI line files for LOCK qualification."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCES = {
    "A": ROOT / "source/CH3SH_list_Astates.csv",
    "E": ROOT / "source/CH3SH_list_Estates.csv",
}
FIELDS = (
    "source_row",
    "symmetry",
    "vt_upper",
    "J_upper",
    "Ka_upper",
    "Kc_upper",
    "parity_upper",
    "vt_lower",
    "J_lower",
    "Ka_lower",
    "Kc_lower",
    "parity_lower",
    "observed_MHz",
    "uncertainty_kHz",
    "published_calculated_MHz",
    "published_residual_MHz",
    "lower_energy_cm-1",
    "upper_energy_cm-1",
    "line_strength",
    "published_uncertainty_MHz",
    "source_flags",
)


def _number(value: str) -> float | None:
    value = value.strip().replace(",", ".")
    if not value or set(value) == {"*"}:
        return None
    return float(value)


def _integer(value: str) -> int:
    return int(value.strip())


def _normalized_row(symmetry: str, source_row: int, row: list[str]) -> dict[str, object]:
    if symmetry == "A":
        upper = row[0:5]
        lower = row[5:10]
        observed, uncertainty, calculated, residual = row[10:14]
        flags = row[14:16]
        energies = row[16:20]
        parity_upper, parity_lower = upper[4].strip(), lower[4].strip()
        upper = upper[:4]
        lower = lower[:4]
    else:
        upper = row[0:4]
        lower = row[4:8]
        observed, uncertainty, calculated, residual = row[8:12]
        flags = row[12:14]
        energies = row[14:18]
        parity_upper = parity_lower = ""
    return {
        "source_row": source_row,
        "symmetry": symmetry,
        "vt_upper": _integer(upper[0]),
        "J_upper": _integer(upper[1]),
        "Ka_upper": _integer(upper[2]),
        "Kc_upper": _integer(upper[3]),
        "parity_upper": parity_upper,
        "vt_lower": _integer(lower[0]),
        "J_lower": _integer(lower[1]),
        "Ka_lower": _integer(lower[2]),
        "Kc_lower": _integer(lower[3]),
        "parity_lower": parity_lower,
        "observed_MHz": _number(observed),
        "uncertainty_kHz": _number(uncertainty),
        "published_calculated_MHz": _number(calculated),
        "published_residual_MHz": _number(residual),
        "lower_energy_cm-1": _number(energies[0]),
        "upper_energy_cm-1": _number(energies[1]),
        "line_strength": _number(energies[2]),
        "published_uncertainty_MHz": _number(energies[3]),
        "source_flags": "".join(value.strip() for value in flags),
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "lines.csv.gz")
    parser.add_argument("--report", type=Path, default=ROOT / "import_report.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    source_counts: dict[str, dict[str, int]] = {}
    for symmetry, path in SOURCES.items():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            next(reader)
            imported = [_normalized_row(symmetry, index, row) for index, row in enumerate(reader, 2)]
        observed = [row for row in imported if row["observed_MHz"] is not None]
        rows.extend(observed)
        source_counts[symmetry] = {"catalog_rows": len(imported), "observed_rows": len(observed)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    residuals = [
        float(row["published_residual_MHz"])
        for row in rows
        if row["published_residual_MHz"] is not None
    ]
    residual_pairs = [
        (
            float(row["observed_MHz"]) - float(row["published_calculated_MHz"]),
            float(row["published_residual_MHz"]),
        )
        for row in rows
        if row["published_calculated_MHz"] is not None
        and row["published_residual_MHz"] is not None
    ]
    acceptance = {
        "both_symmetries_present": {row["symmetry"] for row in rows} == {"A", "E"},
        "three_torsional_states_present": {row["vt_upper"] for row in rows}
        | {row["vt_lower"] for row in rows}
        == {0, 1, 2},
        "all_observations_have_calculations": all(
            row["published_calculated_MHz"] is not None for row in rows
        ),
        "reported_residuals_consistent": max(
            abs(left - right) for left, right in residual_pairs
        )
        <= 0.0011,
    }
    report = {
        "schema": "matrix.lock.ch3sh_cdms_import.v1",
        "source": "CDMS catalog 1084, public CH3SH BELGI line files",
        "source_counts": source_counts,
        "source_sha256": {path.name: _digest(path) for path in SOURCES.values()},
        "observed_rows": len(rows),
        "maximum_J": max(max(int(row["J_upper"]), int(row["J_lower"])) for row in rows),
        "published_residual_rms_MHz": math.sqrt(
            sum(value * value for value in residuals) / len(residuals)
        ),
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"CH3SH CDMS import: {len(rows)} observed lines; "
        f"{sum(acceptance.values())}/{len(acceptance)} gates passed"
    )
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
