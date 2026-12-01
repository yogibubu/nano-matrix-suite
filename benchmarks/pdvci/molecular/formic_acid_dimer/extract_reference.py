"""Extract the DCOOH--HCOOH doublet table from the open experimental SI."""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
from pathlib import Path


EXPECTED_SI_SHA256 = "07eac691ce2f397a25a87c7c0dec8c235d12e0b1c87368c5462fca36bcad1b99"


def extract_table_s1(si_pdf: Path, output_csv: Path) -> None:
    digest = hashlib.sha256(si_pdf.read_bytes()).hexdigest()
    if digest != EXPECTED_SI_SHA256:
        raise ValueError(f"unexpected experimental SI identity: {digest}")
    completed = subprocess.run(
        ("pdftotext", "-layout", str(si_pdf), "-"),
        check=True,
        capture_output=True,
        text=True,
    )
    block = completed.stdout.split(
        "Table S1. Experimental transition frequencies of DCOOH-HCOOH.", 1
    )[1].split("Table S2.", 1)[0]
    rows: list[list[int | float]] = []
    for line in block.splitlines():
        fields = line.split()
        if len(fields) != 12:
            continue
        try:
            quantum_numbers = [int(value) for value in fields[:8]]
            measurements = [float(value) for value in fields[8:]]
        except ValueError:
            continue
        rows.append([*quantum_numbers, *measurements])
    if len(rows) != 50:
        raise ValueError(f"expected 50 Table S1 rows, found {len(rows)}")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "J_upper",
                "Ka_upper",
                "Kc_upper",
                "F_upper",
                "J_lower",
                "Ka_lower",
                "Kc_lower",
                "F_lower",
                "frequency_0plus_MHz",
                "residual_0plus_kHz",
                "frequency_0minus_MHz",
                "residual_0minus_kHz",
            )
        )
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("si_pdf", type=Path)
    parser.add_argument("output_csv", type=Path)
    arguments = parser.parse_args()
    extract_table_s1(arguments.si_pdf, arguments.output_csv)


if __name__ == "__main__":
    main()
