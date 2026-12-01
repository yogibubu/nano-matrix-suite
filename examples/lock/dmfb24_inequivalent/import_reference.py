#!/usr/bin/env python3
"""Download and normalize the published 24DMFB BELGI-Cs-2Tops line list."""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(__file__).resolve().parent / "source"
ARCHIVE_URL = (
    "https://web.archive.org/web/20240506012359id_/"
    "https://www.rsc.org/suppdata/d3/cp/d3cp04748b/d3cp04748b1.pdf"
)
PDF_SHA256 = "b2a74aa6533442821182a29a4efbb26f195bee717e14582433fdcc68167d208a"
LINE_PATTERN = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+"
    r"\((00|10|01|11|12)\)\s+([0-9]+\.[0-9]+)\s+"
    r"([+\-–−]?\d+(?:\.\d+)?)\s+([+\-–−]?\d+(?:\.\d+)?)\s*$",
    re.MULTILINE,
)


def _normalized_number(value: str) -> str:
    return value.replace("–", "-").replace("−", "-")


def parse_lines(text: str) -> list[dict[str, object]]:
    """Parse Table S-5 and freeze an order-independent stratified split."""
    rows: list[dict[str, object]] = []
    species_counts: dict[str, int] = {}
    for index, match in enumerate(LINE_PATTERN.finditer(text), 1):
        values = [_normalized_number(value) for value in match.groups()]
        quantum = [int(value) for value in values[:6]]
        species = values[6]
        observed, xiam, belgi = map(float, values[7:])
        species_counts[species] = species_counts.get(species, 0) + 1
        role = "validation" if species_counts[species] % 5 == 0 else "training"
        rows.append(
            {
                "line_id": f"DMFB24-{index:04d}",
                "species": species,
                "J_upper": quantum[0], "Ka_upper": quantum[1], "Kc_upper": quantum[2],
                "J_lower": quantum[3], "Ka_lower": quantum[4], "Kc_lower": quantum[5],
                "observed_MHz": f"{observed:.4f}",
                "uncertainty_MHz": "0.0100",
                "XIAM_obs_minus_calc_kHz": f"{xiam:.1f}",
                "BELGI_obs_minus_calc_kHz": f"{belgi:.1f}",
                "XIAM_calculated_MHz": f"{observed - xiam / 1000.0:.7f}",
                "BELGI_calculated_MHz": f"{observed - belgi / 1000.0:.7f}",
                "role": role,
            }
        )
    if len(rows) != 885 or species_counts != {
        "00": 186, "10": 200, "01": 151, "11": 172, "12": 176
    }:
        raise RuntimeError(f"unexpected Table S-5 inventory: {len(rows)}, {species_counts}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, help="use an existing ESI PDF")
    parser.add_argument("--output", type=Path, default=SOURCE / "dmfb24_885_lines.csv")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        pdf = args.pdf or Path(directory) / "d3cp04748b1.pdf"
        if args.pdf is None:
            urllib.request.urlretrieve(ARCHIVE_URL, pdf)
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if digest != PDF_SHA256:
            raise RuntimeError(f"ESI checksum changed: {digest}")
        text_path = Path(directory) / "esi.txt"
        subprocess.run(["pdftotext", "-layout", str(pdf), str(text_path)], check=True)
        rows = parse_lines(text_path.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} transitions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
