#!/usr/bin/env python3
"""Extract the published 2-methylfuran BELGI line list deterministically."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
from pathlib import Path
import re
import subprocess
import tempfile


ROW = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+"
    r"([AE])\s+([01])\s+([+-]?\d+(?:\.\d+)?)\s+"
    r"([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*$"
)
HEADER = (
    "source_line",
    "J_upper",
    "Ka_upper",
    "Kc_upper",
    "J_lower",
    "Ka_lower",
    "Kc_lower",
    "symmetry",
    "vt",
    "observed_MHz",
    "observed_minus_belgi_MHz",
    "lower_energy_cm-1",
)


def extract(source: Path, target: Path) -> int:
    if source.suffix.lower() == ".pdf":
        with tempfile.TemporaryDirectory(prefix="lock-belgi-") as directory:
            text_path = Path(directory) / "s3.txt"
            subprocess.run(
                ["pdftotext", "-layout", str(source), str(text_path)], check=True
            )
            text = text_path.read_text(encoding="utf-8")
    else:
        text = source.read_text(encoding="utf-8")
    rows = []
    for source_line, line in enumerate(text.splitlines(), 1):
        if match := ROW.match(line):
            rows.append((source_line, *match.groups()))
    if len(rows) != 17_894:
        raise RuntimeError(f"expected 17894 Table S3 rows, extracted {len(rows)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            stream = io.TextIOWrapper(compressed, encoding="utf-8", newline="")
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(rows)
            stream.flush()
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Table S3 PDF or pdftotext output")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("lines.csv.gz"))
    args = parser.parse_args()
    count = extract(args.source, args.out)
    print(f"wrote {count} BELGI transitions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
