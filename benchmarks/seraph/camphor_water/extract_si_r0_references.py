"""Rebuild the camphor-water r0 validation geometries from the published SI."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


TABLES = {
    "reference_1w_I_r0.xyz": ("S32", 30),
    "reference_1w_II_r0.xyz": ("S33", 30),
    "reference_2w_I_r0.xyz": ("S34", 33),
    "reference_2w_II_r0.xyz": ("S35", 33),
    "reference_3w_r0.xyz": ("S36", 36),
}
SOLUTE_ATOMS = 27


def _symbols(atom_count: int) -> tuple[str, ...]:
    water_count, remainder = divmod(atom_count - SOLUTE_ATOMS, 3)
    if remainder:
        raise ValueError(f"unexpected atom count: {atom_count}")
    return (
        ("O",)
        + ("C",) * 10
        + ("H",) * 16
        + ("O", "H", "H") * water_count
    )


def _coordinates(
    text: str, table: str, atom_count: int
) -> tuple[tuple[float, float, float], ...]:
    start = text.rfind(f"Table {table}")
    if start < 0:
        raise ValueError(f"Table {table} was not found")
    segment = text[start:]
    heading = segment.find("Principal coordinates and estimated uncertainties:")
    if heading < 0:
        raise ValueError(f"principal coordinates missing after Table {table}")
    end = segment.find("NOTES:", heading)
    flat = " ".join(segment[heading:end].split())
    matches = re.findall(
        r"(?<![\d.])(\d+)\s+"
        r"(-?\d+\.\d+)\s+(\d+\.\d+)\s+"
        r"(-?\d+\.\d+)\s+(\d+\.\d+)\s+"
        r"(-?\d+\.\d+)\s+(\d+\.\d+)",
        flat,
    )
    rows: list[tuple[float, float, float]] = []
    for match in matches:
        index = int(match[0])
        if index == len(rows) + 1:
            rows.append((float(match[1]), float(match[3]), float(match[5])))
    if len(rows) != atom_count:
        raise ValueError(
            f"Table {table}: found {len(rows)} principal-coordinate rows, "
            f"expected {atom_count}"
        )
    return tuple(rows)


def _write_xyz(
    path: Path,
    symbols: tuple[str, ...],
    coordinates: tuple[tuple[float, float, float], ...],
    comment: str,
) -> None:
    lines = [str(len(symbols)), comment]
    lines.extend(
        f"{symbol:<2} {x: .8f} {y: .8f} {z: .8f}"
        for symbol, (x, y, z) in zip(symbols, coordinates, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("si_pdf", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    args = parser.parse_args()
    completed = subprocess.run(
        ["pdftotext", "-layout", str(args.si_pdf.expanduser().resolve()), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    references: dict[str, tuple[tuple[float, float, float], ...]] = {}
    for filename, (table, atom_count) in TABLES.items():
        coordinates = _coordinates(completed.stdout, table, atom_count)
        references[filename] = coordinates
        _write_xyz(
            args.output / filename,
            _symbols(atom_count),
            coordinates,
            (
                f"Perez et al. 2016 SI Table {table}; experimental r0 fit; "
                "validation only"
            ),
        )
    _write_xyz(
        args.output / "camphor.xyz",
        _symbols(SOLUTE_ATOMS),
        references["reference_1w_I_r0.xyz"][:SOLUTE_ATOMS],
        (
            "Camphor r0 monomer geometry from Perez et al. 2016 SI Table S32; "
            "water removed"
        ),
    )


if __name__ == "__main__":
    main()
