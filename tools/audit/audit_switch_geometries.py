"""Audit existing geometry files with the SWITCH input contract."""

from __future__ import annotations

import argparse
from pathlib import Path

from matrix_chem import read_geometry, read_xyzin_geometry
from matrix_chem.geometry import MolecularGeometry
from matrix_switch import validate_geometry_file


def audit(root: Path) -> tuple[int, int, list[str]]:
    total = valid = 0
    failures: list[str] = []
    for path in sorted(root.rglob("*.xyz")) + sorted(root.rglob("*.xyzin")):
        total += 1
        try:
            if path.suffix.lower() == ".xyzin":
                parsed = read_xyzin_geometry(path)
                geometry = MolecularGeometry(
                    atoms=parsed.atoms,
                    coordinates_angstrom=parsed.coordinates_angstrom,
                    comment=parsed.comment,
                    source_path=path,
                    source_format="xyzin",
                )
            else:
                geometry = read_geometry(path)
            result = validate_geometry_file(geometry)
        except Exception as exc:  # keep auditing the remaining archive
            failures.append(f"{path}: {exc}")
            continue
        if result.valid:
            valid += 1
        else:
            failures.extend(f"{path}: {error}" for error in result.errors)
    return total, valid, failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    total, valid, failures = audit(args.root.expanduser().resolve())
    print(f"SWITCH geometry audit: {valid}/{total} valid")
    for failure in failures:
        print(failure)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
