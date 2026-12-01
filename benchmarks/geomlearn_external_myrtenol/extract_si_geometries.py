"""Extract assigned myrtenol conformers from Uribe et al. 2024 SI."""

from __future__ import annotations

import argparse
from pathlib import Path
import re


TARGETS = {"acplus_a": "ac+ , a", "acminus_a": "ac− , a", "s_a": "s, a"}
ATOM = re.compile(r"^\s*([A-Z][a-z]?)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s*$")


def extract(text: str, label: str) -> list[str]:
    section = text.rsplit("2.3.6       Myrtenol", 1)[1].split("2.4.1", 1)[0]
    marker = "• " + label
    if section.count(marker) != 1:
        raise ValueError(f"Expected exactly one {marker!r} section")
    lines = section.split(marker, 1)[1].splitlines()
    if int(next(line.strip() for line in lines if line.strip())) != 27:
        raise ValueError(f"Unexpected atom count for {label}")
    atoms = []
    for line in lines:
        match = ATOM.match(line)
        if match:
            atoms.append(" ".join(match.groups()))
            if len(atoms) == 27:
                break
        elif atoms and line.lstrip().startswith("• "):
            break
    if len(atoms) != 27:
        raise ValueError(f"Incomplete coordinates for {label}: {len(atoms)}")
    counts = {symbol: sum(a.split()[0] == symbol for a in atoms) for symbol in ("C", "H", "O")}
    if counts != {"C": 10, "H": 16, "O": 1}:
        raise ValueError(f"Unexpected formula for {label}: {counts}")
    return atoms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("si_text", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    text = args.si_text.read_text()
    for name, label in TARGETS.items():
        atoms = extract(text, label)
        target = args.output_dir / f"myrtenol_{name}_DPCS3.xyz"
        target.write_text("27\nUribe et al. JCP 161, 014307 (2024), SI; myrtenol " + label + " rDSD\n" + "\n".join(atoms) + "\n")
        print(target)


if __name__ == "__main__":
    main()
