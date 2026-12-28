"""Normal-mode complex Raman tensors printed by GDV."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


_HEADER = re.compile(
    r"Complex Raman (?:tensor for mode|transition tensor for state)\s+(\d+)"
    r"\s*\(\s*([-\d.]+)\s+cm\*\*-1\), Fr=\s*(\d+), W=\s*([\d.]+)"
    r"\s+a.u.(?:, iGamma=\s*([\d.]+))?"
)


@dataclass(frozen=True)
class GaussianRamanTensor:
    mode: int
    shift_cm: float
    frequency_index: int
    laser_hartree: float
    damping_hartree: float | None
    tensor: np.ndarray  # Angstrom**2 / sqrt(amu), in GDV Cartesian axes.


def read_gaussian_raman_tensors(
    path: str | Path, *, transitions: bool = False,
) -> tuple[GaussianRamanTensor, ...]:
    """Read both parts of each complete Cartesian tensor without symmetrizing it."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    records = []
    header = "Complex Raman transition tensor" if transitions else "Complex Raman tensor for mode"
    for index, line in enumerate(lines):
        if header not in line:
            continue
        match = _HEADER.search(line)
        rows = [row.split() for row in lines[index + 3:index + 6]]
        if not match or [row[:1] for row in rows] != [["X"], ["Y"], ["Z"]]:
            raise ValueError(f"Incomplete GDV Raman tensor at line {index + 1}")
        if any(len(row) != 7 for row in rows):
            raise ValueError(f"Expected six components per tensor row at line {index + 1}")
        components = np.array([
            [float(value.replace("D", "E").replace("d", "e")) for value in row[1:]]
            for row in rows
        ])
        if not np.all(np.isfinite(components)):
            raise ValueError(f"Nonfinite GDV Raman tensor at line {index + 1}")
        mode, shift, frequency, laser, damping = match.groups()
        records.append(GaussianRamanTensor(
            int(mode), float(shift), int(frequency), float(laser), float(damping) if damping is not None else None,
            components[:, :3] + 1j * components[:, 3:],
        ))
    if not records:
        raise ValueError("No complex GDV normal-mode Raman tensors found")
    return tuple(records)


def read_gaussian_raman_site_tensors(path, modes, count):
    """Read atomic-displacement contributions in mode and input-atom order."""
    from collections import defaultdict

    records = defaultdict(dict)
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(" SERS Raman atom"):
            continue
        row = line.split()[3:]
        if len(row) != 20:
            raise ValueError("Incomplete GDV atomic Raman tensor")
        mode, atom = map(int, row[:2])
        if atom in records[mode]:
            raise ValueError("Duplicate GDV atomic Raman tensor")
        values = np.array([float(value.replace("D", "E")) for value in row[2:]])
        components = values.reshape(3, 3, 2).transpose(1, 0, 2)
        records[mode][atom] = components[..., 0] + 1j * components[..., 1]
    expected = set(range(1, count + 1))
    if set(records) != set(modes) or any(set(row) != expected for row in records.values()):
        raise ValueError("The GDV atomic Raman tensors must cover every requested mode and atom")
    return np.array([[records[mode][atom] for atom in sorted(expected)] for mode in modes])
