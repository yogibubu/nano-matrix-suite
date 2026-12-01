from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from matrix_chem import atomic_mass
from matrix_chem.geometry_io import GeometryParseError


CFOUR_OUTPUT_FORMAT = "cfour_output"
BOHR_TO_ANGSTROM = 0.52917721092
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
CFOUR_FINAL_ENERGY_RE = re.compile(
    r"The final electronic energy is\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)",
    re.I,
)


@dataclass(frozen=True)
class CFOURPointResult:
    path: Path
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    normal_termination: bool


def hessian_input_from_cfour_files(
    fcmfinal: Path | str,
    *,
    grd: Path | str | None = None,
    output: Path | str | None = None,
):
    from matrix_qm import HessianInput

    hessian = parse_cfour_fcmfinal(fcmfinal)
    gradient_path = Path(grd) if grd is not None else Path(fcmfinal).with_name("GRD")
    atomic_numbers, coordinates_bohr = parse_cfour_grd(gradient_path)
    if hessian.shape != (3 * len(atomic_numbers), 3 * len(atomic_numbers)):
        raise GeometryParseError("CFOUR FCMFINAL size does not match GRD atom count")
    frequencies = np.asarray(parse_cfour_frequencies(output), dtype=float) if output else np.asarray([])
    masses = np.asarray([atomic_mass(int(number)) for number in atomic_numbers], dtype=float)
    data = HessianInput(
        atomic_numbers=np.asarray(atomic_numbers, dtype=int),
        cartesian_coordinates_bohr=np.asarray(coordinates_bohr, dtype=float),
        masses_amu=masses,
        cartesian_hessian=np.asarray(hessian, dtype=float),
        harmonic_frequencies_cm=frequencies,
        source="cfour-fcmfinal",
    )
    data.validate()
    return data


def write_cfour_point_input(
    output: Path | str,
    atoms: tuple[str, ...] | list[str],
    coordinates_angstrom,
    *,
    method: str = "HF",
    basis: str = "6-31G*",
    charge: int = 0,
    multiplicity: int = 1,
    route: str = "",
    special_basis: bool = False,
) -> Path:
    """Write a CFOUR ZMAT Cartesian force input suitable for LINK point scans."""

    coords = np.asarray(coordinates_angstrom, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise GeometryParseError("CFOUR point coordinates must have shape natoms x 3")
    if len(atoms) != coords.shape[0]:
        raise GeometryParseError("CFOUR atom count does not match coordinate array")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = ["MATRIX LINK point"]
    for atom, xyz in zip(atoms, coords, strict=True):
        lines.append(
            f"{atom:<3s} {float(xyz[0]): .16f} {float(xyz[1]): .16f} {float(xyz[2]): .16f}"
        )
    options = [
        f"CALC={method}",
        f"BASIS={'SPECIAL' if special_basis else basis}",
        "COORD=CARTESIAN",
        "UNITS=ANGSTROM",
        "DERIV_LEVEL=FIRST",
    ]
    if int(charge) != 0:
        options.append(f"CHARGE={int(charge)}")
    if int(multiplicity) != 1:
        options.append(f"MULT={int(multiplicity)}")
    protected = {"CALC", "BASIS", "COORD", "UNITS", "DERIV_LEVEL", "CHARGE", "MULT"}
    for token in re.split(r"[\s,]+", str(route).strip()):
        if not token:
            continue
        if "=" not in token:
            raise GeometryParseError(f"invalid CFOUR option in route: {token!r}")
        key, value = token.split("=", 1)
        key = key.strip().upper()
        value = value.strip()
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) or not value:
            raise GeometryParseError(f"invalid CFOUR option in route: {token!r}")
        if key in protected:
            raise GeometryParseError(f"CFOUR route cannot override generated option {key}")
        options.append(f"{key}={value}")
    cfour_block = [f"*CFOUR({options[0]}"]
    cfour_block.extend(options[1:-1])
    cfour_block.append(f"{options[-1]})")
    lines.extend(["", *cfour_block, ""])
    if special_basis:
        lines.extend(f"{atom}:{basis}" for atom in atoms)
        lines.append("")
    lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def read_cfour_point_result(
    grd: Path | str,
    *,
    output: Path | str | None = None,
):
    """Read a CFOUR point energy and Cartesian gradient from GRD."""

    gradient_path = Path(grd)
    _numbers, _coords, energy, gradient = parse_cfour_grd_point(gradient_path)
    normal = True
    if output is not None and Path(output).is_file():
        text = Path(output).read_text(encoding="utf-8", errors="replace")
        parsed_energy = _parse_cfour_final_energy(text)
        if parsed_energy is not None:
            energy = parsed_energy
        upper = text.upper()
        normal = "CFOUR ENDING NORMALLY" in upper or "FINAL ELECTRONIC ENERGY" in upper
    return CFOURPointResult(
        path=gradient_path,
        energy_hartree=float(energy),
        gradient_hartree_per_bohr=np.asarray(gradient, dtype=float).reshape(-1),
        normal_termination=normal,
    )


def parse_cfour_fcmfinal(path: Path | str) -> np.ndarray:
    tokens = Path(path).read_text(encoding="utf-8", errors="replace").split()
    if len(tokens) < 2:
        raise GeometryParseError("CFOUR FCMFINAL is empty")
    try:
        _natoms = int(tokens[0])
        size = int(tokens[1])
    except ValueError as exc:
        raise GeometryParseError("Invalid CFOUR FCMFINAL header") from exc
    expected = size * size
    if len(tokens) < 2 + expected:
        raise GeometryParseError("CFOUR FCMFINAL does not contain a full Cartesian Hessian")
    values = np.asarray([float(token.replace("D", "E")) for token in tokens[2 : 2 + expected]])
    matrix = values.reshape((size, size))
    return 0.5 * (matrix + matrix.T)


def parse_cfour_grd(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    atomic_numbers, coordinates, _energy, _gradient = parse_cfour_grd_point(path)
    return atomic_numbers, coordinates


def parse_cfour_grd_point(path: Path | str) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise GeometryParseError("CFOUR GRD is empty")
    try:
        header = lines[0].split()
        natoms = int(header[0])
        energy = float(header[1].replace("D", "E").replace("d", "e")) if len(header) > 1 else 0.0
    except (IndexError, ValueError) as exc:
        raise GeometryParseError("Invalid CFOUR GRD header") from exc
    atom_lines = lines[1 : 1 + natoms]
    if len(atom_lines) != natoms:
        raise GeometryParseError("CFOUR GRD atom block is incomplete")
    atomic_numbers: list[int] = []
    coordinates: list[list[float]] = []
    for raw in atom_lines:
        parts = raw.split()
        if len(parts) < 4:
            raise GeometryParseError("Invalid CFOUR GRD atom row")
        try:
            atomic_numbers.append(int(float(parts[0])))
            coordinates.append([float(parts[1]), float(parts[2]), float(parts[3])])
        except ValueError as exc:
            raise GeometryParseError("Invalid numeric value in CFOUR GRD atom row") from exc
    gradient_lines = lines[1 + natoms : 1 + 2 * natoms]
    gradient: list[list[float]] = []
    for raw in gradient_lines:
        parts = raw.split()
        if len(parts) < 3:
            continue
        try:
            gradient.append([float(parts[-3]), float(parts[-2]), float(parts[-1])])
        except ValueError as exc:
            raise GeometryParseError("Invalid numeric value in CFOUR GRD gradient row") from exc
    if len(gradient) != natoms:
        gradient = [[0.0, 0.0, 0.0] for _ in range(natoms)]
    return (
        np.asarray(atomic_numbers, dtype=int),
        np.asarray(coordinates, dtype=float),
        float(energy),
        np.asarray(gradient, dtype=float),
    )


def _parse_cfour_final_energy(text: str) -> float | None:
    matches = tuple(CFOUR_FINAL_ENERGY_RE.finditer(text))
    if not matches:
        return None
    return float(matches[-1].group(1).replace("D", "E").replace("d", "e"))


def parse_cfour_frequencies(path: Path | str | None) -> list[float]:
    if path is None:
        return []
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    starts = [
        idx
        for idx, line in enumerate(lines)
        if "VIBRATIONAL FREQUENCIES AFTER ROTATIONAL PROJECTION" in line.upper()
    ]
    if not starts:
        return []
    values: list[float] = []
    pattern = re.compile(r"^\s*\d+\s+([-+]?(?:\d+\.\d*|\.\d+)(?:[DEde][-+]?\d+)?)(i?)\s*$")
    for raw in lines[starts[-1] + 1 :]:
        match = pattern.match(raw)
        if match is None:
            if values:
                break
            continue
        value = float(match.group(1).replace("D", "E").replace("d", "e"))
        if match.group(2):
            value = -value
        values.append(value)
    return values
