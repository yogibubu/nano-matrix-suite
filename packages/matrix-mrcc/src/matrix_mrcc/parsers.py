from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import struct
from typing import Mapping

import numpy as np

from matrix_chem import MolecularGeometry, atomic_mass
from matrix_chem.geometry_io import GeometryParseError, normalize_atom_symbol
from matrix_chem.topology.elements import atomic_number


MRCC_OUTPUT_FORMAT = "mrcc_output"
BOHR_TO_ANGSTROM = 0.529177210903
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
HESSIAN_EIGENVALUE_TO_CM = 5140.487143715055
MRCC_ENERGY_RE = re.compile(
    r"(?:FINAL\s+ENERGY|TOTAL\s+ENERGY|ENERGY)\s*(?:=|:)?\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)",
    re.I,
)


@dataclass(frozen=True)
class MRCCOutputSummary:
    path: Path
    geometry: MolecularGeometry
    charge: int
    multiplicity: int
    cartesian_coordinate_blocks: int
    frequencies_cm: tuple[float, ...] = ()
    normal_modes: np.ndarray | None = None
    cartesian_hessian: np.ndarray | None = None


@dataclass(frozen=True)
class MRCCPointResult:
    """Single-point energy and Cartesian gradient parsed from MRCC output."""

    path: Path
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    normal_termination: bool
    gradient_frame: str = "input_orientation"
    gradient_source: str = "output"


def write_mrcc_point_input(
    output: Path | str,
    atoms: tuple[str, ...] | list[str],
    coordinates_angstrom,
    *,
    method: str = "HF",
    basis: str = "STO-3G",
    charge: int = 0,
    multiplicity: int = 1,
    density: int = 2,
    basis_by_element: Mapping[str, str] | None = None,
) -> Path:
    """Write an MRCC Cartesian force input suitable for LINK point scans."""

    coords = np.asarray(coordinates_angstrom, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise GeometryParseError("MRCC point coordinates must have shape natoms x 3")
    if len(atoms) != coords.shape[0]:
        raise GeometryParseError("MRCC atom count does not match coordinate array")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    element_bases = {
        normalize_atom_symbol(element): str(value).strip()
        for element, value in dict(basis_by_element or {}).items()
    }
    if element_bases and set(element_bases) != {
        normalize_atom_symbol(atom) for atom in atoms
    }:
        raise GeometryParseError("MRCC atomtype basis map must cover every element")
    lines = [
        f"calc={method}",
        "basis=atomtype" if element_bases else f"basis={basis}",
        *(f"{element}:{value}" for element, value in element_bases.items()),
        f"charge={int(charge)}",
        f"mult={int(multiplicity)}",
        f"dens={int(density)}",
        "geom=xyz",
        str(len(atoms)),
        "MATRIX LINK point",
    ]
    for atom, xyz in zip(atoms, coords, strict=True):
        lines.append(
            f"{atom:<3s} {float(xyz[0]): .16f} {float(xyz[1]): .16f} {float(xyz[2]): .16f}"
        )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def read_mrcc_point_result(
    path: Path | str,
    *,
    method: str | None = None,
) -> MRCCPointResult:
    """Read the final energy and Cartesian gradient from an MRCC force output."""

    target = Path(path)
    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    energy = _parse_mrcc_point_energy(text, method=method)
    output_gradient, output_frame = _parse_mrcc_gradient(lines)
    binary_gradient = _parse_mrcc_binary_gradient(target.with_name("GRAD"))
    if binary_gradient is not None and (
        output_gradient is None or binary_gradient.size == output_gradient.size
    ):
        # MRCC writes GRAD in its standard orientation.  Keeping that frame
        # explicit lets LINK apply exactly one rotation back to the input
        # geometry while retaining the full binary precision.
        gradient = binary_gradient
        gradient_frame = "standard_orientation"
        gradient_source = "GRAD"
    else:
        gradient = output_gradient
        gradient_frame = output_frame
        gradient_source = "output"
    if energy is None:
        raise GeometryParseError(f"MRCC output contains no parseable point energy: {target}")
    if gradient is None:
        raise GeometryParseError(f"MRCC output contains no Cartesian gradient: {target}")
    return MRCCPointResult(
        path=target,
        energy_hartree=float(energy),
        gradient_hartree_per_bohr=np.asarray(gradient, dtype=float).reshape(-1),
        normal_termination="NORMAL TERMINATION" in text.upper(),
        gradient_frame=gradient_frame,
        gradient_source=gradient_source,
    )


def read_mrcc_energy(path: Path | str, *, method: str | None = None) -> float:
    """Read only the converged electronic energy from an MRCC output."""

    target = Path(path)
    text = target.read_text(encoding="utf-8", errors="replace")
    energy = _parse_mrcc_point_energy(text, method=method)
    if energy is None:
        raise GeometryParseError(f"MRCC output contains no parseable point energy: {target}")
    return float(energy)


def summarize_mrcc_output(path: Path | str) -> MRCCOutputSummary:
    target = Path(path)
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    atoms, coords = _parse_cartesian_coordinates(lines)
    charge, multiplicity = _parse_charge_multiplicity(lines)
    frequencies_cm, normal_modes = _parse_mrcc_molden_normal_modes(
        target.with_name("MOLDEN"),
        natoms=len(atoms),
    )
    if normal_modes is None:
        frequencies_cm, normal_modes = _parse_projected_normal_modes(lines, natoms=len(atoms))
    cartesian_hessian = _reconstruct_cartesian_hessian(atoms, frequencies_cm, normal_modes)
    geometry = MolecularGeometry(
        atoms=tuple(atoms),
        coordinates_angstrom=np.asarray(coords, dtype=float),
        comment=target.name,
        source_format=MRCC_OUTPUT_FORMAT,
        source_path=target,
        charge=charge,
        multiplicity=multiplicity,
        metadata={"coordinate_block": "CARTESIAN COORDINATES"},
    )
    return MRCCOutputSummary(
        path=target,
        geometry=geometry,
        charge=charge,
        multiplicity=multiplicity,
        cartesian_coordinate_blocks=sum(
            1 for line in lines if "CARTESIAN COORDINATES" in line.upper()
        ),
        frequencies_cm=tuple(float(value) for value in frequencies_cm),
        normal_modes=normal_modes,
        cartesian_hessian=cartesian_hessian,
    )


def read_mrcc_output_geometry(path: Path | str) -> MolecularGeometry:
    return summarize_mrcc_output(path).geometry


def hessian_input_from_mrcc_output(path: Path | str):
    from matrix_qm import HessianInput

    summary = summarize_mrcc_output(path)
    if summary.cartesian_hessian is None:
        raise GeometryParseError("MRCC output contains no readable projected normal-mode Hessian")
    numbers = np.asarray([atomic_number(atom) for atom in summary.geometry.atoms], dtype=int)
    masses = np.asarray([atomic_mass(int(number)) for number in numbers], dtype=float)
    data = HessianInput(
        atomic_numbers=numbers,
        cartesian_coordinates_bohr=np.asarray(summary.geometry.coordinates_angstrom, dtype=float)
        * ANGSTROM_TO_BOHR,
        masses_amu=masses,
        cartesian_hessian=np.asarray(summary.cartesian_hessian, dtype=float),
        harmonic_frequencies_cm=np.asarray(summary.frequencies_cm, dtype=float),
        source="mrcc-output",
    )
    data.validate()
    return data


def promote_mrcc_output_to_xyzin(
    source: Path | str,
    xyzin: Path | str,
    *,
    symmetry_distance: float = 1.0e-3,
    symmetry_inertia: float = 1.0e-3,
    max_rotation_order: int = 6,
    write_cartesian_hessian: bool = True,
):
    from matrix_chem import SymmetryThresholds, preprocess_to_enriched_xyz

    result = preprocess_to_enriched_xyz(
        Path(source),
        Path(xyzin),
        source_kind="mrcc",
        symmetry_thresholds=SymmetryThresholds(
            distance_angstrom=symmetry_distance,
            inertia_relative=symmetry_inertia,
            max_rotation_order=max_rotation_order,
        ),
    )
    if write_cartesian_hessian:
        try:
            data = hessian_input_from_mrcc_output(source)
        except GeometryParseError:
            data = None
        if data is not None:
            from matrix_qm import cartesian_hessian_section_from_hessian_input
            from matrix_qm import write_cartesian_hessian_section

            write_cartesian_hessian_section(
                Path(xyzin),
                cartesian_hessian_section_from_hessian_input(
                    data, source=f"mrcc-output {Path(source)}"
                ),
            )
    return result


def _parse_projected_normal_modes(
    lines: list[str],
    *,
    natoms: int,
) -> tuple[list[float], np.ndarray | None]:
    starts = [
        idx
        for idx, line in enumerate(lines)
        if "NORMAL MODES AND HARMONIC FREQUENCIES AFTER PROJECTION" in line.upper()
    ]
    if not starts:
        return [], None

    frequencies: list[float] = []
    columns: list[np.ndarray] = []
    idx = starts[-1] + 1
    while idx < len(lines):
        line = lines[idx]
        upper = line.upper()
        if "THERMODYNAMIC" in upper or line.startswith(" ***") or "NORMAL TERMINATION" in upper:
            break
        if "FREQUENCY" not in upper or "CM-1" not in upper:
            idx += 1
            continue
        block_frequencies = _numbers_after_colon(line)
        if not block_frequencies:
            idx += 1
            continue
        idx += 1
        while idx < len(lines) and not _mode_coordinate_line(lines[idx], len(block_frequencies)):
            if "FREQUENCY" in lines[idx].upper() and "CM-1" in lines[idx].upper():
                break
            idx += 1
        block = np.zeros((3 * natoms, len(block_frequencies)), dtype=float)
        rows_read = 0
        while idx < len(lines):
            parsed = _parse_mode_coordinate_line(lines[idx], len(block_frequencies))
            if parsed is None:
                break
            row_index, values = parsed
            if 0 <= row_index < 3 * natoms:
                block[row_index, :] = values
                rows_read += 1
            idx += 1
        if rows_read:
            frequencies.extend(block_frequencies)
            columns.extend(block[:, col].copy() for col in range(block.shape[1]))
        else:
            idx += 1
    if not columns:
        return frequencies, None
    return frequencies, np.column_stack(columns)


def _reconstruct_cartesian_hessian(
    atoms: list[str],
    frequencies_cm: list[float],
    normal_modes: np.ndarray | None,
) -> np.ndarray | None:
    if normal_modes is None or not frequencies_cm:
        return None
    masses = np.asarray(
        [atomic_mass(int(atomic_number(atom) or 0)) for atom in atoms],
        dtype=float,
    )
    if np.any(masses <= 0.0):
        return None
    modes = np.asarray(normal_modes, dtype=float)
    mode_count = min(modes.shape[1], len(frequencies_cm), modes.shape[0])
    if mode_count == 0:
        return None
    modes = modes[:, :mode_count]
    frequencies = np.asarray(frequencies_cm[:mode_count], dtype=float)
    # MRCC prints projected normal coordinates with finite precision and, for some
    # symmetry blocks, the columns are only a spanning basis for the vibrational
    # subspace.  Re-orthonormalize the printed subspace before assigning the
    # reported projected eigenvalues.
    q_modes, _ = np.linalg.qr(modes)
    q_modes = q_modes[:, :mode_count]
    eigenvalues = np.sign(frequencies) * (np.abs(frequencies) / HESSIAN_EIGENVALUE_TO_CM) ** 2
    mass_weighted = (q_modes * eigenvalues) @ q_modes.T
    sqrt_masses = np.sqrt(np.repeat(masses, 3))
    hessian = mass_weighted * sqrt_masses[:, None] * sqrt_masses[None, :]
    return 0.5 * (hessian + hessian.T)


def _parse_mrcc_molden_normal_modes(
    path: Path,
    *,
    natoms: int,
) -> tuple[list[float], np.ndarray | None]:
    if not path.is_file():
        return [], None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    frequencies: list[float] = []
    mode_columns: list[np.ndarray] = []

    idx = 0
    while idx < len(lines):
        if lines[idx].strip().upper() != "[FREQ]":
            idx += 1
            continue
        idx += 1
        while idx < len(lines) and not lines[idx].strip().startswith("["):
            value = _float_or_none(lines[idx].strip())
            if value is not None:
                frequencies.append(value)
            idx += 1
        break

    idx = 0
    while idx < len(lines):
        if lines[idx].strip().upper() != "[FR-NORM-COORD]":
            idx += 1
            continue
        idx += 1
        while idx < len(lines):
            stripped = lines[idx].strip()
            if stripped.startswith("["):
                break
            if not stripped.lower().startswith("vibration"):
                idx += 1
                continue
            idx += 1
            values: list[float] = []
            while idx < len(lines):
                stripped = lines[idx].strip()
                if stripped.startswith("[") or stripped.lower().startswith("vibration"):
                    break
                parts = stripped.split()
                if len(parts) >= 3:
                    try:
                        values.extend(
                            float(token.replace("D", "E").replace("d", "e"))
                            for token in parts[:3]
                        )
                    except ValueError:
                        values = []
                        break
                idx += 1
            if len(values) == 3 * natoms:
                mode_columns.append(np.asarray(values, dtype=float))
        break

    if not frequencies or not mode_columns:
        return frequencies, None
    mode_count = min(len(frequencies), len(mode_columns))
    return frequencies[:mode_count], np.column_stack(mode_columns[:mode_count])


def _parse_cartesian_coordinates(lines: list[str]) -> tuple[list[str], list[list[float]]]:
    indices = [idx for idx, line in enumerate(lines) if "CARTESIAN COORDINATES" in line.upper()]
    if not indices:
        raise GeometryParseError("MRCC output contains no CARTESIAN COORDINATES section")

    header = lines[indices[-1]]
    factor = BOHR_TO_ANGSTROM if "BOHR" in header.upper() else 1.0
    idx = indices[-1] + 1
    while idx < len(lines) and not _coordinate_candidate(lines[idx]):
        idx += 1

    atoms: list[str] = []
    coords: list[list[float]] = []
    while idx < len(lines):
        parsed = _parse_coordinate_line(lines[idx])
        if parsed is None:
            if atoms:
                break
            idx += 1
            continue
        atom, xyz = parsed
        atoms.append(atom)
        coords.append([factor * value for value in xyz])
        idx += 1

    if not atoms:
        raise GeometryParseError("MRCC CARTESIAN COORDINATES section contains no atoms")
    return atoms, coords


def _parse_charge_multiplicity(lines: list[str]) -> tuple[int, int]:
    charge = 0
    multiplicity = 1
    charge_pattern = re.compile(r"CHARGE\s+OF\s+THE\s+SYSTEM\s*:\s*([-+]?\d+)", re.I)
    multiplicity_pattern = re.compile(r"SPIN\s+MULTIPLICITY\s*:\s*(\d+)", re.I)
    for line in lines:
        charge_match = charge_pattern.search(line)
        if charge_match is not None:
            charge = int(charge_match.group(1))
        multiplicity_match = multiplicity_pattern.search(line)
        if multiplicity_match is not None:
            multiplicity = int(multiplicity_match.group(1))
    return charge, multiplicity


def _coordinate_candidate(line: str) -> bool:
    return _parse_coordinate_line(line) is not None


def _parse_coordinate_line(line: str) -> tuple[str, list[float]] | None:
    parts = line.split()
    if len(parts) < 4:
        return None
    if len(parts) >= 5 and parts[0].isdigit():
        try:
            atom = normalize_atom_symbol(parts[1])
            return atom, [
                float(token.replace("D", "E").replace("d", "e")) for token in parts[2:5]
            ]
        except (GeometryParseError, ValueError):
            return None
    try:
        atom = normalize_atom_symbol(parts[0])
    except GeometryParseError:
        return None
    xyz: list[float] = []
    for token in parts[1:4]:
        value = _float_or_none(token)
        if value is None:
            return None
        xyz.append(value)
    if len(xyz) != 3:
        return None
    return atom, xyz


def _numbers_after_colon(line: str) -> list[float]:
    text = line.split(":", 1)[1] if ":" in line else line
    return [
        float(match.group(1).replace("D", "E").replace("d", "e")) * (-1.0 if match.group(2) else 1.0)
        for match in re.finditer(
            r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[DEde][-+]?\d+)?)(i?)",
            text,
        )
    ]


def _mode_coordinate_line(line: str, width: int) -> bool:
    return _parse_mode_coordinate_line(line, width) is not None


def _parse_mode_coordinate_line(line: str, width: int) -> tuple[int, np.ndarray] | None:
    parts = line.split()
    if len(parts) < 3 + width:
        return None
    try:
        atom_index = int(parts[0])
        normalize_atom_symbol(parts[1])
    except (ValueError, GeometryParseError):
        return None
    axis = parts[2].lower()
    axis_index = {"x": 0, "y": 1, "z": 2}.get(axis)
    if axis_index is None:
        return None
    try:
        values = np.asarray(
            [float(token.replace("D", "E").replace("d", "e")) for token in parts[3 : 3 + width]],
            dtype=float,
        )
    except ValueError:
        return None
    return 3 * (atom_index - 1) + axis_index, values


def _float_or_none(token: str) -> float | None:
    try:
        return float(token.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None


def _last_mrcc_value(text: str, pattern: str) -> float | None:
    matches = list(re.finditer(pattern, text, re.I))
    if not matches:
        return None
    return float(matches[-1].group(1).replace("D", "E").replace("d", "e"))


def _parse_mrcc_point_energy(text: str, *, method: str | None = None) -> float | None:
    number = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)"
    normalized = str(method or "").strip().casefold()
    preferred: tuple[str, ...] = ()
    if "ccsd(t)-f12" in normalized or "ccsd(f12*)(t+)" in normalized:
        # MRCC prints both [T+] and (T+); PCS2 requires the final (T+) energy.
        preferred = (rf"Total\s+CCSD\(F12\*\)\(T\+\)\s+energy\s*\[au\]\s*:\s*{number}",)
    elif "lno-ccsd(t)" in normalized:
        preferred = (
            rf"Total\s+LNO[- ]CCSD\(T\)\s+energy\s+with\s+MP2\s+corrections(?:\s*\[au\])?\s*:\s*{number}",
            rf"Total\s+LNO[- ]CCSD\(T\)\s+energy(?:\s*\[au\])?\s*:\s*{number}",
            rf"LNO[- ]CCSD\(T\)\s+energy(?:\s*\[au\])?\s*:\s*{number}",
        )
    elif "mp2-f12" in normalized:
        preferred = (
            rf"MP2-F12\s+energy(?:\s+in\s+ED)?\s*\[au\]\s*:\s*{number}",
        )
    elif "mp2" in normalized:
        preferred = (
            rf"Total\s+(?:DF[- ]?)?MP2\s+energy(?:\s*\[au\])?\s*:\s*{number}",
            rf"(?:DF[- ]?)?MP2\s+energy(?:\s*\[au\])?\s*:\s*{number}",
        )
    for pattern in preferred:
        value = _last_mrcc_value(text, pattern)
        if value is not None:
            return value
    values = [
        float(match.group(1).replace("D", "E").replace("d", "e"))
        for match in MRCC_ENERGY_RE.finditer(text)
    ]
    return values[-1] if values else None


def _parse_mrcc_gradient(lines: list[str]) -> tuple[np.ndarray | None, str]:
    starts = [
        idx
        for idx, line in enumerate(lines)
        if "GRADIENT" in line.upper() and ("CARTESIAN" in line.upper() or "MOLECULAR" in line.upper())
    ]
    for start in reversed(starts):
        values: list[float] = []
        idx = start + 1
        while idx < len(lines):
            stripped = lines[idx].strip()
            if not stripped:
                if values:
                    break
                idx += 1
                continue
            if stripped.startswith("-"):
                idx += 1
                continue
            parts = stripped.replace(":", " ").split()
            floats = [_float_or_none(token) for token in parts]
            row_values = [value for value in floats if value is not None]
            if len(row_values) >= 3:
                values.extend(row_values[-3:])
            elif values:
                break
            idx += 1
        if values:
            frame = (
                "input_orientation"
                if "ORIGINAL ORIENTATION" in lines[start].upper()
                else "standard_orientation"
            )
            return np.asarray(values, dtype=float), frame
    return None, "unknown"


def _parse_mrcc_binary_gradient(path: Path) -> np.ndarray | None:
    """Read MRCC's Fortran-unformatted GRAD artifact when it is available.

    GNU and Intel-family Fortran builds commonly use either four- or eight-byte
    sequential-record markers, and installations may be little- or big-endian.
    Trying those format variants keeps the adapter independent of compiler and
    operating system.  MRCC stores Cartesian triples in standard orientation.
    """

    try:
        data = path.read_bytes()
    except OSError:
        return None
    if not data:
        return None

    for byte_order in ("<", ">"):
        for marker_code in ("i", "q"):
            marker_size = struct.calcsize(marker_code)
            offset = 0
            values: list[float] = []
            valid = True
            while offset < len(data):
                if offset + marker_size > len(data):
                    valid = False
                    break
                record_size = struct.unpack_from(
                    f"{byte_order}{marker_code}", data, offset
                )[0]
                offset += marker_size
                if (
                    record_size <= 0
                    or record_size % 8
                    or offset + record_size + marker_size > len(data)
                ):
                    valid = False
                    break
                record = data[offset : offset + record_size]
                offset += record_size
                trailing_size = struct.unpack_from(
                    f"{byte_order}{marker_code}", data, offset
                )[0]
                offset += marker_size
                if trailing_size != record_size:
                    valid = False
                    break
                values.extend(
                    struct.unpack(f"{byte_order}{record_size // 8}d", record)
                )
            if valid and offset == len(data) and values and len(values) % 3 == 0:
                gradient = np.asarray(values, dtype=float)
                if np.all(np.isfinite(gradient)):
                    return gradient
    return None
