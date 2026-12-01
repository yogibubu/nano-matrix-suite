from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import numpy as np

from matrix_chem import (
    BOHR_TO_ANGSTROM,
    MolecularGeometry,
    atomic_mass,
    expected_vibrational_mode_count,
    is_linear_geometry,
    read_xyz,
    write_xyz,
)
from matrix_chem.geometry_io import GeometryParseError
from matrix_chem.topology.elements import atomic_number


XTB_OUTPUT_FORMAT = "xtb_output"
_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?"
_ENERGY_RE = re.compile(rf"\bTOTAL\s+ENERGY\s+({_FLOAT})\s+Eh\b", re.I)
_GRADIENT_NORM_RE = re.compile(rf"\bGRADIENT\s+NORM\s+({_FLOAT})\s+Eh", re.I)
_GAP_RE = re.compile(rf"\bHOMO-LUMO\s+GAP\s+({_FLOAT})\s+eV", re.I)
_CHARGE_RE = re.compile(r"\bnet\s+charge\s+([-+]?\d+)\b", re.I)
_UNPAIRED_RE = re.compile(r"\bunpaired\s+electrons\s+(\d+)\b", re.I)
_VERSION_RE = re.compile(r"\bxtb\s+version\s+([^\s]+)", re.I)
_HAMILTONIAN_RE = re.compile(r"\bHamiltonian\s+((?:GFN|IPEA)[^\s:]*)", re.I)
_PROGRAM_CALL_RE = re.compile(
    r"program\s+call\s*:\s*(?:\S+/)?xtb\s+(.+)",
    re.I,
)
_XYZ_VERSION_RE = re.compile(r"\bxtb\s*:\s*([^\s]+)", re.I)
_OPTIMIZATION_ITERATIONS_RE = re.compile(
    r"GEOMETRY\s+OPTIMIZATION\s+CONVERGED\s+AFTER\s+(\d+)\s+ITERATIONS",
    re.I,
)


@dataclass(frozen=True)
class XTBOutputSummary:
    path: Path
    geometry: MolecularGeometry
    charge: int
    multiplicity: int
    final_energy_hartree: float | None
    gradient_norm_hartree_per_bohr: float | None
    homo_lumo_gap_ev: float | None
    optimization_steps: int | None
    normal_termination: bool


@dataclass(frozen=True)
class XTBPointResult:
    path: Path
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray | None
    normal_termination: bool
    hessian_hartree_per_bohr2: np.ndarray | None = None


def write_xtb_point_input(
    output: Path | str,
    atoms: tuple[str, ...] | list[str],
    coordinates_angstrom,
    *,
    charge: int = 0,
    multiplicity: int = 1,
) -> Path:
    """Write the XYZ geometry used by an xTB energy/gradient point job."""

    target = write_xyz(
        Path(output),
        atoms,
        coordinates_angstrom,
        comment=f"MATRIX xTB point charge={int(charge)} multiplicity={int(multiplicity)}",
    )
    return target


def summarize_xtb_output(
    path: Path | str,
    *,
    geometry: Path | str | None = None,
) -> XTBOutputSummary:
    target = Path(path)
    text = target.read_text(encoding="utf-8", errors="replace")
    geometry_path = _resolve_geometry_path(target, geometry)
    parsed_geometry = read_xyz(geometry_path)
    charge = _last_int(_CHARGE_RE, text, default=0)
    unpaired = _last_int(
        _UNPAIRED_RE,
        text,
        default=max(0, int(parsed_geometry.multiplicity or 1) - 1),
    )
    parsed_geometry = MolecularGeometry(
        atoms=parsed_geometry.atoms,
        coordinates_angstrom=parsed_geometry.coordinates_angstrom,
        comment=parsed_geometry.comment,
        source_format=XTB_OUTPUT_FORMAT,
        source_path=target,
        charge=charge,
        multiplicity=unpaired + 1,
        metadata={"geometry_path": str(geometry_path)},
    )
    return XTBOutputSummary(
        path=target,
        geometry=parsed_geometry,
        charge=charge,
        multiplicity=unpaired + 1,
        final_energy_hartree=_last_float(_ENERGY_RE, text),
        gradient_norm_hartree_per_bohr=_last_float(_GRADIENT_NORM_RE, text),
        homo_lumo_gap_ev=_last_float(_GAP_RE, text),
        optimization_steps=_last_optional_int(_OPTIMIZATION_ITERATIONS_RE, text),
        normal_termination="normal termination of xtb" in text.lower(),
    )


def read_xtb_output_geometry(
    path: Path | str,
    *,
    geometry: Path | str | None = None,
) -> MolecularGeometry:
    return summarize_xtb_output(path, geometry=geometry).geometry


def read_xtb_point_result(
    output: Path | str,
    *,
    gradient: Path | str | None = None,
    geometry: Path | str | None = None,
    require_gradient: bool = True,
) -> XTBPointResult:
    target = Path(output)
    summary = summarize_xtb_output(target, geometry=geometry)
    if summary.final_energy_hartree is None:
        raise GeometryParseError(f"xTB output contains no total energy: {target}")
    gradient_path = Path(gradient) if gradient is not None else target.parent / "gradient"
    gradient_values = (
        _parse_xtb_gradient(gradient_path, natoms=summary.geometry.natoms).reshape(-1)
        if require_gradient or gradient_path.is_file()
        else None
    )
    return XTBPointResult(
        path=target,
        energy_hartree=summary.final_energy_hartree,
        gradient_hartree_per_bohr=gradient_values,
        normal_termination=summary.normal_termination,
    )


def hessian_input_from_xtb_files(
    hessian: Path | str,
    *,
    geometry: Path | str | None = None,
    spectrum: Path | str | None = None,
    output: Path | str | None = None,
    method: str | None = None,
    version: str | None = None,
):
    """Read an xTB Cartesian Hessian bundle in native atomic units.

    The native ``hessian`` file contains only the square Cartesian matrix, so
    an XYZ geometry is required to define its dimension, atom order and masses.
    Explicit companion paths are preferred; otherwise the standard files xTB
    writes beside ``hessian`` are resolved deterministically.
    """

    from matrix_qm import HessianInput

    hessian_path = Path(hessian)
    if hessian_path.is_dir():
        hessian_path = hessian_path / "hessian"
    if not hessian_path.is_file():
        raise GeometryParseError(f"xTB Hessian file not found: {hessian_path}")

    geometry_path = _resolve_xtb_hessian_geometry(hessian_path, geometry)
    parsed_geometry = read_xyz(geometry_path)
    atomic_numbers = tuple(_required_atomic_number(atom) for atom in parsed_geometry.atoms)
    size = 3 * parsed_geometry.natoms
    matrix = _parse_xtb_hessian(hessian_path, size=size)

    spectrum_path = _resolve_required_companion(hessian_path, spectrum, "vibspectrum")
    frequencies = _parse_xtb_vibrational_spectrum(spectrum_path)
    coordinates = np.asarray(parsed_geometry.coordinates_angstrom, dtype=float)
    expected_modes = expected_vibrational_mode_count(coordinates)
    if frequencies.size != expected_modes:
        linearity = "linear" if is_linear_geometry(coordinates) else "nonlinear"
        raise GeometryParseError(
            f"xTB vibspectrum contains {frequencies.size} vibrational modes; expected "
            f"{expected_modes} (3N-{'5' if linearity == 'linear' else '6'}) for this "
            f"{linearity} {parsed_geometry.natoms}-atom geometry: {spectrum_path}"
        )
    output_path = _resolve_optional_companion(hessian_path, output, "xtb.out")
    output_text = (
        output_path.read_text(encoding="utf-8", errors="replace")
        if output_path is not None
        else ""
    )
    resolved_version = str(version or _last_match(_VERSION_RE, output_text) or "").strip()
    if not resolved_version:
        resolved_version = str(_last_match(_XYZ_VERSION_RE, parsed_geometry.comment) or "").strip()
    resolved_method = str(method or _last_match(_HAMILTONIAN_RE, output_text) or "").strip()
    if not resolved_method:
        program_call = _last_match(_PROGRAM_CALL_RE, output_text)
        if program_call and re.search(r"(?:^|\s)--gfnff(?:\s|$)", program_call, re.I):
            resolved_method = "GFN-FF"
        elif program_call:
            gfn_match = re.search(r"(?:^|\s)--gfn\s*([012])(?:\s|$)", program_call, re.I)
            if gfn_match:
                resolved_method = f"GFN{gfn_match.group(1)}-xTB"
    if not resolved_version or not resolved_method:
        missing = [
            label
            for label, value in (("xTB version", resolved_version), ("GFN method", resolved_method))
            if not value
        ]
        raise GeometryParseError(
            "xTB Hessian provenance is incomplete (missing "
            + ", ".join(missing)
            + "); provide the xTB output or explicit version/method"
        )
    linear = is_linear_geometry(coordinates)
    data = HessianInput(
        atomic_numbers=np.asarray(atomic_numbers, dtype=int),
        cartesian_coordinates_bohr=(
            np.asarray(parsed_geometry.coordinates_angstrom, dtype=float) / BOHR_TO_ANGSTROM
        ),
        masses_amu=np.asarray([atomic_mass(value) for value in atomic_numbers], dtype=float),
        cartesian_hessian=matrix,
        harmonic_frequencies_cm=frequencies,
        source="xtb-native-hessian",
        provenance={
            "PROGRAM": "xTB",
            "PROGRAM_VERSION": resolved_version,
            "METHOD": resolved_method,
            "HESSIAN_SHA256": _sha256(hessian_path),
            "GEOMETRY_SHA256": _sha256(geometry_path),
            "FREQUENCIES_SHA256": _sha256(spectrum_path),
            "EXPECTED_MODE_COUNT": str(expected_modes),
            "LINEAR": str(linear).lower(),
        },
    )
    data.validate()
    return data


def _resolve_geometry_path(output: Path, explicit: Path | str | None) -> Path:
    if explicit is not None:
        candidate = Path(explicit)
        if not candidate.is_absolute():
            candidate = output.parent / candidate
        if candidate.is_file():
            return candidate
        raise GeometryParseError(f"xTB geometry file not found: {candidate}")
    candidates = (
        output.parent / "xtbopt.xyz",
        output.parent / "xtblast.xyz",
        output.with_suffix(".xyz"),
        output.parent / "xtb.xyz",
        output.parent / "input.xyz",
        output.parent / "molecule.xyz",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise GeometryParseError(
        f"xTB output has no companion geometry; checked {', '.join(item.name for item in candidates)}"
    )


def _resolve_xtb_hessian_geometry(hessian: Path, explicit: Path | str | None) -> Path:
    if explicit is not None:
        candidate = _companion_path(hessian, explicit)
        if candidate.is_file():
            return candidate
        raise GeometryParseError(f"xTB Hessian geometry file not found: {candidate}")
    candidates = (
        hessian.parent / "xtbopt.xyz",
        hessian.parent / "xtblast.xyz",
        hessian.parent / "xtb.xyz",
        hessian.parent / "input.xyz",
        hessian.parent / "molecule.xyz",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise GeometryParseError(
        "xTB Hessian needs a companion XYZ geometry; checked "
        + ", ".join(item.name for item in candidates)
    )


def _resolve_optional_companion(
    hessian: Path,
    explicit: Path | str | None,
    default_name: str,
) -> Path | None:
    if explicit is not None:
        candidate = _companion_path(hessian, explicit)
        if candidate.is_file():
            return candidate
        raise GeometryParseError(f"xTB companion file not found: {candidate}")
    candidate = hessian.parent / default_name
    return candidate if candidate.is_file() else None


def _resolve_required_companion(
    hessian: Path,
    explicit: Path | str | None,
    default_name: str,
) -> Path:
    candidate = _resolve_optional_companion(hessian, explicit, default_name)
    if candidate is None:
        raise GeometryParseError(
            f"xTB Hessian needs companion {default_name} for validated frequencies: "
            f"{hessian.parent / default_name}"
        )
    return candidate


def _companion_path(hessian: Path, companion: Path | str) -> Path:
    candidate = Path(companion)
    return candidate if candidate.is_absolute() else hessian.parent / candidate


def _parse_xtb_hessian(path: Path, *, size: int) -> np.ndarray:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    marker = next((idx for idx, line in enumerate(lines) if line.strip().lower() == "$hessian"), None)
    if marker is None:
        raise GeometryParseError(f"xTB Hessian is missing the $hessian marker: {path}")
    values: list[float] = []
    number_pattern = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[EeDd][-+]?\d+)?")
    for raw in lines[marker + 1 :]:
        if raw.strip().startswith("$"):
            break
        values.extend(
            float(token.replace("D", "E").replace("d", "e"))
            for token in number_pattern.findall(raw)
        )
    expected = size * size
    if len(values) != expected:
        raise GeometryParseError(
            f"xTB Hessian has {len(values)} values; expected {expected} for a {size}x{size} matrix"
        )
    matrix = np.asarray(values, dtype=float).reshape(size, size)
    if not np.all(np.isfinite(matrix)):
        raise GeometryParseError(f"xTB Hessian contains non-finite values: {path}")
    if not np.allclose(matrix, matrix.T, rtol=1.0e-8, atol=1.0e-10):
        error = float(np.max(np.abs(matrix - matrix.T)))
        raise GeometryParseError(
            f"xTB Hessian is not symmetric (maximum mismatch {error:.3e}): {path}"
        )
    return (matrix + matrix.T) * 0.5


def _parse_xtb_vibrational_spectrum(path: Path) -> np.ndarray:
    frequencies: list[float] = []
    active = False
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw.strip()
        if stripped.lower() == "$vibrational spectrum":
            active = True
            continue
        if not active or not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("$"):
            break
        parts = stripped.split()
        try:
            int(parts[0])
        except (IndexError, ValueError):
            continue
        numeric = []
        for token in parts[1:]:
            try:
                numeric.append(float(token.replace("D", "E").replace("d", "e")))
            except ValueError:
                continue
        if numeric and abs(numeric[0]) > 1.0e-8:
            frequencies.append(numeric[0])
    return np.asarray(frequencies, dtype=float)


def _required_atomic_number(symbol: str) -> int:
    value = atomic_number(symbol)
    if value is None:
        raise GeometryParseError(f"unknown atom symbol in xTB Hessian geometry: {symbol}")
    return int(value)


def _parse_xtb_gradient(path: Path, *, natoms: int) -> np.ndarray:
    if not path.is_file():
        raise GeometryParseError(f"xTB gradient file not found: {path}")
    triples: list[list[float]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.split()
        if len(parts) != 3:
            continue
        try:
            triples.append([float(token.replace("D", "E").replace("d", "e")) for token in parts])
        except ValueError:
            continue
    if len(triples) < natoms:
        raise GeometryParseError(
            f"xTB gradient contains {len(triples)} Cartesian rows for {natoms} atoms"
        )
    return np.asarray(triples[-natoms:], dtype=float)


def _last_float(pattern: re.Pattern[str], text: str) -> float | None:
    matches = pattern.findall(text)
    if not matches:
        return None
    return float(str(matches[-1]).replace("D", "E").replace("d", "e"))


def _last_int(pattern: re.Pattern[str], text: str, *, default: int) -> int:
    matches = pattern.findall(text)
    return int(matches[-1]) if matches else int(default)


def _last_optional_int(pattern: re.Pattern[str], text: str) -> int | None:
    matches = pattern.findall(text)
    return int(matches[-1]) if matches else None


def _last_match(pattern: re.Pattern[str], text: str) -> str | None:
    matches = pattern.findall(text)
    return str(matches[-1]) if matches else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
