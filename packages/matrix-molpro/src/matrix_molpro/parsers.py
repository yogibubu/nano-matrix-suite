from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from matrix_chem import MolecularGeometry, atomic_mass
from matrix_chem.geometry_io import GeometryParseError, normalize_atom_symbol
from matrix_chem.topology.elements import atomic_number


MOLPRO_OUTPUT_FORMAT = "molpro_output"
BOHR_TO_ANGSTROM = 0.52917721092
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM
MOLPRO_ENERGY_RE = re.compile(
    r"(?:SETTING\s+\w+\s*=|\bENERGY\s*=|\bTOTAL\s+ENERGY\s*)\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)",
    re.I,
)


@dataclass(frozen=True)
class MolproOutputSummary:
    path: Path
    geometry: MolecularGeometry
    charge: int
    multiplicity: int
    atomic_coordinate_blocks: int
    frequencies_cm: tuple[float, ...] = ()
    cartesian_hessian: np.ndarray | None = None


@dataclass(frozen=True)
class MolproQuadrupolePromotion:
    xyzin: Path
    output_path: Path
    wrote_properties: bool
    property_count: int


@dataclass(frozen=True)
class MolproMoldenPromotion:
    xyzin: Path
    output_path: Path
    molden_path: Path
    wrote_orbitals: bool


@dataclass(frozen=True)
class MolproPointResult:
    """Single-point energy and Cartesian gradient parsed from Molpro output."""

    path: Path
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray | None
    normal_termination: bool


def _scope_molpro_element_basis(lines: list[str], atoms: tuple[str, ...] | list[str]) -> list[str]:
    """Keep the original shell data for the elements used by this geometry."""
    start = 0
    while start < len(lines):
        prefix = lines[start].partition("!")[0].strip().casefold()
        if prefix not in {"", "spherical", "cartesian"}:
            break
        start += 1
    if start == len(lines) or not re.fullmatch(r"basis\s*=\s*\{", lines[start].strip(), re.I):
        return lines
    if lines[-1].strip() != "}":
        return lines
    present = {atom.strip().casefold() for atom in atoms}
    covered: set[str] = set()
    scoped = lines[: start + 1]
    current: str | None = None
    for line in lines[start + 1 : -1]:
        card = line.partition("!")[0].strip()
        if not card:
            continue
        shell = re.fullmatch(r"[spdfghiklmno]\s*,\s*([a-z]{1,2})\s*,\s*.+", card, re.I)
        if shell:
            current = shell.group(1).casefold()
            covered.add(current)
        elif current is None or not re.fullmatch(r"c\s*,\s*\d+\.\d+\s*,\s*.+", card, re.I):
            # Preserve custom/multi-set cards and anything with syntax we
            # cannot safely identify as a literal element basis.
            return lines
        if current in present:
            scoped.append(line)
    if not present or not present.issubset(covered):
        return lines
    return [*scoped, lines[-1]]


def write_molpro_point_input(
    output: Path | str,
    atoms: tuple[str, ...] | list[str],
    coordinates_angstrom,
    *,
    method: str = "hf",
    basis: str = "sto-3g",
    charge: int = 0,
    multiplicity: int = 1,
    memory: str = "200,m",
    gradient: bool = True,
    basis_definition: Path | str | None = None,
    restart_artifact: Path | str | None = None,
    save_artifact: Path | str | None = None,
) -> Path:
    """Write a Molpro energy or Cartesian-force input for LINK point scans."""

    coords = np.asarray(coordinates_angstrom, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise GeometryParseError("Molpro point coordinates must have shape natoms x 3")
    if len(atoms) != coords.shape[0]:
        raise GeometryParseError("Molpro atom count does not match coordinate array")
    spin = max(0, int(multiplicity) - 1)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    normalized_method = str(method).strip().casefold()
    normalized_base_method = normalized_method.split(",", 1)[0].strip()
    density_based_correction = normalized_method == "df-bascorr(pbec)"
    delta_ccsdt_hf = normalized_method == "delta-ccsd(t)-hf"
    delta_pno_ccsdt_hf = normalized_base_method == "delta-pno-lccsd(t)-hf"
    delta_pno_ccsdt_mp2 = normalized_base_method == "delta-pno-lccsd(t)-mp2"
    pno_options = tuple(
        token.strip()
        for token in normalized_method.split(",")[1:]
        if token.strip()
    ) if (delta_pno_ccsdt_hf or delta_pno_ccsdt_mp2) else ()
    unsupported_pno_options = tuple(
        option for option in pno_options if option not in {"domopt=tight"}
    )
    if unsupported_pno_options:
        raise ValueError(
            f"unsupported frozen Molpro PNO option(s): {unsupported_pno_options}"
        )
    pno_ccsdt_command = "pno-lccsd(t)" + (
        "," + ",".join(pno_options) if pno_options else ""
    )
    if density_based_correction and gradient:
        raise ValueError("Molpro DF-BASCORR(PBEC) is an energy-only LINK term")
    lines = [
        (
            "***,MATRIX LINK DELTA-CCSD(T)-HF point"
            if delta_ccsdt_hf
            else "***,MATRIX LINK DELTA-PNO-LCCSD(T)-HF point"
            if delta_pno_ccsdt_hf
            else "***,MATRIX LINK DELTA-PNO-LCCSD(T)-MP2 point"
            if delta_pno_ccsdt_mp2
            else "***,MATRIX LINK point"
        ),
        f"memory,{memory}",
    ]
    if restart_artifact is not None:
        lines.extend([
            f"file,2,{Path(restart_artifact)}",
            "start,2100.2",
        ])
    elif save_artifact is not None:
        lines.append(f"file,2,{Path(save_artifact)}")
    if density_based_correction:
        lines.append("symmetry,nosym")
    lines.extend(["angstrom", "geometry={"])
    for atom, xyz in zip(atoms, coords, strict=True):
        # Twelve decimal places are far below any chemically relevant
        # Cartesian tolerance while suppressing last-bit coordinate jitter.
        # Molpro's PNO domain construction can otherwise select different
        # domains for geometries that differ only at machine precision.
        lines.append(
            f"{atom:<3s} {float(xyz[0]): .12f} {float(xyz[1]): .12f} {float(xyz[2]): .12f}"
        )
    lines.extend(["}", f"charge={int(charge)}", f"spin={spin}"])
    basis_key = str(basis).strip().casefold()
    native_cardinal = {
        "cc-pv(d+d)z": ("cc-pVDZ", "cc-pV(D+d)Z", "cc-pVDZ"),
        "cc-pv(t+d)z": ("cc-pVTZ", "cc-pV(T+d)Z", "cc-pVTZ"),
    }.get(basis_key)
    native_standard_fit = (
        basis_definition is not None
        and native_cardinal is not None
        and (delta_pno_ccsdt_hf or delta_pno_ccsdt_mp2 or density_based_correction)
    )
    if native_standard_fit:
        default_basis, third_row_basis, fit_prefix = native_cardinal
        present = tuple(dict.fromkeys(str(atom).strip() for atom in atoms))
        lines.extend(["basis={", f"default={default_basis}"])
        lines.extend(
            f"{element}={third_row_basis}"
            for element in present
            if 11 <= atomic_number(element) <= 18
        )
        if density_based_correction:
            lines.extend(
                [
                    "set,df",
                    f"default={fit_prefix}/mp2fit",
                    "set,jk",
                    f"default={fit_prefix}/jkfit",
                ]
            )
        lines.append("}")
    elif basis_definition is None:
        basis_parts = [str(basis)]
        present = {str(atom).strip().casefold() for atom in atoms}
        if str(basis).strip().casefold() == "cc-pwcvtz":
            if "h" in present:
                basis_parts.append("H=cc-pVTZ")
            if "he" in present:
                basis_parts.append("He=cc-pVTZ")
        lines.append("basis=" + ",".join(basis_parts))
    else:
        definition_path = Path(basis_definition).expanduser().resolve()
        if not definition_path.is_file():
            raise FileNotFoundError(
                f"Molpro orbital basis artifact does not exist: {definition_path}"
            )
        definition_lines = definition_path.read_text(encoding="utf-8").strip().splitlines()
        # Molpro 2027.1 can exhaust BINPUT's data limit while reading a full
        # element library. The protocol still verifies and keeps the original
        # artifact; the point deck needs only the shells of its own elements.
        definition_lines = _scope_molpro_element_basis(definition_lines, atoms)
        standard_f12_cardinal = {
            "cc-pv(d+d)z": ("cc-pVDZ", "vdz-f12/cabs", "avdz"),
            "cc-pv(t+d)z": ("cc-pVTZ", "vtz-f12/cabs", "avtz"),
        }.get(basis_key)
        if "f12" in normalized_method and standard_f12_cardinal is not None:
            fit_prefix, cabs_basis, pno_ri_basis = standard_f12_cardinal
            closing = max(
                index for index, line in enumerate(definition_lines) if line.strip() == "}"
            )
            additions = [
                "! F12 fitting/CABS sets for the standard orbital basis.",
                "set,df",
                f"default={fit_prefix}/mp2fit",
                "set,jk",
                f"default={fit_prefix}/jkfit",
                "set,ri",
                f"default={cabs_basis}",
                "set,pnori,context=jkfit",
                f"default={pno_ri_basis}",
            ]
            definition_lines[closing:closing] = additions
        elif "f12" in normalized_method and basis_key == "cc-pvdz-f12":
            # The BSE cc-pVDZ-F12 orbital card does not carry Molpro's
            # auxiliary JK/MP2 and PNO-RI defaults.  Supply the standard
            # cc-pVDZ-F12 companion sets explicitly so PNO-F12 can start.
            closing = max(
                index for index, line in enumerate(definition_lines) if line.strip() == "}"
            )
            additions = [
                "! F12 fitting/CABS sets for cc-pVDZ-F12.",
                "set,df",
                "default=cc-pVDZ/mp2fit",
                "set,jk",
                "default=cc-pVDZ/jkfit",
                "set,ri",
                "default=vdz-f12/cabs",
                "set,pnori,context=jkfit",
                "default=avdz",
            ]
            definition_lines[closing:closing] = additions
        lines.extend(definition_lines)

    if density_based_correction:
        frozen_core_orbitals = sum(
            _default_frozen_core_orbitals(atomic_number(atom)) for atom in atoms
        )
        lines.extend(
            [
                "df-hf,basis=jk",
                "{cfit,basis=df}",
                f"{{df-bascorr,core={frozen_core_orbitals},cfun=PBEC}}",
                "energy=ecmd",
            ]
        )
    elif "f12" in normalized_method and basis_definition is not None:
        pno = "pno-" in normalized_method
        # The frozen may-cc-pVTZ protocol uses AVTZ auxiliary sets throughout,
        # even though the orbital basis itself is a trimmed custom basis.
        ri_basis = (
            "pnori"
            if pno
            else "ri"
            if basis_key in {"cc-pv(d+d)z", "cc-pv(t+d)z"}
            else "jk"
        )
        lines.append(
            f"explicit,ri_basis={ri_basis},df_basis=df,df_basis_exch=jk"
        )
        lines.append("df-hf,basis=jk" if pno else "hf")
    elif delta_pno_ccsdt_hf:
        lines.extend(
            [
                "df-hf",
                "ehf_dz=energy",
                "{" + pno_ccsdt_command + "}",
                "epno_dz=energy",
                "edelta_pno_dz=epno_dz-ehf_dz",
                "show,edelta_pno_dz",
            ]
        )
    elif delta_pno_ccsdt_mp2:
        lines.extend(
            [
                "df-hf",
                "{" + pno_ccsdt_command + "}",
                "epno_tz=energy",
                "show,epno_tz",
            ]
        )
    elif not normalized_method.startswith(("hf", "rhf", "uhf")):
        lines.append("hf")
    if delta_ccsdt_hf:
        lines.append("ehf_dz=energy")
        if gradient:
            lines.append("forces;varsav")
        cc_card = "{CCSD(T)}"
        if save_artifact is not None:
            cc_card = "{CCSD(T),save=4000.2}"
        if restart_artifact is not None:
            cc_card = "{CCSD(T),start=4000.2,save=4000.2}"
        lines.extend([cc_card, "ecc_dz=energy"])
        if gradient:
            lines.append("forces;varsav")
        lines.extend(["edelta_dz=ecc_dz-ehf_dz", "show,edelta_dz"])
    elif not density_based_correction and not delta_pno_ccsdt_hf and not delta_pno_ccsdt_mp2:
        method_card = f"{{{method}}}"
        if "ccsd" in normalized_method and "pno-" not in normalized_method:
            options = []
            if restart_artifact is not None:
                options.append("start=4000.2")
            if save_artifact is not None:
                options.append("save=4000.2")
            if options:
                method_card = f"{{{method},{','.join(options)}}}"
        lines.append(method_card)
    if (
        gradient
        and not density_based_correction
        and not delta_ccsdt_hf
        and not delta_pno_ccsdt_hf
        and not delta_pno_ccsdt_mp2
    ):
        lines.append("forces")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _default_frozen_core_orbitals(atomic_number_value: int) -> int:
    """Return the conventional H--Ar frozen-core orbital count for one atom."""

    z = int(atomic_number_value)
    if z <= 2:
        return 0
    if z <= 10:
        return 1
    if z <= 18:
        return 5
    raise ValueError("the frozen DF-BASCORR(PBEC) protocol is limited to H-Ar")


def read_molpro_point_result(
    path: Path | str,
    *,
    require_gradient: bool = True,
) -> MolproPointResult:
    """Read the final energy and Cartesian gradient from a Molpro force output."""

    target = Path(path)
    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    energy = _parse_molpro_point_energy(text)
    gradient = _parse_molpro_gradient(lines)
    if energy is None:
        raise GeometryParseError(f"Molpro output contains no parseable point energy: {target}")
    if gradient is None and require_gradient:
        raise GeometryParseError(f"Molpro output contains no Cartesian gradient: {target}")
    normal = "MOLPRO CALCULATION TERMINATED" in text.upper() or "VARIABLE MEMORY RELEASED" in text.upper()
    return MolproPointResult(
        path=target,
        energy_hartree=float(energy),
        gradient_hartree_per_bohr=(
            None if gradient is None else np.asarray(gradient, dtype=float).reshape(-1)
        ),
        normal_termination=normal,
    )


def summarize_molpro_output(path: Path | str) -> MolproOutputSummary:
    target = Path(path)
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    atoms, coords = _parse_atomic_coordinates(lines)
    charge, multiplicity = _parse_charge_multiplicity(lines)
    geometry = MolecularGeometry(
        atoms=tuple(atoms),
        coordinates_angstrom=np.asarray(coords, dtype=float) * BOHR_TO_ANGSTROM,
        comment=target.name,
        source_format=MOLPRO_OUTPUT_FORMAT,
        source_path=target,
        charge=charge,
        multiplicity=multiplicity,
        metadata={"coordinate_block": "ATOMIC COORDINATES"},
    )
    return MolproOutputSummary(
        path=target,
        geometry=geometry,
        charge=charge,
        multiplicity=multiplicity,
        atomic_coordinate_blocks=sum(1 for line in lines if "ATOMIC COORDINATES" in line.upper()),
        frequencies_cm=tuple(_parse_molpro_frequencies(lines)),
        cartesian_hessian=_parse_molpro_force_constants(lines, size=3 * len(atoms)),
    )


def read_molpro_output_geometry(path: Path | str) -> MolecularGeometry:
    return summarize_molpro_output(path).geometry


def hessian_input_from_molpro_output(path: Path | str):
    from matrix_qm import HessianInput

    summary = summarize_molpro_output(path)
    if summary.cartesian_hessian is None:
        raise GeometryParseError("Molpro output contains no readable Cartesian force constants")
    numbers = np.asarray([atomic_number(atom) for atom in summary.geometry.atoms], dtype=int)
    masses = np.asarray([atomic_mass(int(number)) for number in numbers], dtype=float)
    data = HessianInput(
        atomic_numbers=numbers,
        cartesian_coordinates_bohr=np.asarray(summary.geometry.coordinates_angstrom, dtype=float)
        / 0.52917721092,
        masses_amu=masses,
        cartesian_hessian=np.asarray(summary.cartesian_hessian, dtype=float),
        harmonic_frequencies_cm=np.asarray(summary.frequencies_cm, dtype=float),
        source="molpro-output",
    )
    data.validate()
    return data


def promote_molpro_output_to_xyzin(
    source: Path | str,
    xyzin: Path | str,
    *,
    symmetry_distance: float = 1.0e-3,
    symmetry_inertia: float = 1.0e-3,
    max_rotation_order: int = 6,
):
    from matrix_chem import SymmetryThresholds, preprocess_to_enriched_xyz

    return preprocess_to_enriched_xyz(
        Path(source),
        Path(xyzin),
        source_kind="molpro",
        symmetry_thresholds=SymmetryThresholds(
            distance_angstrom=symmetry_distance,
            inertia_relative=symmetry_inertia,
            max_rotation_order=max_rotation_order,
        ),
    )


def promote_molpro_molden_to_xyzin(
    output: Path | str,
    xyzin: Path | str,
    *,
    molden: Path | str | None = None,
) -> MolproMoldenPromotion:
    """Register a Molden orbital file produced by a Molpro calculation."""
    from matrix_qm import merge_orbitals_section, orbital_file_record_from_path

    source = Path(output)
    target = Path(xyzin)
    molden_path = Path(molden) if molden is not None else _infer_molpro_molden_path(source)
    if not molden_path.is_file():
        raise FileNotFoundError(
            "Molpro Molden file not found. Add a Molpro Molden output directive "
            "to the job and pass --molden, or place the file next to the output."
        )
    merge_orbitals_section(
        target,
        (
            orbital_file_record_from_path(
                molden_path,
                role="orbitals",
                label=molden_path.stem,
                source="molpro-molden",
            ),
        ),
    )
    return MolproMoldenPromotion(
        xyzin=target,
        output_path=source,
        molden_path=molden_path,
        wrote_orbitals=True,
    )


def parse_molpro_quadrupole_properties(
    path: Path | str,
    *,
    atom: int | None = None,
    isotope: str = "",
) -> tuple:
    from matrix_qm import infer_unique_quadrupolar_atom, quadrupole_property_records_from_efg

    target = Path(path)
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    method, relaxation, components = _parse_last_efg_components(lines)
    if not components:
        return ()
    input_atoms = _parse_input_geometry_atoms(lines)
    try:
        atoms, _ = _parse_atomic_coordinates(lines)
    except GeometryParseError:
        atoms = input_atoms
    selected_atom = atom
    selected_number = None
    if selected_atom is not None:
        atom_source = input_atoms if input_atoms and selected_atom <= len(input_atoms) else atoms
        if selected_atom < 1 or selected_atom > len(atom_source):
            raise ValueError(f"Molpro quadrupole atom index out of range: {selected_atom}")
        from matrix_chem.topology.elements import atomic_number

        selected_number = atomic_number(atom_source[selected_atom - 1])
    else:
        inferred = infer_unique_quadrupolar_atom(tuple(atoms))
        if inferred is None and input_atoms:
            inferred = infer_unique_quadrupolar_atom(tuple(input_atoms))
        if inferred is not None:
            selected_atom, selected_number = inferred
    if selected_number is None:
        if not isotope:
            raise ValueError(
                "Molpro EFG output does not identify the nucleus; provide --atom or --isotope"
            )
        from matrix_qm import parse_isotope_label

        selected_number, _, _ = parse_isotope_label(isotope)
    level = _parse_basis(lines)
    efg = (
        components.get("XX", 0.0),
        components.get("YY", 0.0),
        components.get("ZZ", 0.0),
        components.get("XY", 0.0),
        components.get("XZ", 0.0),
        components.get("YZ", 0.0),
    )
    return quadrupole_property_records_from_efg(
        atom=selected_atom,
        atomic_number_value=int(selected_number),
        efg_au=efg,
        program="Molpro",
        source=target,
        isotope=isotope,
        method=method,
        level=level,
        axes="MOLPRO_EFG:xx,yy,zz,xy,xz,yz",
        status="raw",
        comment=f"relaxation={relaxation}; nqcc_convention=Pickett",
        nqcc_sign=-1.0,
        nqcc_convention="Pickett/Molpro-EFG",
    )


def promote_molpro_quadrupole_properties_to_xyzin(
    output: Path | str,
    xyzin: Path | str,
    *,
    atom: int | None = None,
    isotope: str = "",
) -> MolproQuadrupolePromotion:
    from matrix_qm import merge_properties_section

    source = Path(output)
    target = Path(xyzin)
    records = parse_molpro_quadrupole_properties(source, atom=atom, isotope=isotope)
    if records:
        merge_properties_section(target, records)
    return MolproQuadrupolePromotion(
        xyzin=target,
        output_path=source,
        wrote_properties=bool(records),
        property_count=len(records),
    )


def _parse_atomic_coordinates(lines: list[str]) -> tuple[list[str], list[list[float]]]:
    indices = [idx for idx, line in enumerate(lines) if "ATOMIC COORDINATES" in line.upper()]
    if not indices:
        raise GeometryParseError("Molpro output contains no ATOMIC COORDINATES section")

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
        coords.append(xyz)
        idx += 1

    if not atoms:
        raise GeometryParseError("Molpro ATOMIC COORDINATES section contains no atoms")
    return atoms, coords


def _infer_molpro_molden_path(output: Path) -> Path:
    candidates = (
        output.with_suffix(".molden"),
        output.with_suffix(".molden.input"),
        output.with_suffix(".mol"),
        output.parent / f"{output.stem}.molden",
        output.parent / f"{output.stem}.molden.input",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def _parse_charge_multiplicity(lines: list[str]) -> tuple[int, int]:
    charge = 0
    multiplicity = 1
    charge_pattern = re.compile(r"\bCHARGE\b\s*(?:=|:)?\s*([-+]?\d+)", re.I)
    spin_pattern = re.compile(r"SPIN\s+QUANTUM\s+NUMBER\s*(?:=|:)?\s*([-+]?\d*\.?\d+)", re.I)
    mult_pattern = re.compile(r"\bMULTIPLICITY\b\s*(?:=|:)?\s*(\d+)", re.I)
    for line in lines:
        charge_match = charge_pattern.search(line)
        if charge_match is not None:
            charge = int(charge_match.group(1))
        mult_match = mult_pattern.search(line)
        if mult_match is not None:
            multiplicity = int(mult_match.group(1))
        spin_match = spin_pattern.search(line)
        if spin_match is not None:
            multiplicity = max(1, int(round(2.0 * float(spin_match.group(1)) + 1.0)))
    return charge, multiplicity


def _parse_molpro_frequencies(lines: list[str]) -> list[float]:
    starts = [idx for idx, line in enumerate(lines) if "VIBRATION" in line.upper() and "WAVENUMBER" in line.upper()]
    values: list[float] = []
    for start in starts:
        current: list[float] = []
        for raw in lines[start + 1 :]:
            text = raw.strip()
            if not text:
                if current:
                    break
                continue
            parts = text.split()
            if len(parts) < 2:
                if current:
                    break
                continue
            value = _float_or_none(parts[-1])
            if value is None:
                if current:
                    break
                continue
            current.append(float(value))
        if current:
            values = current
    return values


def _parse_molpro_force_constants(lines: list[str], *, size: int) -> np.ndarray | None:
    starts = [
        idx
        for idx, line in enumerate(lines)
        if "FORCE CONSTANTS" in line.upper() and "SECOND DERIVATIVES" in line.upper()
    ]
    for start in reversed(starts):
        matrix = _parse_labelled_lower_triangle(lines[start + 1 :], size=size)
        if matrix is not None:
            return matrix
    return None


def _parse_labelled_lower_triangle(lines: list[str], *, size: int) -> np.ndarray | None:
    matrix = np.zeros((size, size), dtype=float)
    labels: list[str] = []
    columns: list[int] = []
    filled: set[tuple[int, int]] = set()
    label_pattern = re.compile(r"^[A-Za-z]{1,2}[XYZ]\d+$")
    for raw in lines:
        text = raw.strip()
        if not text:
            continue
        parts = text.split()
        if parts and all(label_pattern.match(part) for part in parts):
            for part in parts:
                if part not in labels:
                    labels.append(part)
            columns = [labels.index(part) for part in parts]
            continue
        if not parts or not label_pattern.match(parts[0]):
            if filled and text.upper() == text and not _contains_float(text):
                break
            continue
        row_label = parts[0]
        if row_label not in labels:
            labels.append(row_label)
        row = labels.index(row_label)
        numeric = [value for token in parts[1:] if (value := _float_or_none(token)) is not None]
        if not numeric or not columns:
            continue
        for column, value in zip(columns, numeric):
            if row < size and column < size:
                matrix[row, column] = float(value)
                filled.add((row, column))
    if not filled:
        return None
    return matrix + matrix.T - np.diag(np.diag(matrix))


def _coordinate_candidate(line: str) -> bool:
    return _parse_coordinate_line(line) is not None


def _parse_coordinate_line(line: str) -> tuple[str, list[float]] | None:
    parts = line.split()
    if len(parts) < 4:
        return None
    atom_token = parts[1] if parts[0].isdigit() and len(parts) >= 5 else parts[0]
    try:
        atom = normalize_atom_symbol(atom_token)
    except GeometryParseError:
        return None
    numeric_values: list[float] = []
    for token in parts:
        value = _float_or_none(token)
        if value is not None:
            numeric_values.append(value)
    if len(numeric_values) < 3:
        return None
    return atom, [float(value) for value in numeric_values[-3:]]


def _parse_input_geometry_atoms(lines: list[str]) -> list[str]:
    starts = [idx for idx, line in enumerate(lines) if line.strip().lower().startswith("geometry={")]
    for start in reversed(starts):
        atoms: list[str] = []
        for raw in lines[start + 1 :]:
            text = raw.strip()
            if not text:
                continue
            if text.startswith("}"):
                break
            parts = text.split()
            if len(parts) == 1 and parts[0].isdigit():
                continue
            try:
                atoms.append(normalize_atom_symbol(parts[0]))
            except (GeometryParseError, IndexError):
                continue
        if atoms:
            return atoms
    return []


def _float_or_none(token: str) -> float | None:
    try:
        return float(token.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None


def _parse_molpro_point_energy(text: str) -> float | None:
    if "DELTA-PNO-LCCSD(T)-MP2" in text.upper():
        pno_mp2_values = re.findall(
            r"!PNO-LMP2\s+total energy\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)",
            text,
            flags=re.I,
        )
        pno_cc_values = re.findall(
            r"!PNO-LCCSD\(T\)\s+total energy\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)",
            text,
            flags=re.I,
        )
        if pno_mp2_values and pno_cc_values:
            pno_mp2 = float(pno_mp2_values[-1].replace("D", "E").replace("d", "e"))
            pno_cc = float(pno_cc_values[-1].replace("D", "E").replace("d", "e"))
            return pno_cc - pno_mp2
    if "DELTA-PNO-LCCSD(T)-HF" in text.upper():
        # Molpro's SHOW output for EDELTA_PNO_DZ is limited to eight decimal
        # places.  That precision is insufficient for finite-difference
        # gradients, where the rounding error is amplified by the small
        # displacement.  Prefer the full-precision component energies that
        # the PNO and reference programs print and form the difference here.
        pno_cc_values = re.findall(
            r"!PNO-LCCSD\(T\)\s+total energy\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)",
            text,
            flags=re.I,
        )
        hf_values = re.findall(
            r"!RHF\s+STATE\s+\S+\s+Energy\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)",
            text,
            flags=re.I,
        )
        if pno_cc_values and hf_values:
            pno_cc = float(pno_cc_values[-1].replace("D", "E").replace("d", "e"))
            hf = float(hf_values[-1].replace("D", "E").replace("d", "e"))
            return pno_cc - hf
        delta_values = re.findall(
            r"\bEDELTA_PNO_DZ\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)",
            text,
            flags=re.I,
        )
        if delta_values:
            return float(delta_values[-1].replace("D", "E").replace("d", "e"))
    if "DELTA-CCSD(T)-HF" in text.upper():
        delta_values = re.findall(
            r"\bEDELTA_DZ\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)",
            text,
            flags=re.I,
        )
        if delta_values:
            return float(delta_values[-1].replace("D", "E").replace("d", "e"))
    values = [
        float(match.group(1).replace("D", "E").replace("d", "e"))
        for match in MOLPRO_ENERGY_RE.finditer(text)
    ]
    return values[-1] if values else None


def _parse_molpro_gradient(lines: list[str]) -> np.ndarray | None:
    starts = [
        idx
        for idx, line in enumerate(lines)
        if "GRADIENT" in line.upper()
        and ("ENERGY" in line.upper() or "CARTESIAN" in line.upper() or "MOLPRO" in line.upper())
    ]
    starts.extend(
        idx
        for idx, line in enumerate(lines)
        if "FORCES" in line.upper() and "ATOM" in line.upper()
    )
    parsed_blocks: list[np.ndarray] = []
    for start in starts:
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
            if not parts or _float_or_none(parts[0]) is None:
                if values:
                    break
                idx += 1
                continue
            floats = [_float_or_none(token) for token in parts]
            row_values = [value for value in floats if value is not None]
            if len(row_values) >= 3:
                values.extend(row_values[-3:])
            elif values:
                break
            idx += 1
        if values:
            parsed_blocks.append(np.asarray(values, dtype=float))
    if not parsed_blocks:
        return None
    if any("DELTA-CCSD(T)-HF" in line.upper() for line in lines):
        if len(parsed_blocks) < 2 or parsed_blocks[-1].shape != parsed_blocks[-2].shape:
            raise GeometryParseError(
                "Molpro delta-CCSD(T)-HF output lacks matching HF and CCSD(T) gradients"
            )
        return parsed_blocks[-1] - parsed_blocks[-2]
    return parsed_blocks[-1]


def _contains_float(text: str) -> bool:
    return any(_float_or_none(token) is not None for token in text.split())


def _parse_last_efg_components(lines: list[str]) -> tuple[str, str, dict[str, float]]:
    groups: dict[str, tuple[str, dict[str, float]]] = {}
    for raw in lines:
        upper = raw.upper()
        if "FG" not in upper:
            continue
        component = _efg_component_from_line(upper)
        if component is None:
            continue
        value = _last_float(raw)
        if value is None:
            continue
        method = _method_from_efg_line(raw)
        relaxation = _relaxation_from_efg_line(upper)
        key = relaxation or "unknown"
        current_method, current_components = groups.get(key, (method, {}))
        if method:
            current_method = method
        current_components[component] = value
        groups[key] = (current_method, current_components)
    for key in ("relax", "norela", "unknown"):
        if key in groups:
            method, components = groups[key]
            if {"XX", "YY", "ZZ"}.issubset(components):
                return method, key, components
    return "", "", {}


def _efg_component_from_line(line: str) -> str | None:
    match = re.search(r"\bFG([XYZ][XYZ])\b", line)
    if match is None:
        return None
    component = match.group(1)
    if component in {"YX", "ZX", "ZY"}:
        component = component[::-1]
    return component


def _method_from_efg_line(line: str) -> str:
    match = re.search(r"!\s*([A-Za-z0-9()+\-]+)\s+\(", line)
    return "" if match is None else match.group(1)


def _relaxation_from_efg_line(line: str) -> str:
    if "ED,RELAX" in line:
        return "relax"
    if "ED,NORELA" in line:
        return "norela"
    return ""


def _last_float(line: str) -> float | None:
    for token in reversed(line.replace("=", " ").split()):
        value = _float_or_none(token)
        if value is not None:
            return value
    return None


def _parse_basis(lines: list[str]) -> str:
    basis_pattern = re.compile(r"\bBASIS\s*=\s*([A-Za-z0-9()+.,_\-/]+)", re.I)
    for raw in lines:
        match = basis_pattern.search(raw)
        if match is not None:
            return match.group(1)
    return ""
