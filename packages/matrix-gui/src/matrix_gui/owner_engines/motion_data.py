"""Shared motion data consumed by the SMITH Qt viewer and its tests."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from matrix_chem import Structure, read_enriched_xyz
from matrix_core import read_sectioned_lines, section_content
from matrix_gf import (
    BOHR_TO_ANGSTROM,
    cartesian_normal_modes_from_hessian,
    cartesian_normal_modes_from_sonic_hessian,
)
from matrix_smith import (
    build_gic_b_matrix,
    default_sonic_diagnostics_directory,
    load_sonic_diagnostics_manifest,
    read_gic_definition_from_xyzin,
)
from matrix_qm import read_cartesian_hessian_section


@dataclass(frozen=True)
class MolecularMotion:
    identifier: str
    label: str
    detail: str
    minus_coordinates_angstrom: np.ndarray
    reference_coordinates_angstrom: np.ndarray
    plus_coordinates_angstrom: np.ndarray
    highlighted_atoms: tuple[int, ...] = ()
    ring_atoms: tuple[int, ...] = ()
    component_terms: tuple[str, ...] = ()
    conditioning_status: str = ""
    family: str = ""
    irrep: str = ""
    local_domain: str = ""
    local_group: str = ""
    local_irrep: str = ""
    locally_totally_symmetric: bool = False
    globally_totally_symmetric: bool = False


@dataclass(frozen=True)
class MolecularMotionCollection:
    kind: str
    atoms: tuple[str, ...]
    bonds: tuple[tuple[int, int], ...]
    motions: tuple[MolecularMotion, ...]
    source: str


def load_sonic_motion_collection(xyzin: Path | str) -> MolecularMotionCollection:
    """Read the diagnostics written by ``matrix smith build``."""
    source = Path(xyzin).expanduser().resolve()
    directory = default_sonic_diagnostics_directory(source)
    manifest_path = directory / "sonic_diagnostics.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"SMITH motion diagnostics not found: {manifest_path}. "
            "Build SONIC or regenerate the motion files first."
        )
    payload = load_sonic_diagnostics_manifest(manifest_path)
    geometry = read_enriched_xyz(source)
    motions: list[MolecularMotion] = []
    for record in payload.get("coordinates", ()):
        trajectory = directory / str(record["trajectory"])
        atoms, frames = _read_xyz_frames(trajectory)
        if atoms != geometry.atoms or len(frames) != 3:
            raise ValueError(f"invalid three-frame SMITH trajectory: {trajectory}")
        identifier = str(record.get("identifier", ""))
        name = str(record.get("name", identifier))
        family = str(record.get("family", ""))
        irrep = str(record.get("irrep", ""))
        step = float(record.get("step", 0.0))
        unit = str(record.get("unit", ""))
        condition = str(record.get("conditioning_status", "UNKNOWN"))
        indicator = float(record.get("coordinate_condition_indicator", float("nan")))
        participation = float(record.get("participation_ratio", float("nan")))
        moved_atoms = int(record.get("significant_atom_count", 0))
        largest_atom = int(record.get("maximum_atom_index", 0))
        largest_symbol = str(record.get("maximum_atom_symbol", ""))
        ring_atoms = tuple(int(atom) - 1 for atom in record.get("ring_atoms", ()))
        highlighted_atoms = tuple(int(atom) - 1 for atom in record.get("highlighted_atoms", ()))
        component_terms = tuple(str(term) for term in record.get("component_terms", ()))
        local_domain = str(record.get("local_domain", ""))
        local_group = str(record.get("local_group", ""))
        local_irrep = str(record.get("local_irrep", ""))
        locally_total = bool(record.get("locally_totally_symmetric", False))
        globally_total = bool(record.get("globally_totally_symmetric", False))
        diagnostic = (
            f"conditioning={condition} ({indicator:.4g}) · "
            f"participation={participation:.3g} atoms · moved={moved_atoms} · "
            f"largest={largest_atom}({largest_symbol})"
        )
        if ring_atoms:
            ring_order = "–".join(str(atom + 1) for atom in ring_atoms)
            diagnostic += f" · ordered ring={ring_order} · phase={irrep}"
        if component_terms:
            diagnostic += "\n" + " ; ".join(component_terms)
        if local_domain:
            diagnostic += (
                f"\nlocal domain={local_domain} · group={local_group or 'unknown'} · "
                f"irrep={local_irrep or 'unknown'}"
            )
        mass_detail = str(payload.get("mass_source_detail", ""))
        if mass_detail:
            diagnostic += f"\nmass provenance={mass_detail}"
        motions.append(
            MolecularMotion(
                identifier=identifier,
                label=f"{len(motions) + 1:04d}  {name}",
                detail=(
                    f"{identifier} · {family} · {irrep} · mathematical Δ={step:.6g} "
                    f"{unit} · metric={record.get('cartesian_metric', payload.get('cartesian_metric', 'euclidean'))}\n"
                    f"{diagnostic}"
                ),
                minus_coordinates_angstrom=frames[0],
                reference_coordinates_angstrom=frames[1],
                plus_coordinates_angstrom=frames[2],
                highlighted_atoms=highlighted_atoms,
                ring_atoms=ring_atoms,
                component_terms=component_terms,
                conditioning_status=condition,
                family=family,
                irrep=irrep,
                local_domain=local_domain,
                local_group=local_group,
                local_irrep=local_irrep,
                locally_totally_symmetric=locally_total,
                globally_totally_symmetric=globally_total,
            )
        )
    if not motions:
        raise ValueError(f"SMITH motion manifest contains no coordinates: {manifest_path}")
    return MolecularMotionCollection(
        kind="sonic",
        atoms=geometry.atoms,
        bonds=_topology_bonds(source),
        motions=tuple(motions),
        source=str(manifest_path),
    )


def load_cartesian_normal_mode_collection(xyzin: Path | str) -> MolecularMotionCollection:
    """Build display motions from the canonical ``#CARTESIAN_HESSIAN`` section."""
    source = Path(xyzin).expanduser().resolve()
    section = read_cartesian_hessian_section(source)
    geometry = read_enriched_xyz(source)
    if len(section.atomic_numbers) != geometry.natoms:
        raise ValueError("Cartesian Hessian atom count differs from the SMITH geometry")
    geometry_numbers = _atomic_numbers(geometry.atoms, geometry.coordinates_angstrom)
    if tuple(section.atomic_numbers) != geometry_numbers:
        raise ValueError("Cartesian Hessian atom ordering differs from the SMITH geometry")
    modes = cartesian_normal_modes_from_hessian(
        section.cartesian_hessian,
        np.asarray(section.masses_amu, dtype=float),
        section.cartesian_coordinates_bohr,
        source=section.source or "#CARTESIAN_HESSIAN",
    )
    reference = np.asarray(section.cartesian_coordinates_bohr, dtype=float) * BOHR_TO_ANGSTROM
    return _normal_mode_collection(
        geometry.atoms,
        _topology_bonds(source),
        reference,
        modes.cartesian_directions,
        modes.frequencies_cm,
        source=modes.source,
        detail_suffix=f"mass-weighted Cartesian; projected T/R rank {modes.external_rank}",
    )


def load_sonic_hessian_normal_mode_collection(
    xyzin: Path | str,
    hessian_path: Path | str,
) -> MolecularMotionCollection:
    """Build invariant Cartesian modes from a frozen-SONIC Hessian file."""
    source = Path(xyzin).expanduser().resolve()
    matrix_path = Path(hessian_path).expanduser().resolve()
    payload = _read_sonic_hessian_file(matrix_path)
    definition = read_gic_definition_from_xyzin(source)
    geometry = read_enriched_xyz(source)
    b_matrix = np.asarray(
        build_gic_b_matrix(
            definition,
            coordinates_angstrom=geometry.coordinates_angstrom,
        ).rows,
        dtype=float,
    )
    try:
        cartesian_section = read_cartesian_hessian_section(source)
    except ValueError:
        structure = _structure(geometry.atoms, geometry.coordinates_angstrom)
        masses = np.asarray(structure.mass_isotope, dtype=float)
    else:
        geometry_numbers = _atomic_numbers(geometry.atoms, geometry.coordinates_angstrom)
        if tuple(cartesian_section.atomic_numbers) != geometry_numbers:
            raise ValueError("Cartesian Hessian masses use a different atom ordering")
        masses = np.asarray(cartesian_section.masses_amu, dtype=float)
    modes = cartesian_normal_modes_from_sonic_hessian(
        payload["hessian"],
        b_matrix,
        masses,
        np.asarray(geometry.coordinates_angstrom, dtype=float) / BOHR_TO_ANGSTROM,
        sonic_gradient=payload.get("gradient"),
        gradient_curvature_cartesian_au=payload.get("gradient_curvature_cartesian_au"),
        source=str(matrix_path),
    )
    return _normal_mode_collection(
        geometry.atoms,
        _topology_bonds(source),
        geometry.coordinates_angstrom,
        modes.cartesian_directions,
        modes.frequencies_cm,
        source=str(matrix_path),
        detail_suffix=f"from frozen SONIC Hessian; projected T/R rank {modes.external_rank}",
    )


def _normal_mode_collection(
    atoms: tuple[str, ...],
    bonds: tuple[tuple[int, int], ...],
    reference: np.ndarray,
    directions: np.ndarray,
    frequencies_cm: np.ndarray,
    *,
    source: str,
    detail_suffix: str,
) -> MolecularMotionCollection:
    display_amplitude = 0.25
    motions = []
    for index, (direction, frequency) in enumerate(
        zip(directions, frequencies_cm, strict=True),
        start=1,
    ):
        frequency_label = (
            f"{abs(float(frequency)):.2f}i cm⁻¹"
            if frequency < 0.0
            else f"{float(frequency):.2f} cm⁻¹"
        )
        motions.append(
            MolecularMotion(
                identifier=f"MODE_{index:04d}",
                label=f"Mode {index:04d}  {frequency_label}",
                detail=f"{frequency_label} · {detail_suffix}",
                minus_coordinates_angstrom=reference - display_amplitude * direction,
                reference_coordinates_angstrom=np.asarray(reference, dtype=float).copy(),
                plus_coordinates_angstrom=reference + display_amplitude * direction,
                family="NORMAL_MODE",
            )
        )
    return MolecularMotionCollection(
        kind="normal-mode",
        atoms=atoms,
        bonds=bonds,
        motions=tuple(motions),
        source=source,
    )


def _read_sonic_hessian_file(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"SONIC Hessian file not found: {path}")
    if path.suffix.lower() == ".npy":
        return {"hessian": np.asarray(np.load(path), dtype=float)}
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return {"hessian": np.asarray(raw, dtype=float)}
        if not isinstance(raw, dict) or "hessian" not in raw:
            raise ValueError("SONIC Hessian JSON must contain a 'hessian' matrix")
        schema = str(raw.get("schema", "matrix.smith.sonic_hessian.v1"))
        if schema != "matrix.smith.sonic_hessian.v1":
            raise ValueError(f"unsupported SONIC Hessian schema: {schema}")
        result = {"hessian": np.asarray(raw["hessian"], dtype=float)}
        if raw.get("gradient") is not None:
            result["gradient"] = np.asarray(raw["gradient"], dtype=float)
        if raw.get("gradient_curvature_cartesian_au") is not None:
            result["gradient_curvature_cartesian_au"] = np.asarray(
                raw["gradient_curvature_cartesian_au"], dtype=float
            )
        return result
    return {"hessian": np.asarray(np.loadtxt(path), dtype=float)}


def _read_xyz_frames(path: Path) -> tuple[tuple[str, ...], tuple[np.ndarray, ...]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    cursor = 0
    atoms: tuple[str, ...] = ()
    frames: list[np.ndarray] = []
    while cursor < len(lines):
        if not lines[cursor].strip():
            cursor += 1
            continue
        natoms = int(lines[cursor].strip())
        block = lines[cursor + 2 : cursor + 2 + natoms]
        if len(block) != natoms:
            raise ValueError(f"truncated XYZ trajectory: {path}")
        symbols = tuple(line.split()[0] for line in block)
        coordinates = np.asarray(
            [[float(value) for value in line.split()[1:4]] for line in block],
            dtype=float,
        )
        if atoms and symbols != atoms:
            raise ValueError(f"atom ordering changes in XYZ trajectory: {path}")
        atoms = symbols
        frames.append(coordinates)
        cursor += natoms + 2
    return atoms, tuple(frames)


def _topology_bonds(path: Path) -> tuple[tuple[int, int], ...]:
    content = section_content(read_sectioned_lines(path), "TOPOLOGY")
    active = False
    bonds: list[tuple[int, int]] = []
    for raw in content:
        line = raw.strip()
        if line.upper() == "[BONDS]":
            active = True
            continue
        if active and line.startswith("["):
            break
        if not active or not line or line.upper() == "NONE":
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            bonds.append((int(parts[0]) - 1, int(parts[1]) - 1))
    return tuple(bonds)


def _structure(atoms: tuple[str, ...], coordinates: np.ndarray) -> Structure:
    return Structure.from_atoms_coords(
        list(atoms),
        np.asarray(coordinates, dtype=float).tolist(),
    )


def _atomic_numbers(atoms: tuple[str, ...], coordinates: np.ndarray) -> tuple[int, ...]:
    return tuple(int(value) for value in _structure(atoms, coordinates).Z)
