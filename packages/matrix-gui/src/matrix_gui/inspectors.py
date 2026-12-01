from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from matrix_core import read_sectioned_lines, section_content


@dataclass(frozen=True)
class OracleSnapshot:
    atoms: int = 0
    point_group: str = ""
    bonds: tuple[tuple[str, str], ...] = ()
    rings: tuple[tuple[str, str, str], ...] = ()
    synthons: tuple[tuple[str, ...], ...] = ()
    primitives: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class SmithSnapshot:
    ready: bool = False
    point_group: str = ""
    symmetry_group: str = ""
    rank: int = 0
    target_rank: int = 0
    gics: tuple[tuple[str, str, str, str], ...] = ()
    local_domains: tuple[tuple[str, str, str, str, str, str, str, str, str], ...] = ()
    message: str = ""


def inspect_oracle(path: Path | str | None) -> OracleSnapshot:
    if path is None or not Path(path).is_file():
        return OracleSnapshot()
    target = Path(path)
    lines = read_sectioned_lines(target)
    raw = target.read_text(encoding="utf-8", errors="replace").splitlines()
    atoms = int(raw[0].strip()) if raw and raw[0].strip().isdigit() else 0
    symmetry = section_content(lines, "SYMMETRY")
    topology = section_content(lines, "TOPOLOGY")
    synthons = section_content(lines, "SYNTHONS")
    primitives = section_content(lines, "PRIMITIVES")
    point_group = _field(symmetry, "POINT_GROUP")
    bonds = []
    for line in _subsection(topology, "BONDS"):
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            bonds.append((parts[0], parts[1]))
    rings = []
    for line in _subsection(topology, "RINGS"):
        parts = line.split()
        if not parts or not parts[0].isdigit():
            continue
        fields = _key_values(parts[1:])
        rings.append((parts[0], fields.get("SIZE", ""), fields.get("ATOMS", "")))
    synthon_columns: tuple[str, ...] = ()
    synthon_rows = []
    for line in synthons:
        raw_parts = line.split()
        if raw_parts and raw_parts[0].upper() == "COLUMNS":
            synthon_columns = tuple(raw_parts[1:])
            continue
        if not synthon_columns:
            # Read-only support for the original eight-column ORACLE record.
            synthon_columns = (
                "ATOM", "Z", "ZEFF", "CHARGE", "COVALENCY",
                "DELOCALIZATION", "STRAIN", "SIGNATURE",
            )
        parts = line.split(maxsplit=len(synthon_columns) - 1)
        if len(parts) == len(synthon_columns) and parts[0].isdigit():
            synthon_rows.append(tuple(parts))
    primitive_rows = []
    for line in _subsection(primitives, "DEFINITIONS"):
        parts = line.split()
        if len(parts) >= 7 and parts[0].startswith("P"):
            primitive_rows.append(
                (parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], parts[-1])
            )
    return OracleSnapshot(
        atoms=atoms,
        point_group=point_group,
        bonds=tuple(bonds),
        rings=tuple(rings),
        synthons=tuple(synthon_rows),
        primitives=tuple(primitive_rows),
    )


def inspect_smith(path: Path | str | None) -> SmithSnapshot:
    if path is None or not Path(path).is_file():
        return SmithSnapshot(message="No MATRIX xyzin project is open")
    try:
        from matrix_smith import read_gic_definition_from_xyzin

        definition = read_gic_definition_from_xyzin(path)
    except (ImportError, OSError, ValueError) as exc:
        return SmithSnapshot(message=str(exc))
    symmetry = definition.symmetry_diagnostics
    local_domains: list[tuple[str, str, str, str, str, str, str, str, str]] = []
    reduction = definition.reduction_diagnostics
    for diagnostic in reduction.skipped_dependent_details if reduction else ():
        if not diagnostic.startswith(("LOCAL_SALC ", "LOCAL_EQUIVALENCE ")):
            continue
        fields = _key_values(diagnostic.split())
        domain = fields.get("DOMAIN", fields.get("CENTER", ""))
        if not domain:
            continue
        row = (
            domain,
            fields.get("KIND", ""),
            fields.get("GROUP", ""),
            fields.get("TEMPLATE", ""),
            fields.get("TEMPLATE_STATUS", ""),
            fields.get("TEMPLATE_SCORE", ""),
            fields.get("TEMPLATE_MARGIN", ""),
            fields.get("THRESHOLD_SENSITIVITY", ""),
            fields.get("LIGAND_CLASSES", ""),
        )
        if row not in local_domains:
            local_domains.append(row)
    return SmithSnapshot(
        ready=True,
        point_group=definition.point_group,
        symmetry_group=(symmetry.symmetry_group if symmetry else definition.point_group),
        rank=definition.rank,
        target_rank=definition.target_rank,
        gics=tuple(
            (gic.identifier, gic.name, gic.family, gic.irrep) for gic in definition.gics
        ),
        local_domains=tuple(local_domains),
    )


def _field(lines: list[str], name: str) -> str:
    prefix = name.upper() + " "
    for raw in lines:
        line = raw.strip()
        if line.upper().startswith(prefix):
            return line[len(prefix) :].strip()
    return ""


def _subsection(lines: list[str], name: str) -> tuple[str, ...]:
    header = f"[{name.upper()}]"
    active = False
    result = []
    for raw in lines:
        line = raw.strip()
        if line.upper() == header:
            active = True
            continue
        if active and line.startswith("[") and line.endswith("]"):
            break
        if active and line and line.upper() != "NONE":
            result.append(line)
    return tuple(result)


def _key_values(parts: list[str]) -> dict[str, str]:
    values = {}
    for part in parts:
        if "=" in part:
            key, value = part.split("=", 1)
            values[key.upper()] = value
    return values
