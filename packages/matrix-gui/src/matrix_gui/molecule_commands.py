"""Direct, reproducible molecule utilities exposed by KEYMAKER."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from matrix_chem import write_xyz
from matrix_core.workspace import slugify
from matrix_switch import (
    NameResolutionError,
    build_cartesian_seed,
    parse_smiles,
    render_molecule_svg,
    resolve_name,
    validate_switch_geometry,
    write_smiles,
)

from .molecule_viewer import avogadro_command


@dataclass(frozen=True)
class MoleculeCommandResult:
    text: str
    kind: str
    artifacts: tuple[Path, ...] = ()
    context: dict[str, Any] | None = None


@dataclass(frozen=True)
class NameResolution:
    query: str
    smiles: str
    cid: int | None = None
    title: str = ""
    iupac_name: str = ""
    source: str = "MATRIX SWITCH"


MOLECULE_VALIDATION_SCHEMA = "matrix.keymaker.molecule_validation.v1"


def validate_keymaker_molecule(smiles: str, geometry: Any) -> dict[str, Any]:
    """Validate a Keymaker 2-D identity against its SWITCH 3-D geometry."""

    graph = parse_smiles(str(smiles).strip())
    validation = validate_switch_geometry(graph, geometry)
    stereo_atoms = sum(bool(atom.chirality) for atom in graph.atoms)
    stereo_bonds = sum(bool(bond.direction) for bond in graph.bonds)
    return {
        "schema": MOLECULE_VALIDATION_SCHEMA,
        "valid": validation.valid,
        "errors": list(validation.errors),
        "warnings": list(validation.warnings),
        "formula": validation.formula,
        "charge": int(graph.total_formal_charge),
        "multiplicity": int(geometry.multiplicity or 1),
        "stereochemistry": (
            "specified"
            if stereo_atoms or stereo_bonds
            else "none-declared"
        ),
        "stereocenters": stereo_atoms,
        "directional_bonds": stereo_bonds,
    }


def default_name_cache() -> Path:
    configured = os.environ.get("MATRIX_NAME_TO_SMILES_CACHE", "").strip()
    if configured:
        return Path(configured).expanduser()
    cache_root = Path(
        os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    ).expanduser()
    return cache_root / "matrix" / "pubchem-name-to-smiles.json"


def resolve_name_to_smiles(
    name: str,
    *,
    cache_path: Path | str | None = None,
    timeout: float = 12.0,
) -> NameResolution:
    """Resolve a common name through SWITCH's resident/cache/remote contract."""
    query = " ".join(str(name).strip().split())
    if not query:
        raise ValueError("a molecule name is required")
    target = Path(cache_path) if cache_path is not None else default_name_cache()
    try:
        result = resolve_name(
            query,
            allow_remote=True,
            cache_path=target,
            timeout=timeout,
        )
    except NameResolutionError as exc:
        raise ValueError(str(exc)) from exc
    cid = None
    if result.identifier and result.identifier.startswith("PubChem CID "):
        try:
            cid = int(result.identifier.removeprefix("PubChem CID "))
        except ValueError:
            cid = None
    return NameResolution(
        query=query,
        smiles=_validated_smiles(result.smiles),
        cid=cid,
        title=query,
        source=result.source,
    )


def build_smiles_for_avogadro(
    smiles: str,
    *,
    workspace: Path | str,
    title: str = "",
) -> tuple[Path, Path]:
    """Build one deterministic 3D conformer, preserve its input and open Avogadro."""
    smi_path, xyz_path, _ = build_smiles_artifacts(
        smiles,
        workspace=workspace,
        title=title,
    )
    subprocess.Popen(avogadro_command(xyz_path))
    return smi_path, xyz_path


def build_smiles_artifacts(
    smiles: str,
    *,
    workspace: Path | str,
    title: str = "",
) -> tuple[Path, Path, Path]:
    """Persist validated SMILES, a 3D seed and an internal 2D depiction."""
    validated = _validated_smiles(smiles)
    label = title.strip() or validated
    molecule_root = Path(workspace).expanduser().resolve()
    molecule_root.mkdir(parents=True, exist_ok=True)
    stem = slugify(title)[:64] if title.strip() else "smiles-molecule"
    stem = stem or "smiles-molecule"
    output_dir = _unused_directory(molecule_root / stem)
    output_dir.mkdir()
    smi_path = output_dir / f"{stem}.smi"
    xyz_path = output_dir / f"{stem}.xyz"
    svg_path = output_dir / f"{stem}.svg"
    smi_path.write_text(f"{validated} {label}\n", encoding="utf-8")
    graph = parse_smiles(validated)
    svg_path.write_text(
        render_molecule_svg(graph, explicit_hydrogens=False),
        encoding="utf-8",
    )
    geometry = build_cartesian_seed(
        graph,
        title=label,
    )
    identity = validate_keymaker_molecule(validated, geometry)
    if not identity["valid"]:
        raise ValueError("SWITCH molecule/geometry validation failed: " + "; ".join(identity["errors"]))
    write_xyz(
        xyz_path,
        geometry.atoms,
        geometry.coordinates_angstrom,
        comment=f"{label}; validated SMILES={validated}",
    )
    return smi_path, xyz_path, svg_path


def handle_molecule_command(
    text: str,
    *,
    workspace: Path | str,
    locale: str = "it",
) -> MoleculeCommandResult | None:
    """Recognize only explicit molecule utility requests; leave other text untouched."""
    value = " ".join(str(text).strip().split())
    lowered = value.casefold()
    italian = str(locale).casefold().startswith("it")

    if "avogadro" in lowered and "smiles" in lowered:
        smiles = _smiles_argument(value)
        if not smiles:
            prompt = (
                "Indichi lo SMILES dopo `Avogadro SMILES`, per esempio: "
                "`mostra in Avogadro SMILES CC(=O)O`."
                if italian
                else "Put the SMILES after `Avogadro SMILES`, for example: "
                "`show in Avogadro SMILES CC(=O)O`."
            )
            return MoleculeCommandResult(prompt, "avogadro-smiles-help")
        smi_path, xyz_path = build_smiles_for_avogadro(
            smiles,
            workspace=Path(workspace) / "keymaker-molecules",
        )
        response = (
            f"Ho costruito una geometria 3D deterministica e l'ho aperta in Avogadro2. "
            f"Input SMILES: {smi_path}. Geometria: {xyz_path}."
            if italian
            else f"I built a deterministic 3D geometry and opened it in Avogadro2. "
            f"SMILES input: {smi_path}. Geometry: {xyz_path}."
        )
        return MoleculeCommandResult(
            response,
            "avogadro-smiles",
            (smi_path, xyz_path),
            context={
                "kind": "molecule",
                "smiles": _validated_smiles(smiles),
                "xyz_path": str(xyz_path),
                "smi_path": str(smi_path),
            },
        )

    if "smiles" in lowered and _requests_name_conversion(lowered):
        name = _molecule_name_argument(value)
        if not name:
            prompt = (
                "Indichi il nome, per esempio: `costruisci lo SMILES dal nome uracile`."
                if italian
                else "Give the name, for example: `build the SMILES from the name uracil`."
            )
            return MoleculeCommandResult(prompt, "name-smiles-help")
        resolution = resolve_name_to_smiles(name)
        identifier = (
            f"PubChem CID {resolution.cid}"
            if resolution.cid is not None
            else resolution.source
        )
        response = (
            f"{resolution.title or resolution.query}: `{resolution.smiles}` "
            f"({identifier}; validato da SWITCH)."
            if italian
            else f"{resolution.title or resolution.query}: `{resolution.smiles}` "
            f"({identifier}; validated by SWITCH)."
        )
        return MoleculeCommandResult(
            response,
            "name-smiles",
            context={
                "kind": "molecule",
                "name": resolution.title or resolution.query,
                "smiles": resolution.smiles,
                "source": identifier,
            },
        )
    return None


def _validated_smiles(value: str) -> str:
    graph = parse_smiles(str(value).strip())
    return write_smiles(graph)


def _smiles_argument(value: str) -> str:
    explicit = re.search(r"\bsmiles\b\s*(?:[:=]\s*|\s+)(\S+)", value, re.IGNORECASE)
    if explicit is None:
        return ""
    candidate = explicit.group(1).strip("`'\".,;")
    try:
        return _validated_smiles(candidate)
    except ValueError:
        return ""


def _requests_name_conversion(lowered: str) -> bool:
    return any(
        marker in lowered
        for marker in (
            "dal nome",
            "dato il nome",
            "dando il nome",
            "nome della molecola",
            "from the name",
            "given the name",
            "molecule name",
            "/name-smiles",
        )
    ) or bool(
        re.search(
            r"\bsmiles\b.*\b(?:di|del|della|dello|per|of|for)\b",
            lowered,
        )
    )


def _molecule_name_argument(value: str) -> str:
    quoted = re.search(r"[\"'“”‘’]([^\"'“”‘’]+)[\"'“”‘’]", value)
    if quoted:
        return quoted.group(1).strip()
    patterns = (
        r"(?:dal nome|dato il nome|dando il nome|from the name|given the name)\s*[:=]?\s+(.+)$",
        r"(?:nome della molecola|molecule name)\s*[:=]\s*(.+)$",
        r"\bsmiles\b\s+(?:di|del|della|dello|per|of|for)\s+(.+)$",
        r"\bsmiles\b\s*[:=]\s*([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9' -]+)$",
        r"^/name-smiles\s+(.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, value, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip(" `\"'.,?!")
            if candidate.casefold() not in {"di una molecola", "a molecule", "molecola"}:
                return candidate
    return ""


def _unused_directory(path: Path) -> Path:
    if not path.exists():
        return path
    index = 2
    while True:
        candidate = path.with_name(f"{path.name}-{index}")
        if not candidate.exists():
            return candidate
        index += 1
