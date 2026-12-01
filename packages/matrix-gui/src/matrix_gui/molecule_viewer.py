from __future__ import annotations

import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys

from matrix_core import read_sectioned_lines, section_content
from matrix_switch import graph_from_topology, parse_smiles, render_molecule_png


# Prefer the native current Avogadro2 build.  Keep classic Avogadro 1.2 as a
# fallback for machines where Avogadro2 is not installed.
_MACOS_AVOGADRO_APPS = (
    Path("/Applications/Avogadro2.app"),
    Path("/Applications/Avogadro.app"),
)


def smiles_from_xyzin(path: Path | str) -> str:
    """Return canonical or legacy SMILES stored in an enriched XYZ file."""
    content = section_content(read_sectioned_lines(Path(path)), "SMILES")
    for raw in content:
        line = raw.strip()
        if not line or line.upper().startswith("SCHEMA "):
            continue
        if line.upper().startswith("VALUE "):
            return line.split(maxsplit=1)[1].strip()
        return line
    return ""


def molecule_png(path: Path | str, *, size: tuple[int, int] = (440, 330)) -> bytes:
    """Render a topological 2D view from SMILES or ORACLE-perceived bonds."""
    target = Path(path)
    smiles = smiles_from_xyzin(target)
    graph = parse_smiles(smiles) if smiles else _topology_graph(target)
    if graph is None:
        return b""
    return render_molecule_png(graph, size=size, explicit_hydrogens=bool(smiles))


def clean_xyz_for_avogadro(source: Path | str, target: Path | str) -> Path:
    """Copy only the Cartesian XYZ block, excluding MATRIX sections."""
    source_path = Path(source)
    lines = source_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"empty molecular source: {source_path}")
    try:
        atom_count = int(lines[0].strip())
    except ValueError as exc:
        raise ValueError(f"not an XYZ-like MATRIX project: {source_path}") from exc
    xyz_lines = lines[: atom_count + 2]
    if len(xyz_lines) != atom_count + 2:
        raise ValueError(f"incomplete XYZ block in {source_path}")
    for line_number, line in enumerate(xyz_lines[2:], start=3):
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"invalid XYZ atom line {line_number}: {line!r}")
        try:
            float(fields[1])
            float(fields[2])
            float(fields[3])
        except ValueError as exc:
            raise ValueError(f"invalid XYZ coordinates on line {line_number}: {line!r}") from exc
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text("\n".join(xyz_lines) + "\n", encoding="utf-8")
    return target_path


def avogadro_command(xyz: Path | str) -> tuple[str, ...]:
    """Resolve Avogadro on macOS or PATH and return its launch command."""
    target = str(Path(xyz).resolve())
    for variable in ("MATRIX_AVOGADRO2_EXE", "MATRIX_AVOGADRO1_EXE"):
        configured = os.environ.get(variable, "").strip()
        if not configured:
            continue
        configured_path = Path(configured).expanduser()
        if configured_path.suffix.casefold() == ".app" and configured_path.exists():
            if sys.platform == "darwin":
                return ("open", "-a", str(configured_path), target)
            executable = _app_executable(configured_path)
            return (str(executable or configured_path), target)
        resolved = shutil.which(configured)
        if resolved is None and configured_path.is_file():
            resolved = str(configured_path)
        if resolved:
            return (resolved, target)
    if sys.platform == "darwin":
        for app in _MACOS_AVOGADRO_APPS:
            if app.exists():
                return ("open", "-a", str(app), target)
    for executable in ("avogadro2", "avogadro"):
        resolved = shutil.which(executable)
        if resolved:
            return (resolved, target)
    raise FileNotFoundError(
        "Avogadro was not found. Install Avogadro/Avogadro2 in /Applications or PATH."
    )


def _app_executable(app: Path) -> Path | None:
    """Resolve the native executable inside a macOS application bundle."""

    plist = app / "Contents" / "Info.plist"
    try:
        payload = plistlib.loads(plist.read_bytes())
        name = str(payload.get("CFBundleExecutable", "")).strip()
    except (OSError, ValueError, TypeError):
        return None
    candidate = app / "Contents" / "MacOS" / name
    return candidate if name and candidate.is_file() else None


def launch_avogadro(xyzin: Path | str, preview_dir: Path | str) -> Path:
    """Launch a persistent clean XYZ view of the current ORACLE structure."""
    source = Path(xyzin)
    target = Path(preview_dir) / f"{source.stem}.avogadro.xyz"
    clean_xyz_for_avogadro(source, target)
    subprocess.Popen(avogadro_command(target))
    return target


def _topology_graph(path: Path):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        atom_count = int(lines[0].strip())
    except (IndexError, ValueError):
        return None
    atoms = []
    for raw in lines[2 : atom_count + 2]:
        fields = raw.split()
        if not fields:
            return None
        atoms.append(fields[0])
    bonds = []
    topology = section_content(read_sectioned_lines(path), "TOPOLOGY")
    active = False
    for raw in topology:
        line = raw.strip()
        if line.upper() == "[BONDS]":
            active = True
            continue
        if active and line.startswith("["):
            break
        if not active or not line or line.upper() == "NONE":
            continue
        fields = line.split()
        if len(fields) >= 2 and fields[0].isdigit() and fields[1].isdigit():
            left, right = int(fields[0]) - 1, int(fields[1]) - 1
            if 0 <= left < atom_count and 0 <= right < atom_count and left != right:
                bonds.append((left, right))
    return graph_from_topology(atoms, bonds)
