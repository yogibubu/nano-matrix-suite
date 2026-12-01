"""Read-only scientific dashboard models built from persisted MATRIX artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


HARTREE_TO_KCAL_MOL = 627.509474


@dataclass(frozen=True)
class DashboardTable:
    title: str
    summary: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


def apoc_dashboard(path: Path | str) -> DashboardTable:
    payload = _json(path)
    if payload.get("schema") != "matrix.apoc.analysis.v1":
        raise ValueError("not an APOC analysis v1 artifact")
    atoms = tuple(str(item) for item in payload.get("atoms", ()))
    hirshfeld = tuple(float(item) for item in payload.get("hirshfeld_charges", ()))
    cm5 = tuple(float(item) for item in payload.get("cm5_charges", ()))
    if len(hirshfeld) != len(cm5):
        raise ValueError("APOC charge vectors have different lengths")
    if atoms and len(atoms) != len(cm5):
        raise ValueError("APOC atom and charge counts differ")
    rows = tuple(
        (
            str(index + 1),
            atoms[index] if atoms else "?",
            f"{hirshfeld[index]:+.6f}",
            f"{cm5[index]:+.6f}",
        )
        for index in range(len(cm5))
    )
    strongest = sorted(
        (
            (float(item[2]), int(item[0]), int(item[1]))
            for item in payload.get("mayer_bond_orders", ())
        ),
        reverse=True,
    )[:5]
    bonds = ", ".join(f"{left}-{right}: {value:.3f}" for value, left, right in strongest)
    return DashboardTable(
        title="APOC CM5 / Mayer dashboard",
        summary=(
            f"Backend {payload.get('backend', 'unknown')} · electrons "
            f"{float(payload.get('electron_count', 0.0)):.3f} · molecular charge "
            f"{float(payload.get('molecular_charge', sum(cm5))):+.3f}"
            + (f" · strongest Mayer: {bonds}" if bonds else "")
        ),
        columns=("Atom", "Element", "Hirshfeld", "CM5"),
        rows=rows,
    )


def architect_dashboard(path: Path | str) -> DashboardTable:
    payload = _json(path)
    if payload.get("schema") != "matrix.zaff.force_field.v1":
        raise ValueError("not a ZAFF force-field v1 artifact")
    rows = tuple(
        (
            str(item.get("identifier", item.get("id", ""))),
            str(item.get("coordinate_basis", "")),
            str(item.get("parameter_count", "")),
            str(item.get("coupling_count", "")),
            f"{100.0 * float(item.get('relative_l2_eigenvalue_error', 0.0)):.4f}",
            str(item.get("sign_mismatch_count", 0)),
        )
        for item in payload.get("zoom_levels", ())
    )
    metadata = payload.get("metadata", {})
    backend = metadata.get("backend", "") if isinstance(metadata, Mapping) else ""
    return DashboardTable(
        title="ARCHITECT/ZAFF zoom dashboard",
        summary=(
            f"{len(payload.get('atoms', ()))} atoms · active level "
            f"{payload.get('active_zoom_level', 'unspecified')}"
            + (f" · backend {backend}" if backend else "")
        ),
        columns=("Level", "Basis", "Parameters", "Couplings", "Error / %", "Sign mismatches"),
        rows=rows,
    )


def sentinel_dashboard(path: Path | str) -> DashboardTable:
    payload = _json(path)
    schema = str(payload.get("schema", ""))
    if schema and schema != "matrix.link.sentinel.response.v1":
        raise ValueError("not a LINK–SENTINEL response v1 artifact")
    evaluations = tuple(
        item for item in payload.get("evaluations", ()) if isinstance(item, Mapping)
    )
    energies = [
        float(item["energy_hartree"])
        for item in evaluations
        if item.get("energy_hartree") is not None
    ]
    minimum = min(energies) if energies else 0.0
    rows = tuple(
        (
            str(item.get("point_id", "")),
            str(item.get("status", "")),
            (
                ""
                if item.get("energy_hartree") is None
                else f"{float(item['energy_hartree']):.10f}"
            ),
            (
                ""
                if item.get("energy_hartree") is None
                else f"{(float(item['energy_hartree']) - minimum) * HARTREE_TO_KCAL_MOL:.4f}"
            ),
        )
        for item in sorted(
            evaluations,
            key=lambda row: (
                float("inf")
                if row.get("energy_hartree") is None
                else float(row["energy_hartree"])
            ),
        )
    )
    next_points = payload.get("next_points", ())
    return DashboardTable(
        title="SENTINEL PES / conformer ensemble",
        summary=(
            f"Run {payload.get('run_id', 'unknown')} · cycle {payload.get('cycle', 0)} · "
            f"{len(evaluations)} evaluated · {len(next_points)} proposed · "
            f"status {payload.get('status', 'unknown')}"
        ),
        columns=("Point / conformer", "State", "Energy / Eh", "Relative / kcal mol⁻¹"),
        rows=rows,
    )


def _json(path: Path | str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("dashboard artifact must contain one JSON object")
    return payload
