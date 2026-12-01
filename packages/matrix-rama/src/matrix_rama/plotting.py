"""Publication-oriented reaction-network figures owned by RAMA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .core import ReactionPathCandidate, ReactionPathEnsemble
from .torsions import (
    TORSION_SEQUENCE_SCHEMA,
    normalize_torsion_profiles,
    partition_stiff_torsion_families,
    required_low_energy_connections,
)

HARTREE_TO_KCAL_MOL = 627.509474
FIGURE_SCHEMA = "matrix.rama.connection_figure.v2"


def _format_angle_deg(value: float) -> str:
    rounded = int(np.rint(float(value)))
    return "0" if rounded == 0 else f"{rounded:+d}"


def _one_imaginary(path: ReactionPathCandidate) -> bool:
    count = path.metadata.get(
        "imaginary_frequency_count", path.metadata.get("imaginary_count")
    )
    if count is not None:
        return int(count) == 1
    return bool(path.metadata.get("one_imaginary_frequency", False))


def _path_status(
    path: ReactionPathCandidate, *, only_one_imaginary_ts: bool
) -> str:
    """Return the visual certification state without changing path contracts."""

    if _one_imaginary(path):
        return "confirmed"
    declared = str(path.metadata.get("status", "")).strip().lower()
    if bool(path.metadata.get("formal_connection", False)) or declared == "formal":
        return "formal"
    if declared in {"provisional", "candidate", "pending", "unconverged"}:
        return "provisional"
    return "formal" if only_one_imaginary_ts else "provisional"


def _ts_energy_hartree(path: ReactionPathCandidate) -> float | None:
    declared = path.metadata.get("ts_energy_hartree")
    if declared is not None:
        value = float(declared)
        return value if np.isfinite(value) else None
    if path.energies_hartree:
        if path.ts_image_index is not None:
            return float(path.energies_hartree[path.ts_image_index])
        return float(max(path.energies_hartree))
    return None


def _minimum_positions(
    nodes: Sequence[str],
    edges: Sequence[tuple[str, str, str]],
    supplied: Mapping[str, Sequence[float]],
    nx: Any,
) -> dict[str, np.ndarray]:
    positions: dict[str, np.ndarray] = {}
    for node, value in supplied.items():
        pair = np.asarray(value, dtype=float)
        if pair.shape != (2,) or not np.all(np.isfinite(pair)):
            raise ValueError("each minimum plot position must contain two finite values")
        positions[str(node)] = pair
    if positions and set(positions) != set(nodes):
        missing = sorted(set(nodes) - set(positions))
        extra = sorted(set(positions) - set(nodes))
        raise ValueError(f"minimum plot positions must cover all nodes; missing={missing}, extra={extra}")
    if positions:
        return positions
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for left, right, status in edges:
        weight = 3.0 if status == "confirmed" else 1.5 if status == "provisional" else 0.35
        graph.add_edge(left, right, weight=weight)
    if len(nodes) == 1:
        return {nodes[0]: np.zeros(2, dtype=float)}
    raw = nx.spring_layout(graph, seed=1729, weight="weight", iterations=300)
    return {node: np.asarray(raw[node], dtype=float) for node in nodes}


def _normalise_positions(positions: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    values = np.asarray(list(positions.values()), dtype=float)
    centre = np.mean(values, axis=0)
    shifted = values - centre
    scale = float(np.max(np.abs(shifted))) or 1.0
    return {
        node: (np.asarray(value, dtype=float) - centre) / scale
        for node, value in positions.items()
    }


def write_connection_network_figure(
    ensemble: ReactionPathEnsemble,
    output_path: str | Path,
    *,
    minimum_energies_hartree: Mapping[str, float] | None = None,
    minimum_torsions_deg: Mapping[str, Sequence[float]] | None = None,
    minimum_torsion_labels: Sequence[str] | None = None,
    emphasized_torsion: str | int | None = None,
    title: str | None = None,
    only_one_imaginary_ts: bool = True,
    dpi: int = 300,
) -> Path:
    """Write RAMA's final, publication-ready minimum/TS network.

    Minima are *always* displayed as ``M1 ... Mn`` in increasing-energy order;
    internal archive or seed identifiers are retained only in the JSON sidecar.
    Certified first-order saddles are square nodes on solid paths.  Provisional
    candidates use square nodes on short-dashed paths, while formal connections
    without a located saddle remain pale dashed lines.  Torsions are
    placed in a separate table so labels cannot cover graph nodes or TS marks.
    """

    try:
        import matplotlib.pyplot as plt
        import networkx as nx
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("network figures require matplotlib and networkx") from exc

    target = Path(output_path)
    if target.suffix.lower() not in {".png", ".pdf", ".svg"}:
        raise ValueError("network figure output must be PNG, PDF, or SVG")
    if dpi < 1:
        raise ValueError("figure dpi must be positive")

    energy_source = minimum_energies_hartree or ensemble.metadata.get(
        "minimum_energies_hartree", {}
    )
    energies = {str(key): float(value) for key, value in energy_source.items()}
    if any(not np.isfinite(value) for value in energies.values()):
        raise ValueError("minimum energies must be finite")

    torsion_source = minimum_torsions_deg or ensemble.metadata.get(
        "minimum_torsions_deg", {}
    )
    torsions: dict[str, tuple[float, ...]] = {}
    for key, values in torsion_source.items():
        values_tuple = tuple(float(value) for value in values)
        if not values_tuple or not np.all(np.isfinite(values_tuple)):
            raise ValueError("each minimum torsion vector must be nonempty and finite")
        torsions[str(key)] = values_tuple
    torsion_counts = {len(values) for values in torsions.values()}
    if len(torsion_counts) > 1:
        raise ValueError("all minima must provide the same number of torsion angles")
    labels_value = minimum_torsion_labels or ensemble.metadata.get(
        "minimum_torsion_labels"
    )
    if labels_value is None:
        torsion_count = next(iter(torsion_counts), 0)
        labels_value = tuple(
            f"torsion {index}" for index in range(1, torsion_count + 1)
        )
    torsion_labels = tuple(str(value).strip() for value in labels_value)
    torsion_count = next(iter(torsion_counts), len(torsion_labels))
    if len(torsion_labels) != torsion_count or any(not value for value in torsion_labels):
        raise ValueError("torsion labels must match the minimum torsion-vector length")
    emphasized_value = (
        emphasized_torsion
        if emphasized_torsion is not None
        else ensemble.metadata.get("emphasized_torsion")
    )
    if emphasized_value is None:
        emphasized_index = None
    elif isinstance(emphasized_value, str):
        try:
            emphasized_index = torsion_labels.index(emphasized_value)
        except ValueError as exc:
            raise ValueError("emphasized torsion label is not present") from exc
    else:
        emphasized_index = int(emphasized_value)
    if emphasized_index is not None and emphasized_index not in range(torsion_count):
        raise ValueError("emphasized torsion index is outside the torsion vector")

    nodes = sorted(
        set(energies)
        | set(torsions)
        | {path.start_id for path in ensemble.paths}
        | {path.end_id for path in ensemble.paths}
    )
    if not nodes:
        raise ValueError("a connection figure requires at least one minimum")
    for node in nodes:
        energies.setdefault(node, 0.0)
    floor = min(energies.values())
    ranked_nodes = sorted(nodes, key=lambda node: (energies[node], node))
    editorial_name = {node: f"M{index}" for index, node in enumerate(ranked_nodes, 1)}

    profile_source = ensemble.metadata.get("torsion_profiles", ())
    profiles = normalize_torsion_profiles(profile_source)
    if profiles and len(profiles) != torsion_count:
        raise ValueError("torsion profiles must match the minimum torsion-vector length")
    if profiles and tuple(profile.label for profile in profiles) != torsion_labels:
        raise ValueError(
            "minimum torsion labels must follow the terminal-to-terminal profile order"
        )
    stiff_threshold = float(
        ensemble.metadata.get("stiff_bond_order_threshold", 1.20)
    )
    stiff_torsion_indices = tuple(
        index
        for index, profile in enumerate(profiles)
        if profile.stiffness(stiff_bond_order_threshold=stiff_threshold) == "stiff"
    )
    stiff_families: dict[str, int] = {}
    if profiles:
        missing_torsions = sorted(set(nodes) - set(torsions))
        if missing_torsions:
            raise ValueError(
                f"torsion profiles require values for every minimum: {missing_torsions}"
            )
        stiff_families = partition_stiff_torsion_families(
            torsions,
            profiles,
            reference_minimum_id=ranked_nodes[0],
            stiff_bond_order_threshold=stiff_threshold,
        )

    edge_records: list[dict[str, Any]] = []
    layout_edges: list[tuple[str, str, str]] = []
    for path in ensemble.paths:
        certification_status = _path_status(
            path, only_one_imaginary_ts=only_one_imaginary_ts
        )
        status = certification_status
        if (
            stiff_families
            and stiff_families[path.start_id] != stiff_families[path.end_id]
        ):
            status = "stiff-separated"
        ts_energy = _ts_energy_hartree(path)
        relative_ts = (
            None if ts_energy is None else (ts_energy - floor) * HARTREE_TO_KCAL_MOL
        )
        barrier = (
            None
            if ts_energy is None
            else (ts_energy - min(energies[path.start_id], energies[path.end_id]))
            * HARTREE_TO_KCAL_MOL
        )
        record = {
            "path_id": path.path_id,
            "start": path.start_id,
            "end": path.end_id,
            "start_name": editorial_name[path.start_id],
            "end_name": editorial_name[path.end_id],
            "status": status,
            "certification_status": certification_status,
            "relative_ts_energy_kcal_mol": relative_ts,
            "barrier_kcal_mol": barrier,
        }
        edge_records.append(record)
        layout_edges.append((path.start_id, path.end_id, status))

    required_connections: tuple[tuple[str, str], ...] = ()
    if profiles:
        confirmed_pairs = tuple(
            (record["start"], record["end"])
            for record in edge_records
            if record["status"] == "confirmed"
        )
        required_connections = required_low_energy_connections(
            torsions,
            profiles,
            stiff_families,
            confirmed_pairs,
            stiff_bond_order_threshold=stiff_threshold,
        )
        required_connections = tuple(
            sorted(
                required_connections,
                key=lambda pair: (editorial_name[pair[0]], editorial_name[pair[1]]),
            )
        )
        records_by_pair = {
            frozenset((record["start"], record["end"])): record
            for record in edge_records
        }
        for left, right in required_connections:
            pair = frozenset((left, right))
            existing = records_by_pair.get(pair)
            if existing is not None:
                existing["status"] = "required-search"
                existing["required_by_connectivity"] = True
            else:
                record = {
                    "path_id": None,
                    "start": left,
                    "end": right,
                    "start_name": editorial_name[left],
                    "end_name": editorial_name[right],
                    "status": "required-search",
                    "certification_status": "missing",
                    "relative_ts_energy_kcal_mol": None,
                    "barrier_kcal_mol": None,
                    "required_by_connectivity": True,
                }
                edge_records.append(record)
                records_by_pair[pair] = record
            layout_edges.append((left, right, "required-search"))

    supplied_positions = ensemble.metadata.get("minimum_plot_positions", {})
    if not isinstance(supplied_positions, Mapping):
        raise ValueError("minimum_plot_positions must be a mapping")
    positions = _normalise_positions(
        _minimum_positions(nodes, layout_edges, supplied_positions, nx)
    )

    row_count = len(ranked_nodes)
    figure_height = max(7.0, 0.52 * row_count + 3.4)
    table_weight = max(1.0, 0.55 + 0.30 * torsion_count)
    figure_width = max(11.5, 10.6 + 0.85 * torsion_count)
    figure, (axis, table_axis) = plt.subplots(
        1,
        2,
        figsize=(figure_width, figure_height),
        gridspec_kw={"width_ratios": (1.62, table_weight), "wspace": 0.08},
    )
    figure.patch.set_facecolor("white")
    axis.set_axis_off()
    table_axis.set_axis_off()
    axis.set_aspect("equal")
    axis.set_xlim(-1.30, 1.30)
    axis.set_ylim(-1.25, 1.25)

    status_style = {
        "confirmed": {"colour": "#315f87", "style": "-", "width": 2.2},
        "provisional": {"colour": "#7c828a", "style": (0, (2, 2)), "width": 1.8},
        "required-search": {"colour": "#9a6b32", "style": (0, (2, 2)), "width": 1.6},
        "stiff-separated": {"colour": "#7c828a", "style": (0, (6, 4)), "width": 1.35},
        "formal": {"colour": "#c9cdd2", "style": (0, (4, 4)), "width": 1.0},
    }
    draw_order = {
        "formal": 0,
        "stiff-separated": 1,
        "required-search": 2,
        "provisional": 3,
        "confirmed": 4,
    }
    ordered_edges = sorted(edge_records, key=lambda item: draw_order[item["status"]])
    label_positions: list[tuple[float, float]] = []
    for edge_index, record in enumerate(ordered_edges):
        left = np.asarray(positions[record["start"]], dtype=float)
        right = np.asarray(positions[record["end"]], dtype=float)
        style = status_style[record["status"]]
        axis.plot(
            [left[0], right[0]],
            [left[1], right[1]],
            color=style["colour"],
            linestyle=style["style"],
            linewidth=style["width"],
            zorder=1 + draw_order[record["status"]],
        )
        if record["status"] in {"formal", "stiff-separated", "required-search"}:
            continue
        midpoint = (left + right) / 2.0
        axis.scatter(
            [midpoint[0]],
            [midpoint[1]],
            marker="s",
            s=115,
            facecolor="white",
            edgecolor=style["colour"],
            linewidth=1.8,
            zorder=5,
        )
        tangent = right - left
        length = float(np.linalg.norm(tangent)) or 1.0
        normal = np.asarray((-tangent[1], tangent[0])) / length
        sign = -1.0 if edge_index % 2 else 1.0
        label_position = midpoint + sign * 0.105 * normal
        label_positions.append((float(label_position[0]), float(label_position[1])))
        if record["status"] == "provisional":
            label = "TS provisional"
        elif record["relative_ts_energy_kcal_mol"] is None:
            label = "TS"
        else:
            label = f'{record["relative_ts_energy_kcal_mol"]:.1f}'
        axis.text(
            label_position[0],
            label_position[1],
            label,
            ha="center",
            va="center",
            fontsize=9.0,
            fontstyle="italic" if record["status"] == "provisional" else "normal",
            color="#4f555e",
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "none", "alpha": 0.95},
            zorder=6,
        )

    for node in ranked_nodes:
        x_coord, y_coord = positions[node]
        axis.scatter(
            [x_coord],
            [y_coord],
            s=900,
            facecolor="#315f87",
            edgecolor="white",
            linewidth=2.2,
            zorder=7,
        )
        axis.scatter(
            [x_coord],
            [y_coord],
            s=900,
            facecolor="none",
            edgecolor="#233342",
            linewidth=0.9,
            zorder=8,
        )
        axis.text(
            x_coord,
            y_coord,
            editorial_name[node],
            ha="center",
            va="center",
            fontsize=12.0,
            fontweight="bold",
            color="white",
            zorder=9,
        )

    axis.text(0.0, 1.02, "a   Connection network", transform=axis.transAxes,
              ha="left", va="bottom", fontsize=13.0, fontweight="bold")
    axis.text(
        0.5,
        -0.035,
        "Square: transition state; number: E_TS relative to the absolute PES minimum / kcal mol⁻¹",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=8.8,
        color="#555b66",
    )
    axis.plot([0.03, 0.10], [-0.105, -0.105], transform=axis.transAxes,
              color="#315f87", linewidth=2.2, clip_on=False)
    axis.scatter([0.065], [-0.105], transform=axis.transAxes, marker="s", s=55,
                 facecolor="white", edgecolor="#315f87", linewidth=1.4,
                 clip_on=False, zorder=5)
    axis.text(0.12, -0.105, "confirmed TS", transform=axis.transAxes,
              ha="left", va="center", fontsize=8.8)
    axis.plot([0.38, 0.45], [-0.105, -0.105], transform=axis.transAxes,
              color="#9a6b32", linewidth=1.6, linestyle=(0, (2, 2)), clip_on=False)
    axis.text(0.47, -0.105, "required TS search", transform=axis.transAxes,
              ha="left", va="center", fontsize=8.8)
    if stiff_families:
        axis.plot([0.03, 0.10], [-0.15, -0.15], transform=axis.transAxes,
                  color="#7c828a", linewidth=1.35, linestyle=(0, (6, 4)), clip_on=False)
        axis.text(0.12, -0.15, "different stiff well", transform=axis.transAxes,
                  ha="left", va="center", fontsize=8.8)
    axis.plot([0.52, 0.59], [-0.15, -0.15], transform=axis.transAxes,
              color="#c9cdd2", linewidth=1.0, linestyle=(0, (4, 4)), clip_on=False)
    axis.text(0.61, -0.15, "formal connection", transform=axis.transAxes,
              ha="left", va="center", fontsize=8.8)

    table_axis.set_xlim(0.0, 1.0)
    table_axis.set_ylim(0.0, 1.0)
    table_axis.text(0.0, 1.02, "b   Minima and torsional coordinates",
                    ha="left", va="bottom", fontsize=13.0, fontweight="bold")
    torsion_x = tuple(np.linspace(0.48, 0.95, torsion_count)) if torsion_count else ()
    column_x = (0.02, 0.31, *torsion_x)
    headers = ("Minimum", "ΔE", *torsion_labels)
    bold_columns = {0}
    if stiff_torsion_indices:
        bold_columns.update(index + 2 for index in stiff_torsion_indices)
    elif emphasized_index is not None:
        bold_columns.add(emphasized_index + 2)
    for column, (x_coord, header) in enumerate(zip(column_x, headers)):
        table_axis.text(
            x_coord,
            0.935,
            header,
            ha="left" if column == 0 else "right",
            va="center",
            fontsize=9.5,
            fontweight="bold" if column in bold_columns else "normal",
        )
    table_axis.text(column_x[1], 0.890, "kcal mol⁻¹", ha="right", va="center",
                    fontsize=8.0, color="#666d76")
    for x_coord in column_x[2:]:
        table_axis.text(x_coord, 0.890, "degree", ha="right", va="center",
                        fontsize=8.0, color="#666d76")
    table_axis.plot([0.02, 0.95], [0.855, 0.855], color="#4b525b", linewidth=0.9)

    top_y, bottom_y = 0.800, 0.155
    row_gap = (top_y - bottom_y) / max(row_count - 1, 1)
    table_rows: list[dict[str, Any]] = []
    for index, node in enumerate(ranked_nodes):
        y_coord = top_y - index * row_gap
        relative_energy = (energies[node] - floor) * HARTREE_TO_KCAL_MOL
        row_torsions = torsions.get(node)
        cells = [editorial_name[node], f"{relative_energy:.1f}"]
        cells.extend(
            "—" if row_torsions is None else _format_angle_deg(value)
            for value in (row_torsions or (0.0,) * torsion_count)
        )
        for column, (x_coord, cell) in enumerate(zip(column_x, cells)):
            table_axis.text(
                x_coord,
                y_coord,
                cell,
                ha="left" if column == 0 else "right",
                va="center",
                fontsize=9.7,
                fontweight="bold" if column in bold_columns else "normal",
            )
        if index < row_count - 1:
            table_axis.plot([0.02, 0.95], [y_coord - row_gap / 2, y_coord - row_gap / 2],
                            color="#e0e2e5", linewidth=0.6)
        table_rows.append({
            "minimum_id": node,
            "minimum_name": editorial_name[node],
            "relative_energy_kcal_mol": relative_energy,
            "torsions_deg": None if row_torsions is None else list(row_torsions),
        })
    notes: list[str] = []
    if stiff_torsion_indices:
        notes.append(
            "Bold columns (stiff): "
            + ", ".join(torsion_labels[index] for index in stiff_torsion_indices)
        )
    elif emphasized_index is not None:
        notes.append(f"Bold column: {torsion_labels[emphasized_index]}")
    if stiff_families:
        family_members: dict[int, list[str]] = {}
        for node in ranked_nodes:
            family_members.setdefault(stiff_families[node], []).append(editorial_name[node])
        notes.append(
            "Low-energy stiff families: "
            + "; ".join(
                f"F{family}=" + ",".join(members)
                for family, members in sorted(family_members.items())
            )
        )
    if required_connections:
        notes.append(
            "Required TS searches: "
            + ", ".join(
                f"{editorial_name[left]}–{editorial_name[right]}"
                for left, right in required_connections
            )
        )
    table_axis.text(0.02, 0.075, "\n".join(notes), ha="left", va="center",
                    fontsize=8.6, color="#555b66", linespacing=1.4)

    figure_title = title or str(
        ensemble.metadata.get("figure_title", "RAMA minimum/TS connection network")
    )
    figure.suptitle(figure_title, x=0.5, y=0.985, fontsize=16.0, fontweight="bold")
    figure.text(
        0.5,
        0.018,
        "Minima are numbered strictly by increasing energy; internal IDs are retained only in the sidecar.",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#555b66",
    )
    figure.subplots_adjust(top=0.89, bottom=0.20, left=0.045, right=0.985)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    sidecar = {
        "schema": FIGURE_SCHEMA,
        "run_id": ensemble.run_id,
        "figure_title": figure_title,
        "only_one_imaginary_ts": bool(only_one_imaginary_ts),
        "minimum_torsion_labels": list(torsion_labels),
        "torsion_sequence_schema": TORSION_SEQUENCE_SCHEMA,
        "emphasized_torsion_index": emphasized_index,
        "stiff_torsion_indices": list(stiff_torsion_indices),
        "torsion_profiles": [
            profile.to_dict(stiff_bond_order_threshold=stiff_threshold)
            for profile in profiles
        ],
        "stiff_family_by_internal_id": stiff_families,
        "low_energy_network_complete": not required_connections,
        "required_connections": [
            {
                "start": left,
                "end": right,
                "start_name": editorial_name[left],
                "end_name": editorial_name[right],
            }
            for left, right in required_connections
        ],
        "minimum_name_by_internal_id": editorial_name,
        "minimum_rows": table_rows,
        "minimum_plot_positions": {
            node: [float(value) for value in positions[node]] for node in ranked_nodes
        },
        "ts_label_positions": [list(value) for value in label_positions],
        "edges": edge_records,
    }
    target.with_suffix(target.suffix + ".json").write_text(
        json.dumps(sidecar, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return target


def write_connection_network_bundle(
    ensemble: ReactionPathEnsemble,
    output_directory: str | Path,
    *,
    stem: str = "connection-network",
    formats: Sequence[str] = ("png", "pdf", "svg"),
    **figure_options: Any,
) -> tuple[Path, ...]:
    """Write the standard end-of-search figure bundle.

    The raster preview, vector manuscript files and their machine-readable
    sidecars are generated from the same ensemble and therefore share the same
    energy ranking, M1...Mn labels and layout.
    """

    directory = Path(output_directory)
    if not str(stem).strip() or Path(stem).name != stem:
        raise ValueError("figure bundle stem must be a nonempty file name")
    normalized_formats = tuple(str(value).lower().lstrip(".") for value in formats)
    if not normalized_formats or any(value not in {"png", "pdf", "svg"} for value in normalized_formats):
        raise ValueError("figure bundle formats must be PNG, PDF and/or SVG")
    if len(set(normalized_formats)) != len(normalized_formats):
        raise ValueError("figure bundle formats must be unique")
    return tuple(
        write_connection_network_figure(
            ensemble,
            directory / f"{stem}.{suffix}",
            **figure_options,
        )
        for suffix in normalized_formats
    )


__all__ = [
    "FIGURE_SCHEMA",
    "write_connection_network_bundle",
    "write_connection_network_figure",
]
