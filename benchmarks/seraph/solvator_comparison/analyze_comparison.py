"""Post-evaluate completed SOLVATOR and SENTINEL geometries and draw figures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import read_xyz_atoms_coords  # noqa: E402
from matrix_chem.topology.covalent_radii import covalent_radius  # noqa: E402
from matrix_chem.topology.elements import atomic_number  # noqa: E402


HERE = Path(__file__).resolve().parent
REFERENCE_DISTANCE_ANGSTROM = 2.70
XTB = shutil.which("xtb") or "/opt/homebrew/bin/xtb"
CASES = {
    "imidazole": {"solute_atoms": 9, "waters": 3},
    "uracil": {"solute_atoms": 12, "waters": 5},
}
METHODS = (
    ("solvator_quickdock", "SOLVATOR\nQUICKDOCK"),
    ("solvator_normaldock", "SOLVATOR\nNORMALDOCK"),
    ("sentinel_ga_unconstrained", "SENTINEL GA\nenergy only"),
    ("sentinel_ga", "SENTINEL GA\ncomplete shell"),
)


def _xyz(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    elements, coordinates, _comment = read_xyz_atoms_coords(path)
    return tuple(elements), np.asarray(coordinates, dtype=float)


def _water_coverages(coordinates: np.ndarray, solute_atoms: int) -> np.ndarray:
    solute = coordinates[:solute_atoms]
    waters = coordinates[solute_atoms:].reshape(-1, 3, 3)
    values = []
    for water in waters:
        distance = np.linalg.norm(
            water[:, None, :] - solute[None, :, :],
            axis=2,
        )
        coordination = 1.0 / (
            1.0 + (distance / REFERENCE_DISTANCE_ANGSTROM) ** 6
        )
        values.append(float(np.max(coordination)))
    return np.asarray(values)


def _xtb_energy(path: Path) -> float:
    with tempfile.TemporaryDirectory(prefix="seraph-xtb-") as temporary:
        work = Path(temporary)
        local = work / "structure.xyz"
        shutil.copy2(path, local)
        result = subprocess.run(
            (XTB, local.name, "--gfn", "2", "--sp"),
            cwd=work,
            check=True,
            capture_output=True,
            text=True,
        )
        match = re.findall(r"TOTAL ENERGY\s+([-+0-9.Ee]+)\s+Eh", result.stdout)
        if not match:
            raise RuntimeError(f"xTB energy is absent for {path}")
        return float(match[-1])


def _fragment_energy(elements: tuple[str, ...], coordinates: np.ndarray) -> float:
    with tempfile.TemporaryDirectory(prefix="seraph-fragment-") as temporary:
        path = Path(temporary) / "fragment.xyz"
        lines = [str(len(elements)), "cluster-geometry fragment"]
        lines.extend(
            f"{symbol:2s} {xyz[0]: .12f} {xyz[1]: .12f} {xyz[2]: .12f}"
            for symbol, xyz in zip(elements, coordinates, strict=True)
        )
        path.write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )
        return _xtb_energy(path)


def _wall_seconds(path: Path) -> float | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.findall(
        r"Time needed for microsolvation\s+:\s+\.*\s*([0-9.]+)\s*s",
        text,
    )
    return None if not match else float(match[-1])


def _incremental_interactions(path: Path) -> list[float]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    return [
        float(value)
        for value in re.findall(
            r"LOWEST INTERACTION ENERGY:\s+([-+0-9.Ee]+)\s+kcal/mol",
            text,
        )
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bonded(left: str, right: str, distance: float) -> bool:
    left_radius = covalent_radius(atomic_number(left) or 0) or 0.75
    right_radius = covalent_radius(atomic_number(right) or 0) or 0.75
    return distance <= 1.22 * (left_radius + right_radius)


def _draw_structure(axis, elements: tuple[str, ...], coordinates: np.ndarray, solute_atoms: int) -> None:
    colors = {"C": "#444444", "N": "#3156a4", "O": "#c9362b", "H": "#dedede"}
    sizes = {"C": 42, "N": 52, "O": 58, "H": 18}
    azimuth = np.deg2rad(-55.0)
    elevation = np.deg2rad(24.0)
    horizontal = np.asarray((-np.sin(azimuth), np.cos(azimuth), 0.0))
    vertical = np.asarray(
        (
            -np.sin(elevation) * np.cos(azimuth),
            -np.sin(elevation) * np.sin(azimuth),
            np.cos(elevation),
        )
    )
    projected = np.column_stack(
        (coordinates @ horizontal, coordinates @ vertical)
    )
    for left in range(len(elements)):
        for right in range(left):
            distance = float(np.linalg.norm(coordinates[left] - coordinates[right]))
            if _bonded(elements[left], elements[right], distance):
                segment = projected[[left, right]]
                axis.plot(
                    segment[:, 0],
                    segment[:, 1],
                    color="#777777",
                    linewidth=0.9,
                    zorder=1,
                )
    waters = coordinates[solute_atoms:].reshape(-1, 3, 3)
    solute = coordinates[:solute_atoms]
    for molecule, water in enumerate(waters):
        distance = np.linalg.norm(water[:, None, :] - solute[None, :, :], axis=2)
        water_atom, solute_atom = np.unravel_index(np.argmin(distance), distance.shape)
        atom_indices = (
            solute_atoms + molecule * 3 + water_atom,
            solute_atom,
        )
        segment = projected[list(atom_indices)]
        axis.plot(
            segment[:, 0],
            segment[:, 1],
            color="#2a9d8f",
            linestyle="--",
            linewidth=0.8,
            zorder=0,
        )
    for symbol in ("C", "N", "O", "H"):
        indices = [index for index, value in enumerate(elements) if value == symbol]
        if indices:
            axis.scatter(
                projected[indices, 0],
                projected[indices, 1],
                s=sizes[symbol],
                c=colors[symbol],
                edgecolors="#222222",
                linewidths=0.25,
                zorder=2,
            )
    axis.set_axis_off()
    axis.set_aspect("equal", adjustable="box")
    center = 0.5 * (np.min(projected, axis=0) + np.max(projected, axis=0))
    half_width = 0.62 * max(float(np.max(np.ptp(projected, axis=0))), 1.0)
    axis.set_xlim(center[0] - half_width, center[0] + half_width)
    axis.set_ylim(center[1] - half_width, center[1] + half_width)


def _figures(records: list[dict[str, object]]) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup = {(item["solute"], item["method"]): item for item in records}
    figure_methods = tuple(
        item
        for item in METHODS
        if any((solute, item[0]) in lookup for solute in CASES)
    )
    structures = plt.figure(figsize=(4.1 * len(figure_methods), 7.2))
    for row, (solute, policy) in enumerate(CASES.items()):
        for column, (method, title) in enumerate(figure_methods):
            axis = structures.add_subplot(
                2,
                len(figure_methods),
                row * len(figure_methods) + column + 1,
            )
            record = lookup.get((solute, method))
            if record is None:
                axis.text(
                    0.5,
                    0.5,
                    "not completed",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                )
                axis.set_axis_off()
            else:
                elements, coordinates = _xyz(ROOT / str(record["xyz"]))
                _draw_structure(axis, elements, coordinates, int(policy["solute_atoms"]))
                axis.text(
                    0.02,
                    0.02,
                    f"$C_{{shell}}$={record['direct_shell_coverage']:.3f}",
                    transform=axis.transAxes,
                    fontsize=9,
                )
            if row == 0:
                axis.set_title(title, fontsize=11)
            if column == 0:
                axis.text(
                    -0.08,
                    0.5,
                    f"{solute}·(H$_2$O)$_{{{policy['waters']}}}$",
                    transform=axis.transAxes,
                    rotation=90,
                    va="center",
                    fontsize=11,
                )
    structures.subplots_adjust(
        left=0.07,
        right=0.99,
        bottom=0.03,
        top=0.92,
        wspace=0.02,
        hspace=0.04,
    )
    structure_path = HERE / "comparison_structures.png"
    structures.savefig(structure_path, dpi=260, bbox_inches="tight")
    plt.close(structures)

    metrics, axes = plt.subplots(3, 2, figsize=(10.5, 9.4))
    method_colors = {
        "solvator_quickdock": "#457b9d",
        "solvator_normaldock": "#e9c46a",
        "sentinel_ga_unconstrained": "#6a994e",
        "sentinel_ga": "#e76f51",
    }
    for column, (solute, policy) in enumerate(CASES.items()):
        available = [
            lookup[(solute, method)]
            for method, _title in METHODS
            if (solute, method) in lookup
        ]
        labels = [str(item["short_label"]) for item in available]
        colors = [method_colors[str(item["method"])] for item in available]
        axes[0, column].bar(
            labels,
            [float(item["gfn2_interaction_kcal_per_mol"]) for item in available],
            color=colors,
        )
        axes[0, column].axhline(0.0, color="#333333", linewidth=0.7)
        axes[0, column].set_title(solute)
        axes[0, column].set_ylabel(
            "GFN2-xTB interaction\n(kcal mol$^{-1}$)" if column == 0 else ""
        )
        for method_index, item in enumerate(available):
            values = np.asarray(item["per_water_coverage"], dtype=float)
            axes[1, column].scatter(
                np.full(len(values), method_index),
                values,
                color=colors[method_index],
                s=28,
                zorder=2,
            )
            axes[1, column].hlines(
                float(np.min(values)),
                method_index - 0.28,
                method_index + 0.28,
                color="#111111",
                linewidth=1.1,
            )
        axes[1, column].set_xticks(range(len(labels)), labels)
        axes[1, column].set_ylim(0.0, 1.03)
        axes[1, column].axhline(0.5, color="#777777", linestyle="--", linewidth=0.8)
        axes[1, column].set_ylabel("per-water direct coverage" if column == 0 else "")
        axes[1, column].set_xlabel("method")
        timed = [item for item in available if item["wall_seconds"] is not None]
        timed_labels = [str(item["short_label"]) for item in timed]
        timed_colors = [method_colors[str(item["method"])] for item in timed]
        timed_seconds = [float(item["wall_seconds"]) for item in timed]
        axes[2, column].bar(timed_labels, timed_seconds, color=timed_colors)
        axes[2, column].set_yscale("log")
        axes[2, column].set_ylabel("wall time (s, log scale)" if column == 0 else "")
        axes[2, column].set_xlabel("method")
        for index, seconds in enumerate(timed_seconds):
            axes[2, column].text(
                index,
                seconds * 1.08,
                f"{seconds:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    metrics.tight_layout()
    metrics_path = HERE / "comparison_metrics.png"
    metrics.savefig(metrics_path, dpi=260, bbox_inches="tight")
    plt.close(metrics)
    return structure_path, metrics_path


def main() -> None:
    ga_results = json.loads((HERE / "sentinel_ga_results.json").read_text(encoding="utf-8"))
    unconstrained_results = json.loads(
        (HERE / "sentinel_ga_results_unconstrained.json").read_text(encoding="utf-8")
    )
    ga_lookup = {
        ("sentinel_ga", item["solute"]): item for item in ga_results["cases"]
    }
    ga_lookup.update(
        {
            ("sentinel_ga_unconstrained", item["solute"]): item
            for item in unconstrained_results["cases"]
        }
    )
    records = []
    labels = {
        "solvator_quickdock": "QUICK",
        "solvator_normaldock": "NORMAL",
        "sentinel_ga_unconstrained": "GA free",
        "sentinel_ga": "GA shell",
    }
    for solute, policy in CASES.items():
        solute_path = (
            ROOT
            / "packages/matrix-morpheus/src/matrix_morpheus/data/se_geometries/xyz"
            / f"{solute}.xyz"
        )
        solute_energy = _xtb_energy(solute_path)
        for method, _title in METHODS:
            path = HERE / f"{solute}_{policy['waters']}w_{method}.xyz"
            if not path.is_file():
                continue
            _structure_elements, coordinates = _xyz(path)
            coverage = _water_coverages(coordinates, int(policy["solute_atoms"]))
            cluster_energy = _xtb_energy(path)
            solvent_start = int(policy["solute_atoms"])
            water_coordinates = coordinates[solvent_start:].reshape(-1, 3, 3)
            water_energy = sum(
                _fragment_energy(("O", "H", "H"), water)
                for water in water_coordinates
            )
            interaction = (
                cluster_energy
                - solute_energy
                - water_energy
            ) * 627.5094740631
            raw_output = HERE / f"{solute}_{policy['waters']}w_{method}.out"
            is_ga = method.startswith("sentinel_ga")
            input_name = (
                None
                if is_ga
                else (
                    f"{solute}_{policy['waters']}w_"
                    f"{'quickdock' if method == 'solvator_quickdock' else 'normaldock'}.inp"
                )
            )
            raw_input = None if input_name is None else HERE / input_name
            ga = ga_lookup.get((method, solute), {}) if is_ga else {}
            records.append(
                {
                    "solute": solute,
                    "water_count": int(policy["waters"]),
                    "method": method,
                    "short_label": labels[method],
                    "xyz": str(path.relative_to(ROOT)),
                    "direct_shell_coverage": float(np.min(coverage)),
                    "per_water_coverage": coverage.tolist(),
                    "gfn2_cluster_energy_hartree": cluster_energy,
                    "gfn2_interaction_kcal_per_mol": interaction,
                    "wall_seconds": (
                        float(ga["wall_seconds"])
                        if ga
                        else _wall_seconds(raw_output)
                    ),
                    "evaluations": int(ga["evaluations"]) if ga else None,
                    "backend_evaluations": (
                        int(ga["backend_evaluations"]) if ga else None
                    ),
                    "solvator_incremental_interaction_kcal_per_mol": (
                        _incremental_interactions(raw_output)
                        if not ga
                        else []
                    ),
                    "input_sha256": (
                        _sha256(raw_input)
                        if raw_input is not None and raw_input.is_file()
                        else None
                    ),
                    "output_sha256": (
                        _sha256(raw_output) if raw_output.is_file() else None
                    ),
                    "xyz_sha256": _sha256(path),
                }
            )
    structure_path, metrics_path = _figures(records)
    result = {
        "schema": "matrix.seraph.solvator_comparison.v1",
        "common_post_evaluation": {
            "model": "GFN2-xTB vacuum single point on each constructed geometry",
            "xtb_version": "6.7.1 (edcfbbe)",
            "interaction_definition": (
                "cluster minus solute and isolated solvent fragments at their "
                "cluster geometries"
            ),
        },
        "external_solvator": {
            "program": "ORCA",
            "version": "6.1.1 RELEASE",
            "host": "oracle.sns.it",
        },
        "coverage_reference_distance_angstrom": REFERENCE_DISTANCE_ANGSTROM,
        "records": records,
        "figures": [
            str(structure_path.relative_to(ROOT)),
            str(metrics_path.relative_to(ROOT)),
        ],
    }
    path = HERE / "comparison_results.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
