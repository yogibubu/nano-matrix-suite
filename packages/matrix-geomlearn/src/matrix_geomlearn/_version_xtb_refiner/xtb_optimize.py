"""Generate an audited GFN2-xTB geometry set from the cleaned HPCS2 inputs."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from .chemistry import Atom, infer_bonds, valence_angles


ELECTRONIC_STATES = {
    "formyl cation": {"charge": 1, "uhf": 0},
    "protonated cyanogen": {"charge": 1, "uhf": 0},
    "sulfonium": {"charge": 1, "uhf": 0},
    "phenyl radical": {"charge": 0, "uhf": 1},
}


def read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    count = int(lines[0].strip())
    rows = [line.split() for line in lines[2 : 2 + count]]
    if len(rows) != count or any(len(row) < 4 for row in rows):
        raise ValueError(f"Invalid XYZ: {path}")
    return [row[0] for row in rows], np.asarray([[float(x) for x in row[1:4]] for row in rows])


def atoms(symbols: list[str], xyz: np.ndarray) -> list[Atom]:
    return [Atom(symbol, tuple(map(float, point))) for symbol, point in zip(symbols, xyz)]


def kabsch_rmsd(mobile: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        mobile, reference = mobile[mask], reference[mask]
    x, y = mobile - mobile.mean(0), reference - reference.mean(0)
    u, _, vh = np.linalg.svd(x.T @ y)
    correction = np.ones(3)
    correction[-1] = np.sign(np.linalg.det(u @ vh))
    aligned = x @ (u @ np.diag(correction) @ vh)
    return float(np.sqrt(np.mean(np.sum((aligned - y) ** 2, axis=1))))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def angle(xyz: np.ndarray, indices: tuple[int, int, int]) -> float:
    i, j, k = indices
    u, v = xyz[i] - xyz[j], xyz[k] - xyz[j]
    cosine = float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-15))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def metrics(source: np.ndarray, target: np.ndarray, bonds: list[tuple[int, int]]) -> dict[str, float]:
    angles = valence_angles(len(source), bonds)
    bond_errors = [abs(distance(source[i], source[j]) - distance(target[i], target[j])) for i, j in bonds]
    angle_errors = [abs(angle(source, q) - angle(target, q)) for q in angles]
    return {
        "bond_mae_angstrom": float(np.mean(bond_errors)) if bond_errors else 0.0,
        "bond_rmse_angstrom": float(np.sqrt(np.mean(np.square(bond_errors)))) if bond_errors else 0.0,
        "angle_mae_degrees": float(np.mean(angle_errors)) if angle_errors else 0.0,
        "angle_rmse_degrees": float(np.sqrt(np.mean(np.square(angle_errors)))) if angle_errors else 0.0,
    }


def optimize_one(record: dict[str, Any], xtb: Path, output: Path, keep_logs: bool) -> dict[str, Any]:
    name = record["name"]
    state = ELECTRONIC_STATES.get(name, {"charge": 0, "uhf": 0})
    source_symbols = list(record["symbols"])
    source_xyz = np.asarray(record["hpcs2"], dtype=float)
    target_xyz = np.asarray(record["pcs2"], dtype=float)
    source_bonds = sorted(tuple(row["atoms"]) for row in record["bonds"])
    result: dict[str, Any] = {"name": name, **state, "status": "failed"}
    with tempfile.TemporaryDirectory(prefix="geometry-refiner-xtb-") as tmp:
        work = Path(tmp)
        input_path = work / "input.xyz"
        rows = [str(len(source_symbols)), f"HPCS2 start for {name}"]
        rows += [f"{s:<2s} {x: .12f} {y: .12f} {z: .12f}" for s, (x, y, z) in zip(source_symbols, source_xyz)]
        input_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        command = [
            str(xtb), input_path.name, "--gfn", "2", "--opt", "tight",
            "--chrg", str(state["charge"]), "--uhf", str(state["uhf"]), "--parallel", "1",
        ]
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "1", "OMP_STACKSIZE": "1G", "MKL_NUM_THREADS": "1"})
        completed = subprocess.run(command, cwd=work, env=env, text=True, capture_output=True)
        log = completed.stdout + "\n" + completed.stderr
        if keep_logs:
            (output / "logs").mkdir(parents=True, exist_ok=True)
            (output / "logs" / f"{name}.out").write_text(log, encoding="utf-8")
        result["returncode"] = completed.returncode
        result["normal_termination"] = "normal termination of xtb" in log
        result["optimization_converged"] = "GEOMETRY OPTIMIZATION CONVERGED" in log
        energy_match = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)", log)
        if energy_match:
            result["energy_hartree"] = float(energy_match[-1])
        gradient_match = re.findall(r"GRADIENT NORM\s+(\d+\.\d+)", log)
        if gradient_match:
            result["final_gradient_norm_hartree_per_bohr"] = float(gradient_match[-1])
        optimized_path = work / "xtbopt.xyz"
        if completed.returncode != 0 or not result["optimization_converged"] or not optimized_path.exists():
            result["reason"] = "xtb_failed_or_not_converged"
            return result
        try:
            symbols, optimized = read_xyz(optimized_path)
        except Exception as error:
            result["reason"] = f"invalid_output: {error}"
            return result
        if symbols != source_symbols or optimized.shape != source_xyz.shape or not np.isfinite(optimized).all():
            result["reason"] = "atom_identity_order_or_coordinates_changed"
            return result
        optimized_bonds = sorted(infer_bonds(atoms(symbols, optimized)))
        if optimized_bonds != source_bonds:
            result["reason"] = "covalent_connectivity_changed"
            result["removed_bonds"] = sorted([list(x) for x in set(source_bonds) - set(optimized_bonds)])
            result["added_bonds"] = sorted([list(x) for x in set(optimized_bonds) - set(source_bonds)])
            return result
        heavy = np.asarray([symbol != "H" for symbol in symbols])
        result["rmsd_to_hpcs2_angstrom"] = kabsch_rmsd(optimized, source_xyz)
        result["rmsd_to_pcs2_angstrom"] = kabsch_rmsd(optimized, target_xyz)
        result["heavy_atom_rmsd_to_hpcs2_angstrom"] = kabsch_rmsd(optimized, source_xyz, heavy)
        result["heavy_atom_rmsd_to_pcs2_angstrom"] = kabsch_rmsd(optimized, target_xyz, heavy)
        result.update(metrics(optimized, target_xyz, source_bonds))
        result["status"] = "usable"
        result["reason"] = "converged_and_connectivity_preserved"
        xyz_dir = output / "geometries"
        xyz_dir.mkdir(parents=True, exist_ok=True)
        rows = [str(len(symbols)), f"GFN2-xTB 6.7.1 tight; charge={state['charge']}; uhf={state['uhf']}; source={name}"]
        rows += [f"{s:<2s} {x: .12f} {y: .12f} {z: .12f}" for s, (x, y, z) in zip(symbols, optimized)]
        (xyz_dir / f"{name}.xyz").write_text("\n".join(rows) + "\n", encoding="utf-8")
        return result


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [row for row in rows if row["status"] == "usable"]
    summary: dict[str, Any] = {
        "method": "GFN2-xTB 6.7.1 gas-phase geometry optimization, tight convergence",
        "input": "cleaned HPCS2 subset paired to PCS2",
        "counts": {"requested": len(rows), "usable": len(usable), "excluded": len(rows) - len(usable)},
        "exclusion_reasons": {},
        "electronic_state_overrides": ELECTRONIC_STATES,
    }
    for row in rows:
        if row["status"] != "usable":
            reason = row.get("reason", "unknown")
            summary["exclusion_reasons"][reason] = summary["exclusion_reasons"].get(reason, 0) + 1
    for key in (
        "rmsd_to_pcs2_angstrom", "heavy_atom_rmsd_to_pcs2_angstrom", "bond_mae_angstrom",
        "bond_rmse_angstrom", "angle_mae_degrees", "angle_rmse_degrees",
        "final_gradient_norm_hartree_per_bohr",
    ):
        values = np.asarray([row[key] for row in usable], dtype=float)
        if values.size:
            summary[key] = {
                "mean": float(values.mean()), "median": float(np.median(values)),
                "max": float(values.max()), "p95": float(np.percentile(values, 95)),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/lcb25.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/xtb"))
    parser.add_argument("--xtb", type=Path, default=Path.home() / ".local/share/mamba/envs/.xtb-env/bin/xtb")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--no-logs", action="store_true")
    args = parser.parse_args()
    if not args.xtb.is_file():
        raise FileNotFoundError(f"xTB executable not found: {args.xtb}")
    records = [json.loads(line) for line in args.dataset.open(encoding="utf-8")]
    if args.names:
        selected = set(args.names)
        records = [record for record in records if record["name"] in selected]
        missing = selected - {record["name"] for record in records}
        if missing:
            raise ValueError(f"Unknown molecule names: {sorted(missing)}")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(optimize_one, r, args.xtb, args.output, not args.no_logs): r["name"] for r in records}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(json.dumps({key: row.get(key) for key in ("name", "status", "reason")}), flush=True)
    rows.sort(key=lambda row: row["name"])
    audit = {"summary": aggregate(rows), "molecules": rows}
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    (args.output / "README.md").write_text(
        "# GFN2-xTB geometries\n\n"
        "Gas-phase GFN2-xTB 6.7.1 optimizations at tight convergence, starting from the cleaned HPCS2 set. "
        "Only normally terminated geometries preserving atom identity, ordering, and covalent connectivity are in `geometries/`. "
        "See `audit.json` for per-molecule provenance, electronic state, convergence, RMSDs, and internal-coordinate errors.\n",
        encoding="utf-8",
    )
    print(json.dumps(audit["summary"], indent=2))


if __name__ == "__main__":
    main()
