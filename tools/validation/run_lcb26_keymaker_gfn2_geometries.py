"""Add PCS2- or BDPCS3-seeded KeyMaker/MATRIX-GFN2 minima incrementally."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from matrix_chem import read_xyz_atoms_coords, write_xyz
from matrix_chem.topology.elements import atomic_number
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save_manifest(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _keymaker_optimize_with_restarts(source: Path, work: Path, *, charge: int,
                                     multiplicity: int, max_restarts: int = 3) -> tuple[Path, dict, dict, int]:
    atoms, _, _ = read_xyz_atoms_coords(source)
    current_source = source
    for attempt in range(max_restarts + 1):
        stage = work if attempt == 0 else work / f"restart_{attempt}"
        stage.mkdir(parents=True, exist_ok=True)
        candidate = stage / "optimized.xyz"
        summary_path = stage / "matrix_gfn2_cartesian-preoptimization" / "optimizer_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            if summary.get("converged") and candidate.is_file():
                return candidate, {"route": "matrix_gfn2_cartesian",
                                   "summary_path": str(summary_path)}, summary, attempt
            if summary.get("status") != "max_steps":
                raise RuntimeError(f"KeyMaker stopped without a restartable geometry: {summary.get('status')}")
        else:
            try:
                result = KeymakerPipeline._preoptimize_cartesian_geometry(
                    current_source, output_xyz=candidate, charge=charge,
                    multiplicity=multiplicity,
                )
            except RuntimeError:
                if not summary_path.is_file():
                    raise
                summary = json.loads(summary_path.read_text())
                if summary.get("status") != "max_steps":
                    raise
            else:
                summary = json.loads(Path(result["summary_path"]).read_text())
                if result["route"] != "matrix_gfn2_cartesian":
                    raise RuntimeError("KeyMaker did not select resident MATRIX-GFN2")
                if summary.get("converged"):
                    return candidate, result, summary, attempt
        if attempt == max_restarts:
            break
        next_source = work / f"restart_{attempt + 1}" / "seed.xyz"
        next_source.parent.mkdir(parents=True, exist_ok=True)
        write_xyz(next_source, atoms, summary["final_coordinates_angstrom"],
                  comment=f"MATRIX-GFN2 restart after {attempt + 1} KeyMaker stage(s)")
        current_source = next_source
    raise RuntimeError(f"MATRIX-GFN2 did not converge after {max_restarts + 1} KeyMaker stages")


def run(lcb26_root: Path, run_root: Path, *, limit: int | None = None,
        source_level: str = "PCS2") -> dict:
    lcb26_root = lcb26_root.resolve(strict=True)
    if source_level == "PCS2":
        sources = sorted((lcb26_root / "geometries" / "PCS2").glob("*.xyz"))
        destination = lcb26_root / "geometries" / "XTB"
    elif source_level == "BDPCS3":
        reference_manifest = json.loads(
            (lcb26_root / "geometries" / "BDPCS3" / "manifest.json").read_text()
        )
        sources = [lcb26_root.parent.parent / record["target_xyz"]
                   for record in reference_manifest["records"]]
        if (len(sources) != reference_manifest["record_count"]
                or any(not source.is_file() for source in sources)):
            raise ValueError("BDPCS3 selection is incomplete or has changed")
        destination = lcb26_root / "geometries" / "XTB_BDPCS3"
    else:
        raise ValueError(f"Unsupported source level: {source_level}")
    if not sources:
        raise FileNotFoundError(f"LCB26 has no {source_level} source geometries")
    destination.mkdir(parents=True, exist_ok=True)
    run_root.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "keymaker_matrix_gfn2_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema") != "lcb26.keymaker_matrix_gfn2_geometries.v1":
            raise ValueError("Unknown existing XTB geometry manifest")
        if manifest.get("source_dataset") != source_level:
            raise ValueError("Existing XTB geometry manifest has another reference level")
    else:
        manifest = {
            "schema": "lcb26.keymaker_matrix_gfn2_geometries.v1",
            "source_dataset": source_level,
            "output_dataset": "XTB",
            "method": "MATRIX-GFN2",
            "producer": (
                "matrix_gui.owner_engines.keymaker_pipeline."
                "KeymakerPipeline._preoptimize_cartesian_geometry"
            ),
            "nn_enabled": False,
            "records": {},
        }
    attempted = 0
    for source in sources:
        if limit is not None and attempted >= limit:
            break
        name = source.stem
        target = destination / source.name
        input_hash = _sha256(source)
        record = manifest["records"].get(name)
        if record and record.get("status") == "completed":
            if (record.get("source_sha256") != input_hash or not target.is_file()
                    or record.get("output_sha256") != _sha256(target)):
                raise ValueError(f"Existing LCB26 XTB record changed: {name}")
            continue
        if target.exists():
            raise FileExistsError(f"Untracked XTB geometry would be overwritten: {target}")
        attempted += 1
        work = run_root / name
        work.mkdir(parents=True, exist_ok=True)
        if source_level == "PCS2":
            metadata_path = lcb26_root / "enriched" / "PCS2" / f"{name}.cm5_mayer.json"
            if not metadata_path.is_file():
                raise FileNotFoundError(f"Missing charge/multiplicity metadata: {name}")
            metadata = json.loads(metadata_path.read_text())
            charge = int(metadata["molecular_charge"])
            multiplicity = int(metadata["multiplicity"])
        else:
            atoms, _, _ = read_xyz_atoms_coords(source)
            charge = 0
            multiplicity = 1 if sum(atomic_number(atom) for atom in atoms) % 2 == 0 else 2
        try:
            candidate, result, summary, restart_count = _keymaker_optimize_with_restarts(
                source, work, charge=charge, multiplicity=multiplicity,
            )
            old_atoms, old_xyz, _ = read_xyz_atoms_coords(source)
            new_atoms, new_xyz, _ = read_xyz_atoms_coords(candidate)
            if old_atoms != new_atoms or old_xyz.shape != new_xyz.shape:
                raise RuntimeError("Atom identity or ordering changed")
            if not np.all(np.isfinite(new_xyz)):
                raise RuntimeError("Optimized geometry contains nonfinite coordinates")
            separation = np.linalg.norm(new_xyz[:, None] - new_xyz[None, :], axis=-1)
            if len(new_xyz) > 1 and np.min(separation[np.triu_indices(len(new_xyz), 1)]) < 0.45:
                raise RuntimeError("Optimized geometry contains overlapping atoms")
            temporary = destination / f".{name}.xyz.tmp"
            shutil.copy2(candidate, temporary)
            os.replace(temporary, target)
            manifest["records"][name] = {
                "status": "completed",
                "source_sha256": input_hash,
                "output_sha256": _sha256(target),
                "charge": charge,
                "multiplicity": multiplicity,
                "electronic_state_source": (
                    "LCB26 PCS2 metadata" if source_level == "PCS2"
                    else "neutral state; multiplicity from electron parity"
                ),
                "optimizer_status": summary["status"],
                "optimizer_summary": str(Path(result["summary_path"]).resolve()),
                "restart_count": restart_count,
                "steps": summary.get("gaussian_equivalent_steps"),
                "final_energy_hartree": summary.get("final_energy_hartree"),
                "final_gradient_inf_norm": summary.get("final_gradient_inf_norm"),
            }
            print(f"{name}: completed, {summary.get('gaussian_equivalent_steps')} steps", flush=True)
        except Exception as exc:
            manifest["records"][name] = {
                "status": "failed", "source_sha256": input_hash,
                "charge": charge, "multiplicity": multiplicity,
                "error": str(exc),
            }
            print(f"{name}: FAILED: {exc}", flush=True)
        _save_manifest(manifest_path, manifest)
    counts = {status: sum(value["status"] == status for value in manifest["records"].values())
              for status in ("completed", "failed")}
    return {"source_count": len(sources), "attempted_this_run": attempted,
            **counts, "manifest": str(manifest_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcb26-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--source-level", choices=("PCS2", "BDPCS3"), default="PCS2")
    args = parser.parse_args()
    print(json.dumps(run(args.lcb26_root, args.run_root, limit=args.limit,
                         source_level=args.source_level), indent=2))


if __name__ == "__main__":
    main()
