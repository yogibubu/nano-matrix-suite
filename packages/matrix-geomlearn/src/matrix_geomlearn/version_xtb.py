"""Native xTB-to-PCS2 geometry correction component.

This module is deliberately independent of LINK, KeyMaker, or the command-line
interface.  Any nano-MATRIX tool can call :func:`predict_version_xtb` with an
element list and Cartesian coordinates and receive the same three-seed
valence model plus the signed core--valence correction.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ._version_xtb_refiner.chemistry import (
    Atom, ELEMENTS, atom_descriptors, distance, hydrogen_bond_candidates,
    infer_bonds, pauling_bond_order, valence_angles, valence_quartets,
)
from ._version_xtb_refiner.data import tensorize
from ._version_xtb_refiner.model import GeometryRefiner
from .version_xtb_cv import cv

_MODEL_DIR = Path(__file__).resolve().parent / "models" / "version_xtb"
_L0_MODEL_DIR = Path(__file__).resolve().parent / "models" / "l0"


def _record(symbols: Sequence[str], coordinates: np.ndarray) -> dict:
    symbols = list(symbols)
    xyz = np.asarray(coordinates, dtype=float)
    if xyz.ndim != 2 or xyz.shape != (len(symbols), 3):
        raise ValueError("coordinates must have shape (len(symbols), 3)")
    if not np.isfinite(xyz).all():
        raise ValueError("coordinates must be finite and expressed in angstroms")
    atoms = [Atom(s, tuple(p)) for s, p in zip(symbols, xyz)]
    if any(s not in ELEMENTS for s in symbols):
        raise ValueError("unsupported element in version_xtb model")
    bonds = infer_bonds(atoms)
    if not bonds:
        raise ValueError("no covalent bonds detected")
    hb = hydrogen_bond_candidates(atoms, bonds)
    rows = {
        "name": "in_memory",
        "symbols": symbols,
        "hpcs2": xyz.tolist(),
        "pcs2": xyz.tolist(),
        "atomic_numbers": [a.atomic_number for a in atoms],
        "masses": [a.mass for a in atoms],
        "bonds": [{"atoms": [i, j], "distance": distance(atoms[i], atoms[j]),
                   "pauling_order": pauling_bond_order(atoms[i], atoms[j], .30)}
                  for i, j in bonds],
        "angles": [list(a) for a in valence_angles(len(atoms), bonds)],
        "quartets": [list(q) for q in valence_quartets(len(atoms), bonds)],
        "hydrogen_bonds": hb,
        "atom_descriptors": atom_descriptors(atoms, bonds, .30, hb),
    }
    return rows


def _load_ensemble(model_dir: Path):
    manifest_path = model_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    models = []
    for checkpoint in manifest["checkpoints"]:
        path = model_dir / checkpoint["file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != checkpoint["sha256"]:
            raise ValueError(f"version_xtb checkpoint hash mismatch: {path.name}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = GeometryRefiner(**saved["model_config"])
        model.load_state_dict(saved["model"])
        model.eval()
        models.append((checkpoint["seed"], model))
    return manifest, models


@torch.no_grad()
def predict_version_xtb(
    symbols: Sequence[str], coordinates: np.ndarray, *, model_dir: Path | None = None,
    threads: int | None = None,
) -> dict:
    """Predict corrected bonds and angles from a native MATRIX-GFN2 geometry.

    The returned dictionary contains source values, ensemble means, seed spread,
    and the signed CV-restored targets.  Coordinates are not modified here;
    callers that need Cartesian realization should pass these targets to the
    existing ``matrix_geomlearn.postprocess.realize_internal_coordinates``.
    """
    if threads is not None:
        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
    root = _MODEL_DIR if model_dir is None else Path(model_dir)
    return _predict_with_root(symbols, coordinates, root=root, threads=None)


@torch.no_grad()
def _predict_with_root(symbols: Sequence[str], coordinates: np.ndarray, *, root: Path,
                       threads: int | None = None) -> dict:
    if threads is not None:
        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
    manifest, models = _load_ensemble(root)
    record = _record(symbols, coordinates)
    sample = tensorize(record, torch.device("cpu"))
    outputs = []
    for _, model in models:
        outputs.append(model(sample["z"], sample["mass"], sample["descriptors"], sample["source"],
                             sample["bonds"], sample["bond_orders"], sample["angles"], sample["hydrogen_bonds"],
                             sample["hydrogen_bond_features"], sample["batch"], sample["quartets"],
                             precise_coordinates=sample["source_precise"]))
    result = {"model_id": root.name, "seeds": [s for s, _ in models],
              "units": {"bonds": "angstrom", "angles": "degree"},
              "bonds": [], "angles": [], "warnings": []}
    source_xyz = sample["source_precise"]
    for kind, key, factor in (("bonds", "bond_correction", 1.0),
                              ("angles", "angle_correction", 180.0 / math.pi)):
        ids = sample[kind]
        if kind == "bonds":
            source = torch.linalg.vector_norm(source_xyz[ids[:, 0]] - source_xyz[ids[:, 1]], dim=-1)
        else:
            a = source_xyz[ids[:, 0]] - source_xyz[ids[:, 1]]
            b = source_xyz[ids[:, 2]] - source_xyz[ids[:, 1]]
            source = torch.atan2(torch.linalg.vector_norm(torch.linalg.cross(a, b, dim=-1), dim=-1),
                                 (a * b).sum(dim=-1)) * factor
        residuals = torch.stack([output[key] for output in outputs])
        raw = source + residuals.mean(0).double() * factor
        if kind == "angles":
            bounds = manifest["prediction_postprocessing"]["angle_clip_degrees"]
            values = raw.clamp(*bounds)
        else:
            # The learned head predicts PCS2 minus CV.  Restore the signed,
            # analytic core--valence contribution only after the ensemble mean.
            cv_offsets = torch.tensor(
                [cv(symbols[atoms[0]], symbols[atoms[1]])
                 for atoms in ids.tolist()], dtype=torch.float64)
            values = raw + cv_offsets
        spread = residuals.double().std(dim=0, unbiased=True) * factor
        for atoms, original, corrected, sd in zip(ids.tolist(), source, values, spread):
            result[kind].append({"atoms": atoms, "source": float(original),
                                 "corrected": float(corrected),
                                 "delta": float(corrected - original),
                                 "seed_std": float(sd)})
    result["warnings"] = list(manifest.get("warnings", []))
    if len(symbols) > 26:
        result["warnings"].append("size exceeds the public pre-training subset")
    return result


def predict_l0(symbols: Sequence[str], coordinates: np.ndarray, *,
               model_dir: Path | None = None, threads: int | None = None) -> dict:
    """Predict the B3LYP/6-31+G*-D3BJ geometry correction (the L0 model).

    The source geometry is expected to be an optimized geometry in the same
    Cartesian convention used by the frozen version_1 release.  The output
    schema is identical to :func:`predict_version_xtb`, so downstream tools
    can select the electronic-structure source without changing their
    realization or reporting code.
    """
    root = _L0_MODEL_DIR if model_dir is None else Path(model_dir)
    return _predict_with_root(symbols, coordinates, root=root, threads=threads)


__all__ = ["predict_version_xtb", "predict_l0"]
