"""Apply the updated xTB or HPCS2 ensembles to molecular coordinates."""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from matrix_chem import Structure, rotational_constants_MHz
from matrix_chem.geometry_realization import realize_internal_coordinates
from matrix_chem.inertia import principal_moments

from ._reference.chemistry import ELEMENTS
from ._reference.features import sample
from ._reference.forward import forward


def predict(symbols, coordinates_angstrom, *, source: str = "xtb", model_dir: Path | None = None) -> dict:
    """Predict internal targets from the frozen three-seed ensemble."""
    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    symbols = tuple(symbols)
    if coordinates.shape != (len(symbols), 3) or not np.isfinite(coordinates).all():
        raise ValueError("NEO requires finite N x 3 coordinates matching the element list")
    if len(symbols) < 2:
        raise ValueError("NEO requires at least two atoms")
    try:
        numbers = [ELEMENTS[symbol][0] for symbol in symbols]
    except KeyError as exc:
        raise ValueError(f"NEO does not support element {exc.args[0]}") from exc
    if source not in {"xtb", "hpcs2"}:
        raise ValueError("Select the NEO source xtb or hpcs2")
    directory = Path(__file__).parent / "models" if model_dir is None else Path(model_dir)
    manifest_path = directory / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    entries = json.loads(manifest_bytes)["sources"].get(source, ())
    if [entry["seed"] for entry in entries] != [7, 19, 31]:
        raise ValueError(f"NEO requires the complete {source} ensemble with seeds 7, 19 and 31")

    features = sample(numbers, coordinates, de_core=True)
    if not len(features["bonds"]):
        raise ValueError("NEO found no covalent bonds")
    predictions = []
    for entry in entries:
        name = entry["file"]
        if Path(name).name != name:
            raise ValueError(f"Invalid NEO weight filename: {name}")
        path = directory / name
        weight_bytes = path.read_bytes()
        if hashlib.sha256(weight_bytes).hexdigest() != entry["sha256"]:
            raise ValueError(f"NEO weight checksum mismatch: {path.name}")
        with np.load(BytesIO(weight_bytes), allow_pickle=False) as weights:
            predictions.append(forward(features, {key: weights[key] for key in weights.files}))
    mean = {key: np.stack([value[key] for value in predictions]).mean(axis=0) for key in predictions[0]}
    spread = {key: np.stack([value[key] for value in predictions]).astype(float).std(axis=0, ddof=1)
              for key in mean}
    bond = features["source_bond"] + mean["bond"] + features["cv"]
    angle = np.rad2deg(np.clip(features["source_angle"] + mean["angle"], 0, np.pi))
    hbond = features["source_hbd"] + mean["hbd"] + features["hbf_offset"]
    hangle = np.rad2deg(np.clip(features["source_hba"] + mean["hba"], 0, np.pi))
    if not all(np.isfinite(values).all() for values in (bond, angle, hbond, hangle)):
        raise ValueError("NEO produced nonfinite geometry targets")
    return {
        "source": source,
        "target": "PCS2 prime with CV and HBF1 restored",
        "atom_indices": "zero-based; angle center is the second index",
        "model_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "weights": entries,
        "bonds": [
            {"atoms": atoms.tolist(), "predicted_pcs2": float(value), "seed_standard_deviation": float(sd)}
            for atoms, value, sd in zip(features["bonds"], bond, spread["bond"], strict=True)
        ],
        "angles": [
            {"atoms": atoms.tolist(), "predicted": float(value), "seed_standard_deviation": float(sd)}
            for atoms, value, sd in zip(features["angles"], angle, np.rad2deg(spread["angle"]), strict=True)
        ],
        "hydrogen_bonds": [
            {"atoms": atoms.tolist(), "predicted_full": float(value), "predicted_angle": float(theta)}
            for atoms, value, theta in zip(features["hb_triplets"], hbond, hangle, strict=True)
        ],
    }


def correct_optimized_geometry(symbols, coordinates_angstrom, *, model_dir: Path, run_dir: Path) -> dict:
    """Realize NEO covalent targets after convergence of the LINK minimum."""
    prediction = predict(symbols, coordinates_angstrom, source="xtb", model_dir=model_dir)
    bonds, angles = prediction["bonds"], prediction["angles"]
    corrected, diagnostics = realize_internal_coordinates(
        coordinates_angstrom,
        [row["atoms"] for row in bonds], [row["predicted_pcs2"] for row in bonds],
        [row["atoms"] for row in angles], [row["predicted"] for row in angles],
    )
    structure = Structure(list(symbols), corrected.tolist())
    constants = rotational_constants_MHz(structure, isotopic=True)
    moments = principal_moments(structure, isotopic=True)
    linear = bool(moments[0] <= 1e-8 * moments[1])
    if linear:
        if constants[0] > 1000.0 * constants[1]:
            constants = (None, *constants[1:])
        elif constants[2] == 0.0:
            constants = (None, *constants[:2])
        else:
            raise ValueError("NEO could not identify the transverse rotational constants")
    run_dir.mkdir(parents=True, exist_ok=True)
    source_path = run_dir / "geometry_xtb_stationary.xyz"
    corrected_path = run_dir / "geometry_corrected.xyz"
    for path, xyz, comment in (
        (source_path, coordinates_angstrom, "MATRIX-GFN2 stationary geometry"),
        (corrected_path, corrected, "NEO postprocessed geometry; covalent targets"),
    ):
        rows = [f"{symbol} {x:.12f} {y:.12f} {z:.12f}"
                for symbol, (x, y, z) in zip(symbols, xyz, strict=True)]
        path.write_text("\n".join([str(len(symbols)), comment, *rows, ""]), encoding="utf-8")
    report = {
        "schema": "matrix.neo.postoptimization.v1",
        "model_directory": str(model_dir.resolve()),
        "source_xyz": str(source_path),
        "corrected_xyz": str(corrected_path),
        "rotational_constants_equilibrium_MHz": {key: None if value is None else float(value) for key, value in zip("ABC", constants, strict=True)},
        "prediction": prediction,
        "realization": diagnostics,
        "realized_targets": "covalent bonds and angles",
        "energy_and_gradient_geometry": "uncorrected MATRIX-GFN2 stationary geometry",
    }
    (run_dir / "geometry_correction.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
