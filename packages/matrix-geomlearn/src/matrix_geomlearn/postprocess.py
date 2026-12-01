"""Post-optimization internal-coordinate prediction and Cartesian realization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_chem import Structure, rotational_constants_MHz
from matrix_chem.inertia import principal_moments
from matrix_chem.geometry_realization import realize_internal_coordinates as realize_internal_coordinates

from .bond_booster import load_bond_booster
from .data import prepare_pair
from .train import load_model, predict


def correct_optimized_geometry(
    symbols: list[str] | tuple[str, ...], coordinates_angstrom: np.ndarray,
    *, model_path: Path, run_dir: Path, charge: int = 0, multiplicity: int = 1,
) -> dict:
    """Keep the XTB stationary point intact; write a distinct corrected XYZ."""
    run_dir.mkdir(parents=True, exist_ok=True)
    source = run_dir / "geometry_xtb_stationary.xyz"
    corrected = run_dir / "geometry_corrected.xyz"
    report_path = run_dir / "geometry_correction.json"
    x0 = np.asarray(coordinates_angstrom, dtype=float)
    symbols = tuple(symbols)
    if x0.shape != (len(symbols), 3):
        raise ValueError("atom and coordinate counts differ")
    source.write_text(_xyz(symbols, x0, "MATRIX-GFN2 stationary geometry; uncorrected"))
    record = prepare_pair("xtb_optimized", source, source, charge=charge, multiplicity=multiplicity)
    model = load_model(model_path) if model_path.suffix == ".pt" else load_bond_booster(model_path)
    if getattr(model, "torsion_readout", False):
        from .higher_order import augment_record

        record = augment_record(record)
    prediction = predict(model, record)
    lengths = np.array([item["corrected_A"] for item in prediction["bonds"]])
    angles = np.array([item["corrected_deg"] for item in prediction["angles"]])
    torsion_targets = np.asarray([item["corrected_radians"] for item in prediction.get("torsions", [])])
    x, diagnostics = realize_internal_coordinates(
        x0, record["bonds"], lengths, record["angles"], angles,
        torsions=record.get("torsions"), torsion_radians=torsion_targets,
    )
    corrected.write_text(_xyz(symbols, x, "Geometry-learning correction to MATRIX-GFN2; not an XTB stationary point"))
    structure = Structure(list(symbols), x.tolist())
    constants = rotational_constants_MHz(structure, isotopic=True)
    moments = principal_moments(structure, isotopic=True)
    linear_rotor = bool(moments[0] <= 1e-8 * moments[1])
    if linear_rotor:
        if constants[0] > 1000.0 * constants[1]:
            transverse = constants[1:]
        elif constants[2] == 0.0:
            transverse = constants[:2]
        else:
            raise RuntimeError("linear rotor constants cannot be identified reliably")
        rotational_constants = {"A": None, "B": float(transverse[0]),
                                "C": float(transverse[1])}
    else:
        rotational_constants = {key: float(value) for key, value in zip("ABC", constants)}
    report = {
        "schema": "matrix.geomlearn.postoptimization.v1",
        "model": str(model_path.resolve()),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "source_xyz": str(source), "corrected_xyz": str(corrected),
        "rotational_constants_equilibrium_MHz": rotational_constants,
        "rotor_type": "linear" if linear_rotor else "nonlinear",
        "rotational_constants_note": (
            "Predicted equilibrium constants from corrected Cartesian geometry; not vibrationally averaged. "
            "A is undefined for a linear rotor and is reported as null."
        ),
        "energy_and_gradient_note": "XTB energy and gradient apply only to the uncorrected stationary geometry.",
        "prediction": prediction, "realization": diagnostics,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _xyz(symbols: tuple[str, ...], coordinates: np.ndarray, comment: str) -> str:
    return "\n".join([str(len(symbols)), comment, *(
        f"{symbol:<2s} {r[0]: .12f} {r[1]: .12f} {r[2]: .12f}"
        for symbol, r in zip(symbols, coordinates)
    )]) + "\n"
