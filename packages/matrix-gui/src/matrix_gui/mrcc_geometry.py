"""Optional SWITCH and ZAFF0 geometry preparation for the standalone MRCC GUI."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from .esalc_editor import _xyz


def prepare_mrcc_geometry(payload: dict, lcb26_root: Path | None) -> dict:
    kind = payload.get("source", "xyz")
    if kind not in ("xyz", "smiles"):
        raise ValueError("Choose an XYZ geometry or a SMILES string.")
    use_zaff0 = payload.get("zaff0") is True
    try:
        charge = int(str(payload.get("charge", 0)))
        multiplicity = int(str(payload.get("multiplicity", 1)))
    except ValueError as exc:
        raise ValueError("Charge and multiplicity must be integers.") from exc
    if multiplicity < 1:
        raise ValueError("Multiplicity must be at least 1.")

    if kind == "smiles":
        try:
            from matrix_switch import smiles_to_cartesian
        except ImportError as exc:
            raise ValueError("Activate a compatible nano-MATRIX environment to use SWITCH.") from exc
        smiles = str(payload.get("smiles", "")).strip()
        if not smiles or "\n" in smiles or "\r" in smiles:
            raise ValueError("Enter a SMILES string on one line.")
        geometry = smiles_to_cartesian(smiles, multiplicity=multiplicity, fallback_policy="strict-switch")
        charge = geometry.charge if geometry.charge is not None else charge
        title = geometry.comment
        atoms = [
            f"{atom} {x:.15g} {y:.15g} {z:.15g}"
            for atom, (x, y, z) in zip(geometry.atoms, geometry.coordinates_angstrom, strict=True)
        ]
    else:
        title, atoms = _xyz(str(payload.get("xyz", "")).lstrip("\r\n"))
    xyz = "\n".join((str(len(atoms)), title, *atoms, ""))
    if not use_zaff0:
        return {"xyz": xyz, "charge": charge, "multiplicity": multiplicity, "zaff0": False}

    if lcb26_root is None or not (lcb26_root / "enriched" / "index.json").is_file():
        raise ValueError("Activate nano-MATRIX and specify the catalog with --lcb26 to use ZAFF0.")
    try:
        from matrix_architect import build_initial_geometry_and_zaff0, load_force_field
        from matrix_chem import read_xyz
    except ImportError as exc:
        raise ValueError("Activate a compatible nano-MATRIX environment to use ZAFF0.") from exc
    with TemporaryDirectory(prefix="mrcc-gui-zaff0-") as directory:
        root = Path(directory)
        source = root / "input.xyz"
        source.write_text(xyz, encoding="utf-8")
        result = build_initial_geometry_and_zaff0(
            source, root / "prepared.xyz", lcb26_root=lcb26_root, source_kind="xyz",
            population_strategy="empirical", charge=charge, multiplicity=multiplicity,
        )
        if not result.complete:
            raise RuntimeError("ZAFF0 preparation did not complete.")
        prepared_path = Path(result.geometry_xyz)
        geometry = read_xyz(prepared_path)
        if tuple(read_xyz(source).atoms) != tuple(geometry.atoms):
            raise RuntimeError("ZAFF0 changed the atom identities or order.")
        model = load_force_field(result.force_field).metadata["diagonal_seed_model"]
        positions = _relax_zaff0(model, geometry)
        rows = [f"{atom} {x:.15g} {y:.15g} {z:.15g}"
                for atom, (x, y, z) in zip(geometry.atoms, positions, strict=True)]
        prepared = "\n".join((str(len(rows)), "ZAFF0-preoptimized geometry", *rows, ""))
    return {
        "xyz": prepared, "charge": charge, "multiplicity": multiplicity, "zaff0": True,
        "population_mode": result.population_mode,
    }

def _relax_zaff0(model, geometry):
    """Use the existing analytic ZAFF field to relax all Cartesian variables."""
    import numpy as np
    from scipy.optimize import minimize
    from matrix_chem import build_topology_objects
    from matrix_chem.topology.elements import atomic_number
    from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime

    initial = geometry.coordinates_angstrom
    runtime = ZaffSeedDynamicsRuntime(model)
    bohr_in_angstrom = 0.529177210903

    def objective(vector):
        evaluation = runtime.evaluate(vector.reshape(initial.shape))
        gradient = np.asarray(evaluation.gradient_hartree_per_bohr) / bohr_in_angstrom
        return float(evaluation.energy_hartree), gradient.ravel()

    relaxed = minimize(
        objective, initial.ravel(), method="L-BFGS-B", jac=True,
        options={"maxiter": 200, "gtol": 1e-5, "ftol": 1e-12},
    )
    if not relaxed.success or not np.all(np.isfinite(relaxed.x)):
        raise RuntimeError(f"ZAFF0 preoptimization did not complete: {relaxed.message}")
    positions = relaxed.x.reshape(initial.shape)
    numbers = tuple(atomic_number(atom) for atom in geometry.atoms)
    before = build_topology_objects(initial, numbers)[1]
    after = build_topology_objects(positions, numbers)[1]
    if set(before.bonds) != set(after.bonds):
        raise RuntimeError("ZAFF0 changed the connectivity of the starting geometry.")
    return positions
