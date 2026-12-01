#!/usr/bin/env python3
"""Dense-regime molecular FAST_XTB/TBLite benchmark owned by KEYMAKER.

Unlike the fixed-density kernel series, this protocol uses connected, chemically
representative molecules.  Formula, atom count, and connected-component count
are certified before any timing so that a malformed SMILES cannot silently
turn a molecular benchmark into a fragment/charge-transfer SCF benchmark.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

import numpy as np
from matrix_switch.rdkit_fallback import rdkit_reference_modules
from threadpoolctl import threadpool_info, threadpool_limits


BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
SYSTEMS = (
    ("methane", "C", "CH4", 5),
    ("ethanol", "CCO", "C2H6O", 9),
    ("benzene", "c1ccccc1", "C6H6", 12),
    ("phenol", "Oc1ccccc1", "C6H6O", 13),
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O", "C9H8O4", 21),
    ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "C8H10N4O2", 24),
    ("tryptophan", "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O", "C11H12N2O2", 27),
    # Covalently connected sucrose.  A historical benchmark accidentally used
    # a dot-disconnected pair of fragments and induced eleven SCC iterations.
    ("sucrose", "OCC1OC(O)(CO)C(O)C1OC2(CO)OC(CO)C(O)C2O", "C12H22O11", 45),
)


def geometry(
    name: str, smiles: str, expected_formula: str, expected_atoms: int
) -> tuple[np.ndarray, np.ndarray, str]:
    Chem, AllChem, rdMolDescriptors = rdkit_reference_modules()
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"{name}: invalid SMILES")
    fragments = Chem.GetMolFrags(molecule)
    if len(fragments) != 1:
        raise ValueError(f"{name}: expected one connected component, found {len(fragments)}")
    formula = rdMolDescriptors.CalcMolFormula(molecule)
    if formula != expected_formula:
        raise ValueError(f"{name}: expected formula {expected_formula}, found {formula}")
    molecule = Chem.AddHs(molecule)
    if molecule.GetNumAtoms() != expected_atoms:
        raise ValueError(
            f"{name}: expected {expected_atoms} atoms, found {molecule.GetNumAtoms()}"
        )
    if AllChem.EmbedMolecule(molecule, randomSeed=0xF00D, useRandomCoords=True):
        raise RuntimeError(f"{name}: RDKit embedding failed")
    if AllChem.MMFFHasAllMoleculeParams(molecule):
        AllChem.MMFFOptimizeMolecule(molecule, maxIters=200)
    else:
        AllChem.UFFOptimizeMolecule(molecule, maxIters=200)
    conformer = molecule.GetConformer()
    numbers = np.asarray(
        [atom.GetAtomicNum() for atom in molecule.GetAtoms()], dtype=np.int32
    )
    coordinates = np.asarray(
        [
            (
                conformer.GetAtomPosition(index).x,
                conformer.GetAtomPosition(index).y,
                conformer.GetAtomPosition(index).z,
            )
            for index in range(molecule.GetNumAtoms())
        ],
        dtype=float,
    )
    return numbers, coordinates, formula


def evaluate(backend: str, numbers: np.ndarray, coordinates: np.ndarray, repeats: int) -> dict:
    if backend == "fast-xtb":
        from matrix_gfn2.interface import Calculator
    elif backend == "tblite":
        from tblite.interface import Calculator
    else:
        raise ValueError(f"unsupported backend {backend!r}")
    calculator = Calculator("GFN2-xTB", numbers, coordinates * BOHR_PER_ANGSTROM)
    calculator.set("verbosity", 0)
    calculator.set("accuracy", 1.0)
    if backend == "fast-xtb":
        calculator.set("bond-orders", False)
    result = calculator.singlepoint()
    samples = []
    for sample in range(repeats):
        point = coordinates.copy()
        point[:, 2] += 1.0e-5 * (sample + 1) * np.sin(np.arange(len(point)))
        calculator.update(positions=point * BOHR_PER_ANGSTROM)
        started = perf_counter_ns()
        result = calculator.singlepoint(result)
        samples.append((perf_counter_ns() - started) * 1.0e-9)
    gradient = np.asarray(result.get("gradient"), dtype=float)
    if gradient.shape != coordinates.shape or not np.all(np.isfinite(gradient)):
        raise RuntimeError(f"{backend} returned an invalid analytic gradient")
    median = statistics.median(samples)
    return {
        "median_seconds": median,
        "mad_seconds": statistics.median(abs(value - median) for value in samples),
        "samples_seconds": samples,
        "energy_hartree": float(result.get("energy")),
        "gradient_inf_hartree_per_bohr": float(np.max(np.abs(gradient))),
        "gradient_hartree_per_bohr": gradient.tolist(),
        "iterations": (
            int(result._result.iterations) if backend == "fast-xtb" else None
        ),
    }


def main(request_path: Path) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    options = dict(request["options"])
    repeats = int(options.get("repeats", 9))
    campaigns = int(options.get("campaigns", 1))
    if repeats < 3:
        raise ValueError("at least three repetitions are required")
    if campaigns < 1:
        raise ValueError("at least one campaign is required")
    if os.environ.get("MATRIX_AUTHORIZED_THREADS_PER_PROCESS") != "1":
        raise RuntimeError("the molecular benchmark requires one KEYMAKER-authorized thread")
    systems = []
    for name, smiles, expected_formula, expected_atoms in SYSTEMS:
        numbers, coordinates, formula = geometry(name, smiles, expected_formula, expected_atoms)
        systems.append((name, smiles, formula, expected_atoms, numbers, coordinates))
    # Load both native engines before applying the limit: threadpoolctl can
    # only control OpenMP/BLAS runtimes already present in the process.
    from matrix_gfn2.interface import Calculator as _FastCalculator  # noqa: F401
    from tblite.interface import Calculator as _TbliteCalculator  # noqa: F401

    fast_threshold_probe = _FastCalculator(
        "GFN2-xTB", systems[0][4], systems[0][5] * BOHR_PER_ANGSTROM
    )
    fast_threshold_probe.set("accuracy", 1.0)
    fast_scf = fast_threshold_probe._calculator
    scf_thresholds = {
        "accuracy": 1.0,
        "fast_xtb": {
            "energy_change_hartree": fast_scf.scf_energy_tolerance_hartree,
            "mixer_residual_rms": fast_scf.scf_mixer_tolerance,
            "maximum_iterations": fast_scf.maximum_scf_iterations,
        },
        "tblite": {
            "energy_change_hartree": 1.0e-6,
            "mixer_residual_rms": 2.0e-5,
            "maximum_iterations": 250,
            "mixer": "broyden",
        },
    }
    if (
        not np.isclose(
            scf_thresholds["fast_xtb"]["energy_change_hartree"],
            scf_thresholds["tblite"]["energy_change_hartree"],
            rtol=0.0, atol=1.0e-15,
        )
        or not np.isclose(
            scf_thresholds["fast_xtb"]["mixer_residual_rms"],
            scf_thresholds["tblite"]["mixer_residual_rms"],
            rtol=0.0, atol=1.0e-15,
        )
        or scf_thresholds["fast_xtb"]["maximum_iterations"]
        != scf_thresholds["tblite"]["maximum_iterations"]
    ):
        raise RuntimeError(f"the molecular benchmark has mismatched SCF limits: {scf_thresholds}")

    thread_limit = threadpool_limits(limits=1)
    effective_threadpools = threadpool_info()
    uncontrolled = [
        item for item in effective_threadpools
        if item.get("user_api") in {"openmp", "blas"}
        and int(item.get("num_threads", 1)) != 1
    ]
    if uncontrolled:
        raise RuntimeError(
            "the molecular benchmark requires every loaded OpenMP/BLAS "
            f"runtime to use one thread; found {uncontrolled}"
        )
    collected = {
        name: {"fast-xtb": [], "tblite": []}
        for name, *_rest in systems
    }
    for campaign in range(campaigns):
        backend_order = (
            ("fast-xtb", "tblite")
            if campaign % 2 == 0
            else ("tblite", "fast-xtb")
        )
        for name, _smiles, _formula, _atoms, numbers, coordinates in systems:
            for backend in backend_order:
                collected[name][backend].append(
                    evaluate(backend, numbers, coordinates, repeats)
                )

    def aggregate(values: list[dict]) -> dict:
        campaign_medians = [item["median_seconds"] for item in values]
        median = statistics.median(campaign_medians)
        representative = min(
            values, key=lambda item: abs(item["median_seconds"] - median)
        )
        return {
            **representative,
            "median_seconds": median,
            "mad_seconds": statistics.median(
                abs(value - median) for value in campaign_medians
            ),
            "campaign_medians_seconds": campaign_medians,
        }

    records = []
    for name, smiles, formula, expected_atoms, _numbers, _coordinates in systems:
        fast = aggregate(collected[name]["fast-xtb"])
        tblite = aggregate(collected[name]["tblite"])
        fast_gradient = np.asarray(fast.pop("gradient_hartree_per_bohr"), dtype=float)
        tblite_gradient = np.asarray(
            tblite.pop("gradient_hartree_per_bohr"), dtype=float
        )
        gradient_difference = fast_gradient - tblite_gradient
        records.append(
            {
                "system": name,
                "smiles": smiles,
                "formula": formula,
                "connected_components": 1,
                "atoms": int(len(_numbers)),
                "fast_xtb": fast,
                "tblite": tblite,
                "tblite_over_fast_xtb": (
                    tblite["median_seconds"] / fast["median_seconds"]
                ),
                "energy_difference_hartree": (
                    fast["energy_hartree"] - tblite["energy_hartree"]
                ),
                "gradient_max_difference_hartree_per_bohr": float(
                    np.max(np.abs(gradient_difference))
                ),
                "gradient_rms_difference_hartree_per_bohr": float(
                    np.sqrt(np.mean(gradient_difference**2))
                ),
            }
        )
    target = Path(request["expected_result"]).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "matrix.keymaker.molecular_dense_gfn2.v1",
        "status": "complete",
        "protocol": {
            "property": "energy+analytic-gradient",
            "resident_restart": True,
            "setup_timed": False,
            "warmup_timed": False,
            "threads": 1,
            "effective_threadpools": effective_threadpools,
            "scf_thresholds": scf_thresholds,
            "repeats": repeats,
            "campaigns": campaigns,
            "backend_order": "alternating by campaign",
            "coordinates": "RDKit ETKDG followed by MMFF or UFF relaxation",
            "connectivity_certified": True,
            "formula_certified": True,
        },
        "hardware": {
            "processor": platform.processor(),
            "machine": platform.machine(),
        },
        "software": {
            "python": sys.version.split()[0],
            "tblite": importlib.metadata.version("tblite"),
        },
        "records": records,
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    thread_limit.restore_original_limits()
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: keymaker_molecular_dense.py REQUEST.json")
    raise SystemExit(main(Path(sys.argv[1]).expanduser().resolve()))
