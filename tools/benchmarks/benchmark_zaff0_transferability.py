#!/usr/bin/env python3
"""Compare no-QM ZAFF0 geometries with MMFF and GFN-FF on PCS2 structures.

The benchmark is intentionally geometry based.  Each method starts from the
same PCS2 reference geometry, is optimized independently, and is compared to
the reference after a rigid Kabsch alignment.  ZAFF0 uses only the empirical
electronegativity/Pauling fallbacks exposed by ARCHITECT.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Iterable

import numpy as np
from scipy.optimize import minimize

from matrix_architect import build_zaff_seed_force_field


BOHR_TO_ANGSTROM = 0.529177210903
DEFAULT_SYSTEMS = (
    "water",
    "ammonia",
    "methane",
    "ethane",
    "propane",
    "formaldehyde",
    "acetone",
    "acetic_acid",
    "benzene",
    "cyclohexane",
    "naphthalene",
    "alanine_I",
    "uracil",
    "oxane",
    "hydrogen_peroxide",
    "1-butyne",
    "2-methyl-1-propene",
    "pyridine",
    "furan",
    "1H-1_2_4-triazole",
    "aminoacetonitrile",
    "phenol",
)


@dataclass(frozen=True)
class Result:
    system: str
    method: str
    natoms: int
    success: bool
    cartesian_rmsd_angstrom: float | None
    bond_mae_angstrom: float | None
    max_bond_error_angstrom: float | None
    angle_mae_degrees: float | None
    max_angle_error_degrees: float | None
    topology_preserved: bool | None
    wall_seconds: float
    detail: str
    dihedral_mae_degrees: float | None = None
    max_dihedral_error_degrees: float | None = None
    dihedral_count: int = 0


def read_xyz(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    lines = path.read_text().splitlines()
    natoms = int(lines[0])
    records = [line.split() for line in lines[2 : 2 + natoms]]
    atoms = tuple(record[0] for record in records)
    xyz = np.asarray([[float(value) for value in record[1:4]] for record in records])
    return atoms, xyz


def write_xyz(path: Path, atoms: Iterable[str], xyz: np.ndarray) -> None:
    rows = [str(len(tuple(atoms))), "ZAFF0 transferability benchmark"]
    rows.extend(
        f"{atom:2s} {x: .12f} {y: .12f} {z: .12f}"
        for atom, (x, y, z) in zip(atoms, xyz, strict=True)
    )
    path.write_text("\n".join(rows) + "\n")


def kabsch_rmsd(reference: np.ndarray, trial: np.ndarray) -> float:
    ref = reference - np.mean(reference, axis=0)
    mob = trial - np.mean(trial, axis=0)
    u, _, vt = np.linalg.svd(mob.T @ ref)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    aligned = mob @ (u @ correction @ vt)
    return float(np.sqrt(np.mean(np.sum((aligned - ref) ** 2, axis=1))))


def bond_metrics(
    reference: np.ndarray,
    trial: np.ndarray,
    bonds: Iterable[tuple[int, int]],
) -> tuple[float, float]:
    errors = []
    for i, j in bonds:
        ref = np.linalg.norm(reference[int(i)] - reference[int(j)])
        value = np.linalg.norm(trial[int(i)] - trial[int(j)])
        errors.append(abs(float(value - ref)))
    if not errors:
        return 0.0, 0.0
    return float(np.mean(errors)), float(np.max(errors))


def angle_metrics(
    reference: np.ndarray,
    trial: np.ndarray,
    bonds: Iterable[tuple[int, int]],
) -> tuple[float, float]:
    adjacency = {index: set() for index in range(len(reference))}
    for left, right in bonds:
        adjacency[int(left)].add(int(right))
        adjacency[int(right)].add(int(left))
    errors = []
    for center, neighbors in adjacency.items():
        ordered = sorted(neighbors)
        for position, left in enumerate(ordered):
            for right in ordered[position + 1 :]:
                values = []
                for xyz in (reference, trial):
                    first = xyz[left] - xyz[center]
                    second = xyz[right] - xyz[center]
                    cosine = np.dot(first, second) / (
                        np.linalg.norm(first) * np.linalg.norm(second)
                    )
                    values.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
                errors.append(abs(values[1] - values[0]))
    if not errors:
        return 0.0, 0.0
    return float(np.mean(errors)), float(np.max(errors))


def _dihedral(xyz: np.ndarray, atoms: tuple[int, int, int, int]) -> float | None:
    first, left, right, last = atoms
    b0 = xyz[first] - xyz[left]
    axis = xyz[right] - xyz[left]
    b2 = xyz[last] - xyz[right]
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 1.0e-12:
        return None
    unit = axis / axis_norm
    normal_left = b0 - unit * float(np.dot(b0, unit))
    normal_right = b2 - unit * float(np.dot(b2, unit))
    left_norm = float(np.linalg.norm(normal_left))
    right_norm = float(np.linalg.norm(normal_right))
    # Linear flanks define a two-component bend, not a scalar dihedral.
    # The relative threshold also removes nearly linear sp flanks, whose
    # apparent azimuth can change by many degrees at negligible displacement.
    minimum_sine = math.sin(math.radians(5.0))
    if (
        left_norm <= minimum_sine * float(np.linalg.norm(b0))
        or right_norm <= minimum_sine * float(np.linalg.norm(b2))
    ):
        return None
    normal_left /= left_norm
    normal_right /= right_norm
    return float(np.arctan2(
        np.dot(unit, np.cross(normal_left, normal_right)),
        np.dot(normal_left, normal_right),
    ))


def dihedral_metrics(
    reference: np.ndarray,
    trial: np.ndarray,
    bonds: Iterable[tuple[int, int]],
) -> tuple[float, float, int]:
    """Return periodic valence-dihedral errors without branch-cut artifacts."""

    adjacency = {index: set() for index in range(len(reference))}
    for left, right in bonds:
        adjacency[int(left)].add(int(right))
        adjacency[int(right)].add(int(left))
    errors = []
    for left, right in sorted(tuple(sorted(map(int, pair))) for pair in bonds):
        for first in sorted(adjacency[left] - {right}):
            for last in sorted(adjacency[right] - {left}):
                reference_value = _dihedral(reference, (first, left, right, last))
                trial_value = _dihedral(trial, (first, left, right, last))
                if reference_value is None or trial_value is None:
                    continue
                difference = math.atan2(
                    math.sin(trial_value - reference_value),
                    math.cos(trial_value - reference_value),
                )
                errors.append(abs(math.degrees(difference)))
    if not errors:
        return 0.0, 0.0, 0
    return float(np.mean(errors)), float(np.max(errors)), len(errors)


def topology_preserved(
    atoms: tuple[str, ...],
    trial: np.ndarray,
    reference_bonds: Iterable[tuple[int, int]],
) -> bool:
    from matrix_chem import build_topology_objects
    from matrix_chem.topology.elements import atomic_number

    numbers = tuple(int(atomic_number(atom) or 0) for atom in atoms)
    _continuous, graph, _rings, _synthons, _aromaticity = build_topology_objects(
        trial, numbers
    )
    expected = {tuple(sorted(map(int, pair))) for pair in reference_bonds}
    observed = {tuple(sorted(map(int, pair))) for pair in graph.bonds}
    return observed == expected


def zaff0_optimize(
    name: str, atoms: tuple[str, ...], reference: np.ndarray, *, seed_field=None
) -> tuple[np.ndarray, tuple[tuple[int, int], ...], bool, str, float]:
    started = time.perf_counter()
    field = seed_field
    if field is None:
        field = build_zaff_seed_force_field(
            atoms,
            reference,
            None,
            charge_source="ORACLE electronegativity fallback (no QM)",
            bond_order_source="ORACLE Pauling fallback (no QM)",
        )
    if tuple(field.atoms) != tuple(atoms):
        raise ValueError("precompiled ZAFF seed atom order differs from the optimization geometry")
    bonds = tuple(
        (int(item[0]), int(item[1]))
        for item in field.coordinate_contract.get("topology_bonds", ())
    )
    from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime

    runtime = ZaffSeedDynamicsRuntime(field.metadata["diagonal_seed_model"])
    x0 = reference.reshape(-1)

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        try:
            evaluation = runtime.evaluate(flat.reshape((-1, 3)))
        except FloatingPointError:
            # Reject singular trial geometries proposed by the line search and
            # return a smooth force toward the last chemically valid basin.
            displacement = np.asarray(flat, dtype=float) - x0
            return 1.0e6 + 0.5 * float(displacement @ displacement), displacement
        gradient = np.asarray(evaluation.gradient_hartree_per_bohr, dtype=float)
        return (
            float(evaluation.energy_hartree),
            (gradient / BOHR_TO_ANGSTROM).reshape(-1),
        )

    # A transferable seed can be rough.  The generous Cartesian trust region
    # prevents a failed empirical topology from producing meaningless runaway
    # structures while leaving chemically relevant relaxation unconstrained.
    bounds = [(float(value - 1.25), float(value + 1.25)) for value in x0]
    # A restart discards stale limited-memory curvature accumulated while the
    # rough transferable field is still crossing between local relaxation
    # regimes.  It is normally unused, but makes convergence independent of
    # that optimizer-history accident for the few strongly coupled systems.
    total_iterations = 0
    trial = x0
    for stage in range(2):
        result = minimize(
            objective,
            trial,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={
                "maxiter": 500,
                "ftol": 1.0e-12,
                "gtol": 2.0e-6,
                "maxls": 40,
            },
        )
        total_iterations += int(result.nit)
        if result.success or int(result.status) != 1:
            break
        trial = np.asarray(result.x, dtype=float)
    detail = (
        f"status={result.status}; nit={total_iterations}; "
        f"stages={stage + 1}; {result.message}"
    )
    return (
        np.asarray(result.x).reshape((-1, 3)),
        bonds,
        bool(result.success),
        detail,
        time.perf_counter() - started,
    )


def mmff_optimize(
    atoms: tuple[str, ...], reference: np.ndarray
) -> tuple[np.ndarray, bool, str, float]:
    started = time.perf_counter()
    from matrix_switch.rdkit_fallback import rdkit_reference_modules
    Chem, AllChem, _, rdDetermineBonds = rdkit_reference_modules(include_bond_determination=True)

    block = [str(len(atoms)), "PCS2 reference"]
    block.extend(
        f"{atom} {x:.12f} {y:.12f} {z:.12f}"
        for atom, (x, y, z) in zip(atoms, reference, strict=True)
    )
    mol = Chem.MolFromXYZBlock("\n".join(block) + "\n")
    if mol is None:
        raise RuntimeError("RDKit could not parse XYZ")
    rdDetermineBonds.DetermineBonds(mol, charge=0)
    if not AllChem.MMFFHasAllMoleculeParams(mol):
        raise RuntimeError("MMFF parameters unavailable")
    status = int(AllChem.MMFFOptimizeMolecule(mol, maxIters=1000, nonBondedThresh=100.0))
    conformer = mol.GetConformer()
    xyz = np.asarray([list(conformer.GetAtomPosition(i)) for i in range(len(atoms))])
    return xyz, status == 0, f"MMFFOptimizeMolecule status={status}", time.perf_counter() - started


def gfnff_optimize(
    atoms: tuple[str, ...],
    reference: np.ndarray,
    *,
    xtb: Path,
    threads: int,
) -> tuple[np.ndarray, bool, str, float]:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="zaff0-gfnff-") as directory:
        root = Path(directory)
        write_xyz(root / "input.xyz", atoms, reference)
        env = dict(os.environ)
        env.update(
            OMP_NUM_THREADS=str(threads),
            MKL_NUM_THREADS=str(threads),
            OPENBLAS_NUM_THREADS="1",
        )
        completed = subprocess.run(
            (str(xtb), "input.xyz", "--gfnff", "--opt", "normal"),
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=1800,
            check=False,
        )
        output = root / "xtbopt.xyz"
        if completed.returncode != 0 or not output.exists():
            tail = " | ".join(completed.stdout.splitlines()[-6:])
            raise RuntimeError(f"xtb rc={completed.returncode}: {tail}")
        _, xyz = read_xyz(output)
        converged = "GEOMETRY OPTIMIZATION CONVERGED" in completed.stdout.upper()
        return xyz, converged, f"xtb rc={completed.returncode}", time.perf_counter() - started


def gaff2_optimize(
    atoms: tuple[str, ...],
    reference: np.ndarray,
    bonds: tuple[tuple[int, int], ...],
    *,
    amber_bin: Path,
) -> tuple[np.ndarray, bool, str, float]:
    """Run a complete external GAFF2/AM1-BCC gas-phase minimization."""

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="zaff0-gaff2-") as directory:
        root = Path(directory)
        counts: dict[str, int] = {}
        names = []
        for atom in atoms:
            counts[atom] = counts.get(atom, 0) + 1
            names.append(f"{atom}{counts[atom]}")
        pdb_rows = [
            (
                f"HETATM{index + 1:5d} {names[index]:<4s} MOL A   1    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                f"  1.00  0.00          {atoms[index]:>2s}"
            )
            for index, xyz in enumerate(reference)
        ]
        adjacency = {index: [] for index in range(len(atoms))}
        for left, right in bonds:
            adjacency[left].append(right)
            adjacency[right].append(left)
        pdb_rows.extend(
            "CONECT" + f"{index + 1:5d}" + "".join(
                f"{neighbor + 1:5d}" for neighbor in sorted(adjacency[index])
            )
            for index in range(len(atoms))
            if adjacency[index]
        )
        (root / "input.pdb").write_text("\n".join((*pdb_rows, "END", "")))
        environment = dict(os.environ)
        environment["PATH"] = f"{amber_bin}:{environment.get('PATH', '')}"

        def run(arguments: tuple[str, ...], *, stdin: str | None = None) -> str:
            completed = subprocess.run(
                arguments,
                cwd=root,
                env=environment,
                input=stdin,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=1800,
                check=False,
            )
            if completed.returncode != 0:
                tail = " | ".join(completed.stdout.splitlines()[-8:])
                raise RuntimeError(f"{' '.join(arguments)} rc={completed.returncode}: {tail}")
            return completed.stdout

        run((
            str(amber_bin / "antechamber"), "-i", "input.pdb", "-fi", "pdb",
            "-o", "molecule.mol2", "-fo", "mol2", "-at", "gaff2", "-c", "bcc",
            "-nc", "0", "-s", "0",
        ))
        run((
            str(amber_bin / "parmchk2"), "-i", "molecule.mol2", "-f", "mol2",
            "-o", "molecule.frcmod", "-s", "gaff2",
        ))
        leap = "\n".join((
            "source leaprc.gaff2",
            "mol = loadmol2 molecule.mol2",
            "loadamberparams molecule.frcmod",
            "saveamberparm mol molecule.prmtop molecule.inpcrd",
            "quit",
            "",
        ))
        (root / "tleap.in").write_text(leap)
        run((str(amber_bin / "tleap"), "-f", "tleap.in"))
        (root / "min.in").write_text(
            "ZAFF0 GAFF2 reference minimization\n"
            "&cntrl\n"
            " imin=1, maxcyc=2000, ncyc=1000, ntb=0, cut=999.0,\n"
            " drms=1.0e-4, ntpr=1000,\n"
            "/\n"
        )
        run((
            str(amber_bin / "sander"), "-O", "-i", "min.in", "-o", "min.out",
            "-p", "molecule.prmtop", "-c", "molecule.inpcrd", "-r", "min.rst7",
        ))
        output = (root / "min.out").read_text()
        pdb = run((
            str(amber_bin / "ambpdb"), "-p", "molecule.prmtop", "-c", "min.rst7",
        ))
        xyz = np.asarray([
            [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            for line in pdb.splitlines()
            if line.startswith(("ATOM  ", "HETATM"))
        ])
        if xyz.shape != reference.shape or np.any(~np.isfinite(xyz)):
            raise RuntimeError("AmberTools returned an invalid minimized geometry")
        converged = "Maximum number of minimization cycles reached" not in output
        return (
            xyz,
            converged,
            "AmberTools GAFF2/AM1-BCC gas-phase minimization",
            time.perf_counter() - started,
        )


def one_system(
    path: Path,
    xtb: Path,
    amber_bin: Path | None,
    threads: int,
    methods: tuple[str, ...],
) -> list[Result]:
    name = path.stem
    atoms, reference = read_xyz(path)
    records: list[Result] = []
    if "ZAFF0" in methods:
        try:
            zaff_xyz, bonds, success, detail, elapsed = zaff0_optimize(name, atoms, reference)
        except Exception as exc:  # benchmark records failures rather than aborting the set
            records.append(Result(name, "ZAFF0", len(atoms), False, None, None, None,
                                  None, None, None, 0.0, repr(exc)))
            bonds = ()
        else:
            mae, maximum = bond_metrics(reference, zaff_xyz, bonds)
            angle_mae, angle_maximum = angle_metrics(reference, zaff_xyz, bonds)
            dihedral_mae, dihedral_maximum, dihedral_count = dihedral_metrics(
                reference, zaff_xyz, bonds
            )
            records.append(Result(name, "ZAFF0", len(atoms), success,
                                  kabsch_rmsd(reference, zaff_xyz), mae, maximum,
                                  angle_mae, angle_maximum,
                                  topology_preserved(atoms, zaff_xyz, bonds), elapsed, detail,
                                  dihedral_mae, dihedral_maximum, dihedral_count))
    else:
        # Competitor-only completion must reuse perception without rerunning
        # a ZAFF optimization that has already been archived.
        from matrix_chem import build_topology_objects
        from matrix_chem.topology.elements import atomic_number

        numbers = tuple(int(atomic_number(atom) or 0) for atom in atoms)
        _continuous, graph, _rings, _synthons, _aromaticity = build_topology_objects(
            reference, numbers
        )
        bonds = tuple((int(left), int(right)) for left, right in graph.bonds)
    for method in tuple(item for item in ("GAFF2", "MMFF", "GFN-FF") if item in methods):
        try:
            if method == "MMFF":
                xyz, success, detail, elapsed = mmff_optimize(atoms, reference)
            elif method == "GAFF2":
                if amber_bin is None:
                    raise RuntimeError("GAFF2 benchmark requires --amber-bin")
                xyz, success, detail, elapsed = gaff2_optimize(
                    atoms, reference, bonds, amber_bin=amber_bin
                )
            else:
                xyz, success, detail, elapsed = gfnff_optimize(atoms, reference, xtb=xtb, threads=threads)
            mae, maximum = bond_metrics(reference, xyz, bonds)
            angle_mae, angle_maximum = angle_metrics(reference, xyz, bonds)
            dihedral_mae, dihedral_maximum, dihedral_count = dihedral_metrics(
                reference, xyz, bonds
            )
            records.append(Result(name, method, len(atoms), success,
                                  kabsch_rmsd(reference, xyz), mae, maximum,
                                  angle_mae, angle_maximum,
                                  topology_preserved(atoms, xyz, bonds), elapsed, detail,
                                  dihedral_mae, dihedral_maximum, dihedral_count))
        except Exception as exc:
            records.append(Result(name, method, len(atoms), False, None, None, None,
                                  None, None, None, 0.0, repr(exc)))
    return records


def summarize(records: list[Result]) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for method in ("ZAFF0", "GAFF2", "MMFF", "GFN-FF"):
        valid = [item for item in records if item.method == method and item.cartesian_rmsd_angstrom is not None]
        converged = [item for item in valid if item.success]
        dihedral_valid = [
            item for item in valid
            if item.dihedral_mae_degrees is not None and item.dihedral_count > 0
        ]
        summary[method] = {
            "attempted": sum(item.method == method for item in records),
            "evaluated": len(valid),
            "converged": len(converged),
            "median_cartesian_rmsd_angstrom": float(np.median([item.cartesian_rmsd_angstrom for item in valid])) if valid else float("nan"),
            "mean_cartesian_rmsd_angstrom": float(np.mean([item.cartesian_rmsd_angstrom for item in valid])) if valid else float("nan"),
            "median_bond_mae_angstrom": float(np.median([item.bond_mae_angstrom for item in valid])) if valid else float("nan"),
            "mean_bond_mae_angstrom": float(np.mean([item.bond_mae_angstrom for item in valid])) if valid else float("nan"),
            "p90_bond_mae_angstrom": float(np.quantile([
                item.bond_mae_angstrom for item in valid
            ], 0.90)) if valid else float("nan"),
            "median_angle_mae_degrees": float(np.median([item.angle_mae_degrees for item in valid])) if valid else float("nan"),
            "mean_angle_mae_degrees": float(np.mean([item.angle_mae_degrees for item in valid])) if valid else float("nan"),
            "p90_angle_mae_degrees": float(np.quantile([
                item.angle_mae_degrees for item in valid
            ], 0.90)) if valid else float("nan"),
            "systems_with_dihedrals": len(dihedral_valid),
            "median_dihedral_mae_degrees": float(np.median([
                item.dihedral_mae_degrees for item in dihedral_valid
            ])) if dihedral_valid else float("nan"),
            "mean_dihedral_mae_degrees": float(np.mean([
                item.dihedral_mae_degrees for item in dihedral_valid
            ])) if dihedral_valid else float("nan"),
            "p90_dihedral_mae_degrees": float(np.quantile([
                item.dihedral_mae_degrees for item in dihedral_valid
            ], 0.90)) if dihedral_valid else float("nan"),
            "topology_preserved": sum(item.topology_preserved is True for item in valid),
            "total_wall_seconds": float(sum(item.wall_seconds for item in valid)),
        }
    return summary


def write_payload(
    output: Path,
    paths: list[Path],
    records: list[Result],
    *,
    workers: int,
    threads_per_xtb: int,
    complete: bool,
) -> None:
    elements: set[str] = set()
    atom_counts = []
    for path in paths:
        atoms, _coordinates = read_xyz(path)
        elements.update(atoms)
        atom_counts.append(len(atoms))
    payload = {
        "schema": "ZAFF0_TRANSFERABILITY_BENCHMARK_V2",
        "reference": "reference equilibrium geometries",
        "zaff0_contract": "NO_QM_ELECTRONEGATIVITY_PAULING_FALLBACK",
        "complete": bool(complete),
        "systems": [path.stem for path in paths],
        "coverage": {
            "system_count": len(paths),
            "elements": sorted(elements),
            "minimum_atoms": min(atom_counts, default=0),
            "maximum_atoms": max(atom_counts, default=0),
        },
        "resources": {"workers": workers, "threads_per_xtb": threads_per_xtb},
        "summary": summarize(records),
        "results": [asdict(item) for item in sorted(records, key=lambda item: (item.system, item.method))],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xtb", type=Path, required=True)
    parser.add_argument("--amber-bin", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads-per-xtb", type=int, default=3)
    parser.add_argument("--systems", nargs="*", default=list(DEFAULT_SYSTEMS))
    parser.add_argument("--all-systems", action="store_true")
    parser.add_argument(
        "--methods", nargs="+", choices=("ZAFF0", "GAFF2", "MMFF", "GFN-FF"),
        default=("ZAFF0", "GAFF2", "MMFF", "GFN-FF"),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    paths = (
        sorted(args.geometry_root.glob("*.xyz"))
        if args.all_systems
        else [args.geometry_root / f"{name}.xyz" for name in args.systems]
    )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing PCS2 geometries: " + ", ".join(missing))
    records: list[Result] = []
    if args.resume and args.output.is_file():
        previous = json.loads(args.output.read_text())
        records = [Result(**item) for item in previous.get("results", ())]
    expected_methods = set(args.methods)
    completed = {
        path.stem
        for path in paths
        if expected_methods.issubset(
            {item.method for item in records if item.system == path.stem}
        )
    }
    pending_paths = [path for path in paths if path.stem not in completed]
    # ZAFF compilation and optimization contain substantial Python-side graph
    # and primitive work.  Processes avoid serializing independent molecules
    # behind the interpreter lock; external backends remain isolated as well.
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                one_system,
                path,
                args.xtb,
                args.amber_bin,
                args.threads_per_xtb,
                tuple(method for method in args.methods if not any(
                    item.system == path.stem and item.method == method
                    for item in records
                )),
            ): path.stem
            for path in pending_paths
        }
        for future in as_completed(futures):
            chunk = future.result()
            records.extend(chunk)
            print(f"completed {futures[future]}", flush=True)
            write_payload(
                args.output, paths, records,
                workers=args.workers,
                threads_per_xtb=args.threads_per_xtb,
                complete=False,
            )
    write_payload(
        args.output, paths, records,
        workers=args.workers,
        threads_per_xtb=args.threads_per_xtb,
        complete=True,
    )
    print(json.dumps(summarize(records), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
