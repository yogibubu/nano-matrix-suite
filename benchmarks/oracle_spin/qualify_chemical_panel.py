"""Bounded, resumable independent chemical qualification; remote compute only."""

import argparse
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT / "packages").glob("*/src"))]
sys.path.insert(0, str(Path(__file__).parent))
from chemical_panel import chemical_panel


def atomic_write(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def cached(path, request, calculate):
    key = sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if path.exists():
        old = json.loads(path.read_text())
        if old["request_sha256"] != key:
            raise ValueError(f"incompatible qualification record: {path}")
        return old
    started = time.monotonic()
    record = dict(request=request, request_sha256=key)
    try:
        record.update(calculate())
    except (RuntimeError, ValueError) as error:
        record.update(converged=False, error=str(error))
    record["seconds"] = time.monotonic() - started
    atomic_write(path, record)
    return record


def external_reference(case):
    from tblite.interface import Calculator
    from matrix_chem.topology.elements import atomic_number
    from matrix_gfn2.scc import BOLTZMANN_HARTREE_PER_KELVIN

    calc = Calculator(
        "GFN2-xTB",
        np.array([atomic_number(a) for a in case["atoms"]]),
        np.asarray(case["coordinates_angstrom"]) / 0.529177210903,
        charge=case["charge"],
        uhf=case["multiplicity"] - 1,
    )
    calc.set("verbosity", 0)
    calc.set("accuracy", 0.001)
    calc.set("max-iter", 350)
    calc.set("temperature", 300.0 * BOLTZMANN_HARTREE_PER_KELVIN)
    calc.add("spin-polarization", 1.0)
    result = calc.singlepoint()
    return dict(
        converged=True,
        energy_hartree=float(result.get("energy")),
        charges=np.asarray(result.get("charges")).tolist(),
        gradient=np.asarray(result.get("gradient")).tolist(),
    )


def dft_reference(case, directory, *, recovery=False):
    from pyscf import dft, gto, lib
    from pyscf.scf.smearing import smearing_
    from matrix_gfn2.scc import BOLTZMANN_HARTREE_PER_KELVIN

    lib.num_threads(1)
    molecule = gto.M(
        atom=list(zip(case["atoms"], case["coordinates_angstrom"])),
        basis="def2-svp",
        charge=case["charge"],
        spin=case["multiplicity"] - 1,
        unit="Angstrom",
        verbose=0,
        max_memory=1500,
    )
    mf = dft.UKS(molecule)
    mf.xc = "PBE0"
    mf.grids.level = 2
    smearing_(mf, sigma=300.0 * BOLTZMANN_HARTREE_PER_KELVIN, method="fermi", fix_spin=True)
    if recovery:
        mf.damp = 0.5
        mf.level_shift = 0.5
        mf.diis_start_cycle = 8
        mf.diis_space = 12
    mf.conv_tol = 1.0e-8
    mf.max_cycle = 100
    mf.chkfile = str(directory / (case["name"] + ".chk"))
    checkpoint = Path(mf.chkfile)
    if checkpoint.exists():
        density = mf.from_chk(str(checkpoint))
    else:
        density = None
    mf.kernel(dm0=density)
    return dict(
        converged=bool(mf.converged),
        energy_hartree=float(mf.e_free),
        electronic_energy_hartree=float(mf.e_tot),
        temperature_kelvin=300.0,
        energy_kind="Mermin_free_energy",
        basis="def2-svp",
        xc="PBE0",
        grid_level=2,
        fix_spin=True,
        maximum_cycles=100,
        resumed_from_checkpoint=bool(recovery and checkpoint.exists()),
        execution_strategy="damped-diis-recovery" if recovery else "default-diis",
    )


def native_calculation(case, output, solver):
    from matrix_gfn2 import SpinPolarizedGFN2Calculator

    calc = SpinPolarizedGFN2Calculator(
        case["atoms"],
        charge=case["charge"],
        multiplicity=case["multiplicity"],
        temperature_kelvin=300.0,
        maximum_scf_iterations=350,
        density_solver=solver,
    )
    result = calc.evaluate(
        case["coordinates_angstrom"],
        checkpoint_path=output / (case["name"] + "-" + solver + ".npz"),
        recover_scf=True,
    )
    return dict(
        converged=result.converged,
        energy_hartree=result.energy_hartree,
        charges=result.charges_electron.tolist(),
        spin=result.spin_populations.tolist(),
        gradient=result.gradient.tolist(),
        iterations=result.iterations,
        electronic_quality=result.electronic_quality,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", choices=("references", "native", "all"), default="all")
    parser.add_argument(
        "--resume-failed-dft",
        action="store_true",
        help="One additional 100-cycle attempt from each failed DFT checkpoint",
    )
    args = parser.parse_args()
    host = socket.getfqdn()
    if not (host == "oracle.sns.it" or socket.gethostname().lower().startswith("mac-studio")):
        raise RuntimeError("chemical jobs require verified Oracle or Mac Studio, never the laptop")
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    source_root = ROOT / "packages/matrix-gfn2/src/matrix_gfn2"
    digest = sha256()
    for source in sorted((*source_root.glob("*.py"), *source_root.glob("data/*"))):
        if source.is_file():
            digest.update(source.name.encode())
            digest.update(source.read_bytes())
    source_hash = digest.hexdigest()
    for case in chemical_panel():
        request = dict(case=case, temperature_kelvin=300.0, maximum_iterations=350)
        if args.phase in ("references", "all"):
            cached(
                args.output / (case["name"] + "-tblite.json"),
                dict(request, executor="tblite", version=importlib.metadata.version("tblite")),
                lambda case=case: external_reference(case),
            )
            if case["dft_reference"]:
                cached(
                    args.output / (case["name"] + "-PBE0.json"),
                    dict(
                        request,
                        executor="PySCF",
                        version=importlib.metadata.version("pyscf"),
                        basis="def2-svp",
                        xc="PBE0",
                        grid_level=2,
                        maximum_cycles=100,
                    ),
                    lambda case=case: dft_reference(case, args.output),
                )
        if args.resume_failed_dft and case["dft_reference"]:
            original = args.output / (case["name"] + "-PBE0.json")
            if original.exists() and not json.loads(original.read_text())["converged"]:
                cached(
                    args.output / (case["name"] + "-PBE0-recovery.json"),
                    dict(
                        request,
                        executor="PySCF",
                        version=importlib.metadata.version("pyscf"),
                        basis="def2-svp",
                        xc="PBE0",
                        grid_level=2,
                        maximum_cycles=100,
                        recovery="checkpoint-damped-diis",
                    ),
                    lambda case=case: dft_reference(case, args.output, recovery=True),
                )
        if args.phase in ("native", "all"):
            for solver in ("diagonalization", "sparse-eigsh"):
                cached(
                    args.output / (case["name"] + "-" + solver + ".json"),
                    dict(request, solver=solver, source_sha256=source_hash),
                    lambda case=case, solver=solver: native_calculation(case, args.output, solver),
                )
        print(case["name"], args.phase, "complete", flush=True)
    for case in chemical_panel():
        entries = {
            method: json.loads(path.read_text())
            for method in ("tblite", "diagonalization", "sparse-eigsh", "PBE0")
            if (path := args.output / (case["name"] + "-" + method + ".json")).exists()
        }
        retry = args.output / (case["name"] + "-PBE0-recovery.json")
        if retry.exists():
            entries["PBE0-initial"] = entries.get("PBE0")
            entries["PBE0"] = json.loads(retry.read_text())
        comparison = dict(case=case["name"], calculations=entries)
        if all(
            method in entries and entries[method]["converged"]
            for method in ("tblite", "diagonalization", "sparse-eigsh")
        ):
            dense, other, reference = [
                entries[k] for k in ("diagonalization", "sparse-eigsh", "tblite")
            ]
            comparison.update(
                sparse_dense_energy_difference_hartree=other["energy_hartree"]
                - dense["energy_hartree"],
                sparse_dense_charge_max_difference=float(
                    np.max(abs(np.array(dense["charges"]) - other["charges"]))
                ),
                sparse_dense_spin_max_difference=float(
                    np.max(abs(np.array(dense["spin"]) - other["spin"]))
                ),
                sparse_dense_gradient_max_difference=float(
                    np.max(abs(np.array(dense["gradient"]) - other["gradient"]))
                ),
                tblite_energy_difference_hartree=dense["energy_hartree"]
                - reference["energy_hartree"],
                tblite_charge_max_difference=float(
                    np.max(abs(np.array(dense["charges"]) - reference["charges"]))
                ),
                tblite_gradient_max_difference=float(
                    np.max(abs(np.array(dense["gradient"]) - reference["gradient"]))
                ),
            )
        comparison["implementation_qualified"] = (
            abs(comparison.get("sparse_dense_energy_difference_hartree", float("inf"))) < 2.0e-7
            and abs(comparison.get("tblite_energy_difference_hartree", float("inf"))) < 2.0e-7
            and all(
                comparison.get(key, float("inf")) < 2.0e-6
                for key in (
                    "sparse_dense_charge_max_difference",
                    "sparse_dense_spin_max_difference",
                    "sparse_dense_gradient_max_difference",
                    "tblite_charge_max_difference",
                    "tblite_gradient_max_difference",
                )
            )
        )
        records.append(comparison)
    spin_comparisons = []
    for prefix in ("iron_ion", "iron_hexaaqua"):
        row = dict(system=prefix)
        for method in ("diagonalization", "sparse-eigsh", "tblite", "PBE0"):
            paths = [args.output / (f"{prefix}_m{m}-{method}.json") for m in (1, 5)]
            if all(p.exists() for p in paths):
                if method == "PBE0":
                    paths = [
                        p.with_name(p.stem + "-recovery.json")
                        if p.with_name(p.stem + "-recovery.json").exists()
                        else p
                        for p in paths
                    ]
                pair = [json.loads(p.read_text()) for p in paths]
                if all(p["converged"] for p in pair):
                    row[method + "_quintet_minus_singlet_hartree"] = (
                        pair[1]["energy_hartree"] - pair[0]["energy_hartree"]
                    )
        if (
            "PBE0_quintet_minus_singlet_hartree" in row
            and "diagonalization_quintet_minus_singlet_hartree" in row
        ):
            a, b = (
                row["PBE0_quintet_minus_singlet_hartree"],
                row["diagonalization_quintet_minus_singlet_hartree"],
            )
            row["same_spin_ordering"] = bool(a * b > 0)
            row["spin_gap_difference_hartree"] = b - a
        spin_comparisons.append(row)
    atomic_write(
        args.output / "summary.json",
        dict(
            schema="matrix.oracle.spin.chemical_panel.v1",
            host=host,
            cases=records,
            spin_comparisons=spin_comparisons,
            implementation_qualified=all(r["implementation_qualified"] for r in records),
            dft_coverage_complete=all(
                r["calculations"].get("PBE0", {}).get("converged", False)
                for r in records
                if any(c["name"] == r["case"] and c["dft_reference"] for c in chemical_panel())
            ),
            chemical_accuracy_claim="Parity does not establish chemical accuracy; report higher-level spin-gap differences",
            scope="fixed-geometry comparisons; selected stationary solutions, no global spin-ground-state certificate",
            budget=dict(
                cases=8,
                native_requested_states=16,
                native_maximum_target_attempts_per_state=3,
                native_annealing_maximum_cycles_per_state=16,
                tblite=8,
                pbe0=4,
                threads_per_job=1,
                pbe0_memory_mb=1500,
                pbe0_maximum_cycles=100,
                pbe0_failed_checkpoint_retries=sum(
                    1 for _ in args.output.glob("*-PBE0-recovery.json")
                ),
            ),
        ),
    )

    if args.phase in ("native", "all") and not all(r["implementation_qualified"] for r in records):
        raise RuntimeError(
            "chemical panel implementation parity failed; see persisted summary.json"
        )


if __name__ == "__main__":
    main()
