"""Resume a failed PBE0 reference through a bounded zero-T orbital seed.

The zero-temperature seed is never accepted as the requested 300 K reference.
The regular reference owner rechecks the physical target-temperature density
and stability and retains every earlier failed attempt separately.
"""

import argparse
import json
from pathlib import Path
import shutil
import socket
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT / "packages").glob("*/src"))]
sys.path.insert(0, str(Path(__file__).parent))
from pbe0_references import one_reference, atomic_json


def recover(directory, name):
    from pyscf import dft, scf, lib

    if socket.getfqdn() != "oracle.sns.it":
        raise RuntimeError("reference recovery requires verified Oracle")
    directory = Path(directory)
    record = directory / (name + ".json")
    previous = json.loads(record.read_text())
    if previous["reference_qualified"]:
        return previous
    if (directory / (name + ".recovery.json")).exists():
        return json.loads((directory / (name + ".recovery.json")).read_text())
    request = previous["request"]
    case = request["case"]
    settings = request["settings"]
    multiplicity = request["multiplicity"]
    lib.num_threads(settings["threads"])
    source = directory / (name + ".chk")
    frozen = directory / (name + ".pre-recovery.chk")
    if not frozen.exists():
        shutil.copy2(source, frozen)
    mol, data = scf.chkfile.load_scf(str(frozen))
    if multiplicity == 1 and request.get("state_space") != "spin-restricted-singlet-Mermin-v1":
        raise ValueError("legacy unrestricted MS=0 references are diagnostics, not singlet targets")
    base = (dft.RKS(mol) if multiplicity == 1 else dft.UKS(mol)).density_fit(
        auxbasis="def2-universal-jkfit"
    )
    base.xc = "PBE0"
    base.grids.level = settings["grid_level"]
    base.max_memory = settings["memory_mb"]
    base.conv_tol = 2.0e-9
    solver = base.newton()
    solver.max_cycle = 40
    solver.conv_tol = 2.0e-9
    solver.conv_tol_grad = 1.0e-6
    solver.chkfile = str(directory / (name + ".zero-temperature-seed.chk"))
    dm = np.asarray(base.from_chk(str(frozen)))
    seed_proof = None
    # Prefer the already computed downhill mode to the stationary saddle.
    # All earlier SCF densities remain in their original checkpoints.
    for proof_path in sorted(
        directory.glob(name + ".stability-*.json"),
        key=lambda p: p.stat().st_mtime, reverse=True,
    ):
        proof = json.loads(proof_path.read_text())
        seed_path = proof_path.with_suffix(".npz")
        if (
            proof["request_sha256"] == previous["request_sha256"]
            and proof["stability"]["status"] == "unstable"
            and seed_path.exists()
        ):
            with np.load(seed_path, allow_pickle=False) as archive:
                dm = np.array([archive["alpha"], archive["beta"]])
            if multiplicity == 1:
                dm = dm.sum(axis=0)
            seed_proof = str(proof_path)
            break
    solver.callback = lambda env: atomic_json(
        directory / (name + ".seed-progress.json"),
        dict(
            iteration=int(env.get("imacro", env.get("cycle", -1))),
            energy_hartree=float(env["e_tot"]),
        ),
    )
    solver.kernel(dm0=dm)
    if not solver.converged:
        raise RuntimeError("zero-temperature reference seed exhausted its 40-cycle budget")
    # Copy the converged seed to the standard owner. Its 300 K fixed-point,
    # electron counts and Mermin curvature must all pass before acceptance.
    shutil.copy2(solver.chkfile, source)
    failed = directory / (name + ".initial-failure.json")
    if not failed.exists():
        record.rename(failed)
    else:
        record.unlink()
    result = one_reference((case, multiplicity, settings, str(directory)))
    result["additional_recovery"] = dict(
        seed_temperature_kelvin=0.0,
        accepted_seed_as_reference=False,
        zero_temperature_maximum_cycles=40,
        original_reference_record=str(failed),
        requested_temperature_kelvin=settings["temperature_kelvin"],
        downhill_seed_proof=seed_proof,
    )
    atomic_json(record, result)
    atomic_json(directory / (name + ".recovery.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    result = recover(args.directory, args.name)
    print(args.name, result["reference_qualified"], flush=True)
