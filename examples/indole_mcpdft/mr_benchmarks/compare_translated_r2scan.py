"""Evaluate translated r2SCAN on preserved PCS2 SA-CASSCF references.

No SCF/CASSCF optimization is run. Native tPBE energies must reproduce
the archived calculation before a new on-top functional is evaluated.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
from pyscf import dft, fci, lib, mcpdft, scf
from pyscf.mcpdft.mcpdft import energy_tot
from threadpoolctl import threadpool_limits

from pbe_family_bridge import state_energy

EV = 27.211386245988


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("molecule", choices=("indole", "pyridine"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert platform.node() == "oracle.sns.it", "Qualified compute host required"
    lib.num_threads(8)
    limits = (threadpool_limits(limits=1, user_api="blas"),
              threadpool_limits(limits=8, user_api="openmp"))
    assert limits
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.source
    archive = json.loads((source / "result.json").read_text())
    assert archive["status"] == "PASS"
    wave = source / "wavefunction.npz"
    before = {name: sha(source / name) for name in
              ("wavefunction.npz", "rhf.chk", "casscf.chk", "result.json")}
    assert before["wavefunction.npz"] == archive["wavefunction_sha256"]
    z = np.load(wave)
    mol = lib.chkfile.load_mol(str(source / "rhf.chk"))
    mol.output = str(args.output / "evaluation.log")
    mol.stdout = open(mol.output, "a")
    mol.max_memory = 16000
    mf = scf.RHF(mol)
    mf.__dict__.update(lib.chkfile.load(str(source / "rhf.chk"), "scf"))
    mf.converged = True
    electrons, orbitals = archive["request"]["CAS"]
    labels = archive["request"]["labels"]
    order = archive["physical_root_order"]
    rows = []
    total = {"tPBE": [], "tr2SCAN": [], "ours": []}
    for physical, label in enumerate(labels):
        root = order[physical]
        ci = z["ci"][root]
        rec = json.loads((source / label / "result.json").read_text())
        cache = args.output / (label + ".json")
        if cache.exists():
            row = json.loads(cache.read_text())
            assert row["source_hashes"] == before
            assert row["driver_sha256"] == sha(__file__)
        else:
            row = dict(label=label, root=root, source_hashes=before,
                       driver_sha256=sha(__file__), energies_hartree={})
            for name in ("tPBE", "tR2SCAN"):
                model = mcpdft.CASSCF(mf, name, orbitals, electrons,
                                     grids_level=archive["request"]["grid_level"])
                model.mo_coeff = z["mo_coeff"]
                model.ci = ci
                model.converged = True
                energy, on_top = energy_tot(model)
                row["energies_hartree"][name] = float(energy)
                row.setdefault("on_top_hartree", {})[name] = float(on_top)
                if name == "tPBE":
                    error = energy - rec["energies_hartree"]["tPBE"]
                    row["tPBE_replay_error_hartree"] = float(error)
                    assert abs(error) < 1e-8, "Archived tPBE replay failed"
                print(args.molecule, label, name, energy, flush=True)
            row["energies_hartree"]["ours"] = state_energy(rec, archive["descriptor"])
            assert abs(row["energies_hartree"]["ours"] -
                       archive["energies_hartree"][physical]) < 1e-10
            ss = fci.spin_op.spin_square(ci, orbitals, (electrons // 2,) * 2)[0]
            row["spin_square"] = float(ss)
            assert abs(ss) < 1e-7
            cache.write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        for key, native in (("tPBE", "tPBE"), ("tr2SCAN", "tR2SCAN"), ("ours", "ours")):
            total[key].append(row["energies_hartree"][native])
    assert before == {name: sha(source / name) for name in before}
    comparisons = {}
    for name, energies in total.items():
        excitation = (np.array(energies[1:]) - energies[0]) * EV
        comparisons[name] = dict(energies_hartree=energies,
                                 excitation_ev=excitation.tolist(),
                                 signed_separation_ev=float(excitation[1] - excitation[0]))
    result = dict(status="PASS", host=platform.node(), molecule=args.molecule,
                  request=archive["request"], source_hashes=before,
                  source_unchanged=True, reference_reoptimized=False,
                  libxc_version=dft.libxc.__version__, labels=labels,
                  comparisons=comparisons, states=rows)
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(comparisons, indent=2), flush=True)


if __name__ == "__main__":
    main()
