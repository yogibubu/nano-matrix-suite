"""Remote-only native GDV/PySCF CAS-PDFT baseline qualification."""

import argparse
import json
from pathlib import Path
import platform
import re
import socket
import pyscf
from pyscf import gto, scf, mcscf, mcpdft, lib


def main():
    p = argparse.ArgumentParser()
    p.add_argument("native_log", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    host = socket.gethostname()
    if not (host.startswith("oracle") or host.startswith("Mac-2")):
        raise RuntimeError("Electronic validation must run on Oracle or Mac Studio.")
    lib.num_threads(2)
    mol = gto.M(
        atom="H 0 0 -0.37; H 0 0 0.37",
        basis="sto-3g",
        unit="Angstrom",
        spin=0,
        verbose=4,
        output=str(a.output.with_suffix(".log")),
    )
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, 2, 2).run(conv_tol=1e-11)
    if not mf.converged or not mc.converged:
        raise RuntimeError("Unconverged reference")
    values = {}
    for name in ["tPBE", "ftPBE"]:
        model = mcpdft.CASSCF(mf, name, 2, 2)
        model.mo_coeff = mc.mo_coeff.copy()
        model.ci = mc.ci.copy()
        model.otfnal.grids.atom_grid = (199, 974)
        model.otfnal.grids.prune = None
        values[name] = float(model.energy_tot()[0])
    text = a.native_log.read_text()
    matches = re.findall(r"ITran=\s*(\d+).*?EPDFT=\s*([-+\d.DEe]+)", text)
    native = {int(k): float(v.replace("D", "E")) for k, v in matches}
    if "Normal termination" not in text or 0 not in native:
        raise RuntimeError("Native CAS-PDFT has not terminated normally.")
    delta = native[0] - values["tPBE"]
    record = dict(
        host=host,
        pyscf=pyscf.__version__,
        platform=platform.platform(),
        system="H2 R=0.74 Angstrom STO-3G full CAS(2,2)",
        casscf=float(mc.e_tot),
        pyscf_energies=values,
        native_energies=native,
        tPBE_difference_hartree=delta,
        tolerance_hartree=2e-6,
        status="PASS" if abs(delta) < 2e-6 else "FAIL",
    )
    a.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    if record["status"] != "PASS":
        raise RuntimeError("Native/PySCF CAS-PDFT mismatch")


if __name__ == "__main__":
    main()
