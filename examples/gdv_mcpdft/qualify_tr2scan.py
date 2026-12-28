"""Compare native translated r2SCAN with PySCF on identical state/grid data."""
import argparse
import json
import re
import socket
from pathlib import Path

import numpy as np
from pyscf import dft, gto, lib, mcpdft, scf
from pyscf.fci import cistring
from pyscf.mcpdft.mcpdft import energy_tot

from qualify_states import NativeGrid, fchk_field, read_grid, state_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("reference", type=Path)
    a = p.parse_args()
    assert socket.gethostname() == "oracle.sns.it"
    lib.num_threads(2)
    log = (a.folder / "native.log").read_text()
    assert "Normal termination" in log
    native = re.findall(r"MATRIX tr2SCAN state=\s*(\d+)"
                        r" classical/ontop/total=\s*([-\d.]+)"
                        r"\s*([-\d.]+)\s*([-\d.]+)", log)
    numbers = fchk_field(a.reference / "water.fchk", "Atomic numbers").astype(int)
    xyz = fchk_field(a.reference / "water.fchk", "Current cartesian coordinates").reshape(-1, 3)
    mol = gto.M(atom=list(zip(numbers, xyz)), unit="Bohr", basis="sto-3g",
                spin=0, verbose=0)
    mf = scf.RHF(mol)
    results = []
    for (state, classical, ontop, total) in native:
        state = int(state)
        r = state_file(a.folder / f"matrix_mc_state_{state:03d}.dat")
        old = state_file(a.reference / f"matrix_mc_state_{state:03d}.dat")
        reference_error = max(float(np.max(abs(r[k] - old[k])))
                              for k in ("mo", "da", "ab"))
        assert reference_error < 1e-10, "The existing reference changed"
        fidelity = float(abs(np.vdot(r["ci"], old["ci"])) ** 2)
        assert abs(fidelity - 1) < 1e-10, "The CI reference changed"
        canonical = cistring.make_strings(range(r["ncas"]), r["ne"])
        order = [list(r["strings"]).index(s) for s in canonical]
        ci = r["ci"][np.ix_(order, order)]
        grid = read_grid(a.folder / f"matrix_tr2_grid_{state:03d}.bin")
        model = mcpdft.CASSCF(mf, "tR2SCAN", r["ncas"], (r["ne"],) * 2)
        model.mo_coeff, model.ci = r["mo"], ci
        ng = NativeGrid(mol)
        ng.coords, ng.weights = grid[:, :3].copy(), grid[:, 3].copy()
        model.otfnal.grids = ng
        energy, eot = energy_tot(model)
        # Native Gaussian tau uses |grad phi|^2; LibXC uses half that value.
        rho = np.zeros((2, 6, len(grid)))
        rho[0, :4], rho[1, :4] = grid[:, [4, 6, 7, 8]].T, grid[:, [5, 9, 10, 11]].T
        rho[:, 5] = .5 * grid[:, 12:14].T
        exc = dft.libxc.eval_xc("R2SCAN", rho, spin=1, deriv=0)[0]
        direct = float(np.dot(grid[:, 3], exc * rho[:, 0].sum(axis=0)))
        row = dict(state=state, reference_error=reference_error, ci_fidelity=fidelity,
                   native_energy_hartree=float(total), pyscf_energy_hartree=float(energy),
                   total_error_hartree=float(total) - energy,
                   native_ontop_hartree=float(ontop), pyscf_ontop_hartree=float(eot),
                   translated_grid_libxc_hartree=direct,
                   kernel_integral_error_hartree=float(ontop) - direct,
                   translation_integral_error_hartree=direct - float(eot))
        results.append(row)
        print(json.dumps(row), flush=True)
    assert len(results) == 3
    error = float(max(abs(r["total_error_hartree"]) for r in results))
    translation = float(max(abs(r["translation_integral_error_hartree"]) for r in results))
    result = dict(status="TRANSLATION_PASS" if translation < 1e-7 else "FAIL",
                  states=results, maximum_energy_error_hartree=error,
                  maximum_translation_error_hartree=translation,
                  translation_tolerance_hartree=1e-7,
                  total_energy_agreement_within_1e_minus7=error < 1e-7,
                  native_kernel_retained=True,
                  note="The native r2SCAN kernel and LibXC are compared separately; "
                       "the direct LibXC replay isolates the density translation. "
                       "No native kernel constants or energy tolerances are changed.",
                  host=socket.gethostname(), libxc_version=dft.libxc.__version__)
    (a.folder / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    assert result["status"] == "TRANSLATION_PASS", result


if __name__ == "__main__":
    main()
