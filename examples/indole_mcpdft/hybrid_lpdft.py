"""Native hybrid L-PDFT at fixed, completed SA3-CASSCF reference.

Every requested fraction is evaluated by PySCF. Matrix interpolation is an
independent check, not an interpolation of the final adiabatic energies.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import gto, lib, mcpdft, scf
from pyscf.mcpdft import otfnal


FRACTIONS = (0., .1, .25, .5)
HARTREE_TO_EV = 27.211386245981


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fraction", type=float, help="evaluate only this hybrid fraction")
    args = parser.parse_args()
    fractions = FRACTIONS if args.fraction is None else (args.fraction,)
    assert all(np.isfinite(x) and 0 <= x <= 1 for x in fractions)
    assert platform.system() == "Darwin"
    assert subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip() == "Mac15,14"
    lib.num_threads(8)
    assert lib.num_threads() == 8
    args.output.mkdir(parents=True, exist_ok=True)
    geometry = args.baseline.parent / "indole_published.xyz"
    raw_path = args.baseline / "sa3_wavefunction.npz"
    saved_path = args.baseline / "parallel_postprocessing/l_pdft_reference.npz"
    identity = dict(fractions=fractions, geometry_sha256=digest(geometry),
                    casscf_sha256=digest(raw_path), previous_lpdft_sha256=digest(saved_path),
                    driver_sha256=digest(Path(__file__)), basis="aug-cc-pVDZ",
                    ncas=9, nelecas=10, weights=[1/3]*3, grids_level=4,
                    pyscf_version=pyscf.__version__)
    # JSON-normalize the tuple before comparing a persisted request.
    identity = json.loads(json.dumps(identity))
    request_path = args.output / "request.json"
    if request_path.exists():
        assert json.loads(request_path.read_text()) == identity, "preserve previous incompatible evidence"
    else:
        request_path.write_text(json.dumps(identity, indent=2))
    if (args.output / "result.json").exists():
        print("Completed result retained", flush=True)
        return
    mol = gto.M(atom="\n".join(geometry.read_text().splitlines()[2:]), unit="Angstrom",
                basis=identity["basis"], charge=0, spin=0, max_memory=24000,
                verbose=4, output=str(args.output / "native.log"))
    mf = scf.RHF(mol)
    mf.__dict__.update(lib.chkfile.load(str(args.baseline / "rhf.chk"), "scf"))
    mf.converged = True
    raw = np.load(raw_path)
    saved = np.load(saved_path)
    np.testing.assert_allclose(raw["mo_coeff"], saved["mo_coeff"], rtol=0, atol=1e-12)
    raw_ci = raw["ci"]
    np.testing.assert_allclose(np.einsum("aij,bij->ab", raw_ci, raw_ci),
                               np.eye(3), rtol=0, atol=1e-8)
    base_ham = saved["lpdft_ham"]
    mc_ham = np.diag(raw["e_states"])
    rows = []
    for fraction in fractions:
        point_file = args.output / f"fraction_{fraction:.2f}.json"
        if point_file.exists():
            rows.append(json.loads(point_file.read_text()))
            continue
        functional = "t" + otfnal.make_hybrid_fnal("PBE", fraction, hyb_type="average")
        if fraction == .25:
            # Use the named implementation as a check of the custom definition.
            functional = "tPBE0"
        lp = mcpdft.CASSCF(mf, functional, 9, 10, grids_level=4).multi_state([1/3]*3, method="lin")
        lp.mo_coeff = raw["mo_coeff"].copy()
        lp.mo_energy = raw["mo_energy"].copy()
        lp.ci = list(raw_ci.copy())
        lp.e_mcscf = raw["e_states"].copy()
        lp.e_cas = raw["e_cas"].copy()
        lp.fcisolver.e_states = raw["e_states"].copy()
        lp.converged = True
        matrix_file = args.output / f"hamiltonian_{fraction:.2f}.npy"
        if matrix_file.exists():
            h = np.load(matrix_file)
        else:
            h = lp.make_lpdft_ham_()
            np.save(matrix_file, h)
        np.testing.assert_allclose(h, h.T, rtol=0, atol=1e-9)
        expected = (1-fraction)*base_ham + fraction*mc_ham
        np.testing.assert_allclose(h, expected, rtol=0, atol=1e-8)
        energy, u = lp._eig_si(h)
        if fraction == 0:
            np.testing.assert_allclose(energy, saved["energies"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(h @ u, u*energy, rtol=0, atol=1e-9)
        lp.si_pdft = u
        final_ci = lp._get_ci_adiabats(list(raw_ci.copy()))
        weights = np.einsum("aij,bij->ab", raw_ci, np.asarray(final_ci))**2
        assignment = np.argmax(weights, axis=1)
        confident = (len(set(assignment)) == 3 and assignment[0] == 0
                     and np.min(weights[np.arange(3), assignment]) > .5)
        gaps = (energy-energy[0])*HARTREE_TO_EV
        row = dict(fraction=fraction, native_functional=functional,
                   energies_hartree=energy.tolist(), hamiltonian_hartree=h.tolist(),
                   eigenvectors=u.tolist(), ordered_excitation_ev=gaps[1:].tolist(),
                   casscf_character_weights=weights.tolist(),
                   character_assignment_qualified=bool(confident),
                   max_matrix_interpolation_error_hartree=float(np.max(abs(h-expected))))
        if confident:
            row.update(Lb_ev=float(gaps[assignment[1]]), La_ev=float(gaps[assignment[2]]),
                       La_minus_Lb_ev=float(gaps[assignment[2]]-gaps[assignment[1]]),
                       Lb_character_weight=float(weights[1, assignment[1]]),
                       La_character_weight=float(weights[2, assignment[2]]))
        point_file.write_text(json.dumps(row, indent=2))
        print(json.dumps(row), flush=True)
        rows.append(row)
    result = dict(request=identity, host=platform.node(), openmp_threads=lib.num_threads(),
                  definition="H_hybrid = (1-lambda) H_L-PDFT + lambda H_CASSCF in the common CASSCF basis; native evaluation at every fraction",
                  state_character_reference="Previously assigned SA3-CASSCF roots 1=Lb and 2=La; not energy-order labeling",
                  scope="Fixed-reference sensitivity; no orbital reoptimization, empirical shifts, fitting, or optimum-fraction selection",
                  rows=rows)
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print("HYBRID L-PDFT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
