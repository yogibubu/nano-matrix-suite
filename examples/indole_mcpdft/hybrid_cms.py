"""Fixed-reference hybrid CMS sensitivity, checked by native hybrid evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import numpy as np
from pyscf import gto, scf, mcpdft, lib
from pyscf.mcpdft import otfnal


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fraction", type=float, help="evaluate only this hybrid fraction")
    a = p.parse_args()
    fractions = [0., .1, .25, .5] if a.fraction is None else [a.fraction]
    assert all(np.isfinite(x) and 0 <= x <= 1 for x in fractions)
    checked_fraction = .25 if a.fraction is None else a.fraction
    assert platform.system() == "Darwin"
    assert subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip() == "Mac15,14"
    lib.num_threads(8)
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output/"result.json").exists():
        previous = json.loads((a.output/"result.json").read_text())
        assert [x["fraction"] for x in previous["rows"]] == fractions, "preserve incompatible previous calculation"
        print("Completed result retained")
        return
    geometry = a.baseline.parent/"indole_published.xyz"
    mol = gto.M(atom="\n".join(geometry.read_text().splitlines()[2:]), unit="Angstrom",
                basis="aug-cc-pVDZ", charge=0, spin=0, max_memory=24000,
                verbose=4, output=str(a.output/"native.log"))
    mf = scf.RHF(mol)
    mf.__dict__.update(lib.chkfile.load(str(a.baseline/"rhf.chk"), "scf"))
    mf.converged = True
    raw = np.load(a.baseline/"sa3_wavefunction.npz")
    saved = np.load(a.baseline/"parallel_postprocessing/cms_pdft_reference.npz")
    hmc, diag = saved["heff_mcscf"], saved["hdiag_pdft"]
    ci = saved["ci"]
    functional = "tPBE0" if checked_fraction == .25 else "t" + otfnal.make_hybrid_fnal("PBE", checked_fraction, hyb_type="average")
    native = mcpdft.CASSCF(mf, functional, 9, 10, grids_level=4).multi_state([1/3]*3, method="CMS")
    native.mo_coeff = saved["mo_coeff"]
    native.mo_energy = raw["mo_energy"]
    native.ci = list(ci)
    native.e_mcscf = raw["e_states"]
    native.e_cas = raw["e_cas"]
    native.fcisolver.e_states = raw["e_states"]
    native.heff_mcscf = hmc.copy()
    native.converged = True
    native.hdiag_pdft = native.compute_pdft_energy_(dump_chk=False)[-1]
    expected = (1-checked_fraction)*diag+checked_fraction*np.diag(hmc)
    np.testing.assert_allclose(native.hdiag_pdft, expected, rtol=0, atol=1e-8)
    baseline_h = hmc.copy()
    baseline_h[np.diag_indices(3)] = diag
    np.testing.assert_allclose(np.linalg.eigvalsh(baseline_h), saved["energies"], rtol=0, atol=1e-9)
    rows = []
    for fraction in fractions:
        h = hmc.copy()
        h[np.diag_indices(3)] = (1-fraction)*diag+fraction*np.diag(hmc)
        energy, u = np.linalg.eigh(h)
        if fraction == checked_fraction:
            np.testing.assert_allclose(h, native.get_heff_pdft(), rtol=0, atol=1e-8)
        final_ci = np.einsum("ab,aij->bij", u, ci)
        overlaps = np.einsum("aij,bij->ab", raw["ci"], final_ci)
        weights = overlaps**2
        # Character is tracked against the previously assigned CASSCF states.
        assignment = np.argmax(weights, axis=1)
        assert len(set(assignment)) == 3 and np.min(weights[np.arange(3), assignment]) > .5
        gaps = (energy-energy[0])*27.211386245981
        rows.append(dict(fraction=fraction, energies_hartree=energy.tolist(),
                         Lb_ev=float(gaps[assignment[1]]), La_ev=float(gaps[assignment[2]]),
                         La_minus_Lb_ev=float(gaps[assignment[2]]-gaps[assignment[1]]),
                         casscf_character_weights=weights.tolist()))
    result = dict(definition="hybrid average of CASSCF and tPBE intermediate-state diagonal energies; unchanged CMS molecular-Hamiltonian off-diagonals",
                  native_functional=functional, native_checked_fraction=checked_fraction,
                  native_max_diagonal_error_hartree=float(np.max(abs(native.hdiag_pdft-expected))),
                  geometry_sha256=hashlib.sha256(geometry.read_bytes()).hexdigest(),
                  reference_sha256=hashlib.sha256((a.baseline/"parallel_postprocessing/cms_pdft_reference.npz").read_bytes()).hexdigest(),
                  host=platform.node(), threads=lib.num_threads(), rows=rows,
                  scope="fixed-reference sensitivity; no fitting or new orbital optimization; no selection of an optimum fraction")
    (a.output/"result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
