"""One user-selected CMS/MC25 hybrid fraction on the completed CMS basis."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import gto, lib, mcpdft, scf
from pyscf.mcpdft import otfnal
from scan_mc25_fraction import serial_preset


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("standard_mc25", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fraction", type=float, required=True)
    a = p.parse_args()
    assert np.isfinite(a.fraction) and 0 <= a.fraction <= 1
    assert platform.system() == "Darwin"
    assert subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip() == "Mac15,14"
    lib.num_threads(8)
    a.output.mkdir(parents=True, exist_ok=True)
    geometry = a.baseline.parent / "indole_published.xyz"
    raw_path = a.baseline / "sa3_wavefunction.npz"
    reference_path = a.standard_mc25 / "cms_pdft_mc25.npz"
    original_preset = serial_preset(otfnal.OT_PRESET["MC25"])
    request = dict(method="CMS-PDFT", fraction=a.fraction, standard_fraction=.28,
                   original_preset=original_preset, geometry_sha256=digest(geometry),
                   casscf_sha256=digest(raw_path), cms_reference_sha256=digest(reference_path),
                   driver_sha256=digest(Path(__file__)), pyscf_version=pyscf.__version__,
                   basis="aug-cc-pVDZ", grids_level=4, orbital_optimization=False)
    identity = a.output / "request.json"
    if identity.exists():
        assert json.loads(identity.read_text()) == request
    else:
        identity.write_text(json.dumps(request, indent=2))
    if (a.output / "result.json").exists():
        print("Completed result retained", flush=True)
        return
    mol = gto.M(atom="\n".join(geometry.read_text().splitlines()[2:]), unit="Angstrom",
                basis=request["basis"], charge=0, spin=0, max_memory=24000,
                verbose=4, output=str(a.output / "native.log"))
    mf = scf.RHF(mol)
    mf.__dict__.update(lib.chkfile.load(str(a.baseline / "rhf.chk"), "scf"))
    mf.converged = True
    raw, saved = np.load(raw_path), np.load(reference_path)
    np.testing.assert_array_equal(raw["mo_coeff"], saved["mo_coeff"])
    preset = copy.deepcopy(otfnal.OT_PRESET["MC25"])
    preset["hyb"] = (a.fraction, a.fraction, 0.)
    preset["facs"] = (1-a.fraction, 1-a.fraction)
    name = f"MC25CMSSENS{round(a.fraction*10000)}"
    otfnal.register_otfnal(name, preset)
    native = mcpdft.CASSCF(mf, "t"+name, 9, 10, grids_level=4).multi_state([1/3]*3, method="CMS")
    native.mo_coeff = saved["mo_coeff"].copy()
    native.mo_energy = raw["mo_energy"].copy()
    native.ci = list(saved["ci_intermediate"].copy())
    native.e_mcscf = raw["e_states"].copy()
    native.e_cas = raw["e_cas"].copy()
    native.fcisolver.e_states = raw["e_states"].copy()
    native.heff_mcscf = saved["heff_mcscf"].copy()
    native.converged = True
    native.hdiag_pdft = native.compute_pdft_energy_(dump_chk=False)[-1]
    alpha = (1-a.fraction)/(1-.28)
    expected = alpha*saved["hdiag_pdft"]+(1-alpha)*np.diag(saved["heff_mcscf"])
    np.testing.assert_allclose(native.hdiag_pdft, expected, rtol=0, atol=1e-8)
    h = native.get_heff_pdft()
    energy, u = native._eig_si(h)
    np.testing.assert_allclose(h@u, u*energy, rtol=0, atol=1e-9)
    final_ci = np.einsum("ab,aij->bij", u, np.asarray(native.ci))
    weights = np.einsum("aij,bij->ab", raw["ci"], final_ci)**2
    assignment = np.argmax(weights, axis=1)
    assert len(set(assignment)) == 3 and assignment[0] == 0
    assert np.min(weights[np.arange(3), assignment]) > .5
    gaps = (energy-energy[0])*27.211386245981
    result = dict(request=request, method="CMS-PDFT", functional="modified MC25", fraction=a.fraction,
                  energies_hartree=energy.tolist(), hamiltonian_hartree=h.tolist(),
                  Lb_ev=float(gaps[assignment[1]]), La_ev=float(gaps[assignment[2]]),
                  La_minus_Lb_ev=float(gaps[assignment[2]]-gaps[assignment[1]]),
                  casscf_character_weights=weights.tolist(), character_assignment_qualified=True,
                  max_native_consistency_error_hartree=float(np.max(abs(native.hdiag_pdft-expected))),
                  host=platform.node(), openmp_threads=lib.num_threads())
    assert serial_preset(otfnal.OT_PRESET["MC25"]) == original_preset
    (a.output / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
