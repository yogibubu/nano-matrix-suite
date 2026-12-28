"""MC25 and an MC-PDFT 30% control on the completed indole SA3 reference."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import fci, gto, lib, mcpdft, mcscf, scf
from pyscf.mcpdft import otfnal


HARTREE_TO_EV = 27.211386245981


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("owner_module", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert platform.system() == "Darwin"
    assert subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip() == "Mac15,14"
    lib.num_threads(8)
    assert lib.num_threads() == 8
    args.output.mkdir(parents=True, exist_ok=True)
    geometry = args.baseline.parent / "indole_published.xyz"
    raw_path = args.baseline / "sa3_wavefunction.npz"
    preparation = json.loads((args.baseline / "preparation_result.json").read_text())
    assert preparation["rhf_converged"]
    request = dict(functional="MC25", fraction=.28, basis="aug-cc-pVDZ", ncas=9,
                   nelecas=10, weights=[1/3]*3, grids_level=4,
                   additional_control="MC-PDFT/tPBE hybrid at 30%, native evaluation",
                   geometry_sha256=digest(geometry), casscf_sha256=digest(raw_path),
                   owner_sha256=digest(args.owner_module), driver_sha256=digest(Path(__file__)),
                   pyscf_version=pyscf.__version__, orbital_optimization=False)
    assert request["geometry_sha256"] == preparation["geometry_sha256"]
    identity = args.output / "request.json"
    if identity.exists():
        assert json.loads(identity.read_text()) == request, "preserve previous incompatible calculation"
    else:
        identity.write_text(json.dumps(request, indent=2))
    if (args.output / "result.json").exists():
        print("Completed result retained", flush=True)
        return
    mol = gto.M(atom="\n".join(geometry.read_text().splitlines()[2:]), unit="Angstrom",
                basis=request["basis"], charge=0, spin=0, max_memory=24000,
                verbose=4, output=str(args.output / "native.log"))
    mf = scf.RHF(mol)
    mf.__dict__.update(lib.chkfile.load(str(args.baseline / "rhf.chk"), "scf"))
    mf.converged = True
    raw = np.load(raw_path)
    raw_ci = raw["ci"]
    np.testing.assert_allclose(np.einsum("aij,bij->ab", raw_ci, raw_ci),
                               np.eye(3), rtol=0, atol=1e-8)
    sa = mcscf.CASSCF(mf, 9, 10)
    sa.fcisolver = fci.direct_spin0.FCI(mol)
    sa = sa.state_average_([1/3]*3)
    sa.mo_coeff = raw["mo_coeff"].copy()
    sa.mo_energy = raw["mo_energy"].copy()
    sa.ci = list(raw_ci.copy())
    sa.fcisolver.e_states = raw["e_states"].copy()
    sa.e_tot = float(np.mean(raw["e_states"]))
    sa.e_cas = raw["e_cas"].copy()
    sa.converged = True
    control_path = args.output / "mc_pdft_30.json"
    if not control_path.exists():
        functional = "t" + otfnal.make_hybrid_fnal("PBE", .3, hyb_type="average")
        control = mcpdft.CASSCF(sa, functional, 9, 10, grids_level=4).state_average_([1/3]*3)
        control.mo_coeff = sa.mo_coeff.copy()
        control.mo_energy = sa.mo_energy.copy()
        control.ci = list(raw_ci.copy())
        control.e_mcscf = raw["e_states"].copy()
        control.e_cas = raw["e_cas"].copy()
        control.fcisolver.e_states = raw["e_states"].copy()
        control.converged = True
        control.compute_pdft_energy_(dump_chk=False)
        saved = np.load(args.baseline / "parallel_postprocessing/mc_pdft_reference.npz")
        expected = .7*saved["energies"]+.3*raw["e_states"]
        np.testing.assert_allclose(control.e_states, expected, rtol=0, atol=1e-8)
        energy = np.asarray(control.e_states)
        gaps = (energy-energy[0])*HARTREE_TO_EV
        result = dict(method="MC-PDFT", functional="tPBE average hybrid", fraction=.3,
                      energies_hartree=energy.tolist(), Lb_ev=float(gaps[1]), La_ev=float(gaps[2]),
                      La_minus_Lb_ev=float(gaps[2]-gaps[1]),
                      character_assignment="Unchanged CASSCF states: 1=Lb and 2=La",
                      max_native_energy_error_hartree=float(np.max(abs(energy-expected))))
        control_path.write_text(json.dumps(result, indent=2))
        print("MC-PDFT 30%", json.dumps(result), flush=True)
    spec = importlib.util.spec_from_file_location("qualified_mcpdft_reference", args.owner_module)
    owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner)
    models = owner.pdft_from_completed_casscf(sa, functional="MC25", grids_level=4)
    results = {}
    for name, model in models.items():
        energy = np.asarray(model.e_states)
        if name == "CMS-PDFT":
            if not model.converged:
                raise RuntimeError("CMS diabatization not converged; reference retained")
            final_ci = np.einsum("ab,aij->bij", model.si_pdft, np.asarray(model.ci))
        else:
            final_ci = np.asarray(model.ci)
        weights = np.einsum("aij,bij->ab", raw_ci, final_ci)**2
        assignment = np.argmax(weights, axis=1)
        confident = (len(set(assignment)) == 3 and assignment[0] == 0
                     and np.min(weights[np.arange(3), assignment]) > .5)
        gaps = (energy-energy[0])*HARTREE_TO_EV
        item = dict(method=name, functional="MC25", fraction=.28,
                    energies_hartree=energy.tolist(), casscf_character_weights=weights.tolist(),
                    character_assignment_qualified=bool(confident))
        arrays = dict(mo_coeff=model.mo_coeff, ci_adiabatic=final_ci, energies=energy)
        if name == "L-PDFT":
            h, u = model.lpdft_ham, model.si_pdft
            np.testing.assert_allclose(h, h.T, rtol=0, atol=1e-9)
            np.testing.assert_allclose(h@u, u*energy, rtol=0, atol=1e-9)
            arrays.update(hamiltonian=h, si_pdft=u)
        elif name == "CMS-PDFT":
            h, u = model.get_heff_pdft(), model.si_pdft
            np.testing.assert_allclose(h@u, u*energy, rtol=0, atol=1e-9)
            arrays.update(hamiltonian=h, si_pdft=u, heff_mcscf=model.heff_mcscf,
                          hdiag_pdft=model.hdiag_pdft, ci_intermediate=np.asarray(model.ci))
        if confident:
            item.update(Lb_ev=float(gaps[assignment[1]]), La_ev=float(gaps[assignment[2]]),
                        La_minus_Lb_ev=float(gaps[assignment[2]]-gaps[assignment[1]]),
                        Lb_character_weight=float(weights[1, assignment[1]]),
                        La_character_weight=float(weights[2, assignment[2]]))
        np.savez(args.output / (name.lower().replace("-", "_")+"_mc25.npz"), **arrays)
        results[name] = item
        print("MC25", name, json.dumps(item), flush=True)
    np.testing.assert_array_equal(sa.mo_coeff, raw["mo_coeff"])
    np.testing.assert_array_equal(np.asarray(sa.ci), raw_ci)
    assert digest(raw_path) == request["casscf_sha256"]
    result = dict(request=request, host=platform.node(), openmp_threads=lib.num_threads(),
                  methods=results, control=json.loads(control_path.read_text()),
                  scope="One-geometry functional comparison, no shifts or refitting; basis and active-space convergence not certified")
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    print("MC25 COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    main()
