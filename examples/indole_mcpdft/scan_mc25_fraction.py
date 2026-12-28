"""User-selected MC25 20%/36% sensitivity; retain the published 28% model."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import fci, gto, lib, mcscf, scf
from pyscf.mcpdft import otfnal


FRACTIONS = (.20, .36)
HARTREE_TO_EV = 27.211386245981


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serial_preset(preset):
    return dict(xc_base=preset["xc_base"], hyb=list(preset["hyb"]),
                facs=list(preset["facs"]),
                ext_params={str(k): np.asarray(v).tolist() for k, v in preset["ext_params"].items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("standard_mc25", type=Path)
    p.add_argument("owner_module", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    assert platform.system() == "Darwin"
    assert subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip() == "Mac15,14"
    lib.num_threads(8)
    assert lib.num_threads() == 8
    a.output.mkdir(parents=True, exist_ok=True)
    geometry = a.baseline.parent / "indole_published.xyz"
    raw_path = a.baseline / "sa3_wavefunction.npz"
    standard = json.loads((a.standard_mc25 / "result.json").read_text())
    original_preset = serial_preset(otfnal.OT_PRESET["MC25"])
    request = dict(fractions=list(FRACTIONS), standard_fraction=.28,
                   fractions_selected_by_user="20% and 36%, 23 December 2026",
                   unchanged_preset=original_preset, geometry_sha256=digest(geometry),
                   casscf_sha256=digest(raw_path), owner_sha256=digest(a.owner_module),
                   driver_sha256=digest(Path(__file__)), pyscf_version=pyscf.__version__,
                   basis="aug-cc-pVDZ", ncas=9, nelecas=10, weights=[1/3]*3, grids_level=4,
                   orbital_optimization=False)
    assert request["casscf_sha256"] == standard["request"]["casscf_sha256"]
    assert request["owner_sha256"] == standard["request"]["owner_sha256"]
    identity = a.output / "request.json"
    if identity.exists():
        assert json.loads(identity.read_text()) == request, "preserve previous incompatible calculation"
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
    raw = np.load(raw_path)
    raw_ci = raw["ci"]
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
    spec = importlib.util.spec_from_file_location("qualified_mcpdft_reference", a.owner_module)
    owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner)
    saved_mc = np.load(a.standard_mc25 / "mc_pdft_mc25.npz")
    saved_lp = np.load(a.standard_mc25 / "l_pdft_mc25.npz")
    saved_cms = np.load(a.standard_mc25 / "cms_pdft_mc25.npz")
    np.testing.assert_array_equal(saved_mc["mo_coeff"], raw["mo_coeff"])
    old_rotation = np.einsum("aij,bij->ab", raw_ci, saved_cms["ci_intermediate"])
    np.testing.assert_allclose(old_rotation.T@old_rotation, np.eye(3), rtol=0, atol=1e-8)
    points = []
    for fraction in FRACTIONS:
        point_file = a.output / f"fraction_{fraction:.2f}.json"
        if point_file.exists():
            points.append(json.loads(point_file.read_text()))
            continue
        preset = copy.deepcopy(otfnal.OT_PRESET["MC25"])
        preset["hyb"] = (fraction, fraction, 0.)
        preset["facs"] = (1-fraction, 1-fraction)
        name = f"MC25SENS{round(fraction*100)}"
        otfnal.register_otfnal(name, preset)
        functional = "t"+name
        ni = otfnal.get_transfnal(mol, functional)._numint
        _, _, hyb = ni.rsh_and_hybrid_coeff(functional, spin=0)
        np.testing.assert_allclose(hyb, [fraction, fraction], atol=1e-12, rtol=0)
        models = owner.pdft_from_completed_casscf(sa, functional=functional, grids_level=4)
        alpha = (1-fraction)/(1-.28)
        items = {}
        for method, model in models.items():
            energy = np.asarray(model.e_states)
            if method == "MC-PDFT":
                expected = alpha*saved_mc["energies"]+(1-alpha)*raw["e_states"]
                actual = energy
                final_ci = np.asarray(model.ci)
            elif method == "L-PDFT":
                actual = model.lpdft_ham
                expected = alpha*saved_lp["hamiltonian"]+(1-alpha)*np.diag(raw["e_states"])
                final_ci = np.asarray(model.ci)
            else:
                assert model.converged, "CMS diabatization not converged; reference retained"
                rotation = np.einsum("aij,bij->ab", raw_ci, np.asarray(model.ci))
                actual = rotation@model.get_heff_pdft()@rotation.T
                h0 = saved_cms["heff_mcscf"].copy()
                h0[np.diag_indices(3)] = alpha*saved_cms["hdiag_pdft"]+(1-alpha)*np.diag(h0)
                expected = old_rotation@h0@old_rotation.T
                final_ci = np.einsum("ab,aij->bij", model.si_pdft, np.asarray(model.ci))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
            weights = np.einsum("aij,bij->ab", raw_ci, final_ci)**2
            np.testing.assert_allclose(weights.sum(axis=0), np.ones(3), atol=1e-8, rtol=0)
            assignment = np.argmax(weights, axis=1)
            confident = (len(set(assignment)) == 3 and assignment[0] == 0
                         and np.min(weights[np.arange(3), assignment]) > .5)
            gaps = (energy-energy[0])*HARTREE_TO_EV
            item = dict(method=method, fraction=fraction, functional=functional,
                        energies_hartree=energy.tolist(), casscf_character_weights=weights.tolist(),
                        character_assignment_qualified=bool(confident),
                        max_native_consistency_error_hartree=float(np.max(abs(actual-expected))))
            if confident:
                item.update(Lb_ev=float(gaps[assignment[1]]), La_ev=float(gaps[assignment[2]]),
                            La_minus_Lb_ev=float(gaps[assignment[2]]-gaps[assignment[1]]),
                            Lb_character_weight=float(weights[1, assignment[1]]),
                            La_character_weight=float(weights[2, assignment[2]]))
            items[method] = item
            np.savez(a.output / f"{method.lower().replace('-', '_')}_{fraction:.2f}.npz",
                     energies=energy, ci_adiabatic=final_ci, mo_coeff=model.mo_coeff,
                     native_check_quantity=actual)
            print(json.dumps(item), flush=True)
        point = dict(fraction=fraction, methods=items)
        point_file.write_text(json.dumps(point, indent=2))
        points.append(point)
    assert serial_preset(otfnal.OT_PRESET["MC25"]) == original_preset
    np.testing.assert_array_equal(sa.mo_coeff, raw["mo_coeff"])
    np.testing.assert_array_equal(np.asarray(sa.ci), raw_ci)
    assert digest(raw_path) == request["casscf_sha256"]
    result = dict(request=request, host=platform.node(), openmp_threads=lib.num_threads(),
                  standard_28_percent=standard["methods"], points=points,
                  scope="Modified MC25 fraction sensitivity, not standard MC25 except at 28%; no empirical energy shifts or changes to its other fitted parameters")
    (a.output / "result.json").write_text(json.dumps(result, indent=2))
    print("MC25 FRACTION COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    main()
