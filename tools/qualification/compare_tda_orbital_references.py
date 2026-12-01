#!/usr/bin/env python3
"""Compare unchanged resident sTDA on GFN2 and xtb4stda with QUEST targets.

External programs are comparison oracles only. No production calculator is
modified. See the generated manifest for input hashes and state assignments.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for package in ("matrix-gfn2", "matrix-numerics", "matrix-apoc"):
    sys.path.insert(0, str(ROOT / "packages" / package / "src"))
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from matrix_gfn2 import GFN2Calculator, grimme_xtb_stda, read_wfn_xtb, write_wfn_xtb
from matrix_gfn2 import _gfn2_native
from matrix_gfn2.basis import atomic_multipole_integrals
from matrix_gfn2.tda_two_photon import _cartesian_basis_functions
from matrix_apoc import ExcitedState, match_excited_states

EV = 27.211386245988
BOHR = 0.529177210903
SIGNS = {"sx": (-1, 1, 1), "sy": (1, -1, 1), "sz": (1, 1, -1), "inv": (-1, -1, -1)}
# Fixed before running: name, QUEST geometry, data name, plane normal, targets.
# Each target is (QUEST record index, hole/particle class, transition parities).
# Parities refer to the supplied Cartesian frame, not reoriented irrep labels.
CASES = (
    ("ethylene", "ethylene", "Ethylene", "sx", ((1, "ppi", {}),)),
    ("formaldehyde", "formaldehyde_1", "Formaldehyde", "sx", ((0, "npi", {}),)),
    ("acetaldehyde", "acetaldehyde", "Acetaldehyde", "sy", ((0, "npi", {}),)),
    ("acetone", "acetone", "Acetone", "sx", ((0, "npi", {}),)),
    ("acrolein", "acrolein", "Acrolein", "sz", ((0, "npi", {}), (1, "ppi", {}))),
    ("butadiene", "butadiene", "Butadiene", "sy", ((0, "ppi", {"inv": -1}),)),
    ("aminobenzonitrile", "aminobenzonitrile", "Aminobenzonitrile", "sy",
     ((0, "ppi", {"sx": -1}), (2, "ppi", {"sx": 1}))),
    ("dmab_twisted", "dimethylaminobenzonitrile_2", "Dimethylaminobenzonitrile_twisted", None,
     ((0, None, {"sx": -1, "sy": -1}),)),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def run(command, directory, filename, env=None):
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=directory, env=env, capture_output=True, text=True, timeout=600)
    (directory / filename).write_text(completed.stdout + completed.stderr)
    if completed.returncode:
        raise RuntimeError(f"failed {command}: see {directory / filename}")
    return time.perf_counter() - started


def std2(executable, directory, window):
    elapsed = run([str(executable), "-xtb", "-e", str(window), "-vectm", "0"], directory, "std2.out")
    if "sTDA done." not in (directory / "std2.out").read_text():
        raise RuntimeError(f"std2 did not complete: {directory}")
    lines = (directory / "tda.dat").read_text().splitlines()
    begin = next(i for i, line in enumerate(lines) if line.strip() == "DATXY")
    rows = []
    for line in lines[begin + 1:]:
        fields = line.split()
        if len(fields) < 6 or not fields[0].isdigit():
            break
        rows.append([float(item.replace("D", "E")) for item in fields[:6]])
    if not rows:
        raise RuntimeError(f"std2 produced no roots: {directory}")
    return np.array(rows), elapsed


def reflection(state, functions, overlap, signs):
    coordinates = state.coordinates_bohr
    moved = coordinates * np.array(signs)
    atom_map = []
    for atom, position in enumerate(moved):
        distances = np.linalg.norm(coordinates - position, axis=1)
        distances[state.atomic_numbers != state.atomic_numbers[atom]] = np.inf
        closest = int(np.argmin(distances))
        if distances[closest] > 3.0e-5:
            return None
        atom_map.append(closest)
    if len(set(atom_map)) != len(atom_map):
        return None
    def key(function, atom=None):
        return (function.atom_index if atom is None else atom, function.angular,
                tuple((p.exponent, p.coefficient) for p in function.primitives))
    lookup = {key(function): index for index, function in enumerate(functions)}
    transform = np.zeros_like(overlap)
    for column, function in enumerate(functions):
        index = lookup.get(key(function, atom_map[function.atom_index]))
        if index is None:
            return None
        transform[index, column] = np.prod(np.array(signs) ** np.array(function.angular))
    coefficients = state.basis.spherical_to_cartesian @ state.coefficients
    return coefficients.T @ overlap @ transform @ coefficients


def describe(state, result, table, functions, overlap, plane):
    occ = np.flatnonzero(state.alpha_occupations + state.beta_occupations > 1.99)
    vir = np.flatnonzero(state.alpha_occupations + state.beta_occupations < 0.01)
    occ_lookup = {int(o): i for i, o in enumerate(occ)}
    vir_lookup = {int(v): a for a, v in enumerate(vir)}
    operators = {name: reflection(state, functions, overlap, signs) for name, signs in SIGNS.items()}
    operators = {name: op for name, op in operators.items() if op is not None}
    values, vectors = np.linalg.eigh(state.overlap)
    lowdin = ((vectors * np.sqrt(values)) @ vectors.T) @ state.coefficients
    records, states = [], []
    external_index = 0
    for index, (energy, amplitude) in enumerate(zip(result.excitation_energies_hartree, result.amplitudes)):
        x = np.zeros((len(occ), len(vir)))
        for value, i, a in zip(amplitude, result.occupied_orbitals, result.virtual_orbitals):
            x[occ_lookup[int(i)], vir_lookup[int(a)]] = value
        hole, particle = x @ x.T, x.T @ x
        hpop = np.sum((lowdin[:, occ] @ hole) * lowdin[:, occ], axis=1)
        ppop = np.sum((lowdin[:, vir] @ particle) * lowdin[:, vir], axis=1)
        hp = np.bincount(state.ao_atom, hpop, minlength=len(state.atomic_numbers))
        pp = np.bincount(state.ao_atom, ppop, minlength=len(state.atomic_numbers))
        parities, hole_parities, particle_parities = {}, {}, {}
        for name, op in operators.items():
            oo, vv = op[np.ix_(occ, occ)], op[np.ix_(vir, vir)]
            parities[name] = float(np.einsum("ia,ij,jb,ab", x, oo, x, vv, optimize=True))
            hole_parities[name] = float(np.sum(hole * oo.T))
            particle_parities[name] = float(np.sum(particle * vv.T))
        character = "unresolved"
        if plane in operators:
            h, p = hole_parities[plane], particle_parities[plane]
            if p < -0.7 and h < -0.7:
                character = "ppi"
            elif p < -0.7 and h > 0.7:
                character = "npi"
        transition = state.coefficients[:, occ] @ x @ state.coefficients[:, vir].T
        descriptor = ExcitedState(index + 1, transition, energy_hartree=float(energy))
        states.append(descriptor)
        # std2 suppresses negative eigenvalues in its printed spectrum. Keep
        # those roots in our diagnostics and do not shift optical assignments.
        oscillator = None
        if energy > 0:
            if external_index < len(table):
                oscillator = float(table[external_index, 2])
            external_index += 1
        records.append({
            "root": index + 1, "energy_ev": float(energy * EV), "character": character,
            "transition_parities": parities, "hole_parities": hole_parities,
            "particle_parities": particle_parities,
            "electron_hole_centroid_distance_angstrom": float(np.linalg.norm((hp - pp) @ state.coordinates_bohr) * BOHR),
            "hole_atom_populations": hp.tolist(), "electron_atom_populations": pp.tolist(),
            "oscillator_strength_length": oscillator,
        })
    return records, tuple(states)


def summarize(document):
    rows = []
    for case in document["cases"]:
        for target in case["targets"]:
            row = {"system": case["system"], "quest_state": target["quest_state"],
                   "reference_ev": target["tbe_avtz_ev"], "models": target["models"]}
            row["family"] = "CT" if target["quest_special"] in ("wCT", "sCT") else target["quest_type"]
            left = target["models"]["resident_gfn2"]
            right = target["models"]["xtb4stda"]
            if left.get("assigned") and right.get("assigned"):
                match = next(m for m in case["apoc_cross_reference_matches"] if m["reference_state_id"] == left["root"])
                row["apoc_overlap"] = match["overlap"]
                row["apoc_same_pair_continuous_unambiguous"] = bool(
                    match["candidate_state_id"] == right["root"] and match["continuous"] and not match["ambiguous"]
                )
            rows.append(row)
    summary = {"molecules": len(document["cases"]), "target_transitions": len(rows), "rows": rows, "models": {}}
    for model in ("resident_gfn2", "xtb4stda"):
        assigned = [r["models"][model] for r in rows if r["models"][model].get("assigned")]
        positive = [r for r in assigned if r["energy_ev"] > 0]
        summary["models"][model] = {
            "assigned_targets": len(assigned), "nonpositive_targets": sum(r["energy_ev"] <= 0 for r in assigned),
            "mean_absolute_discrepancy_all_targets_ev": float(np.mean([abs(r["error_ev"]) for r in assigned])),
            "positive_target_mae_ev": float(np.mean([abs(r["error_ev"]) for r in positive])) if positive else None,
            "positive_targets": len(positive),
            "families": {family: {
                "targets": sum(r["family"] == family and r["models"][model].get("assigned", False) for r in rows),
                "nonpositive_targets": sum(r["family"] == family and r["models"][model].get("energy_ev", 1) <= 0 for r in rows),
                "mean_absolute_discrepancy_ev": float(np.mean([abs(r["models"][model]["error_ev"]) for r in rows
                    if r["family"] == family and r["models"][model].get("assigned")])),
            } for family in sorted(set(r["family"] for r in rows))},
        }
    calculations = [v for c in document["cases"] for v in c["models"].values()]
    summary["same_wfn"] = {
        "calculations": len(calculations), "positive_roots_compared": sum(v["same_wfn_compared_roots"] for v in calculations),
        "maximum_native_residual_ev": max(v["same_wfn_native_maximum_residual_ev"] for v in calculations),
        "maximum_printed_residual_ev": max(v["same_wfn_maximum_residual_ev"] for v in calculations),
        "printed_tolerance_ev": 6.0e-5, "printed_tolerance_failures": sum(not v["same_wfn_parity_passed"] for v in calculations),
    }
    summary["official_gfn2_maximum_gap_difference_ev"] = max(abs(c["official_gfn2_cross_check"]["resident_gap_difference_ev"]) for c in document["cases"])
    summary["official_gfn2_maximum_orbital_energy_difference_ev"] = max(c["official_gfn2_cross_check"]["maximum_orbital_energy_difference_ev"] for c in document["cases"])
    summary["official_gfn2_maximum_total_energy_difference_hartree"] = max(abs(c["official_gfn2_cross_check"]["resident_total_energy_difference_hartree"]) for c in document["cases"])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quest-root", type=Path, required=True)
    parser.add_argument("--xtb4stda-home", type=Path, required=True)
    parser.add_argument("--std2", type=Path, default=Path("/opt/homebrew/bin/std2"))
    parser.add_argument("--official-xtb", type=Path, default=Path("/opt/homebrew/bin/xtb"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", default=",".join(c[0] for c in CASES))
    parser.add_argument("--window-ev", type=float, default=12.0)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    quest, xtbhome = args.quest_root.resolve(), args.xtb4stda_home.resolve()
    xtbexe = xtbhome / "_build/xtb4stda"
    document = {
        "schema": "matrix.tda.orbital_reference_comparison.v1",
        "nano_matrix_commit": revision(ROOT), "calculator_sha256": sha(ROOT / "packages/matrix-gfn2/src/matrix_gfn2/calculator.py"),
        "native_extension_path": str(Path(_gfn2_native.__file__).resolve()),
        "native_extension_sha256": sha(_gfn2_native.__file__),
        "driver_sha256": sha(__file__),
        "quest_commit": revision(quest), "quest_source": "https://github.com/pfloos/QUESTDB",
        "quest_license": "CC-BY-SA-4.0; copied geometry/reference files retain this attribution",
        "xtb4stda_commit": revision(xtbhome), "xtb4stda_binary_sha256": sha(xtbexe),
        "xtb4stda_parameter_sha256": {p: sha(xtbhome / p) for p in (".param_stda1.xtb", ".param_stda2.xtb")},
        "std2_binary_sha256": sha(args.std2), "threads": 1, "spectral_range_ev": args.window_ev,
        "official_xtb_binary_sha256": sha(args.official_xtb),
        "scope": "fixed QUEST geometries; identical sTDA-xTB kernel with two distinct orbital references; selected singlet valence/CT targets",
        "assignment_policy": "lowest-energy root with predeclared hole/particle reflection character and transition parities; unresolved targets retained as failures; no nearest-energy matching",
        "cases": [],
    }
    for name, geometry, data, plane, targets in CASES:
        if name not in args.cases.split(","):
            continue
        directory = output / name
        directory.mkdir()
        geomfile = quest / "geometries/xyz" / (geometry + ".xyz")
        reffile = quest / "data/json/MAIN" / (data + ".json")
        shutil.copy2(geomfile, directory / "geometry.xyz")
        shutil.copy2(reffile, directory / "quest_reference.json")
        lines = geomfile.read_text().splitlines()
        records = [line.split() for line in lines[2:2 + int(lines[0])]]
        atoms = tuple(record[0] for record in records)
        coordinates = np.array([[float(value) for value in record[1:4]] for record in records])
        reference = json.loads(reffile.read_text())
        case = {"system": name, "geometry_sha256": sha(geomfile), "quest_reference_sha256": sha(reffile), "atoms": len(atoms), "models": {}}
        wavefunctions = {}
        for model in ("resident_gfn2", "xtb4stda"):
            workdir = directory / model
            workdir.mkdir()
            if model == "resident_gfn2":
                started = time.perf_counter()
                calculator = GFN2Calculator(atoms, temperature_kelvin=0.0)
                ground = calculator.evaluate(coordinates, retain_orbitals=True, compute_bond_orders=False, compute_cm5=False)
                if not ground.converged or ground.orbital_state is None:
                    raise RuntimeError(f"resident ground-state did not converge: {name}")
                state = ground.orbital_state
                ground_time = time.perf_counter() - started
                write_wfn_xtb(workdir / "wfn.xtb", state)
            else:
                shutil.copy2(geomfile, workdir / "geometry.xyz")
                # Feed bohr directly: legacy xtb4stda uses a different rounded
                # angstrom conversion. This keeps the molecular geometry fixed.
                coord = "$coord\n" + "".join(
                    " ".join(f"{value:.16g}" for value in position / BOHR)
                    + f" {atom.lower()}\n" for atom, position in zip(atoms, coordinates)
                ) + "$end\n"
                (workdir / "geometry.coord").write_text(coord)
                env = dict(os.environ, XTB4STDAHOME=str(xtbhome))
                ground_time = run([str(xtbexe), "geometry.coord"], workdir, "xtb4stda.out", env)
                state = read_wfn_xtb(workdir / "wfn.xtb", model_id="GRIMME-XTB4STDA-STDA2-WFN.v1")
            if not np.allclose(state.coordinates_bohr * BOHR, coordinates, atol=2.0e-7, rtol=0):
                raise RuntimeError(f"orbital geometry differs: {name}/{model}")
            started = time.perf_counter()
            excited = grimme_xtb_stda(state, roots=100000, spectral_range_ev=args.window_ev)
            resident_time = time.perf_counter() - started
            external, external_time = std2(args.std2, workdir, args.window_ev)
            positive = np.flatnonzero(excited.excitation_energies_hartree > 0)
            count = min(len(external), len(positive))
            if count < 1:
                raise RuntimeError(f"no positive roots shared with std2: {name}/{model}")
            residual = excited.excitation_energies_hartree[positive[:count]] * EV - external[:count, 1]
            functions = _cartesian_basis_functions(state)
            overlap, _, _ = atomic_multipole_integrals(functions)
            reconstructed = state.basis.spherical_to_cartesian.T @ overlap @ state.basis.spherical_to_cartesian
            metric_error = float(np.max(np.abs(reconstructed - state.overlap)))
            if metric_error > 2.0e-7:
                raise RuntimeError(f"Gaussian metric reconstruction failed: {metric_error}")
            descriptions, states = describe(state, excited, external, functions, overlap, plane)
            nocc = int(np.count_nonzero(state.alpha_occupations + state.beta_occupations > 1.99))
            case["models"][model] = {
                "orbital_model_id": state.model_id, "orbitals": state.nmo, "atomic_orbitals": state.nao,
                "homo_lumo_gap_ev": float((state.orbital_energies_hartree[nocc] - state.orbital_energies_hartree[nocc - 1]) * EV),
                "primary_configurations": excited.primary_count, "secondary_configurations": excited.perturbative_count,
                "negative_excitation_count": int(np.count_nonzero(excited.excitation_energies_hartree < 0)),
                "ground_seconds": ground_time, "resident_tda_seconds": resident_time, "external_std2_seconds": external_time,
                "same_wfn_compared_roots": count, "same_wfn_maximum_residual_ev": float(np.max(np.abs(residual))),
                "std2_printed_root_to_resident_root": (positive[:count] + 1).tolist(),
                "same_wfn_parity_passed": bool(np.max(np.abs(residual)) <= 6.0e-5),
                "metric_reconstruction_max_error": metric_error, "wfn_sha256": sha(workdir / "wfn.xtb"),
                "states": descriptions,
            }
            wavefunctions[model] = (state, excited, functions, states)
            native_energies = np.array([
                float(value.replace("D", "E")) * EV for value in re.findall(
                    r"eigenvalue\s*=\s*([-+0-9.DEded]+)", (workdir / "ciss_a").read_text()
                )
            ])
            if len(native_energies) != len(external):
                raise RuntimeError("std2 native/printed root counts differ")
            case["models"][model]["same_wfn_native_maximum_residual_ev"] = float(
                np.max(np.abs(excited.excitation_energies_hartree[positive[:count]] * EV - native_energies[:count]))
            )
            case["models"][model]["native_to_printed_maximum_rounding_ev"] = float(
                np.max(np.abs(native_energies - external[:, 1]))
            )
            np.savez_compressed(workdir / "resident_eigenpairs.npz", energies=excited.excitation_energies_hartree,
                                amplitudes=excited.amplitudes, occupied=excited.occupied_orbitals, virtual=excited.virtual_orbitals)
        left, right = wavefunctions["resident_gfn2"], wavefunctions["xtb4stda"]
        official = directory / "official_gfn2"
        official.mkdir()
        shutil.copy2(geomfile, official / "geometry.xyz")
        run([str(args.official_xtb), "geometry.xyz", "--gfn", "2", "--molden", "--etemp", "0", "--json"],
            official, "xtb.out")
        if "normal termination of xtb" not in (official / "xtb.out").read_text():
            raise RuntimeError("official xTB did not terminate normally")
        official_data = json.loads((official / "xtbout.json").read_text())
        orbital_errors = left[0].orbital_energies_hartree * EV - np.array(official_data["orbital energies / eV"])
        case["official_gfn2_cross_check"] = {
            "xtb_version": official_data["xtb version"],
            "official_gap_ev": official_data["HOMO-LUMO gap / eV"],
            "resident_gap_difference_ev": case["models"]["resident_gfn2"]["homo_lumo_gap_ev"] - official_data["HOMO-LUMO gap / eV"],
            "maximum_orbital_energy_difference_ev": float(np.max(np.abs(orbital_errors))),
            "resident_total_energy_difference_hartree": left[0].total_energy_hartree - official_data["total energy"],
        }
        overlap, _, _ = atomic_multipole_integrals(left[2] + right[2])
        cross = left[0].basis.spherical_to_cartesian.T @ overlap[:len(left[2]), len(left[2]):] @ right[0].basis.spherical_to_cartesian
        matches = match_excited_states(left[3][:20], right[3][:40], cross,
                                       overlap_reference=left[0].overlap, overlap_candidate=right[0].overlap)
        case["apoc_cross_reference_matches"] = [asdict(match) for match in matches]
        case["targets"] = []
        for record_index, character, parities in targets:
            ref = reference[record_index]
            if ref["Spin"] != 1 or ref.get("Safe ? (~50 meV)") != "Y":
                raise RuntimeError("unexpected QUEST target")
            target = {"quest_record_index": record_index, "quest_state": ref["State"],
                      "quest_type": ref.get("Type"), "quest_special": ref.get("Special ?"),
                      "tbe_avtz_ev": ref["TBE/AVTZ"], "tbe_method": ref["Method"],
                      "required_character": character, "required_parities": parities, "models": {}}
            for model, result in case["models"].items():
                candidates = [r for r in result["states"] if (character is None or r["character"] == character)
                              and all(r["transition_parities"].get(op, 0) * sign > 0.9 for op, sign in parities.items())]
                if not candidates:
                    target["models"][model] = {"assigned": False}
                    continue
                state = candidates[0]
                target["models"][model] = {"assigned": True, "root": state["root"], "energy_ev": state["energy_ev"],
                                           "error_ev": state["energy_ev"] - ref["TBE/AVTZ"],
                                           "electron_hole_centroid_distance_angstrom": state["electron_hole_centroid_distance_angstrom"]}
            case["targets"].append(target)
        document["cases"].append(case)
        (output / "comparison.json").write_text(json.dumps(document, indent=2) + "\n")
        print(name, {m: {k: v[k] for k in ("orbitals", "negative_excitation_count", "same_wfn_maximum_residual_ev")} for m, v in case["models"].items()}, flush=True)
        for target in case["targets"]:
            print(" target", target["quest_state"], target["tbe_avtz_ev"], target["models"], flush=True)
    summary = summarize(document)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
