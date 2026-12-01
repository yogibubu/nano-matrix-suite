#!/usr/bin/env python3
"""Build the immutable closed-shell FAST_TDA two-photon qualification corpus."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "matrix.fast_tda.two_photon_corpus.v1"


CORPUS = {
    "water": (
        ("O", "H", "H"),
        ((0.0, 0.0, 0.0), (0.7586, 0.0, 0.5043), (-0.7586, 0.0, 0.5043)),
    ),
    "methanol": (
        ("C", "O", "H", "H", "H", "H"),
        (
            (0.0, 0.0, 0.0),
            (1.430, 0.0, 0.0),
            (-0.360, 0.900, 0.0),
            (-0.360, -0.450, 0.780),
            (-0.360, -0.450, -0.780),
            (1.790, 0.890, 0.0),
        ),
    ),
    "hydrogen-sulfide": (
        ("S", "H", "H"),
        (
            (0.0, 0.0, 0.0),
            (0.960, 0.0, 0.750),
            (-0.960, 0.0, 0.750),
        ),
    ),
    "ethanol": (
        ("C", "C", "O", "H", "H", "H", "H", "H", "H"),
        (
            (-1.200, 0.0, 0.0),
            (0.250, 0.0, 0.0),
            (1.000, 1.200, 0.0),
            (-1.550, 0.900, 0.0),
            (-1.550, -0.450, 0.780),
            (-1.550, -0.450, -0.780),
            (0.600, -0.500, 0.880),
            (0.600, -0.500, -0.880),
            (1.920, 1.000, 0.0),
        ),
    ),
    "dimethyl-ether": (
        ("C", "O", "C", "H", "H", "H", "H", "H", "H"),
        (
            (-1.200, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (1.200, 0.300, 0.0),
            (-1.550, 0.900, 0.0),
            (-1.550, -0.450, 0.780),
            (-1.550, -0.450, -0.780),
            (1.550, 1.200, 0.0),
            (1.550, -0.150, 0.780),
            (1.550, -0.150, -0.780),
        ),
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stda", type=Path, default=shutil.which("stda"))
    parser.add_argument("--roots", type=int, default=3)
    parser.add_argument("--spectral-range-ev", type=float, default=20.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/science/data/fast-tda-two-photon-corpus-v1.json"),
    )
    arguments = parser.parse_args()
    if arguments.stda is None:
        raise SystemExit("std2 executable was not found")

    from matrix_core import resolve_keymaker_protocol
    from matrix_gfn2 import (
        GFN2Calculator,
        grimme_xtb_stda,
        molecular_dipole_mo,
        read_wfn_xtb,
        sparse_configuration_dipole,
        tda_two_photon_response,
        write_wfn_xtb,
    )

    protocol = resolve_keymaker_protocol("fast-tda-two-photon-corpus.v1")
    if protocol.action != "qualify_external_two_photon_corpus":
        raise RuntimeError("KeyMaker two-photon corpus binding is inconsistent")

    helper_spec = importlib.util.spec_from_file_location(
        "matrix_tda_two_photon_external_qualification",
        ROOT / "tools/qualification/qualify_tda_two_photon_external.py",
    )
    if helper_spec is None or helper_spec.loader is None:
        raise RuntimeError("two-photon external qualification helpers are unavailable")
    helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper)

    records = []
    with tempfile.TemporaryDirectory(prefix="matrix-fast-tda-2pa-corpus-") as temporary:
        work = Path(temporary)
        for name, (atoms, raw_coordinates) in CORPUS.items():
            coordinates = np.asarray(raw_coordinates, dtype=float)
            ground = GFN2Calculator(atoms, temperature_kelvin=0.0).evaluate(
                coordinates,
                retain_orbitals=True,
                compute_cm5=False,
                compute_bond_orders=False,
            )
            if ground.orbital_state is None:
                raise RuntimeError(f"{name} lacks the retained orbital state")
            case = work / name
            case.mkdir()
            wfn = case / "wfn.xtb"
            write_wfn_xtb(wfn, ground.orbital_state)
            common = (
                "-xtb", "-e", str(float(arguments.spectral_range_ev))
            )
            ordinary_output, ordinary_directory = helper._run_std2(
                arguments.stda,
                wfn,
                (*common, "-vectm", str(arguments.roots), "-excprint"),
            )
            del ordinary_output
            external_ev = helper._read_tda_roots(ordinary_directory / "tda.dat")
            external_ground = helper._read_ground_transition_dipoles(
                ordinary_directory / "tda.exc"
            )
            external_root_count = min(int(arguments.roots), len(external_ev))
            external_tensors = []
            s2s_directories = []
            for target in range(1, external_root_count + 1):
                output, directory = helper._run_std2(
                    arguments.stda, wfn, (*common, "-s2s", str(target))
                )
                s2s_directories.append(directory)
                moments = helper._read_state_to_state_dipoles(
                    output, target, len(external_ev)
                )
                external_tensors.append(
                    helper._tda_sos_tensor(
                        external_ev / helper.HARTREE_TO_EV,
                        external_ground,
                        moments,
                        target,
                    )
                )
            external_tensors = np.asarray(external_tensors)

            state = read_wfn_xtb(wfn, model_id="MATRIX-GFN2-WFN-CORPUS.v1")
            excited = grimme_xtb_stda(
                state,
                roots=100000,
                spectral_range_ev=float(arguments.spectral_range_ev),
            )
            amplitudes = np.asarray(excited.amplitudes, dtype=float)
            energies = np.asarray(excited.excitation_energies_hartree, dtype=float)
            dipole = sparse_configuration_dipole(
                excited.occupied_orbitals,
                excited.virtual_orbitals,
                molecular_dipole_mo(state),
            )
            intermediate_count = len(external_ev)
            root_count = min(external_root_count, intermediate_count, len(energies))
            resident_ground = amplitudes[:intermediate_count] @ dipole.ground_vectors.T
            diagonal = np.sum(amplitudes * amplitudes * energies[:, None], axis=0)

            def apply(vector):
                return amplitudes.T @ (energies * (amplitudes @ vector))

            energy_residuals = []
            tensor_residuals = []
            tail_residuals = []
            full_strengths = []
            for root in range(root_count):
                full = tda_two_photon_response(
                    apply,
                    dipole,
                    amplitudes[root],
                    float(energies[root]),
                    hamiltonian_diagonal_hartree=diagonal,
                    target_state=root,
                )
                resident_state = np.stack(
                    [
                        amplitudes[:intermediate_count]
                        @ dipole.apply(component, amplitudes[root])
                        for component in range(3)
                    ],
                    axis=1,
                )
                truncated = helper._tda_sos_tensor(
                    energies[:intermediate_count],
                    resident_ground,
                    resident_state,
                    root + 1,
                )
                energy_residuals.append(
                    abs(energies[root] * helper.HARTREE_TO_EV - external_ev[root])
                )
                tensor_residuals.append(
                    helper._relative_tensor_residual(
                        truncated, external_tensors[root]
                    )
                )
                tail_residuals.append(
                    helper._relative_tensor_residual(
                        truncated, full.transition_tensor_au
                    )
                )
                full_strengths.append(full.isotropic_strength_au)

            rpa_directory = None
            rpa_available = False
            rpa_ratios = []
            minimum_character_overlap = None
            try:
                rpa_output, rpa_directory = helper._run_std2(
                    arguments.stda,
                    wfn,
                    (*common, "-SOS2PA", str(root_count), "-vectm", str(root_count)),
                )
                _, rpa_tensors = helper._read_tensors(rpa_output)
                rpa_strengths = helper._read_strengths(
                    rpa_directory / "2PA-abs-sos"
                )
                _, tda_vectors = helper._read_turbomole_vectors(
                    ordinary_directory / "ciss_a"
                )
                _, rpa_vectors = helper._read_turbomole_vectors(
                    rpa_directory / "sing_a"
                )
                rpa_x_plus_y = rpa_vectors[:, : tda_vectors.shape[1]]
                overlaps = helper._absolute_cosine_overlap(
                    tda_vectors, rpa_x_plus_y
                )
                minimum_character_overlap = float(
                    np.min(np.diag(overlaps[:root_count, :root_count]))
                )
                rpa_ratios = [
                    (
                        float(full_strengths[index] / rpa_strengths[index, 1])
                        if abs(rpa_strengths[index, 1]) > 1.0e-14
                        else None
                    )
                    for index in range(root_count)
                ]
                rpa_available = len(rpa_tensors) >= root_count
            except (RuntimeError, FileNotFoundError, ValueError):
                rpa_available = False
            finally:
                if rpa_directory is not None:
                    shutil.rmtree(rpa_directory)
                shutil.rmtree(ordinary_directory)
                for directory in s2s_directories:
                    shutil.rmtree(directory)

            records.append(
                {
                    "system": name,
                    "atoms": len(atoms),
                    "roots": root_count,
                    "maximum_tda_energy_residual_ev": max(energy_residuals),
                    "maximum_pure_tda_tensor_relative_residual": max(tensor_residuals),
                    "maximum_truncated_to_full_tensor_residual": max(tail_residuals),
                    "rpa_available": rpa_available,
                    "minimum_tda_rpa_character_overlap": minimum_character_overlap,
                    "rpa_parallel_strength_ratios": rpa_ratios,
                }
            )

    document = {
        "schema": SCHEMA,
        "keymaker": {
            "protocol_id": protocol.protocol_id,
            "manifest_version": protocol.manifest_version,
            "sha256": protocol.sha256,
            "action": protocol.action,
        },
        "spectral_range_ev": float(arguments.spectral_range_ev),
        "requested_roots": int(arguments.roots),
        "systems": records,
        "maximum_energy_residual_ev": max(
            item["maximum_tda_energy_residual_ev"] for item in records
        ),
        "maximum_tensor_relative_residual": max(
            item["maximum_pure_tda_tensor_relative_residual"] for item in records
        ),
        "interpretation": (
            "Pure-TDA parity is evaluated on identical truncated intermediate spaces; "
            "the full-response tail and the RPA model change are reported separately."
        ),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
