#!/usr/bin/env python3
"""Compare resident TDA two-photon response with the distinct std2 2PA routes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np


HARTREE_TO_EV = 27.211386245988
SCHEMA = "matrix.fast_tda.two_photon_external_qualification.v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_tda_roots(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").splitlines()
    marker = next(
        (index for index, line in enumerate(lines) if line.strip() == "DATXY"),
        None,
    )
    if marker is None:
        raise RuntimeError("std2 tda.dat lacks its DATXY root table")
    roots: list[float] = []
    for line in lines[marker + 1 :]:
        fields = line.split()
        if len(fields) < 2 or not fields[0].isdigit():
            if roots:
                break
            continue
        roots.append(float(fields[1]))
    return np.asarray(roots, dtype=float)


def _read_strengths(path: Path) -> np.ndarray:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 6:
            continue
        try:
            records.append(tuple(float(value) for value in fields[1:5]))
        except ValueError:
            continue
    if not records:
        raise RuntimeError(f"std2 produced no two-photon records in {path.name}")
    return np.asarray(records, dtype=float)


def _read_tensors(text: str) -> tuple[np.ndarray, np.ndarray]:
    lines = text.splitlines()
    energies = []
    tensors = []
    pattern = re.compile(r"Delta\s*\(\s*([-+0-9.Ee]+)\)")
    for index, line in enumerate(lines):
        match = pattern.search(line)
        if match is None:
            continue
        rows = []
        for candidate in lines[index + 1 : index + 12]:
            fields = candidate.split()
            if len(fields) == 4 and fields[0] in {"x", "y", "z"}:
                rows.append(tuple(float(value) for value in fields[1:]))
        if len(rows) != 3:
            raise RuntimeError("std2 two-photon tensor block is incomplete")
        energies.append(float(match.group(1)))
        tensors.append(rows)
    if not tensors:
        raise RuntimeError("std2 output contains no two-photon tensors")
    return np.asarray(energies), np.asarray(tensors)


def _read_ground_transition_dipoles(path: Path) -> np.ndarray:
    """Read length-gauge ground-to-state moments from ``tda.exc``."""

    values = []
    pattern = re.compile(
        r"^l:\s*([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s*$"
    )
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line.strip())
        if match is not None:
            values.append(tuple(float(value) for value in match.groups()))
    if not values:
        raise RuntimeError("std2 tda.exc contains no ground-transition dipoles")
    return np.asarray(values, dtype=float)


def _read_state_to_state_dipoles(
    text: str, target_state: int, root_count: int
) -> np.ndarray:
    """Read all TDA moments ``<n|mu-mu_0|target>`` from ``-s2s``."""

    lines = text.splitlines()
    result = np.full((int(root_count), 3), np.nan)
    transition = re.compile(
        r"Transition dipole moment from\s+(\d+)\s+to\s+(\d+)"
    )
    diagonal = re.compile(r"<\s*(\d+)\|.*\|\s*(\d+)>")
    component = re.compile(r"^\s*([123])\s+([-+0-9.Ee]+)\s*$")
    for index, line in enumerate(lines):
        match = transition.search(line)
        if match is None:
            match = diagonal.search(line)
        if match is None or int(match.group(1)) != int(target_state):
            continue
        destination = int(match.group(2))
        collected: dict[int, float] = {}
        for candidate in lines[index + 1 : index + 8]:
            parsed = component.match(candidate)
            if parsed is not None:
                collected[int(parsed.group(1)) - 1] = float(parsed.group(2))
            if len(collected) == 3:
                break
        if destination < 1 or destination > root_count or len(collected) != 3:
            raise RuntimeError("std2 -s2s transition block is incomplete")
        result[destination - 1] = tuple(collected[axis] for axis in range(3))
    if not np.all(np.isfinite(result)):
        raise RuntimeError("std2 -s2s did not print every requested TDA moment")
    return result


def _tda_sos_tensor(
    energies_hartree: np.ndarray,
    ground_dipoles: np.ndarray,
    state_dipoles: np.ndarray,
    target_state: int,
) -> np.ndarray:
    """Reconstruct the degenerate pure-TDA SOS tensor used by FAST_TDA."""

    energies = np.asarray(energies_hartree, dtype=float)
    ground = np.asarray(ground_dipoles, dtype=float)
    excited = np.asarray(state_dipoles, dtype=float)
    if ground.shape != excited.shape or ground.shape != (len(energies), 3):
        raise RuntimeError("pure-TDA SOS inputs have inconsistent dimensions")
    photon = 0.5 * float(energies[int(target_state) - 1])
    denominator = energies - photon
    if np.min(np.abs(denominator)) <= 1.0e-10:
        raise RuntimeError("pure-TDA SOS reference contains an intermediate resonance")
    tensor = np.zeros((3, 3))
    for first in range(3):
        for second in range(3):
            tensor[first, second] = -np.sum(
                (
                    ground[:, first] * excited[:, second]
                    + ground[:, second] * excited[:, first]
                )
                / denominator
            )
    return tensor


def _read_turbomole_vectors(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the fixed-width vectors written by std2 ``-vectm``."""

    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"\n\s*\d+\s+eigenvalue\s*=\s*", text)[1:]
    energies = []
    vectors = []
    number = re.compile(r"[-+]?\d*\.\d+D[-+]\d+")
    for block in blocks:
        first, *body = block.splitlines()
        energies.append(float(first.replace("D", "E")))
        vectors.append(
            np.asarray(
                [
                    float(value.replace("D", "E"))
                    for value in number.findall("\n".join(body))
                ],
                dtype=float,
            )
        )
    if not vectors or len({len(vector) for vector in vectors}) != 1:
        raise RuntimeError(f"std2 produced invalid eigenvectors in {path.name}")
    return np.asarray(energies), np.stack(vectors)


def _absolute_cosine_overlap(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    left = np.asarray(first, dtype=float)
    right = np.asarray(second, dtype=float)
    denominator = np.linalg.norm(left, axis=1)[:, None] * np.linalg.norm(
        right, axis=1
    )[None, :]
    if np.any(denominator <= np.finfo(float).tiny):
        raise RuntimeError("std2 state-character vector has zero norm")
    return np.abs(left @ right.T) / denominator


def _run_std2(
    executable: Path,
    wfn: Path,
    arguments: tuple[str, ...],
    *,
    threads: int = 1,
) -> tuple[str, Path]:
    directory = Path(tempfile.mkdtemp(prefix="matrix-fast-tda-2pa-"))
    shutil.copy2(wfn, directory / "wfn.xtb")
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": str(int(threads)),
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        }
    )
    completed = subprocess.run(
        (str(executable), *arguments),
        cwd=directory,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=600.0,
        env=environment,
    )
    if completed.returncode != 0 and "sTD-DFT done." not in completed.stdout:
        raise RuntimeError(
            f"std2 failed with code {completed.returncode}\n{completed.stdout[-4000:]}"
        )
    return completed.stdout, directory


def _tensor_invariants(tensor: np.ndarray) -> dict[str, float]:
    value = np.asarray(tensor, dtype=float)
    sigma_f = float(np.trace(value) ** 2 / 30.0)
    sigma_g = float(np.sum(value * value) / 30.0)
    sigma_h = float(np.sum(value * value.T) / 30.0)
    parallel = 2.0 * (sigma_f + sigma_g + sigma_h)
    perpendicular = -sigma_f + 4.0 * sigma_g - sigma_h
    circular = -2.0 * sigma_f + 3.0 * sigma_g + 3.0 * sigma_h
    return {
        "parallel": parallel,
        "perpendicular": perpendicular,
        "circular": circular,
        "rho": parallel / perpendicular,
    }


def _relative_tensor_residual(first: np.ndarray, second: np.ndarray) -> float:
    reference = np.asarray(second, dtype=float)
    denominator = max(float(np.linalg.norm(reference)), np.finfo(float).tiny)
    return min(
        float(np.linalg.norm(first - reference)),
        float(np.linalg.norm(first + reference)),
    ) / denominator


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wfn", type=Path, required=True)
    parser.add_argument("--stda", type=Path, default=shutil.which("stda"))
    parser.add_argument("--roots", type=int, default=5)
    parser.add_argument("--spectral-range-ev", type=float, default=10.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "docs/science/data/fast-tda-two-photon-external-qualification-v1.json"
        ),
    )
    arguments = parser.parse_args()
    if arguments.stda is None or arguments.roots < 1:
        raise SystemExit("std2 and a positive root count are required")
    wfn = arguments.wfn.expanduser().resolve()
    executable = arguments.stda.expanduser().resolve()

    from matrix_core import resolve_keymaker_protocol
    from matrix_gfn2 import (
        grimme_xtb_stda,
        molecular_dipole_mo,
        qualify_external_two_photon,
        read_wfn_xtb,
        sparse_configuration_dipole,
        tda_two_photon_response,
    )

    keymaker = resolve_keymaker_protocol("fast-tda-two-photon-qualification.v1")
    if (
        keymaker.owner_api != "matrix_gfn2.tda_two_photon"
        or keymaker.action != "qualify_external_two_photon"
    ):
        raise RuntimeError("KeyMaker FAST_TDA two-photon binding is inconsistent")

    common = ("-xtb", "-e", str(float(arguments.spectral_range_ev)))
    ordinary_output, ordinary_directory = _run_std2(
        executable,
        wfn,
        (*common, "-vectm", str(arguments.roots), "-excprint"),
    )
    del ordinary_output
    external_tda_ev = _read_tda_roots(ordinary_directory / "tda.dat")
    sos_output, sos_directory = _run_std2(
        executable,
        wfn,
        (
            *common,
            "-SOS2PA",
            str(arguments.roots),
            "-vectm",
            str(arguments.roots),
        ),
    )
    sos_repeat_output, sos_repeat_directory = _run_std2(
        executable, wfn, (*common, "-SOS2PA", str(arguments.roots))
    )
    response_output, response_directory = _run_std2(
        executable, wfn, (*common, "-2PA", str(arguments.roots))
    )
    response_repeat_output, response_repeat_directory = _run_std2(
        executable, wfn, (*common, "-2PA", str(arguments.roots))
    )
    sos_energy_ev, sos_tensors = _read_tensors(sos_output)
    sos_repeat_energy_ev, sos_repeat_tensors = _read_tensors(sos_repeat_output)
    response_energy_ev, response_tensors = _read_tensors(response_output)
    response_repeat_energy_ev, response_repeat_tensors = _read_tensors(
        response_repeat_output
    )
    sos_strengths = _read_strengths(sos_directory / "2PA-abs-sos")
    response_strengths = _read_strengths(response_directory / "2PA-abs")
    response_repeat_strengths = _read_strengths(
        response_repeat_directory / "2PA-abs"
    )
    sos_repeat_strengths = _read_strengths(
        sos_repeat_directory / "2PA-abs-sos"
    )
    sos_reproducibility = max(
        float(np.max(np.abs(sos_energy_ev - sos_repeat_energy_ev))),
        float(np.max(np.abs(sos_tensors - sos_repeat_tensors))),
        float(np.max(np.abs(sos_strengths - sos_repeat_strengths))),
    )
    response_reproducibility = max(
        float(np.max(np.abs(response_energy_ev - response_repeat_energy_ev))),
        float(np.max(np.abs(response_tensors - response_repeat_tensors))),
        float(np.max(np.abs(response_strengths - response_repeat_strengths))),
    )
    tda_vector_energies, tda_vectors = _read_turbomole_vectors(
        ordinary_directory / "ciss_a"
    )
    rpa_vector_energies, rpa_vectors = _read_turbomole_vectors(
        sos_directory / "sing_a"
    )
    if rpa_vectors.shape[1] != 2 * tda_vectors.shape[1]:
        raise RuntimeError("std2 RPA vector does not contain X+Y and X-Y blocks")
    rpa_x_plus_y = rpa_vectors[:, : tda_vectors.shape[1]]
    state_overlap = _absolute_cosine_overlap(tda_vectors, rpa_x_plus_y)
    ground_dipoles = _read_ground_transition_dipoles(
        ordinary_directory / "tda.exc"
    )
    pure_tda_tensors = []
    pure_tda_directories = []
    for target_state in range(1, int(arguments.roots) + 1):
        s2s_output, s2s_directory = _run_std2(
            executable,
            wfn,
            (*common, "-s2s", str(target_state)),
        )
        pure_tda_directories.append(s2s_directory)
        state_dipoles = _read_state_to_state_dipoles(
            s2s_output, target_state, len(external_tda_ev)
        )
        pure_tda_tensors.append(
            _tda_sos_tensor(
                external_tda_ev / HARTREE_TO_EV,
                ground_dipoles,
                state_dipoles,
                target_state,
            )
        )
    pure_tda_tensors = np.asarray(pure_tda_tensors)
    thread_sensitivity = []
    audit_directories = []
    for threads in (2, 4):
        _, audit_sos_directory = _run_std2(
            executable,
            wfn,
            (*common, "-SOS2PA", str(arguments.roots)),
            threads=threads,
        )
        _, audit_response_directory = _run_std2(
            executable,
            wfn,
            (*common, "-2PA", str(arguments.roots)),
            threads=threads,
        )
        audit_directories.extend((audit_sos_directory, audit_response_directory))
        audit_sos = _read_strengths(audit_sos_directory / "2PA-abs-sos")
        audit_response = _read_strengths(audit_response_directory / "2PA-abs")
        thread_sensitivity.append(
            {
                "threads": threads,
                "sos_parallel_max_absolute_change_au": float(
                    np.max(np.abs(audit_sos[:, 1] - sos_strengths[:, 1]))
                ),
                "response_parallel_max_absolute_change_au": float(
                    np.max(
                        np.abs(audit_response[:, 1] - response_strengths[:, 1])
                    )
                ),
            }
        )
    for directory in (
        ordinary_directory,
        sos_directory,
        sos_repeat_directory,
        response_directory,
        response_repeat_directory,
        *audit_directories,
        *pure_tda_directories,
    ):
        shutil.rmtree(directory)

    state = read_wfn_xtb(wfn, model_id="GRIMME-XTB4STDA-STDA2-WFN.v1")
    resident = grimme_xtb_stda(
        state,
        roots=100000,
        spectral_range_ev=float(arguments.spectral_range_ev),
    )
    amplitudes = np.asarray(resident.amplitudes, dtype=float)
    energies = np.asarray(resident.excitation_energies_hartree, dtype=float)
    if amplitudes.shape[0] != amplitudes.shape[1]:
        raise RuntimeError("resident qualification requires every selected TDA root")
    dipole = sparse_configuration_dipole(
        resident.occupied_orbitals,
        resident.virtual_orbitals,
        molecular_dipole_mo(state),
    )

    def apply(vector: np.ndarray) -> np.ndarray:
        return amplitudes.T @ (energies * (amplitudes @ vector))

    diagonal = np.sum(amplitudes * amplitudes * energies[:, None], axis=0)
    root_count = min(
        int(arguments.roots), len(energies), len(sos_tensors), len(response_tensors)
    )
    records = []
    intermediate_count = len(external_tda_ev)
    resident_ground_dipoles = (
        amplitudes[:intermediate_count] @ dipole.ground_vectors.T
    )
    for root in range(root_count):
        result = tda_two_photon_response(
            apply,
            dipole,
            amplitudes[root],
            float(energies[root]),
            hamiltonian_diagonal_hartree=diagonal,
            target_state=root,
        )
        resident_tensor = np.asarray(result.transition_tensor_au, dtype=float)
        invariants = _tensor_invariants(resident_tensor)
        resident_state_dipoles = np.stack(
            [
                amplitudes[:intermediate_count]
                @ dipole.apply(component, amplitudes[root])
                for component in range(3)
            ],
            axis=1,
        )
        resident_truncated_tensor = _tda_sos_tensor(
            energies[:intermediate_count],
            resident_ground_dipoles,
            resident_state_dipoles,
            root + 1,
        )
        resident_truncated_invariants = _tensor_invariants(
            resident_truncated_tensor
        )
        pure_tda_invariants = _tensor_invariants(pure_tda_tensors[root])
        records.append(
            {
                "state": root + 1,
                "fast_tda": {
                    "energy_ev": float(energies[root] * HARTREE_TO_EV),
                    "tensor_au": resident_tensor.tolist(),
                    "invariants_au": invariants,
                    "response_residual": float(
                        np.max(result.response_residual_norms)
                    ),
                },
                "fast_tda_truncated_sos": {
                    "intermediate_states": intermediate_count,
                    "tensor_au": resident_truncated_tensor.tolist(),
                    "invariants_au": resident_truncated_invariants,
                },
                "std2_tda_energy_ev": float(external_tda_ev[root]),
                "std2_tda_s2s_reconstruction": {
                    "method": "pure TDA sum over std2 -s2s moments",
                    "energy_ev": float(external_tda_ev[root]),
                    "tensor_au": pure_tda_tensors[root].tolist(),
                    "parallel_strength_au": pure_tda_invariants["parallel"],
                },
                "std2_sos2pa": {
                    "method": "sTD-DFT sum over states",
                    "energy_ev": float(sos_energy_ev[root]),
                    "tensor_au": sos_tensors[root].tolist(),
                    "parallel_strength_au": float(sos_strengths[root, 1]),
                },
                "std2_2pa": {
                    "method": "sTD-DFT response",
                    "energy_ev": float(response_energy_ev[root]),
                    "tensor_au": response_tensors[root].tolist(),
                    "parallel_strength_au": float(response_strengths[root, 1]),
                },
                "comparisons": {
                    "tda_energy_residual_ev": float(
                        energies[root] * HARTREE_TO_EV - external_tda_ev[root]
                    ),
                    "pure_tda_tensor_relative_residual": _relative_tensor_residual(
                        resident_truncated_tensor, pure_tda_tensors[root]
                    ),
                    "fast_tda_to_pure_tda_parallel_ratio": float(
                        resident_truncated_invariants["parallel"]
                        / pure_tda_invariants["parallel"]
                    ),
                    "truncated_sos_to_full_response_tensor_residual": (
                        _relative_tensor_residual(
                            resident_truncated_tensor, resident_tensor
                        )
                    ),
                    "sos_tensor_relative_residual": _relative_tensor_residual(
                        resident_tensor, sos_tensors[root]
                    ),
                    "response_tensor_relative_residual": _relative_tensor_residual(
                        resident_tensor, response_tensors[root]
                    ),
                    "fast_tda_to_sos_parallel_ratio": float(
                        invariants["parallel"] / sos_strengths[root, 1]
                    ),
                    "fast_tda_to_response_parallel_ratio": float(
                        invariants["parallel"] / response_strengths[root, 1]
                    ),
                    "tda_rpa_x_plus_y_character_overlap": float(
                        state_overlap[root, root]
                    ),
                    "largest_off_diagonal_tda_rpa_character_overlap": float(
                        np.max(np.delete(state_overlap[root], root))
                    ),
                },
            }
        )

    document = {
        "schema": SCHEMA,
        "keymaker": {
            "protocol_id": keymaker.protocol_id,
            "manifest_version": keymaker.manifest_version,
            "sha256": keymaker.sha256,
            "owner_api": keymaker.owner_api,
            "action": keymaker.action,
        },
        "orbital_reference": {"path": str(wfn), "sha256": _sha256(wfn)},
        "external_oracle": {
            "path": str(executable),
            "sha256": _sha256(executable),
            "version": "std2 2.0",
            "thread_policy": "OMP/BLAS/Accelerate fixed to one thread",
            "sos_repeat_max_absolute_residual": sos_reproducibility,
            "response_repeat_max_absolute_residual": response_reproducibility,
            "thread_sensitivity": thread_sensitivity,
        },
        "spectral_range_ev": float(arguments.spectral_range_ev),
        "states": records,
        "maximum_tda_energy_residual_ev": float(
            max(abs(item["comparisons"]["tda_energy_residual_ev"]) for item in records)
        ),
        "maximum_pure_tda_tensor_relative_residual": float(
            max(
                item["comparisons"]["pure_tda_tensor_relative_residual"]
                for item in records
            )
        ),
        "state_character": {
            "definition": "absolute cosine overlap of std2 TDA and RPA X+Y vectors",
            "tda_vector_energies_hartree": tda_vector_energies.tolist(),
            "rpa_vector_energies_hartree": rpa_vector_energies.tolist(),
            "overlap_matrix": state_overlap.tolist(),
        },
        "interpretation": {
            "parity": (
                "FAST_TDA versus ordinary std2 TDA roots and the SOS tensor "
                "reconstructed from std2 -s2s moments are same-model parity tests."
            ),
            "sos2pa": (
                "std2 -SOS2PA sets the RPA flag and is therefore an sTD-DFT SOS comparison."
            ),
            "response_2pa": (
                "std2 -2PA is an sTD-DFT response calculation with X/Y normalization."
            ),
            "strength": (
                "FAST_TDA isotropic_strength_au equals the std2 parallel Delta_2PA invariant "
                "when evaluated from the same transition tensor."
            ),
            "normalization": (
                "FAST_TDA follows the explicit std2 spin-adapted convention: the "
                "excited-state dipole contraction carries one half while the "
                "ground-to-singlet transition carries sqrt(2)."
            ),
            "state_tracking": (
                "TDA-to-RPA optical comparisons are interpreted together with the "
                "X+Y character-overlap matrix; the second root mixes appreciably with "
                "the first and is not a rootwise tensor-parity datum."
            ),
            "sos_completeness": (
                "Pure-TDA external parity compares identical truncated sums over the "
                "std2 roots printed inside the requested spectral window.  The separate "
                "truncation-to-full-response residual measures the omitted high-state tail."
            ),
        },
    }
    document = qualify_external_two_photon(document)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
