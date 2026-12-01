"""Check TRINITY's Cartesian PT2D algebra on the exact GDV normal-mode field."""

from __future__ import annotations

import argparse
from itertools import permutations
import json
from pathlib import Path
import re

import numpy as np

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2

from .external_gdv_comparison import ROOT, parse_gdv


def _gdv_field(log: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = log.read_text(errors="replace")
    quadratic = source.split("QUADRATIC FORCE CONSTANTS IN NORMAL MODES", 1)[1]
    quadratic = quadratic.split("CUBIC FORCE CONSTANTS", 1)[0]
    frequencies = {
        int(match.group(1)): float(match.group(2))
        for match in re.finditer(r"^\s*(\d+)\s+\1\s+([\d.]+)\s", quadratic, re.M)
    }
    n = len(frequencies)
    if set(frequencies) != set(range(1, n + 1)):
        raise ValueError("GDV quadratic field is incomplete")
    tensors = []
    for rank, title, end in (
        (3, "CUBIC", "QUARTIC FORCE CONSTANTS IN NORMAL MODES"),
        (4, "QUARTIC", "Coriolis contributions to X Matrix"),
    ):
        section = source.split(f"{title} FORCE CONSTANTS IN NORMAL MODES", 1)[1]
        section = section.split(end, 1)[0]
        tensor = np.zeros((n,) * rank)
        for line in section.splitlines():
            words = line.split()
            if len(words) < rank + 3 or not all(word.isdigit() for word in words[:rank]):
                continue
            indices = tuple(int(word) - 1 for word in words[:rank])
            if not all(0 <= index < n for index in indices):
                continue
            try:
                value = float(words[rank])
            except ValueError:
                continue
            for ordered in set(permutations(indices)):
                tensor[ordered] = value
        tensors.append(tensor)
    return (np.asarray(list(frequencies.values())), *tensors)


def _mode_phase_transport(reference_cubic: np.ndarray,
                          target_cubic: np.ndarray) -> np.ndarray:
    """Align real normal-mode phases using all reliable cubic components."""
    if reference_cubic.shape != target_cubic.shape:
        raise ValueError("cubic fields have different dimensions")
    n = reference_cubic.shape[0]
    score = reference_cubic * target_cubic
    rng = np.random.default_rng(117)
    best_score = -np.inf
    best = np.ones(n)
    for trial in range(24):
        phase = np.ones(n) if trial == 0 else rng.choice([-1.0, 1.0], n)
        for _ in range(30):
            changed = False
            for mode in range(n):
                current = np.einsum("ijk,i,j,k->", score, phase, phase, phase)
                phase[mode] *= -1
                flipped = np.einsum("ijk,i,j,k->", score, phase, phase, phase)
                if flipped <= current:
                    phase[mode] *= -1
                else:
                    changed = True
            if not changed:
                break
        value = np.einsum("ijk,i,j,k->", score, phase, phase, phase)
        if value > best_score:
            best_score, best = value, phase.copy()
    return best


def validate(name: str, *, dd_window_cm: float = 100.0) -> dict:
    folder = ROOT / name
    log = folder / "reference/gdv_anharm.log"
    gdv = parse_gdv(log)
    frequencies, cubic, quartic = _gdv_field(log)
    step_events = re.findall(
        r"Re-enter D2Numr:\s+normal mode\s+(\d+)\s+step-(up|down)\s+number 1",
        log.read_text(errors="replace"),
    )
    expected_steps = {
        (str(mode), sign) for mode in range(1, len(frequencies) + 1)
        for sign in ("up", "down")
    }
    if len(step_events) != len(expected_steps) or set(step_events) != expected_steps:
        raise ValueError("Gaussian same-job central/+/- Hessian stencil is incomplete")
    order = [record["gdv_mode"] - 1 for record in gdv]
    frequencies = frequencies[order]
    cubic = cubic[np.ix_(order, order, order)]
    quartic = quartic[np.ix_(order, order, order, order)]
    diagnostic = np.load(folder / "esalcc_field_diagnostics.npz")
    harmonic = np.sqrt(np.diag(diagnostic["harmonic_sonic"])) * HESSIAN_EIGENVALUE_TO_CM
    if np.max(abs(harmonic - frequencies)) > 0.2:
        raise ValueError("GDV and ESALC-C harmonic fields differ")
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    target_cubic = diagnostic["cubic_sonic"] * CM_PER_HARTREE / (
        gamma[:, None, None] * gamma[None, :, None] * gamma[None, None, :]
    )
    phase = _mode_phase_transport(cubic, target_cubic)
    cubic = np.einsum("ijk,i,j,k->ijk", cubic, phase, phase, phase)
    quartic = np.einsum("ijkl,i,j,k,l->ijkl", quartic, phase, phase,
                        phase, phase)
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((frequencies / HESSIAN_EIGENVALUE_TO_CM) ** 2),
        cubic_sonic=np.einsum("ijk,i,j,k->ijk", cubic, gamma, gamma, gamma)
        / CM_PER_HARTREE,
        quartic_sonic=np.einsum("ijkl,i,j,k,l->ijkl", quartic, gamma, gamma,
                                gamma, gamma) / CM_PER_HARTREE,
        metric_sonic=np.eye(len(frequencies)),
        metric_first_sonic=diagnostic["metric_first_sonic"],
        metric_second_sonic=diagnostic["metric_second_sonic"],
        pseudopotential_cm=0.0,
    )
    diagonal_from_same_job_field = np.array([
        quartic[i, i, i, i] for i in range(len(frequencies))
    ])
    diagonal_trinity_roundtrip = np.array([
        field.quartic_sonic[i, i, i, i] * CM_PER_HARTREE / gamma[i] ** 4
        for i in range(len(frequencies))
    ])
    diagonal_roundtrip_error = float(np.max(np.abs(
        diagonal_trinity_roundtrip - diagonal_from_same_job_field,
    )))
    if diagonal_roundtrip_error > 1e-8:
        raise ValueError("the same-job Gaussian fourth-derivative field changed in TRINITY")
    result = solve_sonic_gvpt2(
        field, max_quanta=2, max_states=1000, resonance_policy="gdv",
        fermi_basis_policy="tars_auto", dd_window_cm=dd_window_cm,
    )
    modes = []
    for index, record in enumerate(gdv):
        modes.append({
            "mode": index + 1,
            "harmonic_cm": float(frequencies[index]),
            "gdv_cm": record["fundamental_cm"],
            "trinity_same_field_cm": float(result.fundamentals_cm[index]),
            "trinity_deperturbed_cm": float(result.deperturbed_cm[
                result.states.index(tuple(int(mode == index) for mode in range(len(gdv))))
            ]),
            "difference_cm": float(result.fundamentals_cm[index]
                                   - record["fundamental_cm"]),
        })
    report = {
        "molecule": name,
        "field_source": "GDV printed cubic and semidiagonal quartic normal-mode tensors",
        "same_job_displaced_hessians": len(step_events),
        "same_job_quartic_diagonal_roundtrip_max_cm": diagonal_roundtrip_error,
        "same_job_first_mode_f1111_cm": float(diagonal_from_same_job_field[0]),
        "metric_source": "ESALC-C analytic Cartesian Eckart geometry",
        "gdv_to_esalcc_mode_phase": phase.astype(int).tolist(),
        "resonance_policy": "gdv",
        "resonance_count": sum(item["decision"] == "accepted" for item in result.resonances),
        "accepted_resonances": [
            {"kind": item["kind"], "left": result.states[item["i"]],
             "right": result.states[item["j"]], "coupling_cm": item["coupling_cm"]}
            for item in result.resonances if item["decision"] == "accepted"
        ],
        "fundamental_dd_candidates": [
            {"left": result.states[item["i"]], "right": result.states[item["j"]],
             "gap_cm": item["gap_cm"], "coupling_cm": item["coupling_cm"],
             "decision": item["decision"]}
            for item in result.resonances if item["kind"] == "1-1"
            and sum(result.states[item["i"]]) == 1
            and sum(result.states[item["j"]]) == 1
            and item["gap_cm"] <= 100
        ],
        "overtone_dd_candidates": [
            {"left": result.states[item["i"]], "right": result.states[item["j"]],
             "gap_cm": item["gap_cm"], "coupling_cm": item["coupling_cm"],
             "decision": item["decision"]}
            for item in result.resonances if item["kind"] == "2-2"
            and item["gap_cm"] <= 100
        ],
        "blocks": [
            {"states": [result.states[index] for index in block["indices"]],
             "hamiltonian_cm": np.asarray(block["hamiltonian_cm"]).tolist()}
            for block in result.blocks
        ],
        "maximum_abs_difference_cm": max(abs(mode["difference_cm"]) for mode in modes),
        "modes": modes,
    }
    (folder / "gdv_field_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("acetic_acid", "uracil"))
    parser.add_argument("--dd-window-cm", type=float, default=100.0)
    arguments = parser.parse_args()
    report = validate(arguments.name, dd_window_cm=arguments.dd_window_cm)
    print(json.dumps({"maximum_abs_difference_cm": report["maximum_abs_difference_cm"],
                      "resonance_count": report["resonance_count"]}))
