"""Contract continuum FC/HT operators with the existing ESALC TI and TD tools."""

import argparse
import hashlib
import json
from pathlib import Path
import socket
from time import perf_counter

import numpy as np
from matrix_oracle.keymaker_handoff import analyze_and_freeze
from matrix_smith import build_vibronic_esalc_chart
from matrix_trinity import harmonic_vibronic_from_esalc
from matrix_trinity.vibronic_gaussian import (
    read_gaussian_vibronic_data,
    align_gaussian_vibronic_data,
    gaussian_force_field_in_esalc,
)
from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS
from matrix_trinity.vibronic_workflow import vibronic_json_value
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_sparks import harmonic_photoionization_spectrum


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--final", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--amplitudes", type=Path, required=True)
    p.add_argument("--chart", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--maximum-final-quanta", type=int, default=14)
    a = p.parse_args()
    if not any(h in socket.getfqdn().lower() for h in ["oracle", "mac.homenet"]):
        raise SystemExit("Run nuclear/continuum qualification on Oracle or MAC-STUDIO")
    start = perf_counter()
    a.output.mkdir(parents=True, exist_ok=True)
    chart = a.chart or a.output / "initial.xyzin"
    if not chart.exists():
        analyze_and_freeze(a.initial, chart)
    definition = build_vibronic_esalc_chart(chart)
    original = read_gaussian_vibronic_data(a.initial)
    reference = dict(
        original,
        coordinates_bohr=np.asarray(definition.reference_coordinates_angstrom) / 0.529177210903,
    )
    initial = align_gaussian_vibronic_data(original, reference)
    final = align_gaussian_vibronic_data(read_gaussian_vibronic_data(a.final), initial)
    left, back, initial_audit = gaussian_force_field_in_esalc(initial, definition)
    right, _, final_audit = gaussian_force_field_in_esalc(final, definition)
    model = harmonic_vibronic_from_esalc(
        left,
        right,
        electronic_gap_cm=(final["energy_hartree"] - initial["energy_hartree"]) * CM_PER_HARTREE,
        transition_dipole_au=[0.0, 0.0, 0.0],
    )
    wi, ti, relaxed_initial, _ = left.modes()
    plan = json.loads(a.plan.read_text())
    directions = np.asarray(plan["directions_bohr"])
    if len(plan["frequencies_cm"]) != len(wi):
        raise ValueError("The derivative plan must cover every initial mode")
    # Rotate the Gaussian Cartesian displacement rows with the initial field.
    rotation = np.asarray(initial["alignment"]["rotation"])
    directions = np.einsum(
        "acm,cd->adm", directions.reshape(len(initial["atomic_numbers"]), 3, -1), rotation
    ).reshape(-1, len(wi))
    native_displacements = back @ ti / np.sqrt(wi)[None, :]
    transport = np.linalg.lstsq(directions, native_displacements, rcond=None)[0]
    residual = float(
        np.linalg.norm(directions @ transport - native_displacements)
        / np.linalg.norm(native_displacements)
    )
    if residual > 1e-7:
        raise ValueError("Continuum/GF normal-coordinate transport fails closure")
    property_shift = np.linalg.lstsq(
        directions, back @ (relaxed_initial - left.reference_esalc), rcond=None
    )[0]
    with np.load(a.amplitudes / "center.npz") as data:
        constants = data["amplitudes"]
        energies = data["energies"]
    gradients = np.stack(
        [
            np.load(a.amplitudes / f"derivative-mode{i + 1:02d}.npz")["first"]
            for i in range(len(wi))
        ],
        axis=-1,
    )
    constants = constants + np.einsum("escm,m->esc", gradients, property_shift)
    gradients = np.einsum("escm,mn->escn", gradients, transport)
    controls = dict(temperature_K=0.0, workers=1)
    ti_result = harmonic_photoionization_spectrum(
        model,
        constants,
        gradients,
        electron_energies_hartree=energies,
        method="TI",
        maximum_final_quanta=a.maximum_final_quanta,
        maximum_class=len(wi),
        maximum_states=10000,
        maximum_transitions=10000,
        **controls,
    )
    td_result = harmonic_photoionization_spectrum(
        model,
        constants,
        gradients,
        electron_energies_hartree=energies,
        method="TD",
        time_points=4097,
        time_step_fs=0.25,
        gaussian_sigma_cm=50.0,
        **controls,
    )
    for name, result in [("ti", ti_result), ("td", td_result)]:
        np.savez_compressed(
            a.output / f"{name}.npz",
            **{
                key: np.asarray(result[key])
                for key in (
                    ["wavenumbers_cm", "strengths", "final_quanta", "sum_rules"]
                    if name == "ti"
                    else [
                        "wavenumbers_cm",
                        "densities_per_cm",
                        "times_fs",
                        "correlations",
                        "sum_rules",
                    ]
                )
            },
        )
    # Bounded chunks check every time point without allocating states*times.
    scale = td_result["sum_rules"][:, 3]
    if np.any(scale <= 0):
        raise ValueError("A nonzero continuum strength is required for relative qualification")
    error = np.zeros((len(energies), 4))
    times = td_result["times_fs"]
    for start_time in range(0, len(times), 64):
        stop_time = min(start_time + 64, len(times))
        phase = np.exp(
            -1j
            * ti_result["wavenumbers_cm"][:, None]
            * PHASE_PER_CM_FS
            * times[start_time:stop_time][None, :]
        )
        reconstructed = ti_result["strengths"] @ phase
        exact = td_result["correlations"][:, :, start_time:stop_time]
        error = np.maximum(error, np.max(abs(reconstructed - exact), axis=-1) / scale[:, None])
    axis = td_result["wavenumbers_cm"]
    peaks = np.max(abs(td_result["densities_per_cm"][:, 3, :]), axis=-1)
    density_error = np.zeros_like(error)
    for first in range(0, len(axis), 128):
        last = min(first + 128, len(axis))
        x = (axis[first:last][None, :] - ti_result["wavenumbers_cm"][:, None]) / 50.0
        gaussian = np.exp(-0.5 * x * x) / (np.sqrt(2 * np.pi) * 50.0)
        direct = ti_result["strengths"] @ gaussian
        density_error = np.maximum(
            density_error,
            np.max(abs(direct - td_result["densities_per_cm"][:, :, first:last]), axis=-1)
            / peaks[:, None],
        )
    rows = []
    states = ti_result["final_quanta"]
    target_labels = [tuple([0] * len(wi))] + [
        tuple(1 if j == i else 0 for j in range(len(wi))) for i in range(len(wi))
    ]
    for i, energy in enumerate(energies):
        totals = ti_result["strengths"][i].sum(axis=1)
        rules = ti_result["sum_rules"][i]
        assignments = []
        for state in target_labels:
            indexes = np.flatnonzero(np.all(states == state, axis=1))
            if len(indexes) != 1:
                raise ValueError("Fundamental assignment is not unique")
            index = int(indexes[0])
            values = ti_result["strengths"][i, :, index]
            assignments.append(
                dict(
                    final_quanta=state,
                    excitation_cm=float(np.asarray(state) @ model.final_frequencies_cm),
                    strengths=values,
                )
            )
        rows.append(
            dict(
                electron_energy_hartree=float(energy),
                sum_rules=rules,
                summed_ti_strengths=totals,
                fcht_captured_fraction=float(totals[3] / rules[3]),
                maximum_correlation_difference_relative_fcht=float(error[i].max()),
                maximum_broadened_density_difference_relative_peak=float(density_error[i].max()),
                ht_to_fc_total_ratio=float(rules[1] / rules[0]),
                assignments=assignments,
            )
        )
    report = dict(
        schema="matrix.sparks.vibronic_bridge_qualification.v1",
        host=socket.getfqdn(),
        elapsed_seconds=perf_counter() - start,
        source_sha256={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.initial, a.final, a.plan]
        },
        coordinate_model="canonical ORACLE/SMITH valence ESALC and state-specific Wilson GF",
        initial_frequencies_cm=model.initial_frequencies_cm,
        final_frequencies_cm=model.final_frequencies_cm,
        gaussian_to_initial_gf_normals=transport,
        transport_closure_residual=residual,
        initial_property_shift_gaussian_q=property_shift,
        mode_map=model.mode_map,
        final_shift_dimensionless=model.final_shift_dimensionless,
        origin_cm=model.origin_cm,
        correlation_time_points_checked=len(times),
        spectral_grid_points_checked=len(axis),
        internal_checks_passed=bool(np.max(error) < 1e-8 and np.max(density_error) < 1e-8),
        polynomial_operator_count=len(wi) + 1,
        continuum_channels=constants.shape[2],
        operator_components=ti_result["operator_components"],
        initial_audit=initial_audit,
        final_audit=final_audit,
        ti_diagnostics=ti_result["diagnostics"],
        td_diagnostics=td_result["diagnostics"],
        results=rows,
        scope="harmonic nuclear FC/linear HT dipole-strength distributions at fixed outgoing-electron energy; no photon/spin/orientation prefactors",
    )
    (a.output / "qualification.json").write_text(
        json.dumps(vibronic_json_value(report), indent=2) + "\n"
    )
    print(json.dumps(vibronic_json_value(report), indent=2), flush=True)


if __name__ == "__main__":
    main()
