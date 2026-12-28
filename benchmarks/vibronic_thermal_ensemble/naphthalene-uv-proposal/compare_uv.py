"""Compare normalized harmonic TDA Franck–Condon and published UV envelopes."""
import argparse
import json
from pathlib import Path
import re
import socket
import numpy as np
from scipy.integrate import trapezoid
from matrix_trinity.vibronic_gaussian import (
    gaussian_cartesian_vibronic_model, read_gaussian_vibronic_data,
)
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation
from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS
from matrix_trinity.vibronic_product_trace import broadened_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise RuntimeError("Verified Oracle required")
    log = Path("naphthalene_B2u.log").read_text()
    roots = re.findall(r"Excited State\s+1:\s+Singlet-(\w+)\s+([0-9.]+) eV.*?f=([0-9.]+)", log)
    if not roots or any(label.upper() != "B1U" or float(strength) <= .05
                        for label, _, strength in roots):
        raise ValueError("The Gaussian root history does not identify the bright short-axis state")
    initial = read_gaussian_vibronic_data("naphthalene_S0.fchk")
    excited = read_gaussian_vibronic_data("naphthalene_B2u.fchk")
    # A constant unit dipole suffices for a comparison of normalized FC profiles.
    properties = dict(initial, electronic={"transition_dipole_au": np.array([1., 0., 0.]), "electric_gradient_cartesian": None})
    model = gaussian_cartesian_vibronic_model(initial, excited, property_data=properties)
    harmonic = np.loadtxt("Naphthalene_aHA.dat")
    single_hessian = np.loadtxt("Naphthalene_aSHA.dat")
    scale, width = .963, 50.
    times = np.arange(6401) * .25
    temperatures = (0, 297, 423, 573, 773)
    profiles, short_profiles, report = {}, {}, {}
    for temperature in temperatures:
        values = harmonic_vibronic_correlation(
            model, times, temperature_K=temperature, operator="FC", include_origin=False,
            backend="cpp", native_executable=args.native)
        correlation = values["correlation"] * np.exp(-width / scale * PHASE_PER_CM_FS * times)
        axis, density = broadened_trace(correlation, times, 0., sigma_cm=0., fft_padding_factor=4)
        axis = model.origin_cm + scale * axis
        profiles[temperature] = axis, density / scale
        short_axis, short_density = broadened_trace(
            correlation[:4801], times[:4801], 0., sigma_cm=0., fft_padding_factor=4)
        short_profiles[temperature] = model.origin_cm + scale * short_axis, short_density / scale
    cold_axis, cold_density = profiles[0]
    cold_max = (cold_axis > model.origin_cm - 100) & (cold_axis < model.origin_cm + 3500)
    raw_peak = cold_axis[cold_max][np.argmax(cold_density[cold_max])]
    target_peak = harmonic[np.argmax(harmonic[:, 1]), 0]
    shift = target_peak - raw_peak
    common = np.arange(34200., 41801., 5.)
    arrays = {"axis_cm": common}
    for temperature, (axis, density) in profiles.items():
        y = np.interp(common, axis + shift, density)
        area = trapezoid(y, common)
        y /= area
        arrays[f"tda_{temperature}K"] = y
        row = {"peak_cm": float(common[y.argmax()]), "centroid_cm": float(trapezoid(common*y, common))}
        short_axis, short_density = short_profiles[temperature]
        short = np.interp(common, short_axis + shift, short_density)
        short /= trapezoid(short, common)
        row["time_window_1200_to_1600fs_half_L1"] = float(.5 * trapezoid(abs(y-short), common))
        references = {"single_hessian": (single_hessian, {0: 1, 297: 6, 423: 7, 573: 8, 773: 9}[temperature])}
        if temperature in (0, 573):
            references["full_TD_harmonic"] = (harmonic, 1 if temperature == 0 else 2)
        for name, (data, column) in references.items():
            ref = np.interp(common, data[:, 0], data[:, column])
            ref /= trapezoid(ref, common)
            arrays[f"{name}_{temperature}K"] = ref
            row[f"{name}_half_L1"] = float(.5 * trapezoid(abs(y-ref), common))
        report[temperature] = row
    np.savez_compressed("uv_profiles.npz", **arrays)
    result = dict(
        model="Cartesian AH FC; B3LYP S0 and TDA-B3LYP bright final state",
        root_history=[dict(gaussian_irrep=label, excitation_eV=float(energy),
                           oscillator_strength=float(strength))
                      for label, energy, strength in roots],
        minimum_frequencies_cm=[float(model.initial_frequencies_cm.min()), float(model.final_frequencies_cm.min())],
        mode_count=len(model.initial_frequencies_cm), origin_unshifted_cm=model.origin_cm,
        peak_unshifted_cm=float(raw_peak), common_rigid_shift_cm=float(shift),
        spacing_scale=scale, lorentzian_hwhm_cm=width, window_cm=[common[0], common[-1]],
        cases=report, force_field_sha256=[initial["sha256"], excited["sha256"]],
    )
    Path("uv_results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
