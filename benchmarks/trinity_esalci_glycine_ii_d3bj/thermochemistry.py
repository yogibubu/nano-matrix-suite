"""Matched glycine-I/II DVR, harmonic, SPT and Wang--Landau comparison."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_chem import Phy, get_physical_constants
from matrix_gaussian import read_gaussian_fchk
from matrix_sentinel.quantum_wang_landau import (
    sample_integer_quadratic_wang_landau,
)
from matrix_trinity.torsional_dvr import solve_confined_torsion_dvr

from .adiabatic_levels import adiabatic_levels


ROOT = Path(__file__).resolve().parent
CONFORMER_I = ROOT.parent / "trinity_esalci_glycine_d3bj"
TEMPERATURES = np.array([100.0, 200.0, 298.15, 500.0, 1000.0])


def _constants() -> tuple[float, float, float]:
    constants = get_physical_constants()
    hc = constants[Phy.PLANCK] * constants[Phy.C_LIGHT]
    return (hc / constants[Phy.BOLTZMANN],
            hc * constants[Phy.AVOGADRO] / 1000,
            constants[Phy.AVOGADRO] * constants[Phy.BOLTZMANN])


def _partition(levels_cm: np.ndarray, *, zpe_cm: float,
               temperatures: np.ndarray = TEMPERATURES) -> dict:
    """Canonical thermochemistry of a finite excitation-level list."""
    theta, energy_factor, gas = _constants()
    beta = theta / temperatures
    weights = np.exp(-beta[:, None] * levels_cm[None, :])
    sums = weights.sum(axis=1)
    mean = weights @ levels_cm / sums
    second = weights @ (levels_cm**2) / sums
    entropy = gas * (np.log(sums) + beta * mean)
    return {
        "log_partition": (-beta * zpe_cm + np.log(sums)).tolist(),
        "entropy_j_mol_K": entropy.tolist(),
        "internal_energy_kj_mol": (energy_factor * (zpe_cm + mean)).tolist(),
        "helmholtz_kj_mol": (
            energy_factor * zpe_cm - gas * temperatures * np.log(sums) / 1000
        ).tolist(),
        "heat_capacity_j_mol_K": (
            gas * beta**2 * np.maximum(second - mean**2, 0)
        ).tolist(),
        "highest_level_probability": (weights[:, -1] / sums).tolist(),
    }


def _oscillators(frequencies_cm: np.ndarray, *, zpe_cm: float,
                 temperatures: np.ndarray = TEMPERATURES) -> dict:
    theta, energy_factor, gas = _constants()
    beta = theta / temperatures
    value = beta[:, None] * frequencies_cm[None, :]
    occupation = 1 / np.expm1(value)
    log_q_exc = -np.sum(np.log(-np.expm1(-value)), axis=1)
    mean = np.sum(frequencies_cm[None, :] * occupation, axis=1)
    entropy = gas * (log_q_exc + beta * mean)
    return {
        "log_partition": (-beta * zpe_cm + log_q_exc).tolist(),
        "entropy_j_mol_K": entropy.tolist(),
        "internal_energy_kj_mol": (energy_factor * (zpe_cm + mean)).tolist(),
        "helmholtz_kj_mol": (
            energy_factor * zpe_cm - gas * temperatures * log_q_exc / 1000
        ).tolist(),
        "heat_capacity_j_mol_K": (
            gas * np.sum(value**2 * occupation * (1 + occupation), axis=1)
        ).tolist(),
    }


def _sum_thermochemistry(a: dict, b: dict) -> dict:
    return {key: (np.asarray(a[key]) + np.asarray(b[key])).tolist()
            for key in ("log_partition", "entropy_j_mol_K",
                        "internal_energy_kj_mol", "helmholtz_kj_mol",
                        "heat_capacity_j_mol_K")}


def _gaussian_gap_fit(levels: np.ndarray, *, tolerance_cm: float = 1.0) -> dict:
    """Represent positive gaps by a finite sum of decaying Gaussians.

    log gap(n) = log gap(infinity) + sum_k a_k exp[-(n-k)^2/(2 sigma^2)].
    Thus the fitted ladder is strictly increasing, and the correction to its
    positive limiting gap vanishes outside the fitted domain.
    """
    target = np.asarray(levels, dtype=float)
    n = np.arange(1, len(target))
    gaps = np.diff(target)
    if np.any(gaps <= 0):
        raise ValueError("DVR levels must increase strictly")
    tail_gap = float(np.median(gaps[-min(5, len(gaps)):]))
    centers: list[int] = [1]
    width = 1.0
    for _ in range(len(gaps)):
        basis = np.exp(-0.5 * ((n[:, None] - np.asarray(centers)) / width)**2)
        weight = np.ones(len(n))
        weight[0] = 1e6
        coefficients = np.linalg.lstsq(
            basis * weight[:, None],
            (np.log(gaps) - np.log(tail_gap)) * weight,
            rcond=1e-12,
        )[0]
        fitted_gaps = np.exp(np.log(tail_gap) + basis @ coefficients)
        fitted_gaps[0] = gaps[0]
        fitted = np.r_[0.0, np.cumsum(fitted_gaps)]
        if (np.max(abs(fitted - target)) <= tolerance_cm
                and np.max(abs(fitted_gaps - gaps)) <= 2 * tolerance_cm):
            break
        candidates = np.asarray([index for index in range(len(n))
                                 if int(n[index]) not in centers])
        if len(candidates) == 0:
            break
        worst = candidates[np.argmax(abs(
            np.log(gaps[candidates]) - np.log(fitted_gaps[candidates])
        ))]
        centers.append(int(n[worst]))
    return {
        "limiting_gap_cm": tail_gap,
        "gaussian_width_quanta": width,
        "centers_quanta": centers,
        "coefficients": coefficients.tolist(),
        "fitted_levels_cm": fitted.tolist(),
        "max_level_residual_cm": float(np.max(abs(fitted - target))),
        "max_gap_residual_cm": float(np.max(abs(fitted_gaps - gaps))),
    }


def _conformer_i_levels() -> dict:
    adiabatic = adiabatic_levels(CONFORMER_I, conformer="I", level_count=64)
    scan = json.loads((CONFORMER_I / "torsion_dvr_relaxed.json").read_text())
    indices = np.r_[np.arange(48, 64), np.arange(17)]
    angle = np.arange(-16, 17) * 2 * np.pi / 64
    potential = np.asarray(adiabatic["adiabatic_potential_cm"])[indices]
    inertia = np.asarray(scan["inertia_amu_bohr2"])[indices]
    dvr = solve_confined_torsion_dvr(
        angle, potential, inertia, grid_points=2048, level_count=32,
    )
    count = int(np.count_nonzero(dvr.energies_cm < min(potential[0], potential[-1])))
    return {
        "adiabatic_zpe_cm": (adiabatic["bath_zpe_at_reference_cm"]
                             + float(dvr.energies_cm[0])),
        "bound_levels_relative_cm": (dvr.energies_cm[:count]
                                     - dvr.energies_cm[0]).tolist(),
        "boundary_potential_cm": float(min(potential[0], potential[-1])),
        "periodic_minus_confined_first_gap_cm": (
            adiabatic["adiabatic_levels_relative_cm"][1]
            - float(dvr.energies_cm[1] - dvr.energies_cm[0])
        ),
    }


def _one_conformer(root: Path, levels_data: dict, *, wl_steps: int,
                   seed: int) -> dict:
    comparison = json.loads((root / "comparison.json").read_text())
    harmonic = np.asarray(comparison["esalci"]["harmonic_cm"])
    fundamentals = np.asarray(comparison["esalci"]["fundamentals_cm"])
    levels = np.asarray(levels_data["bound_levels_relative_cm"])
    zpe_harmonic = float(harmonic.sum() / 2)
    zpe_adiabatic = float(levels_data["adiabatic_zpe_cm"])
    harmonic_result = _oscillators(harmonic, zpe_cm=zpe_harmonic)
    bath = _oscillators(fundamentals[1:], zpe_cm=0.0)
    spt = _sum_thermochemistry(
        _oscillators(np.asarray([levels[1]]), zpe_cm=zpe_adiabatic), bath,
    )
    dvr = _sum_thermochemistry(
        _partition(levels, zpe_cm=zpe_adiabatic), bath,
    )
    fit = _gaussian_gap_fit(levels)
    fitted = np.asarray(fit["fitted_levels_cm"])
    theta, energy_factor, gas = _constants()
    beta = theta / TEMPERATURES
    dos = sample_integer_quadratic_wang_landau(
        np.asarray([fitted[1]]), np.zeros((1, 1)),
        mode_levels_cm=fitted[None, :],
        max_total_quanta=len(fitted) - 1,
        inverse_temperatures=beta, energy_bins=200,
        steps=wl_steps, seed=seed,
    )
    wl_mean = dos.first_energy_sums / dos.partition_sums
    wl_variance = np.maximum(
        dos.second_energy_sums / dos.partition_sums - wl_mean**2, 0,
    )
    wl_torsion = {
        "log_partition": (-beta * zpe_adiabatic
                          + np.log(dos.partition_sums)).tolist(),
        "entropy_j_mol_K": (
            gas * (np.log(dos.partition_sums) + beta * wl_mean)
        ).tolist(),
        "internal_energy_kj_mol": (
            energy_factor * (zpe_adiabatic + wl_mean)
        ).tolist(),
        "helmholtz_kj_mol": (
            energy_factor * zpe_adiabatic
            - gas * TEMPERATURES * np.log(dos.partition_sums) / 1000
        ).tolist(),
        "heat_capacity_j_mol_K": (gas * beta**2 * wl_variance).tolist(),
    }
    wl = _sum_thermochemistry(wl_torsion, bath)
    reference = read_gaussian_fchk(root / "reference/reference.fchk")
    return {
        "electronic_energy_hartree": float(reference.total_energy_hartree),
        "harmonic_zpe_cm": zpe_harmonic,
        "pt2d_zpe_cm": float(comparison["esalci"]["zero_point_cm"]),
        "adiabatic_zpe_cm": zpe_adiabatic,
        "dvr_bound_levels_cm": levels.tolist(),
        "gaussian_gap_fit": fit,
        "harmonic": harmonic_result,
        "spt": spt,
        "adiabatic_dvr": dvr,
        "wang_landau": wl,
        "wang_landau_dos": {
            "state_count": dos.state_count,
            "density_of_states": dos.density_of_states.tolist(),
            "energy_bin_edges_cm": dos.energy_bin_edges_cm.tolist(),
            "refinement_count": dos.refinement_count,
            "one_over_t_active": dos.one_over_t_active,
        },
        "dvr_upper_level_probability": _partition(
            levels, zpe_cm=0.0,
        )["highest_level_probability"],
        "periodic_minus_confined_first_gap_cm": levels_data.get(
            "periodic_minus_confined_first_gap_cm"
        ),
    }


def run(*, wl_steps: int = 500_000) -> dict:
    conf_i = _one_conformer(CONFORMER_I, _conformer_i_levels(),
                            wl_steps=wl_steps, seed=61231)
    conf_ii_levels = json.loads((ROOT / "torsion_dvr_adiabatic.json").read_text())
    conf_ii = _one_conformer(ROOT, conf_ii_levels,
                             wl_steps=wl_steps, seed=61232)
    _, energy_factor, _ = _constants()
    constants = get_physical_constants()
    electronic_difference = (
        (conf_ii["electronic_energy_hartree"]
         - conf_i["electronic_energy_hartree"])
        * constants[Phy.HARTREE] * constants[Phy.AVOGADRO] / 1000
    )
    delta = {}
    for method in ("harmonic", "spt", "adiabatic_dvr", "wang_landau"):
        delta[method] = {
            key: (np.asarray(conf_ii[method][key])
                  - np.asarray(conf_i[method][key])).tolist()
            for key in ("entropy_j_mol_K", "internal_energy_kj_mol",
                        "helmholtz_kj_mol", "heat_capacity_j_mol_K")
        }
        delta[method]["electronic_plus_vibrational_helmholtz_kj_mol"] = (
            electronic_difference + np.asarray(delta[method]["helmholtz_kj_mol"])
        ).tolist()
    report = {
        "schema": "trinity.glycine_conformer_thermochemistry.v1",
        "method": "B3LYP-D3BJ/6-31G*",
        "temperatures_K": TEMPERATURES.tolist(),
        "model": ("Conformer-local adiabatic DVR with zero-amplitude well "
                  "boundaries; harmonic and SPT bath partition functions; "
                  "finite-domain tabulated-level Wang-Landau torsion DOS"),
        "electronic_energy_difference_ii_minus_i_kj_mol": electronic_difference,
        "conformer_i": conf_i,
        "conformer_ii": conf_ii,
        "ii_minus_i": delta,
    }
    (ROOT / "thermochemistry.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    report = run()
    for name in ("conformer_i", "conformer_ii"):
        item = report[name]
        print(name, "ZPE", item["adiabatic_zpe_cm"],
              "S298", item["adiabatic_dvr"]["entropy_j_mol_K"][2],
              "WL-S", item["wang_landau"]["entropy_j_mol_K"][2])
