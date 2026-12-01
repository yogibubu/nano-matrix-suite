"""Compare a three-Hessian PES punch with binary GDV checkpoint records.

The two RWF inputs are hexadecimal dumps of records 618 and 719. Hexadecimal
encoding preserves every bit of the checkpoint doubles. When the same-job
Gaussian log is available, its printed final F3/F4 field is audited separately
after the binary-checkpoint reconstruction.
"""

from __future__ import annotations

from itertools import permutations
import json
import hashlib
from pathlib import Path
import re

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import _read_fchk_blocks, lower_to_symmetric
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import (
    SonicVPT2Input, rectilinear_coriolis_metric_second, solve_sonic_gvpt2,
)
from matrix_trinity.gvpt2_spectroscopy import (
    modal_property_derivatives_from_packed_mass_weighted,
    sonic_gvpt2_spectrum,
)
from matrix_trinity.keymaker_esalci_gvpt2 import (
    _eckart_projected_cartesian_modes, _fundamental_polyad_spectrum_states,
)

from .compare import MASSES, ROOT
from .gdv_field_validation import _gdv_field
from .three_hessian_punch import (
    _pair_rotation, _rotate_hessian, modal_force_constants, read_punch,
    reconstruct,
)


def read_hex_checkpoint_dump(path: Path, record: int) -> np.ndarray:
    source = path.read_text()
    match = re.search(r"Dump of file\s+(\d+) length\s+(\d+) \(read left to right\):", source)
    if match is None or int(match.group(1)) != record:
        raise ValueError(f"expected hexadecimal checkpoint record {record}")
    words = source[match.end():].split()
    if len(words) != int(match.group(2)):
        raise ValueError(f"checkpoint record {record} has the wrong length")
    return np.asarray([int(word, 16) for word in words], dtype=np.uint64).view(np.float64)


def _checkpoint_modal_field(values: np.ndarray, nmode: int, energy_index: int,
                            ) -> tuple[np.ndarray, np.ndarray]:
    cubic = np.zeros((nmode,) * 3)
    quartic = np.zeros((nmode,) * 4)
    index = energy_index + 1 + nmode + nmode * (nmode + 1) // 2
    for i in range(nmode):
        for j in range(i + 1):
            for k in range(j + 1):
                for ordered in set(permutations((i, j, k))):
                    cubic[ordered] = values[index]
                index += 1
    for i in range(nmode):
        for j in range(i + 1):
            for k in range(j + 1):
                for l in range(k + 1):
                    for ordered in set(permutations((i, j, k, l))):
                        quartic[ordered] = values[index]
                    index += 1
    return cubic, quartic


def _lowest_checkpoint_transition(path: Path) -> float | None:
    if not path.exists():
        return None
    source = path.read_text()
    match = re.search(r"(?m)^Anharmonic Vib-E2\s+R\s+N=\s+\d+\s*\n\s*([+-]?\d+\.\d+E[+-]\d+)", source)
    if match is None:
        raise ValueError("checkpoint has no anharmonic energy table")
    return float(match.group(1))


def _checkpoint_energy_index(values: np.ndarray, central_energy: float) -> int:
    matches = np.flatnonzero(
        np.isfinite(values) & (np.abs(values - central_energy) < 1e-10)
    )
    if len(matches) != 1:
        raise ValueError("central energy is not unique in the binary checkpoint")
    return int(matches[0])


def _planar_property_frame(
    source_dipole: np.ndarray, target_dipole: np.ndarray,
    source_first: np.ndarray, target_first: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resolve proper/improper planar frames and independent modal signs.

    A three-dimensional proper rotation can reverse the in-plane handedness
    by reversing the normal as well. The equilibrium dipole alone leaves this
    choice ambiguous; the same-job analytic dipole Jacobian resolves it.
    """
    candidates = []
    for reflection in (np.eye(3), np.diag([1.0, -1.0, -1.0])):
        reflected = reflection @ source_dipole
        angle = (np.arctan2(reflected[1], reflected[0])
                 - np.arctan2(target_dipole[1], target_dipole[0]))
        planar = np.array([[np.cos(angle), np.sin(angle)],
                           [-np.sin(angle), np.cos(angle)]])
        rotation = np.eye(3)
        rotation[:2, :2] = planar
        rotation = rotation @ reflection
        rotated = rotation @ source_first
        phases = np.sign(np.sum(rotated * target_first, axis=0))
        if np.any(phases == 0):
            continue
        error = float(np.max(abs(rotated * phases[None, :] - target_first)))
        candidates.append((error, rotation, phases))
    if not candidates:
        raise ValueError("checkpoint property modal phase is ambiguous")
    error, rotation, phases = min(candidates, key=lambda item: item[0])
    return rotation, phases, error


def _transport_saved_metric(metric: np.lib.npyio.NpzFile, old_frequencies: np.ndarray,
                            new_frequencies: np.ndarray, overlap: np.ndarray,
                            ) -> tuple[np.ndarray, np.ndarray]:
    """Move a saved normal-mode G derivative through the complete mode overlap."""
    old_gamma = np.sqrt(old_frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    new_gamma = np.sqrt(new_frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    first = np.asarray(metric["metric_first_sonic"]) * metric_scale
    first *= np.einsum("i,j,k->ijk", old_gamma, old_gamma, 1 / old_gamma)
    second = np.asarray(metric["metric_second_sonic"]) * metric_scale
    second *= np.einsum("i,j,k,l->ijkl", old_gamma, old_gamma,
                        1 / old_gamma, 1 / old_gamma)
    first = np.einsum("ijk,ia,jb,kc->abc", first, overlap, overlap, overlap,
                      optimize=True)
    second = np.einsum("ijkl,ia,jb,kc,ld->abcd", second, overlap, overlap,
                       overlap, overlap, optimize=True)
    first *= np.einsum("i,j,k->ijk", 1 / new_gamma, 1 / new_gamma, new_gamma)
    second *= np.einsum("i,j,k,l->ijkl", 1 / new_gamma, 1 / new_gamma,
                        new_gamma, new_gamma)
    return first / metric_scale, second / metric_scale


def validate(name: str) -> dict:
    folder = ROOT / name
    reference = folder / "reference"
    punch = reference / "pes_punch5.dat"
    fchk = reference / "point.fchk"
    if not all(path.exists() for path in (
        punch, fchk, reference / "rwf618_hex.dat", reference / "rwf719_hex.dat",
        reference / "point.fchk",
    )):
        raise FileNotFoundError(f"no high-precision PES punch/checkpoint set for {name}")
    atom_data = read_gaussian_fchk(fchk)
    masses = np.asarray([MASSES[int(z)] for z in atom_data.atomic_numbers])
    nmode = 3 * len(masses) - 6
    points = read_punch(punch, len(masses))
    if len(points) == 2 + 2 * nmode:
        if not all(np.array_equal(np.asarray(points[0][key]), np.asarray(points[-1][key]))
                   for key in ("energy", "coordinates", "gradient", "hessian")):
            raise ValueError("final punch point does not repeat the reference")
        points.pop()
    if len(points) != 1 + 2 * nmode:
        raise ValueError("incomplete E/G/H normal-mode stencil")
    direct = reconstruct(punch, fchk)
    raw = read_hex_checkpoint_dump(reference / "rwf618_hex.dat", 618)
    checkpoint = read_hex_checkpoint_dump(reference / "rwf719_hex.dat", 719)
    if len(raw) != 2 * nmode * (3 * len(masses)) * (3 * len(masses) + 1) // 2:
        raise ValueError("checkpoint Cartesian derivative record has wrong shape")
    energy_index = _checkpoint_energy_index(checkpoint, points[0]["energy"])
    energy_difference = abs(points[0]["energy"] - checkpoint[energy_index])
    if energy_difference > 1e-10:
        raise ValueError("central energy differs from the binary checkpoint")
    tolerance3, tolerance4 = checkpoint[20], checkpoint[21]
    if not np.isclose(tolerance3, tolerance4, rtol=0, atol=1e-15):
        raise ValueError("this validation requires matching GDV cubic/quartic thresholds")
    first_errors = []
    second_errors = []
    modal_gradient = []
    vectors = []
    mass_step = 0.01 / BOHR_TO_ANGSTROM
    triangular = np.tril_indices(3 * len(masses))
    block = len(triangular[0])
    for k in range(nmode):
        plus, minus = points[1 + 2 * k:3 + 2 * k]
        midpoint = (plus["coordinates"] + minus["coordinates"]) / 2
        rotation = _pair_rotation(points[0], midpoint)
        hp = _rotate_hessian(plus["hessian"], rotation.T, atom_count=len(masses))
        hm = _rotate_hessian(minus["hessian"], rotation.T, atom_count=len(masses))
        first = ((hp - hm) / (2 * mass_step))[triangular]
        second = ((hp + hm - 2 * points[0]["hessian"]) / mass_step**2)[triangular]
        first_errors.append(float(np.max(np.abs(first - raw[k * block:(k + 1) * block]))))
        base = nmode * block + k * block
        second_errors.append(float(np.max(np.abs(second - raw[base:base + block]))))
        mode = (((plus["coordinates"] - minus["coordinates"]) @ rotation.T)
                / (2 * mass_step)).ravel()
        vectors.append(mode)
        modal_gradient.append(float(-mode @ points[0]["gradient"].ravel()))
    frequencies, cubic_cm, quartic_cm = modal_force_constants(
        points, masses, force_constant_cutoff_au=float(tolerance3),
    )
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    cubic = cubic_cm * np.einsum("i,j,k->ijk", gamma, gamma, gamma) / CM_PER_HARTREE
    quartic = quartic_cm * np.einsum(
        "i,j,k,l->ijkl", gamma, gamma, gamma, gamma,
    ) / CM_PER_HARTREE
    check3, check4 = _checkpoint_modal_field(checkpoint, nmode, energy_index)
    semi = np.zeros((nmode,) * 4, dtype=bool)
    for i in range(nmode):
        for j in range(nmode):
            semi[i, i, j, j] = True
    source_data = read_gaussian_fchk(reference / "reference.fchk")
    old_geometry = np.asarray(source_data.cartesian_coordinates_bohr).reshape(-1, 3)
    old_frequencies, old_modes = _eckart_projected_cartesian_modes(
        lower_to_symmetric(source_data.cartesian_hessian_lower), old_geometry, masses, 3,
    )
    orientation = _pair_rotation({"coordinates": old_geometry}, points[0]["coordinates"])
    old_modes = np.einsum("aik,ij->ajk", old_modes.reshape(len(masses), 3, nmode),
                          orientation).reshape(3 * len(masses), nmode)
    overlap = old_modes.T @ (np.repeat(masses, 3)[:, None] * np.column_stack(vectors))
    if np.min(np.abs(np.diag(overlap))) < 0.99:
        raise ValueError("checkpoint normal modes cannot be phase matched")
    # The kinetic tensor must be assembled in the same signed normal-mode
    # gauge as this job's PES and dipole. Transporting a saved G'' from another
    # job can preserve mode overlap while reversing its mixed-index terms.
    normal = (np.asarray(atom_data.normal_modes).reshape(nmode, 3 * len(masses)).T
              / np.sqrt(np.asarray(atom_data.reduced_masses_amu))[None, :])
    point_geometry = np.asarray(atom_data.cartesian_coordinates_bohr).reshape(-1, 3)
    to_point_frame = _pair_rotation(points[0], point_geometry)
    punch_modes = np.einsum(
        "aik,ij->ajk", np.column_stack(vectors).reshape(len(masses), 3, nmode),
        to_point_frame,
    ).reshape(3 * len(masses), nmode)
    mode_overlap = normal.T @ (np.repeat(masses, 3)[:, None] * punch_modes)
    if np.min(abs(np.diag(mode_overlap))) < 0.95:
        raise ValueError("binary property and punch modes cannot be matched")
    metric_first = np.zeros((nmode,) * 3)
    metric_second = rectilinear_coriolis_metric_second(
        point_geometry, masses, normal * np.sign(np.diag(mode_overlap))[None, :],
    )
    # The binary record retains the directional-mean tensors.  L717's
    # X matrix uses a second cutoff on their means after symmetrization.
    cubic_screened = check3.copy()
    cubic_screened[np.abs(cubic_screened) < tolerance3] = 0.0
    quartic_screened = check4.copy()
    quartic_screened[np.abs(quartic_screened) < tolerance4] = 0.0
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((frequencies / HESSIAN_EIGENVALUE_TO_CM)**2),
        cubic_sonic=cubic_screened,
        quartic_sonic=quartic_screened,
        metric_sonic=np.eye(nmode),
        metric_first_sonic=metric_first,
        metric_second_sonic=metric_second,
        pseudopotential_cm=0.0,
    )
    result = solve_sonic_gvpt2(
        field, max_quanta=2, max_states=1000, resonance_policy="gdv",
        fermi_basis_policy="tars_auto", dd_window_cm=100,
    )
    property_count = (1 + nmode + nmode * (nmode + 1) // 2
                      + nmode * (nmode + 1) * (nmode + 2) // 6)
    property_block = checkpoint[-3 * property_count:].reshape(property_count, 3)
    fchk_blocks = _read_fchk_blocks(reference / "point.fchk")
    fchk_dipole = np.asarray(fchk_blocks["Dipole Moment"], dtype=float)
    source_dipole = property_block[0]
    if (abs(np.linalg.norm(fchk_dipole) - np.linalg.norm(source_dipole)) > 1e-6
            or abs(fchk_dipole[2]) > 1e-5 or abs(source_dipole[2]) > 1e-5):
        raise ValueError("binary property block is not the same planar reference dipole")
    cartesian_dipole = np.asarray(
        atom_data.dipole_derivatives_au_per_bohr,
    ).reshape(3 * len(masses), 3).T
    reference_first = cartesian_dipole @ normal * np.sign(np.diag(mode_overlap))[None, :]
    rotation, phases, frame_first_error = _planar_property_frame(
        source_dipole, fchk_dipole, property_block[1:1 + nmode].T,
        reference_first,
    )
    dipole = modal_property_derivatives_from_packed_mass_weighted(
        property_block, frequencies, property_rotation=rotation, mode_signs=phases,
    )
    property_d1_error = float(np.max(abs(dipole.first * gamma[None, :] - reference_first)))
    property_consistent = np.allclose(
        dipole.first * gamma[None, :], reference_first, rtol=1e-5, atol=1e-7,
    )
    if not property_consistent:
        raise ValueError("binary property block fails same-job FCHK dipole identity")
    spectrum = sonic_gvpt2_spectrum(
        _fundamental_polyad_spectrum_states(result), dipole=dipole,
        field=field, transition_order="second",
    )
    best_ir = []
    for frequency in result.fundamentals_cm:
        candidates = np.abs(spectrum.transition_energies_cm - frequency)
        candidates[0] = np.inf
        root = int(np.argmin(candidates))
        if candidates[root] > 1e-4:
            raise ValueError("fundamental polyad root missing from binary-property spectrum")
        intensity = spectrum.ir_intensities_km_mol[root]
        if abs(np.imag(intensity)) > 1e-8:
            raise ValueError("full-precision binary dipole gives complex IR intensity")
        best_ir.append(float(np.real(intensity)))
    target = _lowest_checkpoint_transition(reference / "point.fchk")
    modal_cubic_error = float(np.max(np.abs(cubic - check3)))
    modal_quartic_error = float(np.max(np.abs(quartic[semi] - check4[semi])))
    fundamental_error = (None if target is None else
                         float(result.fundamentals_cm[0] - target))
    if modal_cubic_error > 1e-8 or modal_quartic_error > 1e-7:
        raise ValueError("same-job ESALC-C force constants disagree with the GDV checkpoint")
    if fundamental_error is not None and abs(fundamental_error) > 0.001:
        raise ValueError("same-job ESALC-C first fundamental disagrees with GDV")
    report = {
        "molecule": name,
        "source": "L716 PES.out E/G/H and binary checkpoint RWF 618/719; no log",
        "source_sha256": {
            source.name: hashlib.sha256(source.read_bytes()).hexdigest()
            for source in (punch, reference / "rwf618_hex.dat",
                           reference / "rwf719_hex.dat", reference / "point.fchk")
        },
        "point_count": len(points),
        "central_energy_abs_difference_hartree": energy_difference,
        "central_modal_gradient_max_abs_difference_au": float(np.max(np.abs(
            np.asarray(modal_gradient) - checkpoint[energy_index + 1:energy_index + 1 + nmode]
        ))),
        "cartesian_cubic_derivative_max_abs_difference_au": max(first_errors),
        "cartesian_quartic_derivative_max_abs_difference_au": max(second_errors),
        "gdv_modal_derivative_cutoff_au": float(tolerance3),
        "modal_cubic_max_abs_difference_au": modal_cubic_error,
        "modal_semidiagonal_quartic_max_abs_difference_au": modal_quartic_error,
        "final_symmetric_quartic_cutoff_au": float(tolerance4),
        "final_symmetric_cubic_terms_screened": int(np.count_nonzero(
            (check3 != 0.0) & (cubic_screened == 0.0)
        )),
        "final_symmetric_quartic_terms_screened": int(np.count_nonzero(
            (check4 != 0.0) & (quartic_screened == 0.0)
        )),
        "force_field_source": "same-job RWF 719 full-precision F3/F4 after L717 cutoffs",
        "metric_source": "same-job analytic Watson Coriolis G2 from phase-aligned mass-normalized modes and equilibrium inertia",
        "dipole_source": "same-job RWF 719 full-precision D1/D2/D3",
        "trinity_ir_km_mol": best_ir,
        "property_d1_max_abs_difference_au": property_d1_error,
        "property_frame_first_max_abs_difference_au": frame_first_error,
        "property_frame_in_plane_reflected": bool(np.linalg.det(rotation[:2, :2]) < 0),
        "property_compatible_with_fchk": bool(property_consistent),
        "metric_mode_overlap_min_abs_diagonal": float(np.min(np.abs(np.diag(overlap)))),
        "metric_mode_overlap_max_abs_off_diagonal": float(np.max(np.abs(
            overlap - np.diag(np.diag(overlap))
        ))),
        "first_mode_f1111_three_hessians_cm": float(quartic_cm[0, 0, 0, 0]),
        "first_mode_f1111_checkpoint_cm": float(check4[0, 0, 0, 0]
                                              * CM_PER_HARTREE / gamma[0]**4),
        "first_mode_trinity_fundamental_cm": float(result.fundamentals_cm[0]),
        "first_mode_trinity_deperturbed_cm": float(result.deperturbed_cm[
            result.states.index((1, *([0] * (nmode - 1))))
        ]),
        "first_mode_checkpoint_fundamental_cm": target,
        "first_mode_fundamental_difference_cm": fundamental_error,
        "accepted_resonances": [
            {"kind": item["kind"], "left": result.states[item["i"]],
             "right": result.states[item["j"]], "coupling_cm": item["coupling_cm"]}
            for item in result.resonances if item["decision"] == "accepted"
        ],
        "fundamentals_from_three_hessians_cm": result.fundamentals_cm.tolist(),
        "energy_gradient_hessian_stencil": direct["modes"],
    }
    printed_log = reference / "punch.log"
    if printed_log.exists():
        printed_frequency, printed_cubic, printed_quartic = _gdv_field(printed_log)
        order = np.argsort(printed_frequency)
        if np.max(np.abs(printed_frequency[order] - frequencies)) > 0.01:
            raise ValueError("printed L717 and punch normal-mode frequencies disagree")
        printed_cubic = printed_cubic[np.ix_(order, order, order)]
        printed_quartic = printed_quartic[np.ix_(order, order, order, order)]
        # Odd-rank signs depend on each eigenvector phase; their magnitudes do not.
        cubic_entries = [(i, j, k) for i in range(nmode)
                         for j in range(i, nmode) for k in range(j, nmode)]
        cubic_before = np.asarray([abs(abs(cubic_cm[i, j, k])
                                       - abs(printed_cubic[i, j, k]))
                                   for i, j, k in cubic_entries])
        cubic_after_cm = cubic_screened * CM_PER_HARTREE / np.einsum(
            "i,j,k->ijk", gamma, gamma, gamma,
        )
        cubic_after = np.asarray([abs(abs(cubic_after_cm[i, j, k])
                                      - abs(printed_cubic[i, j, k]))
                                  for i, j, k in cubic_entries])
        quartic_entries = [(i, j) for i in range(nmode) for j in range(i, nmode)]
        quartic_after_cm = quartic_screened * CM_PER_HARTREE / np.einsum(
            "i,j,k,l->ijkl", gamma, gamma, gamma, gamma,
        )
        quartic_before = np.asarray([abs(quartic_cm[i, i, j, j]
                                         - printed_quartic[i, i, j, j])
                                     for i, j in quartic_entries])
        quartic_after = np.asarray([abs(quartic_after_cm[i, i, j, j]
                                        - printed_quartic[i, i, j, j])
                                    for i, j in quartic_entries])
        if np.max(cubic_after) > 0.001 or np.max(quartic_after) > 0.003:
            raise ValueError("final symmetric cutoff does not reproduce printed L717 field")
        report["l717_printed_final_field_audit"] = {
            "source_sha256": hashlib.sha256(printed_log.read_bytes()).hexdigest(),
            "unique_cubic_max_abs_difference_before_final_cutoff_cm": float(
                np.max(cubic_before)),
            "unique_cubic_max_abs_difference_after_final_cutoff_cm": float(
                np.max(cubic_after)),
            "semidiagonal_quartic_max_abs_difference_before_final_cutoff_cm": float(
                np.max(quartic_before)),
            "semidiagonal_quartic_max_abs_difference_after_final_cutoff_cm": float(
                np.max(quartic_after)),
            "semidiagonal_quartic_mismatches_over_0p001_after_cutoff": int(
                np.count_nonzero(quartic_after > 0.001)),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(validate("acetic_acid"), indent=2))
