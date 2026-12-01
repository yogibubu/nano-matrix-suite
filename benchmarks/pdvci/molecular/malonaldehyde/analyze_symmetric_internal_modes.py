"""Compare symmetry-paired in-plane SONIC and Cartesian minimum modes.

This is a harmonic subspace diagnostic, not a tunneling splitting calculation.
The two localized minima are related by the detected C2 operation of the TS.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from matrix_gaussian import hessian_input_from_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric, read_gaussian_fchk
from matrix_gf import gf_from_cartesian_hessian_and_gic_b_matrix
from matrix_smith import (
    build_gic_b_matrix,
    read_gic_definition_from_xyzin,
    write_sonic_build_sections_from_cartesian,
)
from matrix_smith.survibfit.symmetry_detector import symmetry_elements_from_geometry

from ts_normal_modes import ANGSTROM_PER_BOHR, TSNormalModes


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FREQUENCY_FACTOR = 5140.487143715055
SYMBOLS = ("C", "H", "C", "H", "C", "H", "H", "O", "O")


def in_plane_sonic(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    xyzin = path.with_suffix(".sonic.xyzin")
    if not xyzin.exists():
        write_sonic_build_sections_from_cartesian(
            path, xyzin, source_kind="fchk", symmetrize=True
        )
    definition = read_gic_definition_from_xyzin(xyzin)
    hessian = hessian_input_from_gaussian_fchk(path)
    xyz = hessian.cartesian_coordinates_bohr * ANGSTROM_PER_BOHR
    b = np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=xyz).rows)
    # The in-plane stretching and bending SALCs precede torsions and SOOP.
    selected = [i for i, gic in enumerate(definition.gics)
                if "Str" in gic.name or "Bend" in gic.name]
    if len(selected) != 15 or np.linalg.matrix_rank(b[selected]) != 15:
        raise ValueError("the in-plane SONIC subspace is not complete")
    b = b[selected]
    gf = gf_from_cartesian_hessian_and_gic_b_matrix(
        hessian.cartesian_hessian, b, hessian.masses_amu,
        gic_labels=tuple(definition.gics[i].name for i in selected),
        gic_irreps=tuple(definition.gics[i].irrep for i in selected),
        point_group=definition.point_group,
    )
    masses = np.repeat(hessian.masses_amu, 3)
    vectors = b.T @ gf.modes_internal / np.sqrt(masses)[:, None]
    if not np.allclose(vectors.T @ vectors, np.eye(15), atol=2e-6):
        raise ValueError("SONIC modes are not mass orthonormal")
    order = np.argsort(gf.frequencies_cm)
    return gf.frequencies_cm[order], vectors[:, order], tuple(
        definition.gics[i].name for i in selected
    )


def cartesian_in_plane(ts: TSNormalModes, data) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz, rotation = ts.aligned(data.cartesian_coordinates_bohr * ANGSTROM_PER_BOHR)
    h = lower_to_symmetric(data.cartesian_hessian_lower).reshape(9, 3, 9, 3)
    h = np.einsum("ai,bj,paqb->piqj", rotation, rotation, h).reshape(27, 27)
    mass = np.repeat(data.masses_amu, 3)
    tangent = []
    for axis in np.eye(3):
        tangent.append(np.tile(axis, (9, 1)).reshape(-1) * np.sqrt(mass))
        tangent.append(np.cross(np.tile(axis, (9, 1)), xyz).reshape(-1) * np.sqrt(mass))
    vibration = null_space(np.stack(tangent, axis=1).T)
    # The TS frame has the molecular plane yz; both equivalent minima are planar.
    planar = np.tile([0., 1., 1.], 9)
    retained = np.linalg.svd(vibration.T @ np.diag(planar) @ vibration)[0][:, :15]
    basis = vibration @ retained
    eigenvalues, eigenvectors = np.linalg.eigh(basis.T @ (h / np.sqrt(mass[:, None])
                                                         / np.sqrt(mass[None, :])) @ basis)
    return FREQUENCY_FACTOR * np.sign(eigenvalues) * np.sqrt(abs(eigenvalues)), basis @ eigenvectors, xyz


def symmetry_partner(ts: TSNormalModes) -> tuple[np.ndarray, np.ndarray, str]:
    operations, _classes, permutations = symmetry_elements_from_geometry(
        SYMBOLS, ts.reference_angstrom, tol=1e-3, max_n=2
    )
    for (name, rotation, _deviation), permutation in zip(operations, permutations, strict=True):
        if np.linalg.det(rotation) < 0 or tuple(permutation) == tuple(range(9)):
            continue
        rotated = np.empty_like(ts.reference_angstrom)
        rotated[permutation] = ts.reference_angstrom @ rotation.T
        if np.max(abs(rotated - ts.reference_angstrom)) > 1e-8:
            continue
        t = np.zeros((27, 27))
        for source, destination in enumerate(permutation):
            t[3 * destination:3 * destination + 3,
              3 * source:3 * source + 3] = rotation
        if np.dot(ts.vectors[:, 0], t @ ts.vectors[:, 0]) < -0.999999:
            return t, np.asarray(permutation), name
    raise ValueError("no proper TS operation exchanges the minima")


def main() -> None:
    ts = TSNormalModes.from_fchk(RESULTS / "transfer_ts.fchk")
    t, permutation, operation = symmetry_partner(ts)
    ts_freqs_i, ts_vectors_i, _ts_labels = in_plane_sonic(RESULTS / "transfer_ts.fchk")
    ts_freqs_c, ts_vectors_c, _ts_xyz = cartesian_in_plane(
        ts, read_gaussian_fchk(RESULTS / "transfer_ts.fchk")
    )
    if max(abs(ts_freqs_i - ts_freqs_c)) > 0.5:
        raise ValueError("TS in-plane SONIC and Cartesian frequencies disagree")
    if abs(float(ts.vectors[:, 0] @ ts_vectors_i[:, 0])) < 0.999999:
        raise ValueError("TS imaginary mode differs between SONIC and Cartesian")
    minimum = read_gaussian_fchk(RESULTS / "minimum.fchk")
    freqs_c, vectors_c, xyz_a = cartesian_in_plane(ts, minimum)
    freqs_i, vectors_i_local, labels = in_plane_sonic(RESULTS / "minimum.fchk")
    _xyz, rotation = ts.aligned(minimum.cartesian_coordinates_bohr * ANGSTROM_PER_BOHR)
    vectors_i = (vectors_i_local.reshape(9, 3, 15).transpose(0, 2, 1) @ rotation).transpose(0, 2, 1).reshape(27, 15)
    if max(abs(freqs_i - freqs_c)) > 0.5:
        raise ValueError(f"SONIC and Cartesian frequencies differ by {max(abs(freqs_i-freqs_c)):.3f} cm-1")
    # The partner geometry and Hessian follow from the TS symmetry operation;
    # their electronic energies and harmonic frequencies are exactly equal.
    xyz_b = (t @ xyz_a.reshape(-1)).reshape(9, 3)
    qa, qb = ts.project(xyz_a)[0], ts.project(xyz_b)[0]
    if abs(qa + qb) > 1e-8:
        raise ValueError("the minimum pair is not symmetric in Qim")
    normal_a = ts.project(xyz_a)
    normal_b = ts.project(xyz_b)
    even_displacement = .5 * (normal_a + normal_b)
    odd_displacement = .5 * (normal_b - normal_a)
    real_mode_parity = np.einsum("ij,ij->j", ts.vectors[:, 1:], t @ ts.vectors[:, 1:])
    if max(abs(abs(real_mode_parity) - 1)) > 1e-6:
        raise ValueError("TS real normal modes have mixed symmetry")
    if max(abs(normal_a + normal_b - 2 * even_displacement)) > 1e-10:
        raise ValueError("minimum pair decomposition failed")
    bath_entries = []
    for j in range(1, 21):
        bath_entries.append({
            "ts_mode": j + 1,
            "frequency_cm": float(FREQUENCY_FACTOR * np.sqrt(ts.force_eigenvalues[j])),
            "symmetry_parity": int(np.rint(real_mode_parity[j - 1])),
            "minimum_pair_even_coordinate": float(even_displacement[j]),
            "minimum_pair_odd_coordinate": float(odd_displacement[j]),
            "even_displacement_sq": float(even_displacement[j] ** 2),
            "esalc_i_in_plane_subspace_weight": float(
                np.linalg.norm(ts_vectors_i.T @ ts.vectors[:, j]) ** 2
            ),
        })
    bath_entries.sort(key=lambda row: row["even_displacement_sq"], reverse=True)
    total_even = float(np.sum(even_displacement[1:] ** 2))
    transfer = ts.vectors[:, 0]
    def analysis(vectors: np.ndarray) -> list[dict]:
        rows = []
        for j in range(15):
            left = vectors[:, j]
            right = t @ left
            odd = left - right
            norm = np.linalg.norm(odd)
            if norm < 1e-12:
                weight = 0.0
            else:
                weight = float((transfer @ (odd / norm)) ** 2)
            rows.append({"mode": j + 1, "frequency_cm": float(freqs_c[j]),
                         "left_overlap_sq": float((transfer @ left) ** 2),
                         "odd_pair_overlap_sq": weight,
                         "even_pair_overlap": float(transfer @ (left + right))})
        return sorted(rows, key=lambda row: row["odd_pair_overlap_sq"], reverse=True)
    cart_rows = analysis(vectors_c)
    internal_rows = analysis(vectors_i)
    def span_weight(rows: list[dict], vectors: np.ndarray, count: int) -> float:
        indices = [row["mode"] - 1 for row in rows[:count]]
        odd = np.column_stack([vectors[:, j] - t @ vectors[:, j] for j in indices])
        orthogonal, singular, _ = np.linalg.svd(odd, full_matrices=False)
        rank = int(np.sum(singular > 1e-10))
        return float(np.linalg.norm(orthogonal[:, :rank].T @ transfer) ** 2)
    result = {
        "description": "Two equivalent minima combined under the proper TS symmetry; in-plane harmonic subspaces only",
        "symmetry_operation": operation,
        "atom_permutation_zero_based": permutation.tolist(),
        "q_im_minimum_a": float(qa), "q_im_minimum_b": float(qb),
        "frequency_max_difference_cm": float(max(abs(freqs_i - freqs_c))),
        "ts_frequency_max_difference_cm": float(max(abs(ts_freqs_i - ts_freqs_c))),
        "ts_imaginary_mode_esalc_i_cartesian_overlap_sq": float(
            (ts.vectors[:, 0] @ ts_vectors_i[:, 0]) ** 2
        ),
        "ts_bath_even_displacement": {
            "definition": "average of C2-related minima in mass-weighted TS normal coordinates",
            "modes_by_displacement": bath_entries,
            "fraction_top_1": float(sum(row["even_displacement_sq"] for row in bath_entries[:1]) / total_even),
            "fraction_top_2": float(sum(row["even_displacement_sq"] for row in bath_entries[:2]) / total_even),
            "fraction_top_3": float(sum(row["even_displacement_sq"] for row in bath_entries[:3]) / total_even),
        },
        "cartesian": {"modes": cart_rows,
                      "odd_span_weight_top_2": span_weight(cart_rows, vectors_c, 2),
                      "odd_span_weight_top_3": span_weight(cart_rows, vectors_c, 3)},
        "esalc_i": {"modes": internal_rows,
                    "odd_span_weight_top_2": span_weight(internal_rows, vectors_i, 2),
                    "odd_span_weight_top_3": span_weight(internal_rows, vectors_i, 3)},
        "esalc_i_coordinate_labels": list(labels),
    }
    (RESULTS / "symmetric_internal_mode_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"operation": operation,
                      "Qim_left_right": [qa, qb],
                      "frequency_max_difference_cm": result["frequency_max_difference_cm"],
                      "ts_bath_even_top_3": bath_entries[:3],
                      "ts_bath_even_fraction_top_2": result["ts_bath_even_displacement"]["fraction_top_2"],
                      "cartesian_top_3": cart_rows[:3], "esalc_i_top_3": internal_rows[:3],
                      "cartesian_odd_span_weight_top_3": result["cartesian"]["odd_span_weight_top_3"],
                      "esalc_i_odd_span_weight_top_3": result["esalc_i"]["odd_span_weight_top_3"]}, indent=2))


if __name__ == "__main__":
    main()
