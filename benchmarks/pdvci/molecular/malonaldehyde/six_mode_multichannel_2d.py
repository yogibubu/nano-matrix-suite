"""Covariant two-dimensional transport of local out-of-plane VCI states.

The transfer and planar-mode coordinates remain explicit. Local contracted
channels at each sampled point are connected by kinetic matrix elements
multiplied by their independently evaluated modal overlaps. Second- and
fourth-order centered finite differences expose the outer-grid error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags, save_npz
from scipy.sparse.linalg import eigsh

from explicit_transverse_2d import HARTREE_TO_CM, KINETIC_CM
from six_mode_pair_vci import (
    C2_MODAL_SIGNS, WIDTHS, local_overlap_matrix, physical_modal_overlaps,
)


def kinetic_1d(count: int, spacing: float, order: int):
    scale = KINETIC_CM / spacing**2
    if order == 2:
        return diags((
            -scale * np.ones(count - 1),
            2 * scale * np.ones(count),
            -scale * np.ones(count - 1),
        ), (-1, 0, 1), format="csr")
    if order == 4:
        return diags((
            scale / 12 * np.ones(count - 2),
            -4 * scale / 3 * np.ones(count - 1),
            5 * scale / 2 * np.ones(count),
            -4 * scale / 3 * np.ones(count - 1),
            scale / 12 * np.ones(count - 2),
        ), (-2, -1, 0, 1, 2), format="csr")
    raise ValueError("kinetic order must be 2 or 4")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--kinetic-order", type=int, choices=(2, 4), default=4)
    parser.add_argument("--matrix-archive", type=Path,
                        help="Save the assembled finite Hamiltonian for PDVCI comparison")
    args = parser.parse_args()
    with np.load(args.archive) as data:
        q = data["q"]
        u = data["u"]
        electronic = data["electronic_hartree"]
        residual_zpe = data["residual_harmonic_zpe_cm"]
        modals = data["modal_coefficients"]
        coefficients = data["ci_coefficients"]
        levels = data["local_levels_cm"]
        states = data["occupations"]
        active_modes = data["active_ts_modes"]
        offsets = (data["mode_offsets"] if "mode_offsets" in data else
                   np.zeros(modals.shape[:3]))
        widths = (tuple(data["mode_halfwidths"]) if "mode_halfwidths" in data
                  else WIDTHS[:len(active_modes)])
        signs = (tuple(data["active_c2_characters"]) if
                 "active_c2_characters" in data else C2_MODAL_SIGNS)
    if not 1 <= args.channels <= coefficients.shape[-1]:
        raise ValueError("requested channels exceed the stored local space")
    if not np.allclose(np.diff(q), q[1] - q[0]) or not np.allclose(np.diff(u), u[1] - u[0]):
        raise ValueError("outer finite differences require regular acquisition grids")
    if len(signs) != len(active_modes) or len(widths) != len(active_modes):
        raise ValueError("archive lacks C2 characters or modal widths")

    # Interior Dirichlet points in both explicit mass-weighted coordinates.
    qpositive = len(q)
    qi_all = np.r_[np.arange(qpositive - 1, 0, -1), np.arange(qpositive)]
    negative = np.r_[np.ones(qpositive - 1, dtype=bool),
                     np.zeros(qpositive, dtype=bool)]
    qi_all = qi_all[1:-1]
    negative = negative[1:-1]
    uj_all = np.arange(1, len(u) - 1)
    nq, nu = len(qi_all), len(uj_all)
    kq = kinetic_1d(nq, q[1] - q[0], args.kinetic_order)
    ku = kinetic_1d(nu, u[1] - u[0], args.kinetic_order)
    modal_signs = signs
    count = args.channels
    site_count = nq * nu
    matrix_size = site_count * count

    def site(i: int, j: int) -> int:
        return i * nu + j

    def basis(i: int, j: int):
        source_i, source_j = int(qi_all[i]), int(uj_all[j])
        local = modals[source_i, source_j]
        origin = offsets[source_i, source_j]
        if negative[i]:
            local = np.stack([
                modal[::-1] if sign < 0 else modal
                for modal, sign in zip(local, modal_signs)
            ])
            origin = origin * np.asarray(modal_signs)
        return [local[k] for k in range(len(active_modes))], coefficients[
            source_i, source_j, :, :count], origin

    bases = [basis(i, j) for i in range(nq) for j in range(nu)]
    diagonal = np.empty((site_count, count))
    electronic_offset = float(electronic.min())
    for i in range(nq):
        for j in range(nu):
            source_i, source_j = int(qi_all[i]), int(uj_all[j])
            diagonal[site(i, j)] = (
                (electronic[source_i, source_j] - electronic_offset) * HARTREE_TO_CM
                + residual_zpe[source_i, source_j]
                + levels[source_i, source_j, :count]
                + kq[i, i] + ku[j, j]
            )
    rows, columns, values = [], [], []

    def append_block(a: int, b: int, block: np.ndarray) -> None:
        rr, cc = np.nonzero(block)
        rows.extend((a * count + rr).tolist())
        columns.extend((b * count + cc).tolist())
        values.extend(block[rr, cc].tolist())

    for point in range(site_count):
        append_block(point, point, np.diag(diagonal[point]))
    for i in range(nq):
        for j in range(nu):
            a = site(i, j)
            left_modals, left_ci, left_origin = bases[a]
            for step in (1, 2)[:args.kinetic_order // 2]:
                if i + step < nq:
                    b = site(i + step, j)
                    right_modals, right_ci, right_origin = bases[b]
                    overlap = local_overlap_matrix(
                        left_modals, right_modals, left_ci, right_ci, states,
                        physical_modal_overlaps(
                            left_modals, right_modals, left_origin,
                            right_origin, widths,
                        ),
                    )
                    block = float(kq[i, i + step]) * overlap
                    append_block(a, b, block)
                    append_block(b, a, block.T)
                if j + step < nu:
                    b = site(i, j + step)
                    right_modals, right_ci, right_origin = bases[b]
                    overlap = local_overlap_matrix(
                        left_modals, right_modals, left_ci, right_ci, states,
                        physical_modal_overlaps(
                            left_modals, right_modals, left_origin,
                            right_origin, widths,
                        ),
                    )
                    block = float(ku[j, j + step]) * overlap
                    append_block(a, b, block)
                    append_block(b, a, block.T)
    hamiltonian = coo_matrix(
        (values, (rows, columns)), shape=(matrix_size, matrix_size),
    ).tocsr()
    hamiltonian.sum_duplicates()
    symmetry_error = hamiltonian - hamiltonian.T
    if symmetry_error.nnz and np.max(abs(symmetry_error.data)) > 1e-9:
        raise ValueError("multichannel Hamiltonian is not symmetric")
    print(f"assembled {matrix_size} states, {hamiltonian.nnz} nonzero entries", flush=True)
    if args.matrix_archive is not None:
        args.matrix_archive.parent.mkdir(parents=True, exist_ok=True)
        save_npz(args.matrix_archive, hamiltonian)
        args.matrix_archive.with_suffix(".json").write_text(json.dumps({
            "source": str(args.archive),
            "kinetic_order": args.kinetic_order,
            "channels": count,
            "grid_shape": [nq, nu],
            "site_order": "(q index * number of u points + u index) * channels + channel",
        }, indent=2) + "\n")
    eigenvalues, eigenvectors = eigsh(
        hamiltonian, k=4, which="SA", tol=1e-9,
    )
    order = np.argsort(eigenvalues)
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]

    center_i = nq // 2
    parity_at_origin = []
    for j in range(nu):
        source_j = int(uj_all[j])
        local = modals[0, source_j]
        reflected = [modal[::-1] if sign < 0 else modal
                     for modal, sign in zip(local, modal_signs)]
        parity_at_origin.append(local_overlap_matrix(
            [local[k] for k in range(len(active_modes))], reflected,
            coefficients[0, source_j, :, :count],
            coefficients[0, source_j, :, :count], states,
            physical_modal_overlaps(
                [local[k] for k in range(len(active_modes))], reflected,
                offsets[0, source_j],
                offsets[0, source_j] * np.asarray(modal_signs), widths,
            ),
        ))
    parity = []
    for root in range(2):
        amplitudes = eigenvectors[:, root].reshape(nq, nu, count)
        expectation = sum(
            2 * float(np.sum(amplitudes[i] * amplitudes[-1 - i]))
            for i in range(center_i)
        )
        expectation += sum(
            float(amplitudes[center_i, j] @ parity_at_origin[j]
                  @ amplitudes[center_i, j]) for j in range(nu)
        )
        parity.append(expectation)
    edge_population = float(np.sum(eigenvectors.reshape(nq, nu, count, 4)
                                   [[0, -1], :, :, 0]**2)
                            + np.sum(eigenvectors.reshape(nq, nu, count, 4)
                                     [:, [0, -1], :, 0]**2))
    result = {
        "method": "two-dimensional multichannel transport of local six-mode pair VCI states",
        "archive": str(args.archive),
        "kinetic_order": args.kinetic_order,
        "channels": count,
        "explicit_grid_shape": [nq, nu],
        "hamiltonian_dimension": matrix_size,
        "hamiltonian_nonzeros": int(hamiltonian.nnz),
        "levels_cm": eigenvalues.tolist(),
        "splitting_cm": float(eigenvalues[1] - eigenvalues[0]),
        "parity_expectations": parity,
        "ground_near_boundary_population": edge_population,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("splitting", result["splitting_cm"], "parity", parity, flush=True)


if __name__ == "__main__":
    main()
