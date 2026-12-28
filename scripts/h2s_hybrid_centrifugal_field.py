"""Build the common-frame CCSD(T)/revDSD composite field for H2S on Oracle."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from itertools import permutations, product
from math import factorial, prod
import os
from pathlib import Path
import shutil
import socket
import subprocess

import numpy as np
from scipy.linalg import qr

from matrix_cfour.parsers import parse_cfour_fcmfinal, parse_cfour_grd_point, write_cfour_point_input
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_rovib.conversions import conversion_factor
from matrix_rovib.vibin import modes_from_hessian
from matrix_trinity.reference_consistent_composite import (
    FULL_HESSIAN_PROTOCOL_ID, FULL_HESSIAN_REQUEST_SCHEMA,
    assemble_reference_consistent_field_full_hessian, tensor_fingerprint,
)
from h2s_sextic_field import ATOMS, MASSES, PAIRS, acquire_point, design, hessian_rows


def tangent(geometry, hessian):
    omega, modes = modes_from_hessian(
        MASSES, hessian[np.tril_indices(9)], geometry * BOHR_TO_ANGSTROM,
    )
    scale = np.sqrt(1 / (conversion_factor("FACTG") * omega)) / BOHR_TO_ANGSTROM
    cartesian = (modes * scale[:, None, None] / np.sqrt(MASSES)[None, :, None]).reshape(3, 9).T
    return omega, modes, cartesian


def value_design(points, powers):
    return np.array([[prod(q**np.asarray(p)) / prod(map(factorial, p)) for p in powers] for q in points])


def cc_energy(root, name, geometry, basis, executable):
    work = root / name
    work.mkdir(exist_ok=True)
    log = work / "point.out"
    if log.exists():
        report = log.read_text(errors="replace")
        if "The final electronic energy is" in report:
            return float(report.rsplit("The final electronic energy is", 1)[1].split()[0])
    source = work / "ZMAT"
    write_cfour_point_input(source, ATOMS, geometry*BOHR_TO_ANGSTROM, method="CCSD(T)",
                            basis="CCDQ", special_basis=True, route="FROZEN_CORE=ON SCF_CONV=10 CC_CONV=10")
    source.write_text(source.read_text().replace("DERIV_LEVEL=FIRST\n", ""))
    shutil.copyfile(basis, work / "GENBAS")
    env = dict(os.environ, PATH=f"{executable.parent}:{os.environ['PATH']}",
               OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4")
    with log.open("w") as sink:
        subprocess.run([executable], cwd=work, env=env, stdout=sink, stderr=subprocess.STDOUT, check=True)
    report = log.read_text(errors="replace")
    if "The final electronic energy is" not in report:
        raise RuntimeError(f"CC point failed: {name}")
    return float(report.rsplit("The final electronic energy is", 1)[1].split()[0])


def exchange_axis(geometry, modes):
    axis = geometry[1] - geometry[2]
    axis = axis / np.linalg.norm(axis)
    reflect = np.eye(3)-2*np.outer(axis, axis)
    parity = np.einsum("ijk,ijk->i", modes, modes[:, [0, 2, 1]] @ reflect)
    if not np.allclose(abs(parity), 1., atol=1e-7) or np.count_nonzero(parity<0) != 1:
        raise ValueError("the reference must have the exchange symmetry of H2S")
    return int(np.argmin(parity))


def frame_rotation(source, target):
    """Align the final CFOUR frame by its two bonds and their normal."""
    def axes(coords):
        r, s = coords[1:] - coords[0]
        x = (r-s) / np.linalg.norm(r-s)
        y = (r+s) / np.linalg.norm(r+s)
        return np.stack([x, y, np.cross(x, y)])
    rotation = axes(source).T @ axes(target)
    moved = (source-source[0]) @ rotation
    # Older electronic-structure builds use slightly different Angstrom/bohr
    # conversions. Record the actual residual instead of treating it as zero.
    residual = float(np.max(abs(moved - (target-target[0]))))
    if residual > 1e-6:
        raise ValueError("cycle changed the common CC/DFT reference geometry")
    return rotation, residual


def pack(field, powers, values):
    for power, value in zip(powers, values, strict=True):
        degree = sum(power)
        indices = tuple(i for i, n in enumerate(power) for _ in range(n))
        for key in set(permutations(indices)):
            field[degree][key] = value


def main():
    from matrix_core.protocol_library import load_keymaker_protocol_library

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("cc_executable", type=Path)
    parser.add_argument("dft_basis", type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise SystemExit("Oracle is required for this benchmark")
    root = args.run_root.resolve()
    work = root / "hybrid_cc_dft"
    reference = work / "cc_reference"
    previous_hessian = parse_cfour_fcmfinal(root / "ccsd_t_harmonic/FCMFINAL")
    geometry = np.load(work / "proposed_reference_bohr.npy")
    provisional_w, provisional_modes, frozen = tangent(geometry, previous_hessian)
    odd = exchange_axis(geometry, provisional_modes)
    powers = np.array([p for p in product(range(7), repeat=3) if 3 <= sum(p) <= 6 and not p[odd] % 2])
    lower = powers.sum(axis=1) <= 4
    higher = ~lower
    grid = np.array([p for p in product(range(-2, 3), repeat=3)
                     if 0 < sum(map(abs, p)) <= 2 and p[odd] >= 0])
    dft_matrix = design(grid, powers)
    dft_norm = np.linalg.norm(dft_matrix, axis=0)
    if np.linalg.matrix_rank(dft_matrix / dft_norm) != len(powers):
        raise ValueError("the DFT displacement design lacks mixed sextic coverage")
    candidates = np.array([p for p in product(range(-2, 3), repeat=3)
                          if 0 < sum(map(abs, p)) <= 4 and p[odd] >= 0])
    cc_matrix = value_design(candidates, powers[lower])
    _, _, indices = qr((cc_matrix / np.linalg.norm(cc_matrix, axis=0)).T, pivoting=True)
    cc_grid = candidates[indices[:22]]
    design_cc = value_design(cc_grid, powers[lower])
    cc_norm = np.linalg.norm(design_cc, axis=0)
    if np.linalg.matrix_rank(design_cc / cc_norm) != np.count_nonzero(lower):
        raise ValueError("the coupled-cluster displacement design lacks mixed quartic coverage")
    radii = (.20, .32)
    print(f"Fixed common-reference acquisition: {2*len(grid)+1} DFT Hessians, "
          f"{2*len(cc_grid)+1} CC energies, one CC analytic Hessian", flush=True)

    def displace(q):
        return geometry + (frozen @ q).reshape(3, 3)

    dft_root = work / "dft"
    cc_root = work / "cc"
    for folder in (dft_root, cc_root):
        folder.mkdir(exist_ok=True)
    dft_basis = args.dft_basis.read_text()
    cc_basis = reference / "GENBAS"

    def dft(name, q):
        xyz = displace(q)
        fchk = acquire_point(dft_root, name, xyz, dft_basis, os.environ["ORACLE_GAUSSIAN_EXE"], "formchk")
        return hessian_rows(fchk, xyz, frozen)

    def cc(name, q):
        return cc_energy(cc_root, name, displace(q), cc_basis, args.cc_executable.resolve())

    with ThreadPoolExecutor(max_workers=8) as dft_pool, ThreadPoolExecutor(max_workers=10) as cc_pool:
        dft_ref = dft_pool.submit(dft, "center", np.zeros(3))
        cc_ref = cc_pool.submit(cc, "center", np.zeros(3))
        dft_groups = [[dft_pool.submit(dft, f"radius_{j}_{i:02d}", radius*p)
                       for i, p in enumerate(grid)] for j, radius in enumerate(radii)]
        cc_groups = [[cc_pool.submit(cc, f"radius_{j}_{i:02d}", radius*p)
                      for i, p in enumerate(cc_grid)] for j, radius in enumerate(radii)]
        dft_zero, cc_zero = dft_ref.result(), cc_ref.result()
        dft_values = [np.asarray([job.result() for job in group]) for group in dft_groups]
        cc_values = [np.asarray([job.result() for job in group]) for group in cc_groups]

    # The analytic reference must have completed before evaluating the field.
    if not (reference / "FCMFINAL").is_file():
        print("Displaced points completed. Re-run after the analytic CC Hessian finishes.", flush=True)
        return
    _, actual, _, actual_gradient = parse_cfour_grd_point(reference / "GRD")
    rotation, reference_mismatch = frame_rotation(actual, geometry)
    if np.max(abs(actual_gradient)) > 2e-6:
        raise ValueError("the common reference is not stationary at the coupled-cluster level")
    basis_rotation = np.kron(np.eye(3), rotation)
    hcc = basis_rotation.T @ parse_cfour_fcmfinal(reference / "FCMFINAL") @ basis_rotation
    gh = (actual_gradient @ rotation).ravel()
    new_w, new_modes, final_tangent = tangent(geometry, hcc)
    map_q, *_ = np.linalg.lstsq(frozen, final_tangent, rcond=None)
    if np.max(abs(frozen @ map_q - final_tangent)) > 1e-9:
        raise ValueError("the provisional and final normal modes do not share the same Eckart tangent")
    cm = conversion_factor("FAC0AU")
    cc_grad = cm * (frozen.T @ gh)
    cc_second = cm * (frozen.T @ hcc @ frozen)
    dft_center = read_gaussian_fchk(dft_root / "center/point.fchk")
    dft_grad = cm * (frozen.T @ dft_center.cartesian_gradient_hartree_per_bohr.ravel())
    dft_second = np.zeros((3, 3))
    for (i, j), value in zip(PAIRS, dft_zero, strict=True):
        dft_second[i, j] = dft_second[j, i] = value
    fields = []
    residuals = []
    for radius, dh, ce in zip(radii, dft_values, cc_values, strict=True):
        derivative = np.linalg.lstsq(dft_matrix/dft_norm, (dh-dft_zero).ravel(), rcond=1e-10)[0] / dft_norm
        derivative /= radius**(powers.sum(axis=1)-2)
        points = radius*cc_grid
        positive = cm*(ce-cc_zero) - points@cc_grad - .5*np.einsum("ni,ij,nj->n", points, cc_second, points)
        positive -= value_design(points, powers[higher]) @ derivative[higher]
        scaled = np.linalg.lstsq(design_cc/cc_norm, positive, rcond=1e-10)[0] / cc_norm
        residuals.append(float(np.sqrt(np.mean((design_cc@scaled-positive)**2))))
        cc_lower = scaled / radius**powers[lower].sum(axis=1)
        jet = [np.zeros((3,)*d) for d in range(7)]
        pack(jet, powers, derivative)
        jet[1], jet[2] = dft_grad, dft_second
        reference_identity = {
            "geometry_sha256": tensor_fingerprint((geometry,)),
            "coordinate_sha256": tensor_fingerprint((frozen,)),
            "masses_sha256": tensor_fingerprint((MASSES,)),
            "atom_order": list(ATOMS), "isotopologue": "H2(32)S",
            "method": "CCSD(T)", "basis": "cc-pV(Q+d)Z", "triples_scaling": "1",
            "normalization": "dimensionless_q_G0_diagonal_omega_ref_cm",
        }
        library = load_keymaker_protocol_library()
        request = {
            "schema": FULL_HESSIAN_REQUEST_SCHEMA,
            "protocol_sha256": library.resolve(FULL_HESSIAN_PROTOCOL_ID).sha256,
            "parent_tensor_sha256": tensor_fingerprint(jet[:5]),
            "update_id": f"h2s-shared-cc-reference-{radius}", "applied_update_ids": [],
            "reference": reference_identity, "experimental_data_used": False,
            "reference_policy": "retain_origin_and_all_linear_forces",
            "acquired_jet": {
                "geometry_sha256": reference_identity["geometry_sha256"],
                "coordinate_sha256": reference_identity["coordinate_sha256"],
                "gradient_cm": cc_grad, "hessian_cm": cc_second,
                "coverage": "complete_analytic_gradient_and_hessian",
                "electronic_evidence_sha256": tensor_fingerprint((gh, hcc)),
                "derivative_estimation": "analytic Cartesian CCSD(T), projected to the common frame",
            },
        }
        jet[:5], receipt = assemble_reference_consistent_field_full_hessian(request, jet[:5])
        pack(jet, powers[lower], cc_lower)
        receipt["hybrid_tensor_sha256"] = tensor_fingerprint(jet)
        (work / f"composite_{radius}.json").write_text(json.dumps(receipt, indent=2)+"\n")
        contractions = []
        for order in range(3, 7):
            indices = "abcdef"[:order]
            targets = "uvwxyz"[:order]
            arguments = [jet[order], *([map_q]*order)]
            contractions.append(np.einsum(indices+","+
                ",".join(a+b for a,b in zip(indices, targets, strict=True))+"->"+targets,
                *arguments, optimize=True))
        values = [contractions[sum(power)-3][tuple(i for i,n in enumerate(power) for _ in range(n))]
                  for power in powers]
        fields.append(values)

    np.savez_compressed(work/"hybrid_field.npz", powers=powers, derivatives_cm=fields,
                        frequencies_cm=new_w, tangent_bohr=final_tangent, modes_mw=new_modes,
                        geometry_bohr=geometry, masses_amu=MASSES, scales=radii)
    summary = dict(frequencies_cm=new_w.tolist(), cc_fit_residuals_cm=residuals,
                   gradient_max_Eh_bohr=float(np.max(abs(actual_gradient))),
                   reference_geometry_mismatch_bohr=reference_mismatch,
                   between_radius_norm_differences={
                       str(n): float(np.linalg.norm((np.asarray(fields)[1]-fields[0])[powers.sum(axis=1)==n])
                                     / np.linalg.norm(np.asarray(fields)[0, powers.sum(axis=1)==n]))
                       for n in range(3, 7)
                   })
    (work / "hybrid_field_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
