"""Acquire and fit a complete symmetry-adapted H2S sextic field on Oracle."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement, product
import json
from math import factorial, prod
import os
from pathlib import Path
import socket
import subprocess

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_rovib.conversions import conversion_factor
from matrix_rovib.vibin import modes_from_hessian

ATOMS = ("S", "H", "H")
MASSES = np.array([31.9720711744, 1.00782503223, 1.00782503223])
STEPS = (.20, .32)
PAIRS = tuple(combinations_with_replacement(range(3), 2))
METHOD = "revDSDPBEP86D3 Gen Int=SuperFineGrid SCF=(Conver=10) NoSymm Freq"


def design(points, powers):
    rows = []
    for q in points:
        for i, j in PAIRS:
            row = []
            for power in powers:
                exponents = power.copy()
                exponents[i] -= 1
                exponents[j] -= 1
                row.append(0. if min(exponents) < 0 else
                           prod(q[k]**n / factorial(n) for k, n in enumerate(exponents)))
            rows.append(row)
    return np.asarray(rows)


def hessian_rows(path, expected, tangent):
    observation = read_gaussian_fchk(path)
    if np.max(abs(observation.cartesian_coordinates_bohr - expected)) > 3e-7:
        raise ValueError(f"checkpoint geometry or frame changed for {path}")
    cartesian = observation.to_hessian_input().cartesian_hessian
    normal = conversion_factor("FAC0AU") * (tangent.T @ cartesian @ tangent)
    return np.array([normal[i, j] for i, j in PAIRS])


def acquire_point(root, name, xyz, basis, gaussian, formchk):
    work = root / name
    work.mkdir(exist_ok=True)
    log = work / "point.log"
    fchk = work / "point.fchk"
    if fchk.is_file() and "Normal termination" in log.read_text(errors="replace"):
        return fchk
    geometry = "\n".join(atom + " " + " ".join(f"{v:.12f}" for v in row)
                         for atom, row in zip(ATOMS, xyz * BOHR_TO_ANGSTROM, strict=True))
    (work / "point.gjf").write_text(
        f"%chk=point.chk\n%nprocshared=4\n%mem=8GB\n#p {METHOD}\n\n"
        f"H2S anharmonic force field {name}\n\n0 1\n{geometry}\n\n{basis}\n\n"
    )
    with (work / "point.gjf").open() as source, log.open("w") as sink:
        subprocess.run([gaussian], cwd=work, stdin=source, stdout=sink, stderr=subprocess.STDOUT, check=True)
    if "Normal termination" not in log.read_text(errors="replace"):
        raise RuntimeError(f"frequency calculation failed for {name}")
    subprocess.run([formchk, "point.chk", "point.fchk"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return fchk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("basis", type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise SystemExit("Oracle is required for this campaign")
    root = args.campaign.resolve()
    gaussian = os.environ["ORACLE_GAUSSIAN_EXE"]
    formchk = "formchk"
    center_path = root / "opt_freq.fchk"
    if not center_path.exists():
        subprocess.run([formchk, "opt_freq.chk", "opt_freq.fchk"], cwd=root, check=True)
    center = read_gaussian_fchk(center_path)
    xyz = center.cartesian_coordinates_bohr
    if np.max(abs(center.cartesian_gradient_hartree_per_bohr)) > 2e-6:
        raise ValueError("the electronic reference is not stationary")
    omega, modes = modes_from_hessian(MASSES, center.cartesian_hessian_lower, xyz * BOHR_TO_ANGSTROM)
    tangent = (modes / np.sqrt(MASSES)[None, :, None] *
               np.sqrt(1 / (conversion_factor("FACTG") * omega))[:, None, None] /
               BOHR_TO_ANGSTROM).reshape(3, 9).T
    exchange = xyz[1] - xyz[2]
    exchange /= np.linalg.norm(exchange)
    reflection = np.eye(3) - 2 * np.outer(exchange, exchange)
    characters = np.einsum("ijk,ijk->i", modes, modes[:, [0, 2, 1]] @ reflection)
    if not np.allclose(abs(characters), 1., atol=1e-7) or np.count_nonzero(characters < 0) != 1:
        raise ValueError("could not establish the symmetric stretching and bending frame")
    odd = int(np.argmin(characters))
    powers = np.array([p for p in product(range(7), repeat=3) if 3 <= sum(p) <= 6 and p[odd] % 2 == 0])
    lattice = np.array([p for p in product(range(-2, 3), repeat=3)
                        if 0 < sum(map(abs, p)) <= 2 and p[odd] >= 0])
    grid_design = design(lattice, powers)
    norms = np.linalg.norm(grid_design, axis=0)
    singular = np.linalg.svd(grid_design / norms, compute_uv=False)
    if singular[-1] <= singular[0] * 1e-10:
        raise ValueError("mixed Hessian sampling cannot determine the complete sextic field")
    heldout = np.array([[.16, -.12, .11], [-.17, -.08, .13], [.11, .20, -.14], [-.19, .10, .18]])
    groups = [step*lattice for step in STEPS] + [heldout]
    points = [(f"set_{g}_{i:02d}", q) for g, group in enumerate(groups) for i, q in enumerate(group)]
    prepared = [(name, xyz + (tangent @ q).reshape(3, 3)) for name, q in points]
    basis = args.basis.read_text()
    center_rows = hessian_rows(center_path, xyz, tangent)
    with ThreadPoolExecutor(max_workers=8) as executor:
        acquired = tuple(executor.map(
            lambda p: acquire_point(root, *p, basis, gaussian, formchk), prepared))
    observed = np.array([hessian_rows(path, x, tangent) - center_rows
                        for path, (_, x) in zip(acquired, prepared, strict=True)])
    split = len(lattice)
    fields = []
    for g, step in enumerate(STEPS):
        y = observed[g*split:(g+1)*split].ravel()
        scaled = np.linalg.lstsq(grid_design / norms, y, rcond=1e-10)[0] / norms
        fields.append(scaled / (step**(powers.sum(axis=1)-2)))
    fields = np.array(fields)
    prediction = np.array([design(heldout, powers) @ field for field in fields])
    errors = prediction - observed[2*split:].ravel()
    if not np.all(np.isfinite(fields)):
        raise ValueError("non-finite fitted force constants")
    np.savez_compressed(root / "sextic_field.npz", powers=powers, derivatives_cm=fields,
                        frequencies_cm=omega, tangent_bohr=tangent, modes_mw=modes,
                        geometry_bohr=xyz, masses_amu=MASSES,
                        cartesian_hessian_lower=center.cartesian_hessian_lower, scales=STEPS)
    summary = {
        "host": socket.getfqdn(), "reference_gradient_max_Eh_bohr": float(np.max(abs(center.cartesian_gradient_hartree_per_bohr))),
        "harmonic_cm": omega.tolist(), "fitted_points_per_radius": split, "heldout_points": len(heldout),
        "unknowns_by_degree": {str(n): int(np.count_nonzero(powers.sum(axis=1) == n)) for n in range(3, 7)},
        "scaled_design_condition": float(singular[0] / singular[-1]),
        "heldout_rms_cm": np.sqrt(np.mean(errors**2, axis=1)).tolist(),
        "max_between_radius_difference_cm_by_degree": {
            str(n): float(np.max(abs(fields[1]-fields[0])[powers.sum(axis=1) == n])) for n in range(3, 7)
        },
    }
    (root / "sextic_field_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
