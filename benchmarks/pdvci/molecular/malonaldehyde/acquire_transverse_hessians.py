"""Acquire Cartesian Hessians along the symmetric constrained-Qim path on Oracle.

At each point the 20 real saddle modes have already been relaxed. The raw
Cartesian Hessian is rotated into the frozen saddle frame and projected onto
its mass-weighted real-mode basis. No Gaussian normal-mode reorientation or
rotational projection is used at these nonstationary constrained points.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
from pathlib import Path

import numpy as np

from matrix_gaussian.fchk import lower_to_symmetric, read_gaussian_fchk

from run_qim_ts_oracle import ATOMS, FORMCHK, GDV, HERE, RESULTS, _rotation_to_input
from ts_normal_modes import ANGSTROM_PER_BOHR, TSNormalModes


FREQUENCY_FACTOR = 5140.487143715055
ROUTE = "#p B3LYP/6-31+G(d) EmpiricalDispersion=GD3BJ Freq Int=UltraFine SCF=XQC Output=Pickett"
ACTIVE_TS_MODES = (4, 6)  # zero-based: 595.85 and 939.89 cm-1


def projected_hessian(basis: TSNormalModes, fchk: Path, requested_xyz: np.ndarray) -> np.ndarray:
    data = read_gaussian_fchk(fchk)
    xyz_returned = data.cartesian_coordinates_bohr * ANGSTROM_PER_BOHR
    rotation, rmsd = _rotation_to_input(xyz_returned, requested_xyz, basis.masses_amu)
    if rmsd > 2e-5:
        raise ValueError(f"Gaussian changed the constrained geometry: {rmsd:.3g} Angstrom")
    hessian = lower_to_symmetric(data.cartesian_hessian_lower).reshape(9, 3, 9, 3)
    hessian = np.einsum("ai,bj,paqb->piqj", rotation, rotation, hessian).reshape(27, 27)
    hessian = .5 * (hessian + hessian.T)
    inverse_sqrt_mass = 1.0 / np.sqrt(np.repeat(basis.masses_amu, 3))
    mass_hessian = hessian * inverse_sqrt_mass[:, None] * inverse_sqrt_mass[None, :]
    return basis.vectors[:, 1:].T @ mass_hessian @ basis.vectors[:, 1:]


def channel_data(bath_hessian: np.ndarray, active: tuple[int, ...], *,
                 require_active_stability: bool = True) -> dict:
    """Harmonic bath data after relaxing the inactive coordinates at fixed active Q."""
    active_bath = tuple(i - 1 for i in active)
    inactive = tuple(i for i in range(20) if i not in active_bath)
    haa = bath_hessian[np.ix_(active_bath, active_bath)]
    har = bath_hessian[np.ix_(active_bath, inactive)]
    hrr = bath_hessian[np.ix_(inactive, inactive)]
    eig_rr = np.linalg.eigvalsh(hrr)
    if eig_rr[0] <= 0:
        raise ValueError("inactive harmonic bath is not locally stable")
    effective = haa - har @ np.linalg.solve(hrr, har.T)
    effective = .5 * (effective + effective.T)
    if require_active_stability and np.linalg.eigvalsh(effective)[0] <= 0:
        raise ValueError("relaxed active transverse curvature is nonpositive")
    return {
        "active_ts_mode_indices_zero_based": list(active),
        "active_relaxed_hessian_hartree_per_bohr2_amu": effective.tolist(),
        "inactive_harmonic_zpe_cm": float(.5 * FREQUENCY_FACTOR * np.sqrt(eig_rr).sum()),
        "inactive_frequency_cm": (FREQUENCY_FACTOR * np.sqrt(eig_rr)).tolist(),
    }


def acquire(q: float, t: float = 0.) -> dict:
    if "oracle" not in socket.gethostname().lower():
        raise RuntimeError("Cartesian Hessians must be calculated on Oracle")
    if q < 0:
        raise ValueError("negative-Qim Hessians are obtained by exact C2 symmetry")
    basis = TSNormalModes.from_fchk(RESULTS / "transfer_ts.fchk")
    point_dir = (HERE / f"Q{q:.5f}" if t == 0. else
                 HERE / f"S_q{q:.5f}_t{t:+.5f}")
    record = json.loads((point_dir / "optimized.json").read_text())
    xyz = np.asarray(record["xyz_angstrom"], dtype=float)
    if abs(float(record["q_im_sqrt_amu_angstrom"]) - q) > 1e-8:
        raise ValueError("requested Qim and optimized point differ")
    fchk = point_dir / "transverse.fchk"
    if q == 0.0 and t == 0.:
        fchk = RESULTS / "transfer_ts.fchk"
    elif not fchk.exists():
        checkpoint = point_dir / "wavefunction.chk"
        route = ROUTE + (" Guess=Read" if checkpoint.exists() else "")
        lines = ["%chk=wavefunction.chk", "%nprocshared=4", "%mem=8GB", route,
                 "", f"Transverse Hessian at Qim={q:.8f}, t={t:.8f}", "", "0 1"]
        lines.extend(f"{atom} {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}"
                     for atom, r in zip(ATOMS, xyz, strict=True))
        input_path = point_dir / "transverse.gjf"
        input_path.write_text("\n".join((*lines, "", "")))
        with (point_dir / "transverse.stdout").open("w") as output:
            subprocess.run((GDV, input_path.name), cwd=point_dir, stdout=output,
                           stderr=subprocess.STDOUT, timeout=3600, check=True)
        log = point_dir / "transverse.log"
        if not log.exists() or "Normal termination of Gaussian" not in log.read_text(errors="replace"):
            raise RuntimeError(f"Gaussian Hessian job failed at Qim={q:.3f}")
        subprocess.run((FORMCHK, checkpoint.name, fchk.name), cwd=point_dir,
                       stdout=subprocess.DEVNULL, timeout=120, check=True)
    bath = projected_hessian(basis, fchk, xyz)
    bath = .5 * (bath + bath.T)
    eig = np.linalg.eigvalsh(bath)
    if t == 0. and eig[0] <= 0:
        raise ValueError(f"transverse bath unstable at Qim={q:.3f}: {eig[0]:.6g}")
    result = {
        "q_im_sqrt_amu_angstrom": q,
        "transverse_offset_sqrt_amu_angstrom": t,
        "source_fchk": str(fchk),
        "full_bath_hessian_hartree_per_bohr2_amu": bath.tolist(),
        "full_bath_smallest_eigenvalue": float(eig[0]),
        "full_bath_harmonic_zpe_cm": (float(.5 * FREQUENCY_FACTOR * np.sqrt(eig).sum())
                                      if eig[0] > 0 else None),
        "full_bath_frequency_cm": (FREQUENCY_FACTOR * np.sign(eig)
                                   * np.sqrt(abs(eig))).tolist(),
        "one_explicit_transverse": channel_data(
            bath, (ACTIVE_TS_MODES[0],), require_active_stability=t == 0.),
        "two_explicit_transverse": channel_data(
            bath, ACTIVE_TS_MODES, require_active_stability=t == 0.),
    }
    (point_dir / "transverse_projected.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("q", type=float)
    parser.add_argument("--t", type=float, default=0.)
    args = parser.parse_args()
    result = acquire(args.q, args.t)
    print(json.dumps({k: v for k, v in result.items() if k not in {
        "full_bath_hessian_hartree_per_bohr2_amu", "full_bath_frequency_cm",
    }}, indent=2))


if __name__ == "__main__":
    main()
