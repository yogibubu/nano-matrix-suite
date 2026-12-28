"""Reuse a qualified native four-root TDA solution in an identical MO basis."""

from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import pyscf
from indole_eri_cache import fingerprint


def validate(td):
    if not np.all(td.converged):
        raise RuntimeError("Native TDA roots are not all converged")
    x = np.asarray([a.ravel() for a, _ in td.xy])
    if any(np.max(np.abs(b)) > 1e-14 for _, b in td.xy):
        raise RuntimeError("Only TDA amplitudes may enter this cache")
    vind, _ = td.gen_vind()
    residuals = np.linalg.norm(vind(x) - np.asarray(td.e)[:, None] * x, axis=1)
    if np.max(residuals) > td.conv_tol:
        raise RuntimeError(f"TDA residual exceeds the unchanged tolerance: {residuals}")
    if np.max(np.abs(2 * np.sum(x * x, axis=1) - 1)) > 1e-10:
        raise RuntimeError("TDA amplitude normalization failed")
    return residuals.tolist()


def canonicalize_scf(mf, root):
    """Use one completed native SCF gauge at an identical electronic point."""
    settings = dict(
        geometry_basis=fingerprint(mf.mol),
        xc=mf.xc,
        charge=mf.mol.charge,
        spin=mf.mol.spin,
        grid_level=mf.grids.level,
        SCF_tolerance=mf.conv_tol,
        SCF_max_cycle=mf.max_cycle,
        pyscf=pyscf.__version__,
    )
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    folder = Path(root) / ("SCF_" + key)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "completed_scf.npz"
    with (folder / "solution.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not mf.converged:
            raise RuntimeError("Only a completed native SCF may be shared")
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if abs(float(data["energy"]) - mf.e_tot) > 1e-8:
                    raise RuntimeError("Independent SCF energies disagree")
                mf.e_tot = float(data["energy"])
                mf.mo_coeff = data["coefficients"].copy()
                mf.mo_energy = data["orbital_energies"].copy()
                mf.mo_occ = data["occupations"].copy()
        else:
            tmp = folder / "completed_scf.building.npz"
            np.savez(
                tmp,
                energy=mf.e_tot,
                coefficients=mf.mo_coeff,
                orbital_energies=mf.mo_energy,
                occupations=mf.mo_occ,
            )
            tmp.replace(path)
            (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    return mf


def solve(td, root, x0=None):
    """The key includes MO signs, occupations, settings and library version."""
    mf = td._scf
    settings = dict(
        geometry_basis=fingerprint(mf.mol),
        xc=mf.xc,
        grid_level=mf.grids.level,
        SCF_tolerance=mf.conv_tol,
        TDA_tolerance=td.conv_tol,
        TDA_max_cycle=td.max_cycle,
        roots=td.nstates,
        singlet=td.singlet,
        pyscf=pyscf.__version__,
    )
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for value in [mf.mo_coeff, mf.mo_energy, mf.mo_occ]:
        digest.update(np.asarray(value, dtype="<f8").tobytes())
    folder = Path(root) / digest.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "tda.npz"
    with (folder / "solution.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                td.e = data["energies"].copy()
                td.xy = [(x.copy(), 0) for x in data["X"]]
                td.converged = data["converged"].copy()
            residuals = validate(td)
            reused = True
        else:
            td.kernel(x0=x0)
            residuals = validate(td)
            temporary = folder / "tda.building.npz"
            np.savez(
                temporary,
                energies=td.e,
                X=np.asarray([x for x, _ in td.xy]),
                converged=td.converged,
            )
            temporary.replace(path)
            (folder / "qualification.json").write_text(
                json.dumps(dict(settings=settings, residuals=residuals, status="PASS"), indent=2)
                + "\n"
            )
            reused = False
    print(
        "SHARED_TDA",
        json.dumps(dict(path=str(path), reused=reused, residuals=residuals)),
        flush=True,
    )
    return td
