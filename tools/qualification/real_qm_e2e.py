#!/usr/bin/env python3
"""Run the available real QM smoke path for glycine and report unavailable engines."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from matrix_core import atomic_json_write


ROOT = Path(__file__).resolve().parents[2]
GLYCINE = ROOT / "data/lcb26/geometries/PCS2/glycine_Ip.xyz"
BACKENDS = ("GDV", "ORCA", "XTB", "Molpro", "MRCC", "PySCF", "eT")


def _repository_commit() -> str:
    completed = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _provenance() -> dict[str, str]:
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repository_commit": _repository_commit(),
        "source_sha256": hashlib.sha256(GLYCINE.read_bytes()).hexdigest(),
    }


def _xyz_geometry(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line for line in lines[2:] if line.strip()]


def _run_xtb(work: Path) -> dict[str, Any]:
    executable = shutil.which("xtb")
    if not executable:
        return {"status": "unavailable", "reason": "xtb not found on PATH"}
    source = work / "glycine.xyz"
    source.write_text(GLYCINE.read_text(encoding="utf-8"), encoding="utf-8")
    completed = subprocess.run(
        [executable, source.name, "--opt", "tight", "--hess"],
        cwd=work, capture_output=True, text=True, check=False, timeout=300,
    )
    output = completed.stdout + completed.stderr
    success = completed.returncode == 0 and "ANC optimizer" in output
    return {
        "status": "completed" if success else "failed",
        "executable": executable,
        "returncode": completed.returncode,
        "optimization": success,
        "hessian": (work / "hessian").is_file(),
        "geometry": (work / "xtbopt.xyz").is_file(),
        "tail": output[-1200:],
    }


def _run_gdv(work: Path) -> dict[str, Any]:
    executable = shutil.which("matrix-gdv") or shutil.which("gdv")
    if not executable:
        return {"status": "unavailable", "reason": "matrix-gdv/gdv not found on PATH"}
    gjf = work / "gauin.gjf"
    route = "#p B3LYP/6-31G* Opt Freq"
    gjf.write_text("%chk=glycine.chk\n" + route + "\n\nMATRIX glycine real E2E\n\n0 1\n" + "\n".join(_xyz_geometry(GLYCINE)) + "\n\n", encoding="utf-8")
    completed = subprocess.run([executable, str(gjf)], cwd=work, capture_output=True, text=True, check=False, timeout=900)
    log = work / "gauin.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else completed.stdout + completed.stderr
    normal = "Normal termination of Gaussian" in text
    return {
        "status": "completed" if normal and completed.returncode == 0 else "failed",
        "executable": executable,
        "returncode": completed.returncode,
        "optimization": "Optimization completed" in text,
        "hessian": "Frequencies --" in text,
        "normal_termination": normal,
        "tail": text[-1200:],
    }


def _run_pyscf(work: Path) -> dict[str, Any]:
    try:
        from pyscf import dft, gto  # type: ignore
        from pyscf.hessian import rks  # type: ignore
    except Exception as exc:
        return {"status": "unavailable", "reason": f"PySCF import failed: {exc}"}
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    atoms = "; ".join(_xyz_geometry(GLYCINE))
    molecule = gto.M(atom=atoms, basis="sto-3g", charge=0, spin=0, verbose=0)
    mf = dft.RKS(molecule).set(xc="b3lyp")
    mf.grids.level = 0
    mf.grids.prune = None
    mf.kernel()
    hess = rks.Hessian(mf).kernel()
    finite = bool(hess.size and __import__("numpy").isfinite(hess).all())
    (work / "pyscf-result.json").write_text(json.dumps({"energy_hartree": float(mf.e_tot), "hessian_shape": list(hess.shape)}), encoding="utf-8")
    return {
        "status": "completed" if mf.converged and finite else "failed",
        "optimization": False,
        "optimization_note": "PySCF fixed-geometry SCF/Hessian smoke; geometric optimizer not assumed",
        "hessian": finite,
        "energy_hartree": float(mf.e_tot),
        "hessian_shape": list(hess.shape),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="matrix-real-glycine-") as temporary:
        root = Path(temporary)
        results: dict[str, Any] = {
            "schema": "matrix.keymaker.real-qm-e2e-report.v2",
            "molecule": "glycine",
            "provenance": _provenance(),
            "results": {},
        }
        for name in BACKENDS:
            backend_dir = root / name
            backend_dir.mkdir()
            if name == "XTB":
                results["results"][name] = _run_xtb(backend_dir)
            elif name == "GDV":
                results["results"][name] = _run_gdv(backend_dir)
            elif name == "PySCF":
                results["results"][name] = _run_pyscf(backend_dir)
            else:
                executable = {"ORCA": "orca", "Molpro": "molpro", "MRCC": "mrcc", "eT": "et"}[name]
                results["results"][name] = {"status": "unavailable", "reason": f"{executable} not found in local runtime; remote execution required"} if not shutil.which(executable) else {"status": "available-not-run", "reason": "runner adapter requires remote profile"}
        results["available"] = [name for name, result in results["results"].items() if result["status"] == "completed"]
        results["unavailable"] = {name: result["reason"] for name, result in results["results"].items() if result["status"] == "unavailable"}
        if args.output is None:
            print(json.dumps(results, indent=2, sort_keys=True))
        else:
            atomic_json_write(args.output, results)
            print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
