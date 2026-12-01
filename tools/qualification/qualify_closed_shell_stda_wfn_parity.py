#!/usr/bin/env python3
"""Qualify resident closed-shell sTDA against std2 on one identical wfn.xtb.

The external executable is an oracle used only by this qualification tool.
Production MATRIX reads or constructs an orbital state and runs its compiled
resident kernel without invoking std2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from matrix_gfn2 import grimme_xtb_stda, read_wfn_xtb


HARTREE_TO_EV = 27.211386245988


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_tda_roots(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").splitlines()
    marker = next((index for index, line in enumerate(lines) if line.strip() == "DATXY"), None)
    if marker is None:
        raise RuntimeError("std2 tda.dat lacks its DATXY root table")
    roots: list[float] = []
    for line in lines[marker + 1 :]:
        fields = line.split()
        if len(fields) < 2 or not fields[0].isdigit():
            if roots:
                break
            continue
        roots.append(float(fields[1]))
    if not roots:
        raise RuntimeError("std2 tda.dat contains no excitation roots")
    return np.asarray(roots, dtype=float)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wfn", type=Path, required=True)
    parser.add_argument("--stda", type=Path, default=shutil.which("stda"))
    parser.add_argument("--roots", type=int, default=10)
    parser.add_argument("--spectral-range-ev", type=float, default=10.0)
    parser.add_argument("--tolerance-ev", type=float, default=6.0e-5)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.stda is None:
        raise SystemExit("stda executable was not found")
    wfn = arguments.wfn.expanduser().resolve()
    executable = arguments.stda.expanduser().resolve()
    state = read_wfn_xtb(wfn, model_id="GRIMME-XTB4STDA-STDA2-WFN.v1")
    resident = grimme_xtb_stda(
        state,
        roots=arguments.roots,
        spectral_range_ev=arguments.spectral_range_ev,
    )
    if not resident.absolute_grimme_reference_compatible:
        raise RuntimeError("qualification state lacks explicit Grimme orbital provenance")
    resident_ev = resident.excitation_energies_hartree * HARTREE_TO_EV
    with tempfile.TemporaryDirectory(prefix="matrix-stda-parity-") as directory:
        workdir = Path(directory)
        shutil.copy2(wfn, workdir / "wfn.xtb")
        completed = subprocess.run(
            (str(executable), "-xtb", "-e", str(arguments.spectral_range_ev)),
            cwd=workdir,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=300.0,
        )
        if completed.returncode != 0 and "sTDA done." not in completed.stdout:
            raise RuntimeError(
                f"external stda failed with code {completed.returncode}\n"
                f"{completed.stdout[-4000:]}"
            )
        external_ev = _read_tda_roots(workdir / "tda.dat")
    compared = min(len(resident_ev), len(external_ev), int(arguments.roots))
    if compared < 1:
        raise RuntimeError("resident and external calculations share no roots")
    residual = resident_ev[:compared] - external_ev[:compared]
    maximum = float(np.max(np.abs(residual)))
    document = {
        "schema": "matrix.closed_shell_stda.same_wfn_parity.v1",
        "scope": "TDA kernel parity on an identical Grimme xtb4stda orbital reference",
        "excludes": "parity of the distinct MATRIX-GFN2 and xtb4stda ground-state parametrizations",
        "input": {"path": str(wfn), "sha256": _sha256(wfn)},
        "external_oracle": {"path": str(executable), "sha256": _sha256(executable)},
        "spectral_range_ev": float(arguments.spectral_range_ev),
        "compared_roots": compared,
        "resident_roots_ev": resident_ev[:compared].tolist(),
        "external_roots_ev": external_ev[:compared].tolist(),
        "residuals_ev": residual.tolist(),
        "maximum_absolute_residual_ev": maximum,
        "tolerance_ev": float(arguments.tolerance_ev),
        "passed": maximum <= float(arguments.tolerance_ev),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=2))
    return 0 if document["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
