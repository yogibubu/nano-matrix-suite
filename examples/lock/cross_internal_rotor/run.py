#!/usr/bin/env python3
"""Run a reproducible acetone cross example with LOCK, XIAM, and ERHAM."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request

import numpy as np

from matrix_rovib import (
    LAMRotationSurface,
    NativeRotorParameters,
    diagonalize_rotor,
    lock_native_available,
    solve_lam_rotation,
)


FILES = {
    "xiam.tgz": (
        "http://info.ifpan.edu.pl/~kisiel/introt/xiam/xiam-25e.tgz",
        "d69b462ca452d8b1b5fdf60ba172d7259c37669000d0779cfb1ad775e74db094",
    ),
    "aceton.xi": (
        "http://info.ifpan.edu.pl/~kisiel/introt/xiam/aceton.xi",
        "51b22385740800fac434c88a9df7f58c609505ea5f5aa1a98dc8dea46f1ba00e",
    ),
    "aceton.xo": (
        "http://info.ifpan.edu.pl/~kisiel/introt/xiam/aceton.xo",
        "79e54ae448348dc23ef88bc4ca1f8dc6edeeb38936bb29f0c894045b262169ce",
    ),
    "erham.for": (
        "http://info.ifpan.edu.pl/~kisiel/introt/erham/erhamv16g-r3.for",
        "3ea69d627188a2c94dc028347fa725cabca61e0b170f2cb2d60369dd1659908b",
    ),
    "ac10x.in": (
        "http://info.ifpan.edu.pl/~kisiel/introt/erham/ac10x-r3.in",
        "1eee93e6aca0ddba2bfb6ebda46372ce53650c06346481af1a8cec3f8862a4d5",
    ),
    "ac10x.out": (
        "http://info.ifpan.edu.pl/~kisiel/introt/erham/ac10x-r3.out",
        "7251f3cb93a1cc795821945f1e1e6174c63f14a755810fb732496cf69f47fc16",
    ),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _download(work: Path) -> dict[str, Path]:
    paths = {}
    for name, (url, expected) in FILES.items():
        target = work / name
        request = urllib.request.Request(url, headers={"User-Agent": "MATRIX-LOCK/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            target.write_bytes(response.read())
        observed = _sha256(target)
        if observed != expected:
            raise RuntimeError(f"checksum mismatch for {url}: {observed}")
        paths[name] = target
    return paths


def _run(command, *, cwd: Path, input_text: str | None = None, timeout=240.0):
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=cwd,
        input=input_text,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(map(str, command))}\n"
            + completed.stdout[-4000:]
        )
    return elapsed, completed.stdout


def _compile_and_run_xiam(work: Path, paths: dict[str, Path], gfortran: str):
    source = work / "xiam-source"
    source.mkdir()
    with tarfile.open(paths["xiam.tgz"], "r:gz") as archive:
        archive.extractall(source, filter="data")
    source = next(path for path in source.iterdir() if path.is_dir())
    wrapper = (source / "iamwrap.c").read_text(encoding="utf-8")
    wrapper = wrapper.replace("c_signal__()", "c_signal_()")
    wrapper = wrapper.replace("sig_func__", "sig_func_")
    (source / "iamwrap_lock.c").write_text(wrapper, encoding="utf-8")
    _run(["cc", "-std=gnu89", "-O2", "-c", "iamwrap_lock.c", "-o", "iamwrap_lock.o"], cwd=source)
    for item in sorted(source.glob("*.f")):
        _run(
            [gfortran, "-std=legacy", "-O2", "-fallow-argument-mismatch", "-c", item.name],
            cwd=source,
        )
    objects = [path.name for path in sorted(source.glob("*.o"))]
    _run([gfortran, "-o", "xiam", *objects], cwd=source)
    output = work / "aceton-lock.xo"
    elapsed, stdout = _run(
        [str(source / "xiam")], cwd=work, input_text=paths["aceton.xi"].read_text()
    )
    output.write_text(stdout, encoding="utf-8")
    return elapsed, stdout


def _compile_and_run_erham(work: Path, paths: dict[str, Path], gfortran: str):
    source = paths["erham.for"].read_text(encoding="utf-8", errors="replace")
    source = source.replace("CALL RANDOM(R4)", "CALL RANDOM_NUMBER(R4)")
    source = source.replace("FRQ(1),WT(1),BL(1),ITRA(8,1),", "FRQ(1),WT(10),BL(1),ITRA(8,1),")
    source = source.replace(
        "NSIG(1),ISIG(4,10,1),SPAR(37),IGR(37),DIP(1),SCP(80),",
        "NSIG(1),ISIG(4,10,1),SPAR(37),IGR(37),DIP(3),SCP(80),",
    )
    source = source.replace(
        "      OPEN(5,FILE=FILEIN)\n      WRITE (*,*) 'Enter output file name !'\n"
        "      READ (*,*) FILEOUT\n      OPEN(6,FILE=FILEOUT)",
        "      WRITE (*,*) 'Enter output file name !'\n      READ (*,*) FILEOUT\n"
        "      OPEN(5,FILE=FILEIN)\n      OPEN(6,FILE=FILEOUT)",
    )
    patched_source = work / "erham_lock.for"
    patched_source.write_text(source, encoding="utf-8")
    _run(
        [
            gfortran,
            "-std=legacy",
            "-O2",
            "-fallow-argument-mismatch",
            "-ffixed-line-length-none",
            "-o",
            "erham",
            patched_source.name,
        ],
        cwd=work,
    )
    # IFPR=3 suppresses the optional interactive JPL-catalog prompts. The fit
    # Hamiltonian, observations, weights, and iteration count are unchanged.
    lines = paths["ac10x.in"].read_text(encoding="utf-8").splitlines()
    control = lines[1].split()
    control[4] = "3"
    lines[1] = " ".join(control)
    input_path = work / "ac10x-lock.in"
    input_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output_path = work / "ac10x-lock.out"
    elapsed, _stdout = _run(
        [str(work / "erham")],
        cwd=work,
        input_text=f"{input_path.name}\n{output_path.name}\n",
    )
    return elapsed, output_path.read_text(encoding="utf-8", errors="replace")


def _last_float(pattern: str, text: str) -> float:
    values = re.findall(pattern, text, re.MULTILINE)
    if not values:
        raise RuntimeError(f"missing external-program result: {pattern}")
    return float(values[-1].replace("D", "E"))


def _xiam_result(text: str) -> dict[str, float]:
    constants = {
        name: _last_float(rf"^\s*{re.escape(name)}\s+([-+0-9.EeD]+)", text)
        for name in ("BJ", "BK", "B-", "F", "V1n", "rho", "beta")
    }
    selected = re.search(
        r"1\s+1\s+1\s+0\s+0\s+0\s+rigid\s+([-+0-9.]+).*?\n"
        r"\s*1\s+1\s+1\s+0\s+0\s+0\s+S\s+1\s+V\s+1\s+B\s+1\s+([-+0-9.]+)",
        text,
    )
    if selected is None:
        raise RuntimeError("XIAM selected acetone transitions were not found")
    return {
        **constants,
        "rigid_1_11_minus_0_00_GHz": float(selected.group(1)),
        "torsion_1_11_minus_0_00_GHz": float(selected.group(2)),
    }


def _erham_result(text: str) -> dict[str, float | int]:
    return {
        "final_standard_deviation": _last_float(
            r"STANDARD DEVIATION\s*=\s*([-+0-9.EeD]+)", text
        ),
        "singular_values_used": int(
            _last_float(r"(\d+)\s+SINGULAR VALUES USED OUT OF", text)
        ),
        **{
            name + "_MHz": _last_float(
                rf"^\s*1\s+{identifier}\s+{name}\s+([-+0-9.EeD]+)", text
            )
            for name, identifier in (("A", 3), ("B", 4), ("C", 5))
        },
    }


def _acetone_surface(xiam: dict[str, float], grid_size: int) -> tuple[LAMRotationSurface, dict]:
    q = np.arange(grid_size, dtype=float) * (2.0 * np.pi / grid_size)
    shape = (grid_size, grid_size)
    F = np.zeros(shape + (2, 2))
    F[..., 0, 0] = F[..., 1, 1] = xiam["F"] * 1000.0
    rho = np.zeros(shape + (3, 2))
    direction = float(xiam["beta"])
    magnitude = float(xiam["rho"])
    rho[..., 0, 0] = rho[..., 0, 1] = magnitude * math.cos(direction)
    rho[..., 1, 0] = magnitude * math.sin(direction)
    rho[..., 1, 1] = -magnitude * math.sin(direction)
    A = (xiam["BJ"] + xiam["BK"]) * 1000.0
    B = (xiam["BJ"] + xiam["B-"]) * 1000.0
    C = (xiam["BJ"] - xiam["B-"]) * 1000.0
    rotational = np.broadcast_to(np.diag([A, B, C]), shape + (3, 3))
    barrier = xiam["V1n"] * 1000.0
    potential = 0.5 * barrier * (
        2.0 - np.cos(3.0 * q[:, None]) - np.cos(3.0 * q[None, :])
    )
    return (
        LAMRotationSurface(
            coordinates=(q, q),
            potential_MHz=potential,
            F_MHz=F,
            rho=rho,
            R_MHz=rotational,
            periodic=(True, True),
            labels=("methyl-1", "methyl-2"),
            torsional_symmetry_order=3,
            metadata={"source": "PROSPE XIAM acetone low-order mapping"},
        ),
        {"A_MHz": A, "B_MHz": B, "C_MHz": C, "V3_MHz": barrier},
    )


def _solve_lock(surface, *, workers: int, j_max: int):
    started = time.perf_counter()
    result = solve_lam_rotation(
        surface,
        j_values=range(j_max + 1),
        lam_state_count=32,
        level_count=120,
        assembly_backend="compiled",
        diagonalizer_backend="scipy",
        workers=workers,
    )
    return result, time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--gfortran", default=shutil.which("gfortran"))
    parser.add_argument("--grid-size", type=int, default=18)
    parser.add_argument("--benchmark-j-max", type=int, default=24)
    args = parser.parse_args()
    if args.gfortran is None:
        raise RuntimeError("gfortran is required for the XIAM/ERHAM cross example")
    if not lock_native_available():
        raise RuntimeError("the compiled matrix_rovib._lock_native extension is required")

    with tempfile.TemporaryDirectory(prefix="matrix-lock-xiam-erham-") as directory:
        work = Path(directory)
        paths = _download(work)
        xiam_seconds, xiam_text = _compile_and_run_xiam(work, paths, args.gfortran)
        erham_seconds, erham_text = _compile_and_run_erham(work, paths, args.gfortran)
        xiam = _xiam_result(xiam_text)
        xiam_reference = _xiam_result(paths["aceton.xo"].read_text(errors="replace"))
        erham = _erham_result(erham_text)
        erham_reference = _erham_result(paths["ac10x.out"].read_text(errors="replace"))

    surface, mapped = _acetone_surface(xiam, args.grid_size)
    serial, serial_seconds = _solve_lock(surface, workers=1, j_max=args.benchmark_j_max)
    parallel, parallel_seconds = _solve_lock(
        surface, workers=args.workers, j_max=args.benchmark_j_max
    )
    maximum_parallel_difference = max(
        float(np.max(np.abs(serial.blocks[J].energies_MHz - parallel.blocks[J].energies_MHz)))
        for J in serial.blocks
    )
    rigid = diagonalize_rotor(
        NativeRotorParameters(mapped["A_MHz"], mapped["B_MHz"], mapped["C_MHz"]), 1
    )
    rigid_111 = float(rigid.energies_MHz[1]) / 1000.0
    external_reproduction = {
        "xiam_selected_frequency_maximum_difference_GHz": max(
            abs(xiam[key] - xiam_reference[key])
            for key in ("rigid_1_11_minus_0_00_GHz", "torsion_1_11_minus_0_00_GHz")
        ),
        "erham_standard_deviation_difference": abs(
            float(erham["final_standard_deviation"])
            - float(erham_reference["final_standard_deviation"])
        ),
    }
    passed = (
        external_reproduction["xiam_selected_frequency_maximum_difference_GHz"] < 1.0e-9
        and external_reproduction["erham_standard_deviation_difference"] < 1.0e-7
        and abs(rigid_111 - xiam["rigid_1_11_minus_0_00_GHz"]) < 1.0e-9
        and maximum_parallel_difference < 2.0e-7
        and parallel.hermiticity_error_MHz < 1.0e-7
        and "lock-cpp" in parallel.assembly_backends
    )
    report = {
        "schema": "matrix.lock.cross_internal_rotor.v1",
        "molecule": "acetone, two equivalent methyl internal rotors",
        "source": {
            name: {"url": url, "sha256": checksum}
            for name, (url, checksum) in FILES.items()
        },
        "external_reproduction": external_reproduction,
        "xiam": {
            "version": "2.5E",
            "run_seconds": xiam_seconds,
            "result": xiam,
            "portability_patch": "gfortran C-wrapper symbol spelling only",
        },
        "erham": {
            "version": "V16g-R3",
            "run_seconds": erham_seconds,
            "result": erham,
            "portability_patches": [
                "RANDOM to standard RANDOM_NUMBER",
                "explicit legacy assumed-array extents for title and dipole",
                "read both filenames before reassigning preconnected unit 5",
                "IFPR 4 to 3 to suppress optional interactive catalog output",
            ],
        },
        "lock": {
            "model": "two-dimensional periodic DVR mapped from XIAM low-order constants",
            "mapping": mapped,
            "grid_shape": list(surface.grid_shape),
            "lam_states": len(serial.basis.energies_MHz),
            "J_range": [0, args.benchmark_j_max],
            "rigid_1_11_minus_0_00_GHz": rigid_111,
            "serial_seconds": serial_seconds,
            "parallel_seconds": parallel_seconds,
            "workers": args.workers,
            "speedup": serial_seconds / parallel_seconds,
            "maximum_serial_parallel_energy_difference_MHz": maximum_parallel_difference,
            "hermiticity_error_MHz": parallel.hermiticity_error_MHz,
            "assembly_backends": list(parallel.assembly_backends),
            "diagonalizer_backends": list(parallel.diagonalizer_backends),
        },
        "scientific_scope": {
            "common_result": "identical rigid asymmetric-top limit and reproducible external reference runs",
            "nonidentity_note": "XIAM, ERHAM, and LOCK use different finite effective/variational Hamiltonians; their higher-order parameters are not interchangeable",
            "lock_novelty": [
                "variational DVR treatment of one or two arbitrary LAM coordinates",
                "coordinate-dependent rotational, distortion, dipole, and spin tensors",
                "contraction over LAM functions for fine/hyperfine structure and intensities",
                "parallel independent J and F blocks with serial-equivalence checks",
                "compiled assembly, partial eigensolvers, matrix-free large-block path",
                "one typed artifact model from QM surfaces through fit and prediction",
            ],
            "lock_robustness": [
                "positive-definite kinetic and rotational metrics checked at input",
                "Hamiltonian hermiticity reported",
                "molecular-symmetry sectors and state parents retained",
                "external downloads checksum pinned and temporary builds removed",
            ],
        },
        "acceptance": {"passed": passed},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"XIAM/ERHAM reproduced; LOCK serial-parallel max={maximum_parallel_difference:.3e} MHz, "
        f"speedup={serial_seconds / parallel_seconds:.2f}x, passed={passed}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
