#!/usr/bin/env python3
"""Run and collect the ARCHITECT+APOC formaldehyde cross-backend benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_apoc import analyze_gaussian, analyze_orca, analyze_pyscf_output, attach_apoc_analysis  # noqa: E402
from matrix_architect import (  # noqa: E402
    ZaffBuildConfig,
    build_zaff_force_field,
    save_force_field,
    validate_force_field_derivatives,
)
from matrix_oracle import analyze_structure  # noqa: E402
from matrix_chem import BOHR_TO_ANGSTROM  # noqa: E402
from matrix_chem import (
    kabsch_rotation,
    rotate_cartesian_derivatives,
)
from matrix_pyscf import write_pyscf_hessian_input  # noqa: E402
from matrix_qm import (  # noqa: E402
    cartesian_hessian_section_from_hessian_input,
    hessian_input_from_engine,
    write_cartesian_hessian_section,
)


BENCHMARK_SCHEMA = "matrix.architect.apoc.cross_backend.v1"
ATOMS = ("C", "O", "H", "H")
COORDINATES_ANGSTROM = np.asarray(
    (
        (0.0000000000, 0.0000000000, 0.0000000000),
        (1.2057000000, 0.0000000000, 0.0000000000),
        (-0.5820000000, 0.9349000000, 0.0000000000),
        (-0.5820000000, -0.9349000000, 0.0000000000),
    ),
    dtype=float,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "collect", "all"))
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--gdv", default=os.environ.get("MATRIX_GDV_EXE", "gdv"))
    parser.add_argument("--orca", default=os.environ.get("MATRIX_ORCA_EXE", "orca"))
    parser.add_argument(
        "--orca-2mkl",
        default=os.environ.get("MATRIX_ORCA_2MKL_EXE", "orca_2mkl"),
    )
    parser.add_argument(
        "--pyscf-python",
        default=os.environ.get("MATRIX_PYSCF_EXE", "pyscf-python"),
    )
    parser.add_argument("--nproc", type=int, default=8)
    parser.add_argument("--architect-workers", type=int, default=8)
    return parser


def prepare(workdir: Path, *, nproc: int) -> dict[str, Path]:
    if nproc < 1:
        raise ValueError("nproc must be positive")
    workdir.mkdir(parents=True, exist_ok=True)
    xyz = workdir / "formaldehyde.xyz"
    xyz.write_text(_xyz_text(), encoding="utf-8")
    gaussian = workdir / "gaussian"
    orca = workdir / "orca"
    pyscf = workdir / "pyscf"
    for directory in (gaussian, orca, pyscf):
        directory.mkdir(parents=True, exist_ok=True)
    (gaussian / "gaussian.gjf").write_text(_gaussian_input(nproc), encoding="utf-8")
    (orca / "orca.inp").write_text(_orca_input(nproc), encoding="utf-8")
    write_pyscf_hessian_input(
        pyscf / "pyscf_job.py",
        ATOMS,
        COORDINATES_ANGSTROM,
        method="B3LYP",
        basis="6-31g(d)",
    )
    manifest = {
        "schema": BENCHMARK_SCHEMA,
        "molecule": "formaldehyde",
        "atoms": list(ATOMS),
        "coordinates_angstrom": COORDINATES_ANGSTROM.tolist(),
        "method": "B3LYP",
        "basis": "6-31G(d)",
        "geometry_policy": "ONE_FIXED_COMMON_GEOMETRY",
        "nproc_per_backend": int(nproc),
        "backends": ["Gaussian/GDV", "ORCA", "PySCF"],
        "requested_observables": ["Cartesian Hessian", "CM5 charges", "Mayer bond orders"],
    }
    (workdir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"xyz": xyz, "gaussian": gaussian, "orca": orca, "pyscf": pyscf}


def run_calculations(
    workdir: Path,
    *,
    gdv: str,
    orca: str,
    pyscf_python: str,
    nproc: int,
) -> dict[str, int]:
    paths = prepare(workdir, nproc=nproc)
    jobs: dict[str, Callable[[], int]] = {
        "gaussian": lambda: _run_to_log(
            (gdv, "gaussian.gjf"), paths["gaussian"], "launcher.stdout"
        ),
        "orca": lambda: _run_to_log((orca, "orca.inp"), paths["orca"], "orca.out"),
        "pyscf": lambda: _run_to_log(
            (pyscf_python, "pyscf_job.py"), paths["pyscf"], "pyscf.out"
        ),
    }
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {name: pool.submit(job) for name, job in jobs.items()}
        statuses = {name: future.result() for name, future in futures.items()}
    (workdir / "run_status.json").write_text(
        json.dumps(statuses, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    failed = {name: code for name, code in statuses.items() if code != 0}
    if failed:
        raise RuntimeError(f"cross-backend QM calculations failed: {failed}")
    return statuses


def collect(
    workdir: Path,
    *,
    orca_2mkl: str,
    architect_workers: int,
) -> Path:
    sources = {
        "gaussian": workdir / "gaussian" / "gaussian.log",
        "orca": workdir / "orca" / "orca.out",
        "pyscf": workdir / "pyscf" / "pyscf.out",
    }
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    analyses = {
        "gaussian": analyze_gaussian(sources["gaussian"]),
        "orca": analyze_orca(
            workdir / "orca" / "orca.gbw",
            converter_executable=orca_2mkl,
            grid_level=4,
            charge=0,
        ),
        "pyscf": analyze_pyscf_output(sources["pyscf"]),
    }
    hessians = {
        "gaussian": hessian_input_from_engine("gaussian", sources["gaussian"]),
        "orca": hessian_input_from_engine("orca", sources["orca"]),
        "pyscf": hessian_input_from_engine(
            "pyscf",
            sources["pyscf"],
            input_path=workdir / "pyscf" / "pyscf_job.py",
        ),
    }
    hessians = {
        name: _hessian_in_analysis_frame(hessian, analyses[name])
        for name, hessian in hessians.items()
    }
    fields = {}
    backend_rows = {}
    for name in ("gaussian", "orca", "pyscf"):
        analysis = analyses[name]
        hessian = hessians[name]
        backend_dir = workdir / "architect" / name
        backend_dir.mkdir(parents=True, exist_ok=True)
        xyz = backend_dir / "formaldehyde.xyz"
        xyz.write_text("\n".join(analysis.geometry.xyz_lines()) + "\n", encoding="utf-8")
        xyzin = backend_dir / "formaldehyde.xyzin"
        analyze_structure(xyz, xyzin)
        write_cartesian_hessian_section(
            xyzin,
            cartesian_hessian_section_from_hessian_input(
                hessian,
                source=f"{name} B3LYP/6-31G(d)",
                atomic_charges=analysis.observables.cm5_charges,
                charge_model="CM5",
            ),
        )
        attach_apoc_analysis(xyzin, analysis)
        field = build_zaff_force_field(
            xyzin,
            config=ZaffBuildConfig(
                allow_inexact_equilibrium=True,
                parallel_workers=max(1, int(architect_workers)),
            ),
        )
        field_path = save_force_field(backend_dir / "formaldehyde.zaff.json", field)
        validation = validate_force_field_derivatives(field)
        fields[name] = field
        observables = analysis.observables
        backend_rows[name] = {
            "source": str(sources[name]),
            "apoc_backend": analysis.backend,
            "electron_count": observables.electron_count,
            "cm5_charges": observables.cm5_charges.tolist(),
            "cm5_sum": float(np.sum(observables.cm5_charges)),
            "mayer_bond_orders": observables.mayer_bond_orders.tolist(),
            "hessian_source": hessian.source,
            "harmonic_frequencies_cm": hessian.harmonic_frequencies_cm.tolist(),
            "zaff_path": str(field_path),
            "zaff_zoom_levels": [level.to_dict() for level in field.zoom_levels],
            "zaff_derivative_validation": validation.to_dict(),
        }
    comparison = _comparison(analyses, hessians)
    payload = {
        "schema": BENCHMARK_SCHEMA,
        "status": "PASS",
        "molecule": "formaldehyde",
        "method": "B3LYP",
        "basis": "6-31G(d)",
        "geometry_policy": "ONE_FIXED_COMMON_GEOMETRY",
        "backends": backend_rows,
        "comparison": comparison,
    }
    result = workdir / "results.json"
    result.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (workdir / "results.md").write_text(_markdown(payload), encoding="utf-8")
    return result


def _comparison(analyses, hessians) -> dict[str, object]:
    names = ("gaussian", "orca", "pyscf")
    pairs = {}
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            left_h = hessians[left].cartesian_hessian
            right_h = hessians[right].cartesian_hessian
            scale = max(float(np.linalg.norm(left_h)), float(np.linalg.norm(right_h)), 1.0e-15)
            pairs[f"{left}_vs_{right}"] = {
                "cm5_rms_e": float(
                    np.sqrt(
                        np.mean(
                            (
                                analyses[left].observables.cm5_charges
                                - analyses[right].observables.cm5_charges
                            )
                            ** 2
                        )
                    )
                ),
                "mayer_rms": float(
                    np.sqrt(
                        np.mean(
                            (
                                analyses[left].observables.mayer_bond_orders
                                - analyses[right].observables.mayer_bond_orders
                            )
                            ** 2
                        )
                    )
                ),
                "cartesian_hessian_relative_frobenius": float(
                    np.linalg.norm(left_h - right_h) / scale
                ),
            }
    return {"pairwise": pairs}


def _hessian_in_analysis_frame(hessian, analysis):
    moving = np.asarray(hessian.cartesian_coordinates_bohr, dtype=float) * BOHR_TO_ANGSTROM
    reference = np.asarray(analysis.geometry.coordinates_angstrom, dtype=float)
    if moving.shape != reference.shape:
        raise ValueError("APOC and Hessian geometries have different shapes")
    rotation = kabsch_rotation(moving, reference)
    moving_centered = moving - np.mean(moving, axis=0)
    reference_centered = reference - np.mean(reference, axis=0)
    aligned = moving_centered @ rotation
    rms = float(np.sqrt(np.mean((aligned - reference_centered) ** 2)))
    if rms > 2.0e-6:
        raise ValueError(f"APOC and Hessian geometries differ after rigid alignment: RMS={rms:.3e}")
    zero_gradient = np.zeros(moving.size, dtype=float)
    _gradient, rotated = rotate_cartesian_derivatives(
        zero_gradient,
        rotation,
        hessian.cartesian_hessian,
    )
    provenance = dict(hessian.provenance)
    provenance["APOC_FRAME_ALIGNMENT_RMS_ANGSTROM"] = f"{rms:.12e}"
    return replace(
        hessian,
        cartesian_coordinates_bohr=reference / BOHR_TO_ANGSTROM,
        cartesian_hessian=rotated,
        provenance=provenance,
    )


def _run_to_log(command: tuple[str, ...], cwd: Path, log_name: str) -> int:
    log = cwd / log_name
    environment = os.environ.copy()
    environment.setdefault("OMP_NUM_THREADS", "8")
    environment.setdefault("MKL_NUM_THREADS", "8")
    with log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return int(completed.returncode)


def _xyz_text() -> str:
    rows = [str(len(ATOMS)), "Formaldehyde common fixed geometry"]
    rows.extend(
        f"{atom:<2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for atom, xyz in zip(ATOMS, COORDINATES_ANGSTROM, strict=True)
    )
    return "\n".join(rows) + "\n"


def _gaussian_input(nproc: int) -> str:
    rows = [
        "%chk=gaussian.chk",
        f"%nprocshared={nproc}",
        "%mem=32GB",
        "#p B3LYP/6-31G(d) Freq SCF=(Tight,XQC) Int=UltraFine "
        "Density=All Pop=Hirshfeld IOp(6/80=1)",
        "",
        "ARCHITECT+APOC formaldehyde cross-backend benchmark",
        "",
        "0 1",
    ]
    rows.extend(
        f"{atom:<2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for atom, xyz in zip(ATOMS, COORDINATES_ANGSTROM, strict=True)
    )
    return "\n".join((*rows, "", ""))


def _orca_input(nproc: int) -> str:
    rows = [
        "! B3LYP 6-31G(d) TightSCF Freq",
        f"%pal nprocs {nproc} end",
        "%maxcore 4000",
        "* xyz 0 1",
    ]
    rows.extend(
        f"  {atom:<2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for atom, xyz in zip(ATOMS, COORDINATES_ANGSTROM, strict=True)
    )
    return "\n".join((*rows, "*", ""))


def _markdown(payload: dict[str, object]) -> str:
    rows = [
        "# ARCHITECT + APOC cross-backend benchmark",
        "",
        "Formaldehyde at one fixed geometry; B3LYP/6-31G(d) in all three backends.",
        "",
        "| Backend | CM5 (C, O, H, H) / e | Mayer C–O | Hessian modes | ZAFF validation |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, data in payload["backends"].items():
        charges = ", ".join(f"{value:.6f}" for value in data["cm5_charges"])
        mayer = data["mayer_bond_orders"][0][1]
        modes = len(data["harmonic_frequencies_cm"])
        valid = data["zaff_derivative_validation"]["passed"]
        rows.append(f"| {name} | {charges} | {mayer:.6f} | {modes} | {valid} |")
    rows.extend(("", "## Pairwise numerical differences", ""))
    for pair, data in payload["comparison"]["pairwise"].items():
        rows.append(
            f"- {pair}: CM5 RMS {data['cm5_rms_e']:.3e} e; Mayer RMS "
            f"{data['mayer_rms']:.3e}; Hessian relative Frobenius "
            f"{data['cartesian_hessian_relative_frobenius']:.3e}."
        )
    return "\n".join(rows) + "\n"


def main() -> int:
    args = _parser().parse_args()
    workdir = args.workdir.expanduser().resolve()
    if args.command in {"prepare", "all"}:
        prepare(workdir, nproc=args.nproc)
    if args.command in {"run", "all"}:
        run_calculations(
            workdir,
            gdv=args.gdv,
            orca=args.orca,
            pyscf_python=args.pyscf_python,
            nproc=args.nproc,
        )
    if args.command in {"collect", "all"}:
        result = collect(
            workdir,
            orca_2mkl=args.orca_2mkl,
            architect_workers=args.architect_workers,
        )
        print(result)
    else:
        print(workdir / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
