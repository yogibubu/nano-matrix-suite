#!/usr/bin/env python3
"""Generate the compact MATRIX GFN-FF atomic/reference parameter bundle.

The input is an official xTB source tree plus its ``.param_gfnff.xtb`` file.
The generated NPZ contains only numerical parameters needed to reproduce the
charge/CN-dependent non-bonded compilation; no executable xTB code is copied.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np


def _numbers(text: str) -> np.ndarray:
    clean = re.sub(r"!.*", "", text)
    clean = clean.replace("&", " ").replace("_wp", " ")
    return np.asarray(
        [
            float(value.replace("D", "E").replace("d", "e"))
            for value in re.findall(
                r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?",
                clean,
            )
        ],
        dtype=float,
    )


def _fortran_array(text: str, name: str, count: int) -> np.ndarray:
    pattern = (
        rf"\b{name}\s*\([^=]*\)\s*=\s*"
        rf"(?:\[\s*&?|\(/\s*&?)(.*?)(?:\]|\s*/\))"
    )
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if match is None:
        raise ValueError(f"cannot find Fortran array {name}")
    values = _numbers(match.group(1))
    if len(values) < count:
        raise ValueError(f"Fortran array {name} has {len(values)} rather than {count} values")
    return values[:count]


def _scalar_assignments(text: str, name: str, dimensions: int) -> dict[tuple[int, ...], float]:
    indices = r"\s*,\s*".join([r"(\d+)"] * dimensions)
    pattern = rf"\b{name}\s*\(\s*{indices}\s*\)\s*/\s*([^/]+)\s*/"
    output: dict[tuple[int, ...], float] = {}
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        output[tuple(int(match.group(i + 1)) for i in range(dimensions))] = float(
            _numbers(match.group(dimensions + 1))[0]
        )
    return output


def _vector_assignments(text: str, name: str, dimensions: int) -> dict[tuple[int, ...], np.ndarray]:
    indices = r"\s*,\s*".join([r"(\d+)"] * dimensions)
    pattern = rf"\b{name}\s*\(\s*:\s*,\s*{indices}\s*\)\s*/(.*?)/"
    output: dict[tuple[int, ...], np.ndarray] = {}
    for match in re.finditer(pattern, text, flags=re.IGNORECASE | re.DOTALL):
        output[tuple(int(match.group(i + 1)) for i in range(dimensions))] = _numbers(
            match.group(dimensions + 1)
        )
    return output


def generate(source_root: Path, parameter_file: Path, output: Path) -> None:
    reference_text = (source_root / "include/param_ref.fh").read_text()
    gfnff_parameter_text = (source_root / "src/gfnff/gfnff_param.f90").read_text()
    gfnff_initialization_text = (source_root / "src/gfnff/gfnff_ini.f90").read_text()
    r4r2_text = (source_root / "src/param/sqrtzr4r2.f90").read_text()
    covalent_text = (source_root / "src/param/covalentradd3.f90").read_text()

    rows = np.loadtxt(parameter_file)
    if rows.shape != (86, 12):
        raise ValueError("GFN-FF element parameter file must contain 86 rows and 12 columns")
    repan = rows[:, 7]
    torsion_central = rows[:, 10]
    torsion_terminal = rows[:, 11]
    repz = _fortran_array(gfnff_parameter_text, "repz", 86)
    effective_charge = _fortran_array(gfnff_initialization_text, "zeff", 86)
    hardness = _fortran_array(gfnff_initialization_text, "c", 86)
    r4_over_r2 = _fortran_array(r4r2_text, "r4Overr2", 118)[:86]
    sqrt_z_r4_over_r2 = np.sqrt(
        0.5 * r4_over_r2 * np.sqrt(np.arange(1.0, 87.0))
    )
    # The Fortran array expression ends with ``* aatoau * 4/3``; the parser
    # extracts only the literal bracket contents, so apply that unit/scale
    # factor explicitly here.
    covalent_radii = (
        _fortran_array(covalent_text, "covalentRadD3", 118)[:86]
        * 1.8897261254578281
        * (4.0 / 3.0)
    )

    refn_raw = _scalar_assignments(reference_text, "refn", 1)
    refcn_raw = _scalar_assignments(reference_text, "refcn", 2)
    hcount_raw = _scalar_assignments(reference_text, "hcount", 2)
    ascale_raw = _scalar_assignments(reference_text, "ascale", 2)
    refsys_raw = _scalar_assignments(reference_text, "refsys", 2)
    sscale_raw = _scalar_assignments(reference_text, "sscale", 1)
    alphaiw_raw = _vector_assignments(reference_text, "alphaiw", 2)
    secaiw_raw = _vector_assignments(reference_text, "secaiw", 1)

    reference_count = np.zeros(86, dtype=np.int16)
    reference_cn = np.zeros((86, 7), dtype=float)
    reference_alpha = np.zeros((86, 7, 23), dtype=float)
    for z in range(1, 87):
        count = int(refn_raw[(z,)])
        reference_count[z - 1] = count
        for ref in range(1, count + 1):
            reference_cn[z - 1, ref - 1] = refcn_raw[(ref, z)]
            alpha = alphaiw_raw[(ref, z)]
            system = int(refsys_raw[(ref, z)])
            secondary = float(sscale_raw[(system,)]) * secaiw_raw[(system,)]
            corrected = float(ascale_raw[(ref, z)]) * (
                alpha - float(hcount_raw[(ref, z)]) * secondary
            )
            reference_alpha[z - 1, ref - 1] = np.maximum(corrected, 0.0)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        schema=np.asarray("matrix.zaff.gfnff_reference.v1"),
        xtb_license=np.asarray("LGPL-3.0-or-later"),
        repan=repan,
        torsion_central=torsion_central,
        torsion_terminal=torsion_terminal,
        repz=repz,
        effective_nuclear_charge=effective_charge,
        hardness=hardness,
        sqrt_z_r4_over_r2=sqrt_z_r4_over_r2,
        covalent_radii_bohr=covalent_radii,
        reference_count=reference_count,
        reference_cn=reference_cn,
        reference_alpha_iw=reference_alpha,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("xtb_source", type=Path)
    parser.add_argument("gfnff_parameter_file", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.xtb_source.resolve(), args.gfnff_parameter_file.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
