#!/usr/bin/env python3
"""Install SMITH into a fresh venv and exercise its four release examples."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


PROJECTS = (
    "matrix-core",
    "matrix-chem",
    "matrix-fragments",
    "matrix-qm",
    "matrix-rovib",
    "matrix-gaussian",
    "matrix-engines",
    "matrix-link",
    "matrix-smith",
    "matrix-morpheus",
    "matrix-trinity",
)

CLEAN_INSTALL_PROGRAM = r"""
import json
from pathlib import Path
import sys

import numpy as np

from matrix_chem import preprocess_to_enriched_xyz, read_enriched_xyz, write_validation_section
from matrix_core import replace_section
from matrix_fragments import (
    AtomCenterInteractionRecord,
    InteractionCenterDefinition,
    InteractionCenterRecord,
    interaction_center_section_lines,
)
from matrix_morpheus import read_geometry_input
from matrix_smith import (
    LocalSALCSettings,
    audit_gic_b_matrix_derivatives,
    build_gic_b_matrix,
    write_gicforge_build_sections,
    write_gicforge_gaussian_input,
    write_smith_build_sections_from_input,
)
from matrix_link import coordinate_model_from_xyzin

release = Path(sys.argv[1])
scratch = Path(sys.argv[2])
summary_path = Path(sys.argv[3])
examples = release / "examples"
records = {}


def validate_case(name, xyzin, definition, expected_rank):
    rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    audit = audit_gic_b_matrix_derivatives(definition)
    morpheus_geometry = read_geometry_input(xyzin)
    link_model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    gaussian = scratch / f"{name}.gjf"
    write_gicforge_gaussian_input(xyzin, gaussian)
    if definition.rank != expected_rank or definition.target_rank != expected_rank:
        raise RuntimeError(f"{name}: expected rank {expected_rank}, got {definition.rank}")
    if np.linalg.matrix_rank(rows, tol=1.0e-8) != expected_rank:
        raise RuntimeError(f"{name}: Cartesian SONIC matrix is rank deficient")
    if not audit.passed:
        raise RuntimeError(f"{name}: analytic B audit failed ({audit.max_abs_error})")
    if morpheus_geometry.source_format != "xyzin":
        raise RuntimeError(f"{name}: MORPHEUS did not consume xyzin")
    if link_model.directions_angstrom.shape != (expected_rank, 3 * len(morpheus_geometry.atoms)):
        raise RuntimeError(f"{name}: LINK SONIC direction shape mismatch")
    if not gaussian.is_file() or "readallgic" not in gaussian.read_text(encoding="utf-8").lower():
        raise RuntimeError(f"{name}: Gaussian 16 export failed")
    records[name] = {
        "rank": expected_rank,
        "families": sorted({gic.family for gic in definition.gics}),
        "derivative_max_abs_error": audit.max_abs_error,
        "morpheus": "PASS",
        "link_direction_shape": list(link_model.directions_angstrom.shape),
        "gaussian16": "PASS",
    }


for name, filename, expected_rank, settings in (
    (
        "sf6_distorted",
        "sf6_distorted.xyz",
        15,
        LocalSALCSettings(zeff_tolerance=0.1, distance_tolerance_angstrom=0.05),
    ),
    (
        "zrf8_square_antiprismatic",
        "zrf8_square_antiprismatic.xyz",
        21,
        LocalSALCSettings(),
    ),
):
    xyzin = scratch / f"{name}.xyzin"
    preprocess_to_enriched_xyz(examples / filename, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        local_salc=True,
        local_salc_settings=settings,
    )
    validate_case(name, xyzin, definition, expected_rank)

formic_xyzin = scratch / "formic_acid_water.xyzin"
formic_definition = write_smith_build_sections_from_input(
    examples / "formic_acid_water.smith.xyz",
    formic_xyzin,
)
validate_case("formic_acid_water", formic_xyzin, formic_definition, 18)

eta_source = examples / "eta3_allyl_palladium.xyz"
eta_xyzin = scratch / "eta3_allyl_palladium.xyzin"
preprocess_to_enriched_xyz(eta_source, eta_xyzin)
eta_geometry = read_enriched_xyz(eta_xyzin)
ligand_atoms = (3, 4, 5)
center = tuple(
    float(value)
    for value in eta_geometry.coordinates_angstrom[[index - 1 for index in ligand_atoms]].mean(axis=0)
)
eta_contract = InteractionCenterDefinition(
    strategy="ORACLE_EXPLICIT_ETA_CENTER",
    centers=(
        InteractionCenterRecord(
            "C001",
            "ETA3_CENTER",
            "allyl_eta3",
            ligand_atoms,
            center,
            "SMITH_RELEASE_FIXTURE",
        ),
    ),
    interactions=(
        AtomCenterInteractionRecord(
            "I001",
            "ATOM_ETA3_CENTER",
            1,
            "C001",
            1.0,
            "SMITH_RELEASE_FIXTURE",
        ),
    ),
)
replace_section(
    eta_xyzin,
    "INTERACTION_CENTERS",
    interaction_center_section_lines(eta_contract),
)
write_validation_section(eta_xyzin)
eta_definition = write_gicforge_build_sections(eta_xyzin)
validate_case("eta3_allyl_palladium", eta_xyzin, eta_definition, 24)

summary_path.write_text(
    json.dumps(
        {
            "schema": "matrix.smith.clean_install.v1",
            "cases": records,
            "status": "PASS",
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Directory made by build_smith_release.py")
    parser.add_argument("--python", default=sys.executable, help="Python used to create the venv")
    args = parser.parse_args()
    release = args.release.expanduser().resolve()
    wheelhouse = release / "wheels"
    if not wheelhouse.is_dir():
        raise SystemExit(f"missing SMITH wheelhouse: {wheelhouse}")
    _verify_release_manifest(release)

    with tempfile.TemporaryDirectory(prefix="smith-clean-install-") as scratch_text:
        scratch = Path(scratch_text)
        environment = scratch / "venv"
        clean_environment = os.environ.copy()
        clean_environment.pop("PYTHONPATH", None)
        subprocess.run(
            [args.python, "-m", "venv", str(environment)],
            check=True,
            env=clean_environment,
        )
        python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        subprocess.run(
            [str(python), "-m", "pip", "install", "--upgrade", "pip"],
            check=True,
            env=clean_environment,
        )
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "autograd>=1.8,<2",
                "numba>=0.62,<0.63",
                "numpy>=1.24",
                "Pillow>=10",
                "networkx>=3.2",
                "scipy>=1.10",
                "matplotlib>=3.7",
                "pandas>=2.0",
                "sympy>=1.12",
                "threadpoolctl>=3.1",
            ],
            check=True,
            env=clean_environment,
        )
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-index",
                "--find-links",
                str(wheelhouse),
                "matrix-smith",
                "matrix-morpheus",
                "matrix-trinity",
            ],
            check=True,
            env=clean_environment,
        )
        summary_path = release / "smith-clean-install.json"
        subprocess.run(
            [
                str(python),
                "-c",
                CLEAN_INSTALL_PROGRAM,
                str(release),
                str(scratch),
                str(summary_path),
            ],
            check=True,
            cwd=scratch,
            env=clean_environment,
        )
        print(summary_path)
    return 0


def _verify_release_manifest(release: Path) -> None:
    manifest = json.loads((release / "smith-release-manifest.json").read_text(encoding="utf-8"))
    for record in manifest["artifacts"]:
        path = release / record["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record["sha256"]:
            raise RuntimeError(f"release checksum mismatch: {path}")


if __name__ == "__main__":
    raise SystemExit(main())
