"""Transform one complete v4 cubic field to every measured isotopologue."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM, read_xyzin_geometry
from matrix_core.entrypoints import matrix_command
from matrix_link.gfn2_zaff_composite import Gfn2ZaffCompositeSession
from matrix_morpheus import read_msr_input
from matrix_morpheus.dual_deltavib import combine_isotopic_deltabvib_channels
from matrix_morpheus.msr_import import msr_geometry_policy
from matrix_qm import hessian_input_from_engine
from matrix_smith import build_gic_b_matrix, read_gic_definition_from_xyzin
from matrix_trinity.computed_cubic_job import (
    acquire_computed_cubic_job_from_hessians,
    read_computed_cubic_job,
    write_computed_cubic_job,
)
from matrix_trinity.curvilinear_rovib import (
    CurvilinearIsotopologueDefinition,
    curvilinear_deltabvib_to_dict,
)


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
GEOMETRY = ROOT / "docs/reports/glycine_II_computed_trinity_20261004/composite-hessian.xyzin"
MSR = ROOT / "docs/reports/morpheus_glycine_II_dpcs3_20261004/glycine_II_dpcs3_table5_constraints.msr"
FIELD = OUT / "residual-fit.zaff-field.json"
HESSIAN = OUT / "composite-hessian-v4.xyzin"
JOB = OUT / "computed-f2-f3-v4.json"
BOHR = float(BOHR_TO_ANGSTROM)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def acquire() -> None:
    geometry = read_xyzin_geometry(GEOMETRY)
    xyz = np.asarray(geometry.coordinates_angstrom, dtype=float)
    hessian = hessian_input_from_engine("xyzin", HESSIAN)
    smith = read_gic_definition_from_xyzin(GEOMETRY)

    def b_matrix(at_xyz: np.ndarray) -> np.ndarray:
        return np.asarray(
            build_gic_b_matrix(smith, coordinates_angstrom=at_xyz).rows,
            dtype=float,
        ) * BOHR

    b = b_matrix(xyz)
    step_bohr = 1.0e-3
    b_prime = np.empty((b.shape[0], xyz.size, xyz.size))
    for column in range(xyz.size):
        plus = xyz.copy().reshape(-1)
        minus = xyz.copy().reshape(-1)
        plus[column] += step_bohr * BOHR
        minus[column] -= step_bohr * BOHR
        b_prime[:, :, column] = (
            b_matrix(plus.reshape(xyz.shape)) - b_matrix(minus.reshape(xyz.shape))
        ) / (2.0 * step_bohr)
    b_prime = 0.5 * (b_prime + b_prime.transpose(0, 2, 1))
    session = Gfn2ZaffCompositeSession(
        geometry.atoms,
        force_field=FIELD,
        required_fit_protocol_id="zaff-gfn2-residual-fit.v4",
    )
    sampling_started = perf_counter()
    job, evidence = acquire_computed_cubic_job_from_hessians(
        symbols=tuple(geometry.atoms),
        coordinates_angstrom=xyz,
        masses_amu=np.asarray(hessian.masses_amu),
        cartesian_hessian=np.asarray(hessian.cartesian_hessian),
        b_matrix_per_bohr=b,
        b_prime_per_bohr2=b_prime,
        evaluator=lambda at_xyz: session.evaluate(at_xyz, hessian=True),
    )
    evidence["parent_sampling_wall_seconds"] = perf_counter() - sampling_started
    write_computed_cubic_job(
        JOB,
        job,
        method="resident GFN2-XTB+Delta(ZAFF) v4 analytic Hessian stencil",
        method_artifact_sha256=digest(FIELD),
        hessian_sha256=digest(HESSIAN),
        acquisition_evidence=evidence,
    )


def transform() -> None:
    job, artifact = read_computed_cubic_job(JOB)
    if artifact["method_artifact_sha256"] != digest(FIELD):
        raise ValueError("full cubic field is bound to another v4 force field")
    if artifact["hessian_sha256"] != digest(HESSIAN):
        raise ValueError("full cubic field is bound to another reference Hessian")
    parsed = read_msr_input(MSR)
    definitions = tuple(
        CurvilinearIsotopologueDefinition(row.label, row.substitutions)
        for row in parsed.observations
    )
    rows = job.calculate(definitions)
    if len(rows) != len(definitions):
        raise ValueError("TRINITY did not transform every measured isotopologue")
    corrections = OUT / "full-cubic-isotope-corrections-v4.json"
    corrections.write_text(json.dumps({
        "schema": "matrix.trinity.isotope_full_cubic_deltabvib.v1",
        "computed_cubic_job_sha256": digest(JOB),
        "isotopologue_corrections": [curvilinear_deltabvib_to_dict(row) for row in rows],
    }, indent=2, sort_keys=True) + "\n")
    observations = OUT / "full-cubic-corrected-observations-v4.csv"
    combine_isotopic_deltabvib_channels(
        parsed.observations, rows,
        output_csv=observations,
        report_json=OUT / "full-cubic-isotope-comparison-v4.json",
    )
    working = OUT / "full-cubic-working.xyzin"
    shutil.copy2(GEOMETRY, working)
    command = [
        *matrix_command(), "semiexp", "--job", str(MSR),
        "--observations", str(observations), "--xyzin", str(working),
        "--outdir", str(OUT / "full-cubic-fit"), "--backend", "python",
        "--compare-free-fit", "--max-iter", "100", "--no-write-section",
    ]
    if parsed.geometry.fixed_parameters:
        command.append("--preserve-explicit-model")
    if msr_geometry_policy(parsed.source_method) == "aligned_atom_0.003_A":
        command.extend(("--max-atom-displacement", "0.003"))
    else:
        command.append("--geometry-review-required")
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError((completed.stderr or completed.stdout)[-2000:])
    fit = json.loads((OUT / "full-cubic-fit/semiexp_fit_comparison.json").read_text())
    safety = json.loads((OUT / "full-cubic-fit/semiexp_geometry_safety.json").read_text())
    constrained = fit["constrained_fit"]
    if constrained["rank"] != constrained["n_optimized_parameters"]:
        raise ValueError("MORPHEUS full-cubic fit is rank deficient")
    gradient_rows = json.loads((OUT / "isotope-corrections-v4.json").read_text())[
        "isotopologue_corrections"
    ]
    gradient_by_label = {row["label"]: row for row in gradient_rows}
    maximum_delta_difference = max(
        np.max(np.abs(
            np.asarray(row.delta_MHz)
            - np.asarray(gradient_by_label[row.label]["delta_MHz"])
        ))
        for row in rows
    )
    summary = {
        "schema": "matrix.glycine_II.v4_full_cubic_isotope_transform.v1",
        "computed_cubic_job_sha256": digest(JOB),
        "acquisition": artifact["acquisition_evidence"],
        "isotopologue_count": len(rows),
        "additional_electronic_evaluations_for_isotopologues": 0,
        "maximum_delta_MHz_difference_from_isotope_EG_sampling": float(maximum_delta_difference),
        "morpheus": {
            "rotational_rms_MHz": constrained["rotational_rms_MHz"],
            "rank": constrained["rank"],
            "n_optimized_parameters": constrained["n_optimized_parameters"],
            "status": "CERTIFIED" if safety["reliable"] else "REVIEW_REQUIRED",
            "max_atom_displacement_A": constrained["max_atom_displacement_A"],
        },
    }
    (OUT / "full-cubic-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reacquire", action="store_true", help="repeat the 97 Hessian evaluations")
    args = parser.parse_args()
    if args.reacquire or not JOB.exists():
        acquire()
    transform()
