"""Acquire isotope-specific semidiagonal F3 and diagonal F4 from v4 E/G."""

from __future__ import annotations

import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from matrix_architect.gfn2_residual import Gfn2ResidualFitRequest, fit_gfn2_residual_zaff
from matrix_chem import BOHR_TO_ANGSTROM, read_xyzin_geometry
from matrix_core import load_keymaker_protocol_library
from matrix_core.entrypoints import matrix_command
from matrix_link import prepare_modal_gradient_batch
from matrix_link.gfn2_zaff_composite import Gfn2ZaffCompositeSession
from matrix_morpheus import read_msr_input
from matrix_morpheus.dual_deltavib import combine_isotopic_deltabvib_channels
from matrix_morpheus.msr_import import msr_geometry_policy
from matrix_qm import (
    CartesianHessianSection,
    cartesian_normal_modes_from_hessian,
    hessian_input_from_engine,
    write_cartesian_hessian_section,
)
from matrix_rovib import isotopic_masses_amu
from matrix_smith import build_gic_b_matrix, read_gic_definition_from_xyzin
from matrix_trinity.anharmonic_sampling import semidiagonal_cubic_from_modal_gradient_stencil
from matrix_trinity.curvilinear_rovib import (
    CurvilinearIsotopologueDefinition,
    curvilinear_deltabvib_to_dict,
    curvilinear_deltabvib_from_semidiagonal_cubic,
    curvilinear_isotopologue_state_from_internal_field,
)
from matrix_trinity.isotopic_internal_qff import internal_cubic_from_parent_normal_field


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
OLD = ROOT / "docs/reports/glycine_II_computed_trinity_20261004"
MSR = ROOT / "docs/reports/morpheus_glycine_II_dpcs3_20261004/glycine_II_dpcs3_table5_constraints.msr"
GEOMETRY = OLD / "composite-hessian.xyzin"
BOHR = float(BOHR_TO_ANGSTROM)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = load_keymaker_protocol_library().resolve("zaff-gfn2-residual-fit.v4")
    with tempfile.TemporaryDirectory(prefix="matrix-glycine-v4-fchk-") as temp:
        fchk = Path(temp) / "gly_II.fchk"
        with gzip.open(OLD / "gly_II.fchk.gz", "rb") as source:
            fchk.write_bytes(source.read())
        fit = fit_gfn2_residual_zaff(Gfn2ResidualFitRequest(
            geometry_path=GEOMETRY,
            qm_hessian_path=fchk,
            output_path=OUT / "residual-fit.json",
            protocol_manifest=protocol.to_dict(),
            protocol_sha256=protocol.sha256,
        ))
    if not fit["accepted"]:
        raise ValueError("ARCHITECT v4 did not accept the Glycine II reference")
    field_path = Path(fit["fitted_field"])
    geometry = read_xyzin_geometry(GEOMETRY)
    xyz = np.asarray(geometry.coordinates_angstrom, dtype=float)
    source_hessian = hessian_input_from_engine("xyzin", GEOMETRY)
    smith = read_gic_definition_from_xyzin(GEOMETRY)
    session = Gfn2ZaffCompositeSession(
        geometry.atoms,
        force_field=field_path,
        required_fit_protocol_id=protocol.protocol_id,
    )
    at_reference = session.evaluate(xyz, hessian=True)
    hessian = np.asarray(at_reference.hessian_hartree_per_bohr2, dtype=float)
    if np.max(np.abs(at_reference.gradient_hartree_per_bohr)) > 1.0e-6:
        raise ValueError("composite v4 reference gradient is not stationary")
    relative_hessian_difference = float(
        np.linalg.norm(hessian - source_hessian.cartesian_hessian)
        / np.linalg.norm(source_hessian.cartesian_hessian)
    )
    if relative_hessian_difference > 1.0e-8:
        raise ValueError("composite v4 reference Hessian differs from the frozen field")

    hessian_path = OUT / "composite-hessian-v4.xyzin"
    shutil.copy2(GEOMETRY, hessian_path)
    write_cartesian_hessian_section(hessian_path, CartesianHessianSection(
        atomic_numbers=tuple(int(value) for value in source_hessian.atomic_numbers),
        cartesian_coordinates_bohr=xyz / BOHR,
        masses_amu=tuple(float(value) for value in source_hessian.masses_amu),
        cartesian_hessian=hessian,
        source="resident GFN2-XTB+Delta(ZAFF) v4 analytic Hessian",
    ))

    def b_matrix(at_xyz: np.ndarray) -> np.ndarray:
        return np.asarray(
            build_gic_b_matrix(smith, coordinates_angstrom=at_xyz).rows,
            dtype=float,
        ) * BOHR

    b = b_matrix(xyz)
    if b.shape != (24, 30) or np.linalg.matrix_rank(b) != 24:
        raise ValueError("Glycine II frozen SMITH B matrix is not full rank")
    step_bohr = 1.0e-3
    b_prime = np.empty((24, 30, 30), dtype=float)
    for column in range(30):
        plus = xyz.copy().reshape(-1)
        minus = xyz.copy().reshape(-1)
        plus[column] += step_bohr * BOHR
        minus[column] -= step_bohr * BOHR
        b_prime[:, :, column] = (
            b_matrix(plus.reshape((10, 3))) - b_matrix(minus.reshape((10, 3)))
        ) / (2.0 * step_bohr)
    b_prime = 0.5 * (b_prime + b_prime.transpose(0, 2, 1))

    parsed = read_msr_input(MSR)
    if tuple(parsed.geometry.atoms) != tuple(geometry.atoms):
        raise ValueError("MSR atom order differs from the v4 field")
    definitions = tuple(
        CurvilinearIsotopologueDefinition(row.label, row.substitutions)
        for row in parsed.observations
    )
    masses_parent = np.asarray(source_hessian.masses_amu, dtype=float)
    parent_modes = cartesian_normal_modes_from_hessian(
        hessian, masses_parent, xyz / BOHR,
    )
    cartesian_per_parent_q = (
        np.asarray(parent_modes.mass_weighted_modes).reshape((24, -1)).T
        / np.sqrt(np.repeat(masses_parent, 3))[:, None]
    )
    harmonic_internal = internal_cubic_from_parent_normal_field(
        np.diag(parent_modes.eigenvalues),
        np.zeros((24, 24, 24)),
        b, b_prime, cartesian_per_parent_q,
    )
    step = 0.02
    rows = []
    derivatives = []
    sampling_started = perf_counter()

    def evaluate_independent(point_bohr: np.ndarray):
        # LINK's composite session now evaluates each point through the
        # resident calculator's independent SCF entry point.
        return session.evaluate(point_bohr * BOHR, hessian=False)

    for definition in definitions:
        state = curvilinear_isotopologue_state_from_internal_field(
            harmonic_internal,
            b,
            isotopic_masses_amu(tuple(geometry.atoms), dict(definition.substitutions)),
            definition,
        )
        fine_batch = prepare_modal_gradient_batch(
            xyz / BOHR, state.modes_mw, state.masses_amu, np.full(24, step),
        )
        coarse_batch = prepare_modal_gradient_batch(
            xyz / BOHR, state.modes_mw, state.masses_amu, np.full(24, 2.0 * step),
        )
        samples = []
        for batch in (fine_batch, coarse_batch):
            plus = [evaluate_independent(point) for point in batch.plus_bohr]
            minus = [evaluate_independent(point) for point in batch.minus_bohr]
            gp = np.asarray([item.gradient_hartree_per_bohr for item in plus])
            gm = np.asarray([item.gradient_hartree_per_bohr for item in minus])
            cubic = semidiagonal_cubic_from_modal_gradient_stencil(
                at_reference.gradient_hartree_per_bohr,
                gp, gm, state.modes_mw, state.masses_amu,
                batch.steps_sqrt_amu_bohr,
            ).cubic_fjkk_qmw
            samples.append((plus, minus, gp, gm, cubic))
        fine, coarse = samples
        cubic = (4.0 * fine[4] - coarse[4]) / 3.0
        cartesian_per_q = (
            np.asarray(state.modes_mw).reshape((24, -1)).T
            / np.sqrt(np.repeat(state.masses_amu, 3))[:, None]
        )
        quartic_energy = []
        quartic_gradient = []
        for index in range(24):
            e1 = fine[0][index].energy_hartree + fine[1][index].energy_hartree - 2.0 * at_reference.energy_hartree
            e2 = coarse[0][index].energy_hartree + coarse[1][index].energy_hartree - 2.0 * at_reference.energy_hartree
            quartic_energy.append((e2 - 4.0 * e1) / step**4)
            direction = cartesian_per_q[:, index]
            d1 = float((fine[2][index] - fine[3][index]) @ direction) / (2.0 * step)
            d2 = float((coarse[2][index] - coarse[3][index]) @ direction) / (4.0 * step)
            quartic_gradient.append(2.0 * (d2 - d1) / step**2)
        rows.append(curvilinear_deltabvib_from_semidiagonal_cubic(
            xyz, state, cubic,
            source="TRINITY isotope-specific v4 E/G semidiagonal F3",
        ))
        derivatives.append({
            "label": state.label,
            "substitutions": dict(state.substitutions),
            "frequencies_cm1": state.frequencies_cm1.tolist(),
            "cubic_fjkk_hartree_per_sqrt_amu_bohr_cubed": cubic.tolist(),
            "quartic_fiiii_from_energy": quartic_energy,
            "quartic_fiiii_from_gradient": quartic_gradient,
            "cubic_step_relative_difference": float(
                np.linalg.norm(fine[4] - coarse[4]) / max(np.linalg.norm(cubic), 1.0e-15)
            ),
        })
        print(f"TRINITY E/G isotope {state.label}: 96 points", flush=True)
    sampling_seconds = perf_counter() - sampling_started
    rows = tuple(rows)
    if len(rows) != len(parsed.observations):
        raise ValueError("TRINITY did not calculate every MSR isotopologue")
    if max(item["cubic_step_relative_difference"] for item in derivatives) > 0.01:
        raise ValueError("the semidiagonal cubic gradient stencil is not step stable")
    if max(
        abs(a - b)
        for item in derivatives
        for a, b in zip(
            item["quartic_fiiii_from_energy"],
            item["quartic_fiiii_from_gradient"],
            strict=True,
        )
    ) > 0.01:
        raise ValueError("diagonal quartics from energy and gradient disagree")
    derivative_path = OUT / "isotope-mode-derivatives-v4.json"
    derivative_path.write_text(json.dumps({
        "schema": "matrix.trinity.isotope_mode_derivatives.v1",
        "source": "resident GFN2-XTB+Delta(ZAFF) v4 E/G",
        "coverage": "ISOTOPE_SPECIFIC_SEMIDIAGONAL_CUBIC_AND_DIAGONAL_QUARTIC",
        "field_sha256": digest(field_path),
        "hessian_sha256": digest(hessian_path),
        "steps_sqrt_amu_bohr": [step, 2.0 * step],
        "energy_gradient_evaluations": 1 + 4 * 24 * len(rows),
        "isotope_sampling_wall_seconds": sampling_seconds,
        "isotopologues": derivatives,
    }, indent=2, sort_keys=True) + "\n")
    (OUT / "isotope-corrections-v4.json").write_text(
        json.dumps({
            "schema": "matrix.trinity.isotope_semidiagonal_deltabvib.v1",
            "mode_derivatives_sha256": digest(derivative_path),
            "method_artifact_sha256": digest(field_path),
            "isotopologue_corrections": [curvilinear_deltabvib_to_dict(row) for row in rows],
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    combined = combine_isotopic_deltabvib_channels(
        parsed.observations, rows,
        output_csv=OUT / "corrected-observations-v4.csv",
        report_json=OUT / "isotope-comparison-v4.json",
    )
    if len(combined.observations) != len(parsed.observations):
        raise ValueError("MORPHEUS observations are incomplete")
    command = [
        *matrix_command(), "semiexp", "--job", str(MSR),
        "--observations", str(OUT / "corrected-observations-v4.csv"),
        "--xyzin", str(OUT / "working.xyzin"),
        "--outdir", str(OUT / "fit"), "--backend", "python",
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
    comparison = json.loads((OUT / "fit/semiexp_fit_comparison.json").read_text())
    safety = json.loads((OUT / "fit/semiexp_geometry_safety.json").read_text())
    constrained = comparison["constrained_fit"]
    if constrained["rank"] != constrained["n_optimized_parameters"] or constrained["stationary_point"] != "minimum":
        raise ValueError("MORPHEUS v4 fit is not a full-rank minimum")

    with gzip.open(OLD / "isotope-corrections.json.gz", "rt") as source:
        old_rows = json.load(source)["isotopologue_corrections"]
    old_by_label = {row["label"]: row for row in old_rows}
    differences = {
        row.label: (
            np.asarray(row.delta_MHz, dtype=float)
            - np.asarray(old_by_label[row.label]["delta_MHz"], dtype=float)
        ).tolist()
        for row in rows
    }
    summary = {
        "schema": "matrix.glycine_II.v4_computed_trinity_morpheus_validation.v1",
        "architect_protocol_id": protocol.protocol_id,
        "architect_protocol_sha256": protocol.sha256,
        "source_fchk_gz_sha256": digest(OLD / "gly_II.fchk.gz"),
        "source_msr_sha256": digest(MSR),
        "field_sha256": digest(field_path),
        "hessian_sha256": digest(hessian_path),
        "mode_derivatives_sha256": digest(derivative_path),
        "reference_gradient_max_abs_hartree_per_bohr": float(np.max(np.abs(at_reference.gradient_hartree_per_bohr))),
        "reference_hessian_relative_difference_from_prior_frozen_field": relative_hessian_difference,
        "architect_hessian_relative_error": float(fit["hessian_relative_frobenius_error"]),
        "acquisition": {
            "coverage": "ISOTOPE_SPECIFIC_SEMIDIAGONAL_CUBIC_AND_DIAGONAL_QUARTIC",
            "steps_sqrt_amu_bohr": [step, 2.0 * step],
            "energy_gradient_evaluations": 1 + 4 * 24 * len(rows),
            "isotope_sampling_wall_seconds": sampling_seconds,
            "maximum_cubic_step_relative_difference": float(max(
                item["cubic_step_relative_difference"] for item in derivatives
            )),
            "maximum_quartic_energy_gradient_abs_difference": float(max(
                max(abs(a - b) for a, b in zip(
                    item["quartic_fiiii_from_energy"],
                    item["quartic_fiiii_from_gradient"], strict=True,
                )) for item in derivatives
            )),
        },
        "isotopologue_count": len(rows),
        "v4_minus_v2_delta_MHz": differences,
        "max_abs_v4_minus_v2_delta_MHz": float(max(np.max(np.abs(value)) for value in differences.values())),
        "morpheus": {
            "rank": constrained["rank"],
            "n_optimized_parameters": constrained["n_optimized_parameters"],
            "rotational_rms_MHz": constrained["rotational_rms_MHz"],
            "max_atom_displacement_A": constrained["max_atom_displacement_A"],
            "status": "CERTIFIED" if safety["reliable"] else "REVIEW_REQUIRED",
            "safety_policy": safety.get("policy"),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
