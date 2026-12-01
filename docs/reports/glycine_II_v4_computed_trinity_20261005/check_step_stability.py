"""Check isotope E/G DeltaBvib convergence against the parent Hessian route."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_link import prepare_modal_gradient_batch
from matrix_link.gfn2_zaff_composite import Gfn2ZaffCompositeSession
from matrix_rovib import isotopic_masses_amu
from matrix_trinity.anharmonic_sampling import semidiagonal_cubic_from_modal_gradient_stencil
from matrix_trinity.computed_cubic_job import read_computed_cubic_job
from matrix_trinity.curvilinear_rovib import (
    CurvilinearIsotopologueDefinition,
    curvilinear_deltabvib_from_semidiagonal_cubic,
    curvilinear_isotopologue_state_from_internal_field,
)


OUT = Path(__file__).resolve().parent
FIELD = OUT / "residual-fit.zaff-field.json"
STEPS = (0.01, 0.02, 0.04)


def evaluate(symbols: tuple[str, ...], point_bohr: np.ndarray):
    session = Gfn2ZaffCompositeSession(
        symbols, force_field=FIELD,
        required_fit_protocol_id="zaff-gfn2-residual-fit.v4",
    )
    return session.evaluate(point_bohr * BOHR_TO_ANGSTROM, hessian=False)


def main() -> None:
    job, _ = read_computed_cubic_job(OUT / "computed-f2-f3-v4.json")
    full_rows = {
        row["label"]: row
        for row in json.loads((OUT / "full-cubic-isotope-corrections-v4.json").read_text())[
            "isotopologue_corrections"
        ]
    }
    derivatives = {
        row["label"]: row
        for row in json.loads((OUT / "isotope-mode-derivatives-v4.json").read_text())[
            "isotopologues"
        ]
    }
    xyz = np.asarray(job.coordinates_angstrom) / BOHR_TO_ANGSTROM
    g0 = evaluate(job.symbols, xyz).gradient_hartree_per_bohr
    results = []
    for label in ("parent", "OD_NH2"):
        substitutions = {
            int(key): int(value)
            for key, value in derivatives[label]["substitutions"].items()
        }
        state = curvilinear_isotopologue_state_from_internal_field(
            job.field, job.b_matrix,
            isotopic_masses_amu(job.symbols, substitutions),
            CurvilinearIsotopologueDefinition(label, substitutions),
        )
        stencils = {}
        for step in STEPS:
            batch = prepare_modal_gradient_batch(
                xyz, state.modes_mw, state.masses_amu,
                np.full(len(state.frequencies_cm1), step),
            )
            gp = np.asarray([
                evaluate(job.symbols, point).gradient_hartree_per_bohr
                for point in batch.plus_bohr
            ])
            gm = np.asarray([
                evaluate(job.symbols, point).gradient_hartree_per_bohr
                for point in batch.minus_bohr
            ])
            stencils[step] = semidiagonal_cubic_from_modal_gradient_stencil(
                g0, gp, gm, state.modes_mw, state.masses_amu,
                batch.steps_sqrt_amu_bohr,
            ).cubic_fjkk_qmw
        full_delta = np.asarray(full_rows[label]["delta_MHz"])
        estimates = {}
        for name, cubic in (
            ("h_0.01", stencils[0.01]),
            ("h_0.02", stencils[0.02]),
            ("h_0.04", stencils[0.04]),
            ("richardson_0.01_0.02", (4 * stencils[0.01] - stencils[0.02]) / 3),
            ("richardson_0.02_0.04", (4 * stencils[0.02] - stencils[0.04]) / 3),
        ):
            row = curvilinear_deltabvib_from_semidiagonal_cubic(
                job.coordinates_angstrom, state, cubic
            )
            delta = np.asarray(row.delta_MHz)
            estimates[name] = {
                "delta_MHz": delta.tolist(),
                "minus_full_hessian_delta_MHz": (delta - full_delta).tolist(),
            }
        results.append({"label": label, "estimates": estimates})
        print(label, estimates["richardson_0.01_0.02"]["minus_full_hessian_delta_MHz"], flush=True)
    result = {
        "schema": "matrix.glycine_II.v4_isotope_EG_step_stability.v1",
        "steps_sqrt_amu_bohr": list(STEPS),
        "independent_scf_per_point": True,
        "isotopologues": results,
    }
    (OUT / "step-stability.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
