"""Prepare and verify reusable contractions for a native scaled-PES fit."""

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE / "packages").glob("*/src"))]
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.scaled_field_fit import ScaledGVPT2Evaluator
from matrix_trinity.targeted_polyads import _decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-directory", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.field_directory / "dual_level_field.npz"
    arrays = np.load(path)
    assignments = json.loads((args.field_directory / "assignments.json").read_text())
    reference = json.loads(args.reference.read_text(), object_hook=_decode)
    profile = reference["diagnostics"]["effective_operator_profile"]
    if (
        profile["resonance_policy"] != "gdv"
        or profile.get("polyad_excluded_modes")
        or profile.get("resonance_criteria")
    ):
        raise ValueError("precontracted evaluator requires the unexcluded native GDV policy")
    field = SonicVPT2Input(
        *(arrays[k] for k in ("f2", "f3", "f4", "g0", "g1", "g2")),
        float(arrays.get("pseudopotential_cm", 0)),
        quartic_coverage=assignments["quartic_coverage"],
        symmetry_actions=tuple(arrays["symmetry_actions"])
        if "symmetry_actions" in arrays
        else None,
    )
    options = {
        key: profile[key]
        for key in (
            "fermi_window_cm",
            "dd_window_cm",
            "martin_threshold_cm",
            "numerical_zero_cm",
            "denominator_tolerance_cm",
        )
        if key in profile
    }
    started = perf_counter()
    ev = ScaledGVPT2Evaluator(field, reference["states"], **options)
    preparation = perf_counter() - started
    h, diagnostics = ev.matrix(np.zeros(ev.n))
    error = 0.0
    for block in reference["blocks"]:
        ix = block["indices"]
        error = max(
            error, float(np.max(abs(h[np.ix_(ix, ix)] - np.asarray(block["hamiltonian_cm"]))))
        )
    if error > 1e-7:
        raise ValueError(f"fast operator differs from supplied native reference: {error}")
    started = perf_counter()
    ev.matrix(np.zeros(ev.n))
    warm = perf_counter() - started
    with (args.output / "compiled_evaluator.pickle").open("wb") as fp:
        pickle.dump(ev, fp, protocol=5)
    checks = dict(
        maximum_native_block_difference_cm=error,
        preparation_seconds=preparation,
        warm_evaluation_seconds=warm,
        diagnostics=diagnostics,
        field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(
            (CODE / "packages/matrix-trinity/src/matrix_trinity/scaled_field_fit.py").read_bytes()
        ).hexdigest(),
    )
    (args.output / "initial_matrix_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        main()
