"""Validate unchanged training parameters against uniform spin-adapted holdouts.

Both native predictions and PBE0 references are at zero temperature. This is
an independent transfer test of the 300 K-trained, temperature-independent
energy functional, not a relabeling of the earlier 300 K UKS certificate.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT / "packages").glob("*/src"))]
sys.path.insert(0, str(Path(__file__).parent))
from calibration_panel import iron_calibration_panel
from calibrate_spin_profile import NativeStates, atomic_json
from matrix_gfn2.spin_profile import SpinParameterProfile


def reference_passes(row, case, multiplicity):
    from pyscf.data.elements import charge as nuclear_charge

    selected = row.get("selected") or {}
    stability = selected.get("stability") or {}
    electrons = sum(nuclear_charge(a) for a in case["atoms"])-case["charge"]
    expected_counts = np.array([(electrons+multiplicity-1)/2, (electrons-multiplicity+1)/2])
    counts = np.asarray(selected.get("channel_electrons", []))
    curvature = stability.get("lowest_preconditioned_curvature", -np.inf)
    residual = stability.get("preconditioned_residual", np.inf)
    curvature_ok = bool(np.isfinite(curvature) and 0 <= residual <= 1e-7 and curvature-residual >= -1e-7)
    if stability.get("metric") == "physical":
        curvature = stability.get("lowest_curvature_hartree", -np.inf)
        residual = stability.get("residual_hartree", np.inf)
        curvature_ok = bool(np.isfinite(curvature) and 0 <= residual <= 1e-8 and curvature-residual > 1e-7)
    return bool(
        row.get("reference_qualified") and selected.get("converged")
        and np.isfinite(selected.get("energy_hartree", np.nan))
        and stability.get("status") == "stable"
        and 0 <= stability.get("orbital_gradient_maximum", np.inf) < 1e-6
        and curvature_ok
        and abs(selected.get("spin_square", np.inf)-(multiplicity**2-1)/4) < 1e-6
        and counts.shape == (2,) and np.max(abs(counts-expected_counts)) < 1e-8
    )


def audit_native_spin(states, case, multiplicity, parameters):
    row = states.calculate(case, multiplicity, parameters)
    path = states.directory / row["spin_parameter_sha256"] / (case["name"]+f"-m{multiplicity}.npz")
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if metadata["identity"]["source_sha256"] != row["request"]["source_sha256"]:
            raise ValueError("native spin audit source mismatch")
        for key, checksum in metadata["checksums"].items():
            value = archive[key]
            if value.dtype.kind not in "biuf" or not np.isfinite(value).all() or sha256(value.tobytes()).hexdigest() != checksum:
                raise ValueError("corrupted native spin-audit checkpoint")
        fields = metadata["payload"]["result"]["fields"]
        if not metadata["payload"]["stationary"] or not fields["converged"] or fields["energy_hartree"] != row["energy_hartree"]:
            raise ValueError("native spin audit requires its completed matching state")
        alpha, beta = [archive[fields[k]["array"]] for k in ("density_alpha", "density_beta")]
        overlap = archive[metadata["payload"]["overlap"]["array"]]
        counts = np.array([np.trace(d@overlap) for d in (alpha, beta)])
        spin_square = float(((counts[0]-counts[1])/2)**2 + counts.sum()/2 - np.trace(alpha@overlap@beta@overlap))
        target = (multiplicity**2-1)/4
        idempotency = max(float(np.max(abs(d@overlap@d-d))) for d in (alpha, beta))
        count_error = max(abs(np.array([archive[fields[k]["array"]].sum() for k in ("alpha_occupations", "beta_occupations")])-counts))
    return dict(
        case=case["name"], multiplicity=multiplicity, profile_sha256=row["spin_parameter_sha256"],
        checkpoint_sha256=sha256(path.read_bytes()).hexdigest(), spin_square=spin_square,
        target_spin_square=target, absolute_spin_square_error=abs(spin_square-target),
        channel_count_residual=float(count_error), ao_metric_idempotency_residual=idempotency,
        passed=bool(abs(spin_square-target) <= .1 and idempotency < 1e-7 and count_error < 1e-8),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--seed-states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise RuntimeError("spin qualification requires verified Oracle")
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(args.fit.read_text())
    inputs = frozen["inputs"]
    input_digest = sha256(json.dumps(inputs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if input_digest != frozen["inputs_sha256"] or frozen["holdout_used"]:
        raise ValueError("invalid frozen training fit")
    panel = iron_calibration_panel()
    if inputs["frozen_split"] != panel:
        raise ValueError("frozen holdout assignments changed")
    parameters = np.asarray(frozen["coefficients_hartree"])
    states = NativeStates(
        args.output / "states", maximum_profiles=2, seed_directory=args.seed_states,
        temperature_kelvin=0.0, seed_temperature_kelvin=(0.0, 300.0),
    )
    plan = dict(
        schema="matrix.spin.frozen-fit-spin-adapted-validation-plan.v1",
        frozen_fit_sha256=sha256(args.fit.read_bytes()).hexdigest(),
        coefficients_hartree=parameters.tolist(), cases=[c for c in panel if c["split"] == "holdout"],
        native_temperature_kelvin=0.0, reference_temperature_kelvin=0.0,
        reference_orbital_constraint="RKS singlets; ROKS open shells, uniformly across holdouts",
        criteria=dict(complete_cases=4,maximum_mae_ratio=0.9,maximum_error_deterioration_hartree=0.0015936),
        holdout_used_for_fit_or_selection=False,
    )
    plan_path = args.output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("spin-adapted validation plan changed")
    atomic_json(plan_path, plan)
    predictions, failures, native_diagnostics = [], [], []
    reference_fingerprints = []
    for case in plan["cases"]:
        # Acquire all native predictions under the frozen plan before reading
        # any new reference gap. No optimizer is present in this executor.
        try:
            baseline = states.gap(case, [0.0, 0.0])[0]
            candidate = states.gap(case, parameters)[0]
            for coefficients in ([0., 0.], parameters):
                for multiplicity in case["multiplicities"]:
                    diagnostic = audit_native_spin(states, case, multiplicity, coefficients)
                    native_diagnostics.append(diagnostic)
                    if not diagnostic["passed"]:
                        failures.append(dict(case=case["name"],reason="native spin/metric diagnostic gate",state=diagnostic))
            predictions.append(dict(case=case["name"], baseline_gap_hartree=baseline, candidate_gap_hartree=candidate))
        except RuntimeError as error:
            failures.append(dict(case=case["name"], reason=str(error)))
    atomic_json(args.output / "native-predictions.json", dict(predictions=predictions, failures=failures, diagnostics=native_diagnostics))
    if args.native_only:
        return
    evaluated = []
    for case in plan["cases"]:
        prediction = next((p for p in predictions if p["case"] == case["name"]), None)
        if prediction is None:
            continue
        references = []
        for multiplicity in case["multiplicities"]:
            path = args.references / (case["name"] + f"-m{multiplicity}.json")
            if not path.exists():
                raise RuntimeError("spin-adapted reference acquisition is incomplete")
            row = json.loads(path.read_text())
            request = row["request"]
            digest = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            if (
                request["case"] != case or request["multiplicity"] != multiplicity
                or digest != row["request_sha256"] or request["temperature_kelvin"] != 0.0
                or request["basis"] != "def2-tzvp" or request["grid_level"] != 3
                or request["method"] != "PBE0" or request["occupations"] != "integer"
                or request["density_fitting"] != "def2-universal-jkfit"
                or request["orbital_constraint"] != ("RKS" if multiplicity == 1 else "ROKS")
            ):
                raise ValueError("incompatible spin-adapted reference protocol")
            reference_fingerprints.append(dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest()))
            references.append(row)
        if not all(reference_passes(r, case, m) for r, m in zip(references, case["multiplicities"])):
            failures.append(dict(case=case["name"], reason="spin-adapted reference did not qualify"))
            continue
        gap = references[1]["selected"]["energy_hartree"] - references[0]["selected"]["energy_hartree"]
        evaluated.append(dict(prediction, reference_gap_hartree=gap,
                              baseline_error_hartree=prediction["baseline_gap_hartree"]-gap,
                              candidate_error_hartree=prediction["candidate_gap_hartree"]-gap))
    metrics = {}
    for version in ("baseline", "candidate"):
        errors = np.array([abs(p[version+"_error_hartree"]) for p in evaluated])
        metrics[version] = dict(mae_hartree=float(errors.mean()) if len(errors) else None,
                                maximum_error_hartree=float(errors.max()) if len(errors) else None)
    passed = bool(
        len(evaluated) == 4 and not failures and frozen["optimizer_converged"]
        and metrics["candidate"]["mae_hartree"] < .9 * metrics["baseline"]["mae_hartree"]
        and metrics["candidate"]["maximum_error_hartree"] <= metrics["baseline"]["maximum_error_hartree"] + .0015936
    )
    certificate = dict(
        schema="matrix.spin.frozen-fit-spin-adapted-validation.v1", plan=plan,
        reference_fingerprints=reference_fingerprints, predictions=evaluated,
        metrics=metrics, failures=failures, validation_gate=passed,
        native_source_sha256=states.source_sha256,
        native_spin_diagnostics=native_diagnostics,
        native_spin_diagnostic_gates=dict(maximum_absolute_spin_square_error=.1,
                                         maximum_metric_idempotency_residual=1e-7,
                                         maximum_channel_count_residual=1e-8),
        scope="frozen 300K-trained Fe energy profile tested on four independent zero-T spin-adapted PBE0 holdouts; no universal accuracy claim",
    )
    digest = sha256(json.dumps(certificate, sort_keys=True, allow_nan=False).encode()).hexdigest()
    profile = SpinParameterProfile(
        "MATRIX-Fe-spin-PBE0-TZVP-20261126", *parameters,
        status="validated" if passed else "rejected", qualification_sha256=digest,
    )
    atomic_json(args.output / "qualification.json", certificate)
    atomic_json(args.output / "profile.json", profile.to_dict())
    print(json.dumps(dict(metrics=metrics, validation_gate=passed, failures=failures)), flush=True)


if __name__ == "__main__":
    main()
