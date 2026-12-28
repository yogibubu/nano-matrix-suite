"""Fit the minimum identifiable Fe profile, then evaluate a frozen holdout set.

References are qualified PBE0/TZVP Mermin states at 300 K: spin-restricted
singlets and unrestricted fixed-channel open-shell states. Holdout
energies never enter model selection or parameter optimization. Runtime states
and logs stay outside the source tree; only a compact certificate is exported.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT / "packages").glob("*/src"))]
sys.path.insert(0, str(Path(__file__).parent))
from calibration_panel import iron_calibration_panel
from matrix_gfn2 import SpinPolarizedGFN2Calculator
from matrix_gfn2.spin_profile import SpinParameterProfile
from matrix_gfn2.spin_checkpoint import SpinCheckpoint
from matrix_gfn2.spin_polarized import spin_parameter_profile


def atomic_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class NativeStates:
    def __init__(self, directory, maximum_profiles=24, seed_directory=None,
                 temperature_kelvin=300.0, seed_temperature_kelvin=None):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.maximum_profiles = maximum_profiles
        self.profiles = set()
        self.warm = {}
        self.seed_directory = seed_directory
        self.temperature_kelvin = float(temperature_kelvin)
        self.seed_temperature_kelvin = seed_temperature_kelvin

    def checkpoint_seed(self, path, expected_identity):
        """Reuse numeric densities across source revisions as guesses only.

        Geometry, model, state, controls and every numeric checksum must match.
        A fresh fixed-point calculation certifies all output properties under
        the current source; no old energy or sensitivity is accepted as output.
        """
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            old = dict(metadata["identity"])
            expected = dict(expected_identity)
            for key in ("source_sha256", "initial_density_sha256"):
                old.pop(key, None)
                expected.pop(key, None)
            if old != expected:
                raise ValueError("incompatible native density seed scientific identity")
            for key, checksum in metadata["checksums"].items():
                value = archive[key]
                if (
                    value.dtype.kind not in "biuf" or not np.isfinite(value).all()
                    or sha256(value.tobytes()).hexdigest() != checksum
                ):
                    raise ValueError("corrupted native density seed")
            payload = metadata["payload"]
            state = payload["result"]
            if not payload["stationary"] or state["type"] != "SpinPolarizedGFN2Result" or not state["fields"]["converged"]:
                raise ValueError("native density seed must be a completed dense state")
            fields = state["fields"]
            density = tuple(archive[fields[key]["array"]].copy() for key in ("density_alpha", "density_beta"))
        return density, dict(
            path=str(path),
            checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
            source_sha256=metadata["identity"]["source_sha256"],
            reused_as="initial density only; properties requalified under current source",
        )

    def calculate(self, case, multiplicity, coefficients):
        profile = SpinParameterProfile(
            "Fe-calibration-candidate", float(coefficients[0]), float(coefficients[1])
        )
        digest = profile.fingerprint
        self.profiles.add(digest)
        if len(self.profiles) > self.maximum_profiles:
            raise RuntimeError("declared 24-profile calibration budget exhausted")
        folder = self.directory / digest
        folder.mkdir(exist_ok=True)
        name = case["name"] + f"-m{multiplicity}"
        record = folder / (name + ".json")
        checkpoint = folder / (name + ".npz")
        options = dict(
            charge=case["charge"],
            multiplicity=multiplicity,
            temperature_kelvin=self.temperature_kelvin,
            density_solver="diagonalization",
            maximum_scf_iterations=500,
            scf_energy_tolerance_hartree=1.0e-12,
            scf_wavefunction_tolerance_electron=1.0e-10,
        )
        calc = SpinPolarizedGFN2Calculator(case["atoms"], spin_profile=profile, **options)
        identity = SpinCheckpoint(
            calc,
            case["coordinates_angstrom"],
            checkpoint,
            controls=dict(follow_instability=False, recover_scf=True),
        )
        self.source_sha256 = identity.identity["source_sha256"]
        request = dict(
            case=case,
            multiplicity=multiplicity,
            profile=profile.to_dict(),
            source_sha256=identity.identity["source_sha256"],
        )
        if self.temperature_kelvin != 300.0:
            request["temperature_kelvin"] = self.temperature_kelvin
        key = sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if record.exists():
            cached = json.loads(record.read_text())
            if cached["request_sha256"] != key:
                raise ValueError("incompatible native calibration record")
            return cached
        # Each geometry/state owns a continuous seed path across parameter
        # trials. Persistent scientific checkpoints retain the actual seed hash.
        seed = self.warm.get(name)
        seed_provenance = None
        if seed is None and self.seed_directory is not None:
            source = self.seed_directory / digest / (name + ".npz")
            if source.exists():
                seed_identity = dict(identity.identity)
                if self.seed_temperature_kelvin is not None:
                    allowed = self.seed_temperature_kelvin
                    if isinstance(allowed, (tuple, list)):
                        with np.load(source, allow_pickle=False) as archive:
                            seed_temperature = json.loads(str(archive["metadata"]))["identity"]["options"]["temperature_kelvin"]
                        if seed_temperature not in allowed:
                            raise ValueError("native density seed temperature is not authorized")
                    else:
                        seed_temperature = allowed
                    seed_identity["options"] = dict(
                        identity.identity["options"], temperature_kelvin=seed_temperature
                    )
                seed, seed_provenance = self.checkpoint_seed(source, seed_identity)
                seed_provenance["requested_temperature_kelvin"] = self.temperature_kelvin
        result = calc.evaluate(
            case["coordinates_angstrom"],
            compute_gradient=False,
            initial_density_matrices=seed,
            checkpoint_path=checkpoint,
            recover_scf=True,
        )
        gradient = calc.spin_parameter_gradient(case["coordinates_angstrom"], result=result)
        stability = None
        if self.temperature_kelvin == 0:
            from matrix_gfn2.spin_hessian import SpinHessianOperator
            from matrix_gfn2.spin_orbital_solver import integer_orbital_stability

            operator = SpinHessianOperator(calc, case["coordinates_angstrom"], result)
            stability = integer_orbital_stability(
                operator.result, operator.kernel, restricted_singlet=multiplicity == 1
            )
            if stability["status"] != "stable":
                raise RuntimeError("native zero-T orbital stability did not qualify: " + repr(stability))
        self.warm[name] = (result.density_alpha, result.density_beta)
        payload = dict(
            request=request,
            request_sha256=key,
            converged=result.converged,
            energy_hartree=result.energy_hartree,
            parameter_gradient=gradient["gradient"],
            coordination=gradient["coordination"],
            shell_magnetization=gradient["shell_magnetization"],
            density_residual=result.density_residual,
            spin_parameter_sha256=result.spin_parameter_sha256,
            seed_checkpoint=seed_provenance,
            density_solver=result.density_solver,
            orbital_stability=stability,
            electronic_quality=result.electronic_quality,
        )
        atomic_json(record, payload)
        return payload

    def gap(self, case, coefficients):
        lo, hi = [self.calculate(case, m, coefficients) for m in case["multiplicities"]]
        return hi["energy_hartree"] - lo["energy_hartree"], np.subtract(
            hi["parameter_gradient"], lo["parameter_gradient"]
        )


def linear_model_selection(sensitivities, targets, regularization=0.05):
    """Training-only leave-one-complex-out selection with a declared ridge."""
    reports = []
    for model in ("constant-dd", "coordination-dd"):
        design = (
            sensitivities[:, 0:1]
            if model == "constant-dd"
            else np.column_stack((sensitivities[:, 0] - sensitivities[:, 1], sensitivities[:, 1]))
        )
        errors = []
        for omitted in range(len(targets)):
            keep = np.arange(len(targets)) != omitted
            a = design[keep]
            b = targets[keep]
            coefficients = np.linalg.solve(a.T @ a + regularization * np.eye(a.shape[1]), a.T @ b)
            base = spin_parameter_profile()[0]["constants"]["26"][5]
            coefficients = np.clip(coefficients, -0.1 - base, -1.0e-6 - base)
            errors.append(float(design[omitted] @ coefficients - targets[omitted]))
        singular = np.linalg.svd(design, compute_uv=False)
        reports.append(
            dict(
                model=model,
                leave_one_out_mae_hartree=float(np.mean(abs(np.array(errors)))),
                rank=int(np.linalg.matrix_rank(design)),
                singular_values=singular.tolist(),
            )
        )
    best = reports[0]
    if (
        reports[1]["rank"] == 2
        and reports[1]["leave_one_out_mae_hartree"] < 0.9 * best["leave_one_out_mae_hartree"]
    ):
        best = reports[1]
    return best["model"], reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-states", type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise RuntimeError("spin calibration is authorized only on verified Oracle")
    args.output.mkdir(parents=True, exist_ok=True)
    cases = iron_calibration_panel()
    references = {}
    reference_provenance = []
    excluded = []
    for case in cases:
        rows = []
        for multiplicity in case["multiplicities"]:
            path = args.references / (case["name"] + f"-m{multiplicity}.json")
            if not path.exists():
                raise RuntimeError("reference acquisition is incomplete: " + str(path))
            row = json.loads(path.read_text())
            request = row["request"]
            expected_hash = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            if request["case"] != case or request["multiplicity"] != multiplicity:
                raise ValueError("PBE0 reference geometry/state does not match the frozen panel")
            if expected_hash != row["request_sha256"]:
                raise ValueError("PBE0 reference request fingerprint mismatch")
            settings = request["settings"]
            if (
                settings["basis"].lower() != "def2-tzvp"
                or settings["temperature_kelvin"] != 300.0
                or settings["grid_level"] != 3
                or settings.get("density_fitting") != "def2-universal-jkfit"
            ):
                raise ValueError("PBE0 reference protocol does not match the calibration")
            if multiplicity == 1 and request.get("state_space") != "spin-restricted-singlet-Mermin-v1":
                raise ValueError("unrestricted MS=0 states cannot be fitted as singlet references")
            reference_provenance.append(dict(
                case=case["name"], multiplicity=multiplicity,
                record_sha256=sha256(path.read_bytes()).hexdigest(),
                request_sha256=row["request_sha256"],
            ))
            rows.append(row)
        if not all(r["reference_qualified"] for r in rows):
            excluded.append(
                dict(
                    case=case["name"],
                    split=case["split"],
                    reason="PBE0 reference did not pass convergence/stability",
                )
            )
            continue
        # A stationary UKS solution at fixed MS can still have substantial
        # spin contamination. These pre-fit diagnostic gates prevent fitting
        # such a solution under the name of a well-defined spin multiplet.
        spin_failures = []
        for row in rows:
            selected = row["selected"]
            spin = (row["request"]["multiplicity"] - 1) / 2.0
            deviation = abs(selected["spin_square_wick_estimate"] - spin * (spin + 1))
            if deviation > 0.1 or selected["thermal_occupation_variance"] > 0.01:
                spin_failures.append(dict(
                    multiplicity=row["request"]["multiplicity"],
                    spin_square_deviation=deviation,
                    occupation_variance=selected["thermal_occupation_variance"],
                ))
        if spin_failures:
            excluded.append(dict(
                case=case["name"], split=case["split"],
                reason="PBE0 spin-purity/thermal diagnostic gate", states=spin_failures,
            ))
            continue
        references[case["name"]] = (
            rows[1]["selected"]["energy_hartree"] - rows[0]["selected"]["energy_hartree"]
        )
    train = [c for c in cases if c["split"] == "train" and c["name"] in references]
    holdout = [c for c in cases if c["split"] == "holdout" and c["name"] in references]
    if len(train) < 3:
        raise RuntimeError(
            "at least three independently qualified training gaps are required; no fit performed"
        )
    states = NativeStates(args.output / "states", seed_directory=args.seed_states)
    baseline = {}
    sensitivities = []
    targets = []
    # Holdout predictions are deliberately deferred until model/parameters are frozen.
    for case in train:
        gap, gradient = states.gap(case, [0.0, 0.0])
        baseline[case["name"]] = gap
        sensitivities.append(gradient)
        targets.append(references[case["name"]] - gap)
    sensitivities = np.array(sensitivities)
    targets = np.array(targets)
    model, selection = linear_model_selection(sensitivities, targets)
    evaluations = {}

    def physical_parameters(x):
        return np.array([x[0], 0.0]) if model == "constant-dd" else np.array([x[0], x[1] - x[0]])

    def evaluate(x):
        key = tuple(float(v) for v in x)
        if key not in evaluations:
            parameters = physical_parameters(x)
            errors = []
            jac = []
            for case in train:
                gap, gradient = states.gap(case, parameters)
                errors.append((gap - references[case["name"]]) / 0.01)
                jac.append(
                    np.asarray(
                        gradient[:1]
                        if model == "constant-dd"
                        else [gradient[0] - gradient[1], gradient[1]]
                    )
                    / 0.01
                )
            # Ridge is specified before holdout inspection; it favors the
            # smallest parameter displacement compatible with training gaps.
            errors = np.r_[errors, np.sqrt(0.05) * np.array(x) / 0.02]
            jac = np.vstack((jac, np.sqrt(0.05) / 0.02 * np.eye(len(x))))
            evaluations[key] = (errors, jac)
        return evaluations[key]

    dimension = 1 if model == "constant-dd" else 2
    frozen_inputs = dict(
        source_sha256=states.source_sha256,
        training_references=[p for p in reference_provenance if p["case"] in {c["name"] for c in train}],
        frozen_split=cases,
        model=model,
        training_sensitivities=sensitivities.tolist(),
        training_targets=targets.tolist(),
        regularization=0.05,
        energy_scale_hartree=0.01,
        parameter_scale_hartree=0.02,
        maximum_evaluations=12,
    )
    frozen_key = sha256(json.dumps(frozen_inputs, sort_keys=True, allow_nan=False).encode()).hexdigest()
    frozen_path = args.output / "frozen-fit.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if frozen["inputs_sha256"] != frozen_key:
            raise ValueError("frozen training fit no longer matches its source or references")
        fitted = SimpleNamespace(success=frozen["optimizer_converged"], message=frozen["optimizer_message"])
        parameters = np.asarray(frozen["coefficients_hartree"])
        evaluation_count = frozen["unique_parameter_evaluations"]
    else:
        fitted = least_squares(
            lambda x: evaluate(x)[0],
            np.zeros(dimension),
            jac=lambda x: evaluate(x)[1],
            bounds=(
                -0.1 - spin_parameter_profile()[0]["constants"]["26"][5],
                -1.0e-6 - spin_parameter_profile()[0]["constants"]["26"][5],
            ),
            max_nfev=12,
            ftol=1.0e-7,
            gtol=1.0e-7,
            xtol=1.0e-7,
        )
        parameters = physical_parameters(fitted.x)
        evaluation_count = len(evaluations)
        atomic_json(frozen_path, dict(
            schema="matrix.gfn2.Fe-spin-frozen-fit.v1",
            inputs=frozen_inputs,
            inputs_sha256=frozen_key,
            coefficients_hartree=parameters.tolist(),
            optimizer_converged=bool(fitted.success),
            optimizer_message=fitted.message,
            unique_parameter_evaluations=evaluation_count,
            holdout_used=False,
        ))
    predictions = []
    for case in cases:
        if case["name"] not in references:
            continue
        base = baseline.get(case["name"])
        if base is None:
            base = states.gap(case, [0.0, 0.0])[0]
        candidate = states.gap(case, parameters)[0]
        predictions.append(
            dict(
                case=case["name"],
                split=case["split"],
                reference_gap_hartree=references[case["name"]],
                baseline_gap_hartree=base,
                candidate_gap_hartree=candidate,
                baseline_error_hartree=base - references[case["name"]],
                candidate_error_hartree=candidate - references[case["name"]],
            )
        )
    metrics = {}
    for split in ("train", "holdout"):
        rows = [r for r in predictions if r["split"] == split]
        metrics[split] = {}
        for version in ("baseline", "candidate"):
            values = np.array([abs(r[version + "_error_hartree"]) for r in rows])
            metrics[split][version] = dict(
                mae_hartree=float(np.mean(values)) if len(values) else None,
                maximum_error_hartree=float(np.max(values)) if len(values) else None,
            )
    complete = len(holdout) == 4 and len(train) == 4
    improved = bool(
        complete
        and metrics["holdout"]["candidate"]["mae_hartree"]
        < 0.9 * metrics["holdout"]["baseline"]["mae_hartree"]
        and metrics["holdout"]["candidate"]["maximum_error_hartree"]
        <= metrics["holdout"]["baseline"]["maximum_error_hartree"] + 0.0015936
    )
    qualification = dict(
        schema="matrix.gfn2.Fe-spin-calibration.v1",
        selected_model=model,
        selection=selection,
        parameter_order=["dd_offset_hartree", "dd_cn_amplitude_hartree"],
        coefficients_hartree=parameters.tolist(),
        training_sensitivities=sensitivities.tolist(),
        metrics=metrics,
        predictions=predictions,
        excluded=excluded,
        frozen_split=cases,
        reference_protocol="PBE0/def2-TZVP, grid3, 300K; restricted singlets, unrestricted fixed-channel open-shell states; sector-specific Mermin stability",
        reference_provenance=reference_provenance,
        reference_spin_diagnostic_gates=dict(
            maximum_absolute_wick_s2_deviation=0.1,
            maximum_thermal_occupation_variance=0.01,
            interpretation="diagnostic exclusions; not an exact spin-eigenfunction certificate",
        ),
        optimizer_converged=bool(fitted.success),
        optimizer_message=fitted.message,
        unique_parameter_evaluations=evaluation_count,
        frozen_fit_inputs_sha256=frozen_key,
        maximum_profiles=24,
        maximum_parameter_evaluations=12,
        holdout_used_for_model_selection=False,
        validation_gate=bool(improved and fitted.success),
        coverage_complete=complete,
        scope="Fe molecular fixed-count spin gaps relative to this PBE0 protocol; not a universal or experimental accuracy claim",
    )
    certificate = sha256(
        json.dumps(qualification, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    profile = SpinParameterProfile(
        "MATRIX-Fe-spin-PBE0-TZVP-20261126",
        *parameters,
        status="validated" if qualification["validation_gate"] else "rejected",
        qualification_sha256=certificate,
    )
    atomic_json(args.output / "qualification.json", qualification)
    atomic_json(args.output / "profile.json", profile.to_dict())
    print(
        json.dumps(
            dict(
                profile=profile.to_dict(),
                metrics=metrics,
                validation_gate=qualification["validation_gate"],
            ),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
