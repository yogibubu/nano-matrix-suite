"""Evidence-based audit of a transition-state exploration campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from matrix_chem import (
    TS_CAMPAIGN_OUTCOME_NO_TRANSITION_STATE,
    validate_transition_state_exploration_campaign,
)

from .ts_tier_contract import (
    transition_state_tier_for_result_schema,
    transition_state_tier_is_complete,
)


TS_EXPLORATION_AUDIT_SCHEMA = "matrix.keymaker.ts_exploration_audit.v1"
TS_PATH_DECOMPOSITION_AUDIT_SCHEMA = (
    "matrix.keymaker.ts_path_decomposition_audit.v1"
)
TS_QUALIFIED_BASELINE_SCHEMA = (
    "matrix.keymaker.ts_exploration_qualified_baseline.v1"
)


def audit_transition_state_campaign(
    campaign_definition: Path | str,
    campaign_directory: Path | str,
    *,
    output_directory: Path | str,
) -> dict[str, object]:
    """Classify cases from scientific result payloads, never process return codes."""

    definition_path = Path(campaign_definition).expanduser().resolve()
    root = Path(campaign_directory).expanduser().resolve()
    target = Path(output_directory).expanduser().resolve()
    definition = _read_object(definition_path)
    validate_transition_state_exploration_campaign(definition)
    cases = definition.get("cases")
    if not isinstance(cases, list):
        raise ValueError("campaign definition contains no cases")
    if not root.is_dir():
        raise ValueError(f"campaign directory does not exist: {root}")
    if target.exists():
        raise FileExistsError(f"campaign audit directory already exists: {target}")

    case_ids = tuple(str(raw["case_id"]) for raw in cases if isinstance(raw, Mapping))
    case_directories = _resolve_case_directories(root, case_ids)
    default_outcome = str(definition["default_expected_outcome"])
    records = []
    for raw_case in cases:
        if not isinstance(raw_case, Mapping):
            raise ValueError("invalid campaign case")
        case_id = str(raw_case["case_id"])
        case_dir = case_directories.get(case_id)
        expected_outcome = str(raw_case.get("expected_outcome", default_outcome))
        records.append(
            _audit_case(raw_case, case_dir, root, expected_outcome=expected_outcome)
        )

    reciprocal_by_id = {
        str(raw["case_id"]): str(raw["reciprocal_case_id"])
        for raw in cases
        if isinstance(raw, Mapping) and raw.get("reciprocal_case_id")
    }
    by_id = {str(record["case_id"]): record for record in records}
    for case_id, reciprocal_id in reciprocal_by_id.items():
        record = by_id[case_id]
        reciprocal = by_id.get(reciprocal_id)
        if (
            record["endpoint_minima_verified"] is False
            and reciprocal is not None
            and reciprocal["endpoint_minima_verified"] is True
        ):
            record["endpoint_minima_verified"] = True
            record["endpoint_evidence_case"] = reciprocal_id
        if (
            record["classification"]
            not in {
                "QUALIFIED",
                "QUALIFIED_MULTISTEP_PATH",
                "QUALIFIED_BY_RECIPROCAL_PATH",
            }
            and reciprocal is not None
            and reciprocal["classification"]
            in {"QUALIFIED", "QUALIFIED_MULTISTEP_PATH"}
            and _reciprocal_pair_identity_matches(record, reciprocal)
        ):
            record["classification"] = "QUALIFIED_BY_RECIPROCAL_PATH"
            record["reciprocal_evidence_case"] = reciprocal_id

    counts: dict[str, int] = {}
    for record in records:
        classification = str(record["classification"])
        counts[classification] = counts.get(classification, 0) + 1
    payload = {
        "schema": TS_EXPLORATION_AUDIT_SCHEMA,
        "campaign_id": definition.get("campaign_id"),
        "campaign_definition": str(definition_path),
        "campaign_directory": str(root),
        "classification_policy": (
            "RESULT_SCHEMAS_AND_SCIENTIFIC_ACCEPTANCE_ONLY; "
            "STAGE_RETURN_CODES_AND_SUPERSEDED_FAILURES_IGNORED"
        ),
        "summary": counts,
        "cases": records,
    }
    target.mkdir(parents=True)
    json_path = target / "campaign-audit.json"
    markdown_path = target / "campaign-audit.md"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(_render_markdown(payload), encoding="utf-8")
    return payload


def validate_transition_state_qualified_baseline(
    audit: Mapping[str, object], baseline: Path | str
) -> None:
    """Reject a loss of any frozen scientific qualification invariant."""

    baseline_path = Path(baseline).expanduser().resolve()
    expected = _read_object(baseline_path)
    if expected.get("schema") != TS_QUALIFIED_BASELINE_SCHEMA:
        raise ValueError("unsupported transition-state qualification baseline")
    if expected.get("campaign_id") != audit.get("campaign_id"):
        raise ValueError("transition-state qualification baseline belongs to another campaign")
    cases = expected.get("accepted_cases")
    records = audit.get("cases")
    if not isinstance(cases, list) or not isinstance(records, list):
        raise ValueError("invalid transition-state qualification baseline")
    observed = {
        str(record["case_id"]): record
        for record in records
        if isinstance(record, Mapping) and "case_id" in record
    }
    failures: list[str] = []
    for raw_case in cases:
        if not isinstance(raw_case, Mapping):
            raise ValueError("invalid accepted-case baseline record")
        case_id = str(raw_case["case_id"])
        record = observed.get(case_id)
        if record is None:
            failures.append(f"{case_id}: missing from campaign audit")
            continue
        if record.get("classification") != raw_case.get("classification"):
            failures.append(
                f"{case_id}: classification {record.get('classification')!r} "
                f"!= {raw_case.get('classification')!r}"
            )
        if record.get("endpoint_minima_verified") is not True:
            failures.append(f"{case_id}: endpoint minima are no longer verified")
        reciprocal = raw_case.get("required_reciprocal_evidence_case")
        if reciprocal is not None and record.get("reciprocal_evidence_case") != reciprocal:
            failures.append(f"{case_id}: reciprocal-path evidence changed")
        if raw_case.get("required_path_decomposition") is True and not isinstance(
            record.get("path_decomposition"), Mapping
        ):
            failures.append(f"{case_id}: multistep path decomposition is missing")
        observed_saddles = record.get("saddles")
        if not isinstance(observed_saddles, list):
            failures.append(f"{case_id}: saddle records are missing")
            continue
        requirements = raw_case.get("saddles", [])
        if not isinstance(requirements, list):
            raise ValueError("invalid saddle baseline requirements")
        for requirement in requirements:
            if not isinstance(requirement, Mapping):
                raise ValueError("invalid saddle baseline requirement")
            role = str(requirement["role"])
            candidates = [
                saddle
                for saddle in observed_saddles
                if isinstance(saddle, Mapping) and saddle.get("role") == role
            ]
            if not candidates:
                failures.append(f"{case_id}: required saddle role {role} is missing")
                continue
            saddle = min(candidates, key=lambda value: int(value["iterations"]))
            maximum = int(requirement["maximum_iterations"])
            if int(saddle.get("iterations", maximum + 1)) > maximum:
                failures.append(
                    f"{case_id}/{role}: iteration count exceeds frozen maximum {maximum}"
                )
            if int(saddle.get("exact_hessian_index", -1)) != 1:
                failures.append(f"{case_id}/{role}: exact Hessian index is not one")
            if requirement.get("irc_required") is True and saddle.get(
                "irc_verified"
            ) is not True:
                failures.append(f"{case_id}/{role}: IRC qualification was lost")
    if failures:
        raise ValueError("transition-state qualification regression:\n" + "\n".join(failures))


def _audit_case(
    case: Mapping[str, object],
    case_dir: Path | None,
    campaign_root: Path,
    *,
    expected_outcome: str,
) -> dict[str, object]:
    case_id = str(case["case_id"])
    if case_dir is None:
        classification = (
            "NOT_RUN_NEGATIVE_CONTROL"
            if expected_outcome == TS_CAMPAIGN_OUTCOME_NO_TRANSITION_STATE
            else "MISSING_CASE_DIRECTORY"
        )
        return {
            "case_id": case_id,
            "reaction_class_id": case.get("reaction_class_id"),
            "system": case.get("system"),
            "expected_outcome": expected_outcome,
            "classification": classification,
            "endpoint_minima_verified": False,
            "highest_completed_tier": None,
            "highest_attempted_tier": None,
            "saddles": [],
            "evidence": [],
        }

    artifacts = []
    for path in sorted(case_dir.rglob("*.json")):
        try:
            payload = _read_object(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        schema = str(payload.get("schema", ""))
        if schema.startswith("matrix.keymaker.ts_"):
            artifacts.append((path, payload))

    endpoint_results = [
        (path, payload)
        for path, payload in artifacts
        if payload.get("status") == "ENDPOINTS_READY_FOR_PATH_REBUILD"
        and _endpoints_are_exact_minima(payload)
    ]
    endpoint_verified = bool(endpoint_results)

    completed_tiers = set()
    attempted_tiers = set()
    for _, payload in artifacts:
        schema = str(payload.get("schema", ""))
        status = str(payload.get("status", ""))
        tier = transition_state_tier_for_result_schema(schema)
        if tier is None:
            continue
        attempted_tiers.add(tier)
        if transition_state_tier_is_complete(tier, status):
            completed_tiers.add(tier)

    exploitations = [
        (path, payload)
        for path, payload in artifacts
        if payload.get("schema") == "matrix.keymaker.ts_guess_exploitation_result.v1"
        and payload.get("status")
        == "STANDARD_TS_EXPLOITATION_COMPLETE_EXACT_INDEX_ONE"
        and payload.get("exact_final_hessian") is True
        and int(payload.get("final_hessian_index", -1)) == 1
    ]
    verified_ircs = [
        (path, payload)
        for path, payload in artifacts
        if payload.get("schema")
        in {
            "matrix.keymaker.ts_guess_irc_result.v1",
            "matrix.keymaker.ts_guess_irc_continuation_result.v1",
        }
        and payload.get("status") in {
            "BIDIRECTIONAL_IRC_VERIFIED_TO_DECLARED_MINIMA",
            "CONTINUED_BIDIRECTIONAL_IRC_VERIFIED_TO_DECLARED_MINIMA",
        }
        and _irc_targets_verified(payload)
    ]
    failure_messages = tuple(
        str(payload.get("message", ""))
        for _, payload in artifacts
        if str(payload.get("schema", "")).endswith("_failure.v1")
    )
    higher_index_structures = []
    for path, payload in artifacts:
        if not str(payload.get("schema", "")).endswith("_failure.v1"):
            continue
        if completed_tiers and _failure_lineage_tier(path) < max(completed_tiers):
            continue
        physical = _physical_hessian_diagnosis(path)
        if physical is not None and int(physical["index"]) > 1:
            higher_index_structures.append(
                {"failure": _relative(path, campaign_root), **physical}
            )
    saddles = []
    for path, payload in exploitations:
        relative_path = _relative(path, campaign_root)
        role = (
            "PATH_DECOMPOSITION_COMPONENT"
            if "/path-decomposition/" in f"/{relative_path}"
            else "PRIMARY_CASE_SADDLE"
        )
        matching = [
            irc_path
            for irc_path, irc in verified_ircs
            if _same_exploitation_lineage(path, irc, campaign_root)
        ]
        saddles.append(
            {
                "exploitation_result": relative_path,
                "role": role,
                "iterations": int(payload["iterations"]),
                "energy_evaluations": int(payload["energy_evaluations"]),
                "gradient_evaluations": int(payload["gradient_evaluations"]),
                "exact_hessian_index": 1,
                "irc_verified": bool(matching),
                "irc_results": [
                    _relative(value, campaign_root) for value in matching
                ],
            }
        )

    decomposition = _accepted_path_decomposition(artifacts, campaign_root)
    if any(
        bool(saddle["irc_verified"])
        and saddle["role"] == "PRIMARY_CASE_SADDLE"
        for saddle in saddles
    ):
        classification = "QUALIFIED"
    elif decomposition is not None:
        classification = "QUALIFIED_MULTISTEP_PATH"
    elif saddles and any(
        "IRC endpoints do not match the declared minima" in message
        or "IRC did not recover the two declared minima" in message
        for message in failure_messages
    ):
        classification = "EXACT_SADDLE_WRONG_CONNECTIVITY"
    elif saddles:
        classification = "EXACT_INDEX_ONE_IRC_PENDING"
    elif any("did not converge: max_steps" in message for message in failure_messages):
        classification = "EXPLOITATION_NOT_CONVERGED_WITHIN_50_STEPS"
    elif higher_index_structures:
        classification = "HIGHER_INDEX_PATH_DECOMPOSITION_REQUIRED"
    elif any(
        "exact IRC initiation requires one negative" in message
        or "failed exact index-one verification" in message
        for message in failure_messages
    ):
        classification = "EXPLOITATION_EXACT_INDEX_MISMATCH"
    elif any(
        "freezing string did not close within its nominal-node safety bound"
        in message
        for message in failure_messages
    ):
        classification = "TIER2_SAFETY_BOUND_REACHED"
    elif completed_tiers:
        classification = "READY_FOR_EXPLOITATION"
    elif attempted_tiers:
        classification = "ESCALATION_REQUIRED"
    elif endpoint_verified:
        classification = "EXPLORATION_REQUIRED"
    else:
        classification = "ENDPOINT_VALIDATION_REQUIRED"

    evidence = [
        _relative(path, campaign_root) for path, _ in endpoint_results
    ]
    evidence.extend(
        _relative(path, campaign_root) for path, _ in exploitations
    )
    evidence.extend(
        _relative(path, campaign_root) for path, _ in verified_ircs
    )
    record = {
        "case_id": case_id,
        "reaction_class_id": case.get("reaction_class_id"),
        "system": case.get("system"),
        "expected_outcome": expected_outcome,
        "classification": classification,
        "endpoint_minima_verified": endpoint_verified,
        "highest_completed_tier": max(completed_tiers) if completed_tiers else None,
        "highest_attempted_tier": max(attempted_tiers) if attempted_tiers else None,
        "saddles": saddles,
        "evidence": sorted(set(evidence)),
    }
    endpoint_pair_identity = _case_endpoint_pair_identity(case_dir)
    if endpoint_pair_identity is not None:
        record["endpoint_pair_identity_sha256"] = endpoint_pair_identity
    if decomposition is not None:
        record["path_decomposition"] = decomposition
    if higher_index_structures:
        record["higher_index_structures"] = higher_index_structures
    return record


def _resolve_case_directories(root: Path, case_ids: Sequence[str]) -> dict[str, Path]:
    """Resolve arbitrary case identifiers without naming-prefix conventions."""

    directories = tuple(path for path in root.iterdir() if path.is_dir())
    resolved: dict[str, Path] = {}
    for case_id in case_ids:
        matches = tuple(
            path
            for path in directories
            if path.name == case_id or path.name.startswith(f"{case_id}_")
        )
        if len(matches) > 1:
            raise ValueError(
                f"campaign case {case_id} has ambiguous result directories: "
                + ", ".join(path.name for path in matches)
            )
        if matches:
            resolved[case_id] = matches[0]
    return resolved


def _failure_lineage_tier(path: Path) -> int:
    value = path.as_posix()
    if "/complete-string/" in value:
        return 3
    if "/freezing-string/" in value:
        return 2
    if "/orthogonal-relaxation/" in value or "/tier1-" in value:
        return 1
    return 0


def _case_endpoint_pair_identity(case_directory: Path | None) -> str | None:
    if case_directory is None:
        return None
    identities: set[str] = set()
    for path in case_directory.rglob("guess-manifest.json"):
        try:
            payload = _read_object(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        value = str(payload.get("endpoint_pair_identity_sha256", "")).strip()
        if value:
            identities.add(value)
    if len(identities) > 1:
        raise ValueError(
            f"case {case_directory.name} contains contradictory endpoint-pair identities"
        )
    return next(iter(identities), None)


def _reciprocal_pair_identity_matches(
    first: Mapping[str, object], second: Mapping[str, object]
) -> bool:
    left = first.get("endpoint_pair_identity_sha256")
    right = second.get("endpoint_pair_identity_sha256")
    # Legacy campaigns predate the key.  Newly generated reciprocal records
    # must both carry it and match exactly.
    if left is None and right is None:
        return True
    return left is not None and left == right


def _physical_hessian_diagnosis(
    failure_path: Path,
) -> dict[str, object] | None:
    """Count all physical modes when a failed exploitation left an exact Hessian."""

    hessian_path = failure_path.parent / "link" / "final_cartesian_hessian.json"
    if not hessian_path.is_file():
        return None
    try:
        payload = _read_object(hessian_path)
        atoms = tuple(str(value) for value in payload["atoms"])
        coordinates = np.asarray(payload["coordinates_angstrom"], dtype=float)
        hessian = np.asarray(payload["hessian"], dtype=float)
        from matrix_chem.average_atomic_masses import atomic_mass
        from matrix_chem.topology.elements import atomic_number
        from matrix_qm import cartesian_normal_modes_from_hessian

        masses = np.asarray(
            [atomic_mass(int(atomic_number(atom) or 0)) for atom in atoms],
            dtype=float,
        )
        modes = cartesian_normal_modes_from_hessian(
            hessian,
            masses,
            coordinates * 1.8897261254578281,
            source=f"TS exploration audit {hessian_path}",
        )
    except (KeyError, TypeError, ValueError, OSError):
        return None
    frequencies = np.asarray(modes.frequencies_cm, dtype=float)
    negative = frequencies[frequencies < -1.0e-6]
    return {
        "index": int(negative.size),
        "negative_frequencies_cm-1": [float(value) for value in negative],
        "hessian": str(hessian_path.resolve()),
        "classification_policy": "ALL_PROJECTED_MASS_WEIGHTED_CARTESIAN_MODES",
    }


def _endpoints_are_exact_minima(payload: Mapping[str, object]) -> bool:
    endpoints = payload.get("endpoints")
    if not isinstance(endpoints, list) or len(endpoints) != 2:
        return False
    for endpoint in endpoints:
        if not isinstance(endpoint, Mapping):
            return False
        exact = endpoint.get("exact_final_hessian", endpoint.get("exact_hessian"))
        index = endpoint.get("final_hessian_index", endpoint.get("hessian_index"))
        if exact is not True or int(index if index is not None else -1) != 0:
            return False
    return True


def _irc_targets_verified(payload: Mapping[str, object]) -> bool:
    verification = payload.get("irc_verification")
    return (
        isinstance(verification, Mapping)
        and verification.get("verified") is True
        and isinstance(verification.get("target_minima"), Mapping)
        and verification["target_minima"].get("verified") is True
    )


def _same_exploitation_lineage(
    exploitation_path: Path,
    irc_payload: Mapping[str, object],
    campaign_root: Path,
) -> bool:
    request_path = irc_payload.get("request_path")
    if request_path is None:
        return False
    try:
        request = _read_object(_localize_path(str(request_path), campaign_root))
    except (OSError, ValueError, json.JSONDecodeError):
        return exploitation_path.parent in _localize_path(
            str(request_path), campaign_root
        ).parents
    source = request.get("exploitation_result")
    if source is None:
        return exploitation_path.parent in _localize_path(
            str(request_path), campaign_root
        ).parents
    return _campaign_tail(str(source), campaign_root) == _relative(
        exploitation_path, campaign_root
    )


def _accepted_path_decomposition(
    artifacts: Sequence[tuple[Path, Mapping[str, object]]], campaign_root: Path
) -> dict[str, object] | None:
    for path, payload in artifacts:
        if (
            payload.get("schema") == TS_PATH_DECOMPOSITION_AUDIT_SCHEMA
            and payload.get("status") == "VERIFIED_MULTISTEP_CONNECTION"
        ):
            return {
                "audit": _relative(path, campaign_root),
                "elementary_saddles": payload.get("elementary_saddles", []),
            }
    return None


def _localize_path(value: str, campaign_root: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    return campaign_root / _campaign_tail(value, campaign_root)


def _campaign_tail(value: str, campaign_root: Path) -> str:
    marker = campaign_root.name + "/"
    text = str(value)
    return text.split(marker, 1)[1] if marker in text else text


def _relative(path: Path, campaign_root: Path) -> str:
    return str(path.resolve().relative_to(campaign_root.resolve()))


def _render_markdown(payload: Mapping[str, object]) -> str:
    lines = [
        "# GFN2-xTB transition-state exploration campaign audit",
        "",
        "The table is generated from result schemas and scientific acceptance "
        "fields. Parent-stage return codes and superseded failures are ignored.",
        "",
        "| Case | Endpoint minima | Highest tier (complete/attempted) | TS iterations | Exact index | IRC | Classification |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for record in payload["cases"]:
        saddles = record["saddles"]
        iterations = ", ".join(str(value["iterations"]) for value in saddles) or "--"
        exact = "1" if saddles else "--"
        irc = "yes" if any(value["irc_verified"] for value in saddles) else "no"
        complete = record["highest_completed_tier"]
        attempted = record["highest_attempted_tier"]
        lines.append(
            f"| {record['case_id']} | {'yes' if record['endpoint_minima_verified'] else 'no'} "
            f"| {complete if complete is not None else '--'}/{attempted if attempted is not None else '--'} "
            f"| {iterations} | {exact} | {irc} | {record['classification']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _read_object(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-definition", type=Path, required=True)
    parser.add_argument("--campaign-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--qualified-baseline", type=Path)
    args = parser.parse_args(argv)
    result = audit_transition_state_campaign(
        args.campaign_definition,
        args.campaign_directory,
        output_directory=args.output_directory,
    )
    if args.qualified_baseline is not None:
        validate_transition_state_qualified_baseline(
            result, args.qualified_baseline
        )
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "TS_EXPLORATION_AUDIT_SCHEMA",
    "TS_PATH_DECOMPOSITION_AUDIT_SCHEMA",
    "TS_QUALIFIED_BASELINE_SCHEMA",
    "audit_transition_state_campaign",
    "validate_transition_state_qualified_baseline",
]
