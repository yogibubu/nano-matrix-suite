#!/usr/bin/env python3
"""Validate real QM predicates and their deterministic experimental split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
for source in (ROOT / "packages").glob("*/src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from matrix_rovib import build_qm_seeded_lam_request, read_qm_seed  # noqa: E402


EXAMPLE = ROOT / "examples/lock/qm_seeded_refinement"
DEFAULT_REPORT = ROOT / "docs/reports/lock_qm_predicates_validation_20261016.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report() -> dict[str, object]:
    seed_path = EXAMPLE / "qm_predicates_seed.json"
    observations_path = EXAMPLE / "qm_predicate_observations.json"
    seed = read_qm_seed(seed_path)
    observations_payload = json.loads(observations_path.read_text(encoding="utf-8"))
    observations = observations_payload["observations"]
    request = build_qm_seeded_lam_request(
        seed, observations, lam_states=24, validation_fraction=0.2, workers=4
    )
    predicate_paths = [item["path"] for item in request["predicates"]]
    expected_paths = [
        "R.0.0.scale", "R.1.1.scale", "R.2.2.scale",
        "F.0.0.scale", "rho.0.0.scale",
        "potential.cos.3", "potential.cos.6",
    ]
    roles = [item["role"] for item in request["observations"]]
    repeated = build_qm_seeded_lam_request(
        seed, observations, lam_states=24, validation_fraction=0.2, workers=4
    )
    deterministic = roles == [item["role"] for item in repeated["observations"]]
    sources = sorted({item["source"] for item in request["predicates"]})
    passed = (
        predicate_paths == expected_paths
        and deterministic
        and roles.count("training") > 0
        and roles.count("validation") > 0
        and all("path_pattern" in item for item in request["predicates"])
    )
    return {
        "schema": "matrix.lock.qm_predicates_validation.v1",
        "status": "pass" if passed else "fail",
        "molecule": "2-methylfuran",
        "qm_method": seed["method"],
        "qm_provenance": seed["provenance"],
        "experimental_provenance": observations_payload["source"],
        "seed_sha256": _sha256(seed_path),
        "observations_sha256": _sha256(observations_path),
        "fitted_parameter_count": len(request["variables"]),
        "expanded_predicate_count": len(request["predicates"]),
        "expanded_predicate_paths": predicate_paths,
        "predicate_sources": sources,
        "training_observations": roles.count("training"),
        "validation_observations": roles.count("validation"),
        "deterministic_split": deterministic,
        "request_qm_seed_sha256": request["qm_seed_sha256"],
        "fit_options": request["options"],
        "scope": (
            "real B3LYP/aug-cc-pVTZ rotational, torsional-metric, rho and "
            "Fourier-surface values expanded to exact LOCK paths before fitting "
            "the published 2-methylfuran line subset"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"QM predicates: {report['expanded_predicate_count']} exact paths, "
        f"{report['training_observations']} training + "
        f"{report['validation_observations']} validation, {report['status']}"
    )
    return int(args.check and report["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
