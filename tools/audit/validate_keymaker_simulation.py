#!/usr/bin/env python3
"""Run the deterministic KEYMAKER interview-to-report validation corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from matrix_gui.owner_engines.owner_bridge import run_sentinel_bridge
from matrix_gui.owner_engines.simulation_workflow import KeymakerSimulationWorkflow


SCHEMA = "matrix.keymaker.scientific_validation.v1"


def run_validation(root: Path, expected_path: Path) -> dict[str, object]:
    root.mkdir(parents=True, exist_ok=True)
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    workflow = KeymakerSimulationWorkflow(root)
    workflow.reset("MC")
    workflow.update(
        "molecules",
        {
            "molecule_count": 2,
            "molecules": [
                {"label": "acqua", "count": 1},
                {"label": "metanolo", "count": 1},
            ],
        },
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    workflow.update(
        "boundary",
        {"kind": "ellipsoid", "padding_angstrom": 5.0},
    )
    workflow.update(
        "parameters",
        {
            "values": {
                "steps": 6,
                "walkers": 2,
                "temperature_kelvin": 298.15,
                "proposal_scale": 0.05,
                "seed": 61453,
            }
        },
    )
    prepared = workflow.update("launch", {})
    request_path = Path(prepared["request_path"])
    variable = "MATRIX_KEYMAKER_SENTINEL_ENGINE"
    config_variable = "MATRIX_KEYMAKER_ENGINE_CONFIG"
    previous_engine = os.environ.get(variable)
    previous_config = os.environ.get(config_variable)
    factory = "matrix_gui.owner_engines.validation_engine:build_engine"
    reference_field = expected.get("field_reference")
    if reference_field is None:
        os.environ[variable] = factory
    else:
        from matrix_gui.owner_engines.owner_bridge import ENGINE_CONFIG_SCHEMA
        field_path = (expected_path.parent / reference_field).resolve(strict=True)
        config_path = root / "fixed-model-engine.json"
        config_path.write_text(json.dumps(dict(schema=ENGINE_CONFIG_SCHEMA,
            engines={"SENTINEL":dict(factory=factory,settings={"reference_field":str(field_path)})})))
        os.environ.pop(variable, None)
        os.environ[config_variable] = str(config_path)
        # The fixed-model corpus exercises the configured ZAFF owner, not
        # the automatic external-xTB route selected for an unconfigured request.
        request = json.loads(request_path.read_text())
        request.setdefault("evaluation", {})["level"] = "ZAFF"
        request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
    try:
        archive = run_sentinel_bridge(request_path)
    finally:
        for name, previous in ((variable, previous_engine),(config_variable, previous_config)):
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous
    with np.load(archive, allow_pickle=False) as produced:
        engine_factory = str(produced["engine_factory"].item())
        feasible_count = int(
            np.count_nonzero(
                np.asarray(produced["constraint_violation"]) <= 0.0
            )
        )
        boundary_acknowledgement = json.loads(
            str(produced["engine_boundary_acknowledgement"].item())
        )
    analyzed = workflow.update("analysis", {"path": str(archive)})
    completed = workflow.update(
        "medoid_optimization",
        {"level": "none", "report_destination": str(root / "reports")},
    )
    observed = {
        "sampler": prepared["sampler"],
        "molecule_labels": [item["label"] for item in prepared["molecules"]],
        "molecule_count": prepared["molecule_count"],
        "search_mode": prepared["search_mode"],
        "structures_produced": analyzed["structures_produced"],
        "cluster_count": len(analyzed["clusters"]),
        "cluster_populations": sorted(
            int(item["population"]) for item in analyzed["clusters"]
        ),
        "medoid_sample_indices": sorted(
            int(item["sample_index"]) for item in analyzed["clusters"]
        ),
        "report_schema": json.loads(
            Path(completed["report_manifest"]).read_text(encoding="utf-8")
        )["schema"],
        "engine_factory": engine_factory,
        "feasible_structures": feasible_count,
        "boundary_acknowledgement": boundary_acknowledgement["status"],
    }
    checks = {
        key: {"expected": value, "observed": observed.get(key), "passed": observed.get(key) == value}
        for key, value in expected["expected"].items()
    }
    artifacts = {
        "request": prepared["request_path"],
        "archive": str(archive),
        "report_tex": completed["report_tex"],
        "report_pdf": completed["report_pdf"],
        "report_manifest": completed["report_manifest"],
    }
    result = {
        "schema": SCHEMA,
        "passed": all(item["passed"] for item in checks.values()),
        "checks": checks,
        "observed": observed,
        "artifacts": [
            {
                "role": role,
                "path": value,
                "sha256": hashlib.sha256(Path(value).read_bytes()).hexdigest(),
            }
            for role, value in artifacts.items()
        ],
    }
    target = root / "keymaker-scientific-validation.json"
    target.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result["result_path"] = str(target)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "tests/fixtures/golden_corpus/keymaker_simulation_validation.json",
    )
    args = parser.parse_args(argv)
    result = run_validation(args.output.resolve(), args.expected.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
