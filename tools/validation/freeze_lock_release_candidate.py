#!/usr/bin/env python3
"""Create or verify the reproducible LOCK release-candidate manifest."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "docs/releases/lock-0.1.0rc8-manifest.json"
PUBLICATION_OUTPUT = ROOT / "docs/releases/lock-publication-source-manifest.json"

FROZEN_ARTIFACTS = (
    ".github/workflows/lock.yml",
    "packages/matrix-cli/src/matrix_cli/commands/spectroscopy.py",
    "packages/matrix-cli/src/matrix_cli/parsers/spectroscopy.py",
    "packages/matrix-gui/src/matrix_gui/keymaker_tool_runner.py",
    "packages/matrix-gui/src/matrix_gui/actions.py",
    "packages/matrix-gui/src/matrix_gui/windows.py",
    "tools/validation/freeze_lock_release_candidate.py",
    "docs/reports/lock_belgi_2mf_unregularized_convergence_20261016.json.gz",
    "docs/reports/lock_belgi_2mf_unregularized_convergence_20261016.checkpoint.json",
    "examples/lock/belgi_2mf_global/lines.csv.gz",
    "examples/lock/belgi_2mf_global/belgi_s1.json",
    "examples/lock/ch3sh_ram36_2019/source_manifest.json",
    "examples/lock/ch3sh_ram36_2019/published_refit_report.json",
    "examples/lock/ch3sh_ram36_2019/fixed_parameter_refined_report.json",
    "docs/reports/lock_scientific_qualification_suite4_20261016.json",
    "docs/reports/lock_literature_regimes_20261015.json",
    "docs/reports/lock_cross_rigid_20261015.json",
    "docs/reports/lock_cross_internal_rotor_20261015.json",
    "docs/papers/lock_jcp/lock_jcp_draft.tex",
    "docs/papers/lock_jcp/lock_jcp_supporting_information.tex",
    "docs/manuals/LOCK_USER_GUIDE.md",
    "docs/reports/LOCK_RELEASE_CANDIDATE_20261016.md",
    "examples/lock/dme_g36_2009/observations.csv.gz",
    "examples/lock/dme_g36_2009/import_report.json",
    "docs/reports/lock_fad_multidimensional_qualification_20261018.json",
    "docs/reports/lock_predictive_uncertainty_qualification_20261018.json",
    "docs/reports/lock_multi_lam_response_20261018.json",
    "docs/reports/lock_reference_scope_qualification_20261018.json",
    "docs/reports/lock_confined_metric_benchmark_macos_20261018.json",
    "docs/reports/lock_confined_metric_benchmark_linux_20261018.json",
)


def _frozen_paths() -> tuple[str, ...]:
    paths = set(FROZEN_ARTIFACTS)
    package = ROOT / "packages/matrix-rovib"
    paths.add("packages/matrix-rovib/pyproject.toml")
    paths.add("packages/matrix-rovib/setup.py")
    for path in (package / "src/matrix_rovib").rglob("*"):
        if path.is_file() and path.suffix in {".cpp", ".py", ".toml"}:
            if not any(part.startswith(".") or part == "__pycache__" for part in path.parts):
                paths.add(path.relative_to(ROOT).as_posix())
    for path in (ROOT / "docs/schemas").glob("matrix.lock.*.json"):
        paths.add(path.relative_to(ROOT).as_posix())
    return tuple(sorted(paths))


def _read_json(path: Path) -> dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _identity(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    payload = path.read_bytes()
    return {
        "path": relative,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def build_manifest(*, publication: bool = False) -> dict[str, Any]:
    belgi = _read_json(
        ROOT / "docs/reports/lock_belgi_2mf_unregularized_convergence_20261016.json.gz"
    )
    ch3sh = _read_json(ROOT / "examples/lock/ch3sh_ram36_2019/published_refit_report.json")
    suite4 = _read_json(
        ROOT / "docs/reports/lock_scientific_qualification_suite4_20261016.json"
    )

    belgi_metrics = belgi["metrics"]
    belgi_acceptance = belgi["acceptance"]
    ch3sh_metrics = ch3sh["metrics"]
    ch3sh_acceptance = ch3sh["acceptance"]

    gates = {
        "belgi_complete_line_count": belgi["configuration"]["line_count"] == 17_894,
        "belgi_reaches_J70": bool(belgi_acceptance["reaches_J70"]),
        "belgi_full_rank": belgi_metrics["rank"] == belgi_metrics["parameter_count"] == 21,
        "belgi_within_printed_resolution": (
            belgi_metrics["lock_minus_belgi_rms_MHz"] <= 0.0005
            and bool(belgi_acceptance["belgi_equivalence_within_published_resolution"])
        ),
        "ch3sh_complete_frequency_count": ch3sh_metrics["frequency_count"] == 23_310,
        "ch3sh_full_rank": (
            ch3sh_metrics["numerical_rank"] == ch3sh_metrics["active_parameter_count"] == 124
        ),
        "ch3sh_holdout_below_0_35_MHz": (
            ch3sh_metrics["fitted_validation_rms_MHz"] <= 0.35
            and bool(ch3sh_acceptance["validation_improved"])
        ),
        "scientific_suite_v4": bool(suite4["passed"]),
    }

    paths = _frozen_paths()
    if publication:
        paths = tuple(sorted((*paths,
            "examples/lock/molecular_tensor_validation/tensor_inputs.json",
            "tools/validation/validate_lock_fad_multidimensional.py",
        )))
    artifacts = [_identity(relative) for relative in paths]
    tree_digest = hashlib.sha256(
        "".join(f"{item['path']}\0{item['sha256']}\n" for item in artifacts).encode()
    ).hexdigest()
    return {
        "schema": "matrix.lock.release_candidate.v1",
        "release_candidate": "LOCK 0.1.0rc8",
        "release_date": "2026-10-16",
        "source_branch": "feature/lock-rovib-v01",
        "artifact_tree_sha256": tree_digest,
        "qualification": {
            "belgi_2mf": {
                "line_count": belgi["configuration"]["line_count"],
                "maximum_J": belgi["configuration"]["j_max"],
                "LOCK_minus_BELGI_rms_MHz": belgi_metrics["lock_minus_belgi_rms_MHz"],
                "published_frequency_resolution_MHz": 0.0005,
                "rank": belgi_metrics["rank"],
                "parameter_count": belgi_metrics["parameter_count"],
            },
            "ch3sh_ram36": {
                "frequency_count": ch3sh_metrics["frequency_count"],
                "component_count": ch3sh_metrics["component_count"],
                "maximum_J": 61,
                "validation_rms_MHz": ch3sh_metrics["fitted_validation_rms_MHz"],
                "rank": ch3sh_metrics["numerical_rank"],
                "parameter_count": ch3sh_metrics["active_parameter_count"],
            },
            "gates": gates,
            "passed": all(gates.values()),
        },
        "build_contract": {
            "package": "matrix-rovib==0.1.0rc8",
            "python": ">=3.11",
            "native_extension": "matrix_rovib._lock_native",
            "compiler_language": "C++17",
            "wheel_must_contain_native_extension": True,
            "ci_operating_systems": ["ubuntu-latest", "macos-14"],
        },
        "artifacts": artifacts,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--publication", action="store_true", help="Record publication sources and archived numerical evidence")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    expected = build_manifest(publication=args.publication)
    if args.publication:
        expected["schema"] = "matrix.lock.publication-source-manifest.v1"
        expected["archived_qualification_manifest"] = DEFAULT_OUTPUT.relative_to(ROOT).as_posix()
        del expected["source_branch"]
        del expected["release_date"]
    default_output = PUBLICATION_OUTPUT if args.publication else DEFAULT_OUTPUT
    output = ROOT / (args.out or default_output)
    if args.check:
        actual = _read_json(output)
        if actual != expected:
            raise SystemExit(f"LOCK release-candidate manifest is stale: {output}")
        if not actual["qualification"]["passed"]:
            raise SystemExit("LOCK release-candidate qualification failed")
        print(
            "LOCK release candidate verified: "
            f"{actual['artifact_tree_sha256']} ({len(actual['artifacts'])} artifacts)"
        )
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
