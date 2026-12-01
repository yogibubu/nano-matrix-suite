#!/usr/bin/env python3
"""Compare deterministic native-kernel results across MATRIX architectures."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Callable

import numpy as np

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from matrix_core import DEFAULT_CONFIG_PATH
from matrix_core.environment import load_runtime_environment
from tools.release.remote_execution import run_ssh


NATIVE_NUMERICAL_PARITY_SCHEMA = "matrix.native_numerical_parity.v1"
DEFAULT_ABSOLUTE_TOLERANCE = 5.0e-12


def local_probe() -> dict[str, object]:
    """Evaluate one small deterministic problem in each required extension."""

    from matrix_chem.native_topology import compiled_elementary_cycle_basis
    from matrix_link import _optimizer_native
    from matrix_mifune.native_kernels import (
        minimum_site_distance,
        rigid_atomic_coordinates,
    )
    from matrix_zaff.native_kernels import direct_gaussian_energy_gradient

    if _optimizer_native is None:
        raise RuntimeError("matrix_link._optimizer_native is unavailable")

    cycle = compiled_elementary_cycle_basis(
        6,
        ((0, 1), (0, 5), (1, 2), (2, 3), (3, 4), (4, 5)),
        set(range(6)),
        8,
    )
    trust_step, trust_rmsd, trust_scale, trust_iterations = (
        _optimizer_native.restrict_cartesian_trust(
            np.asarray((1.0, -2.0, 0.5)),
            lambda scale: (0.5 * float(scale), True),
            0.5,
            0.4,
            1.0e-12,
            32,
            0,
        )
    )
    rigid = rigid_atomic_coordinates(
        np.asarray(((1.0, 2.0, 3.0),)),
        np.asarray(((1.0, 0.0, 0.0, 0.0),)),
        np.asarray(((0.0, 0.0, 0.0), (0.5, -0.25, 1.0))),
        np.asarray((0, 2), dtype=np.intp),
    )
    distances = minimum_site_distance(
        np.asarray(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))),
        np.asarray(((0.0, 1.0, 0.0), (3.0, 0.0, 0.0))),
    )
    energy, gradient, pair_count = direct_gaussian_energy_gradient(
        np.asarray(((0.0, 0.0, 0.0), (1.25, -0.5, 0.75), (-0.4, 1.1, 0.2))),
        np.asarray((0.7, -0.4, 0.2)),
        np.asarray((0.35, 0.45, 0.55)),
    )
    return {
        "schema": NATIVE_NUMERICAL_PARITY_SCHEMA,
        "kernels": {
            "matrix_chem": {
                "cycles": [list(item) for item in cycle[0]],
                "candidate_count": cycle[1],
                "cycle_rank": cycle[2],
            },
            "matrix_link": {
                "step": np.asarray(trust_step, dtype=float).tolist(),
                "rmsd": float(trust_rmsd),
                "scale": float(trust_scale),
                "iterations": int(trust_iterations),
            },
            "matrix_mifune": {
                "rigid_coordinates": rigid.tolist(),
                "minimum_site_distances": distances.tolist(),
            },
            "matrix_zaff": {
                "energy": float(energy),
                "gradient": gradient.tolist(),
                "pair_count": int(pair_count),
            },
        },
    }


def _numeric_differences(left: Any, right: Any, path: str = "") -> list[tuple[str, float]]:
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return [(path or "<root>", math.inf)]
        differences: list[tuple[str, float]] = []
        for key in sorted(left):
            if key == "schema":
                continue
            differences.extend(
                _numeric_differences(left[key], right[key], f"{path}.{key}".strip("."))
            )
        return differences
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [(path, math.inf)]
        differences = []
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            differences.extend(
                _numeric_differences(left_item, right_item, f"{path}[{index}]")
            )
        return differences
    if (
        isinstance(left, (int, float))
        and not isinstance(left, bool)
        and isinstance(right, (int, float))
        and not isinstance(right, bool)
    ):
        return [(path, abs(float(left) - float(right)))]
    return [] if left == right else [(path, math.inf)]


def compare_snapshots(
    snapshots: dict[str, dict[str, object]],
    *,
    absolute_tolerance: float = DEFAULT_ABSOLUTE_TOLERANCE,
) -> dict[str, object]:
    names = tuple(snapshots)
    if not names:
        raise ValueError("native parity requires at least one snapshot")
    reference_name = names[0]
    reference = snapshots[reference_name]
    comparisons = {}
    for name in names[1:]:
        differences = _numeric_differences(reference, snapshots[name])
        worst_path, maximum = max(differences, key=lambda item: item[1], default=("", 0.0))
        comparisons[f"{reference_name}__{name}"] = {
            "status": "PASS" if maximum <= absolute_tolerance else "MISMATCH",
            "maximum_absolute_difference": maximum,
            "worst_path": worst_path,
        }
    status = (
        "PASS"
        if all(item["status"] == "PASS" for item in comparisons.values())
        else "MISMATCH"
    )
    return {
        "schema": NATIVE_NUMERICAL_PARITY_SCHEMA,
        "status": status,
        "absolute_tolerance": absolute_tolerance,
        "snapshots": snapshots,
        "comparisons": comparisons,
    }


def collect_remote_probe(
    machine,
    runner: Callable[..., subprocess.CompletedProcess[str]],
    *,
    python_executable: str,
):
    expand = shlex.quote(
        "import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))"
    )
    script = "\n".join(
        (
            f"root=$(python3 -c {expand} {shlex.quote(machine.remote_root)})",
            'cd "$root"',
            shlex.quote(python_executable)
            + ' "$root/tools/audit/check_native_numerical_parity.py" --probe-only',
        )
    )
    result = run_ssh(machine.host, script, runner=runner)
    return json.loads(result.stdout[result.stdout.find("{") :])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--qualification",
        type=Path,
        help="remote wheelhouse qualification that owns each clean-install interpreter",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--absolute-tolerance", type=float, default=DEFAULT_ABSOLUTE_TOLERANCE)
    arguments = parser.parse_args()
    if arguments.probe_only:
        print(json.dumps(local_probe(), sort_keys=True))
        return 0
    environment = load_runtime_environment(arguments.environment)
    qualification = None
    if arguments.qualification is not None:
        qualification = json.loads(
            arguments.qualification.expanduser().resolve().read_text(encoding="utf-8")
        )
        if qualification.get("status") != "PASS":
            raise RuntimeError("native parity requires a PASS remote qualification")
    snapshots = {"local": local_probe()}
    errors = {}
    for machine in environment.remote_machines:
        if not machine.enabled:
            continue
        try:
            if qualification is None:
                remote_python = str(
                    Path(machine.runtime_venv).expanduser() / "bin" / "python"
                )
            else:
                remote_python = str(
                    qualification["hosts"][machine.name]["qualification"]["runtime"][
                        "python_executable"
                    ]
                )
            snapshots[machine.name] = collect_remote_probe(
                machine,
                subprocess.run,
                python_executable=remote_python,
            )
        except (OSError, RuntimeError, json.JSONDecodeError) as exc:
            errors[machine.name] = str(exc)
    payload = compare_snapshots(
        snapshots,
        absolute_tolerance=arguments.absolute_tolerance,
    )
    payload["errors"] = errors
    if errors:
        payload["status"] = "UNAVAILABLE"
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if arguments.output:
        destination = arguments.output.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
