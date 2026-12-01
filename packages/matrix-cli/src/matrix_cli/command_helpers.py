"""Shared implementation helpers for the installed MATRIX command modules."""

from __future__ import annotations

import argparse
import json
import re
import subprocess  # noqa: F401 - public monkeypatch seam used by CLI integrations
from pathlib import Path

_MORPHEUS_HELPER_NAMES = (
    "_append_manifest_output",
    "_compile_semiexperimental_latex",
    "_ensemble_output_paths",
    "_job_default",
    "_merge_unique",
    "_parse_fixed_parameters",
    "_parse_parameter_classes",
    "_parse_qm_predicates",
    "_primitive_class_budget",
    "_prune_semiexp_delivery_artifacts",
    "_semiexp_aligned_displacements",
    "_semiexp_components_for_budget",
    "_semiexp_fit_comparison_contract",
    "_semiexp_geometry_delta",
    "_semiexp_rotational_rms",
    "_semiexp_synthon_auto_score",
    "_sensitivity_min_fit_count",
    "_sensitivity_safe_apply_gate",
    "_split_top_level",
    "_write_sensitivity_gate_summary",
)


def _lazy_morpheus_helper(name: str):
    """Delay the optional MORPHEUS stack until one of its commands uses it."""

    def call(*args, **kwargs):
        from matrix_morpheus import cli_support

        implementation = getattr(cli_support, name)
        globals()[name] = implementation
        return implementation(*args, **kwargs)

    call.__name__ = name
    call.__qualname__ = name
    return call


globals().update(
    {name: _lazy_morpheus_helper(name) for name in _MORPHEUS_HELPER_NAMES}
)
UNHANDLED = object()
MATRIX_PROGRESS_PREFIX = "MATRIX_PROGRESS "


def _print_matrix_progress(current: int, total: int, detail: str) -> None:
    print(
        MATRIX_PROGRESS_PREFIX
        + json.dumps(
            {"current": int(current), "total": int(total), "detail": str(detail)},
            sort_keys=True,
        ),
        flush=True,
    )


def _semidiagonal_summary_dict(log_path, data, delta, cubic_count: int) -> dict[str, object]:
    return {
        "path": str(log_path),
        "natoms": data.natoms,
        "nvib": data.nvib,
        "linear": bool(data.linear),
        "beq_MHz": list(delta.beq_MHz),
        "deltabvib_MHz": list(delta.total_MHz),
        "deltabvib_harmonic_MHz": list(delta.harmonic_MHz),
        "deltabvib_coriolis_MHz": list(delta.coriolis_MHz),
        "deltabvib_anharmonic_MHz": list(delta.anharmonic_MHz),
        "semidiagonal_cubic_terms": int(cubic_count),
    }


def _print_semidiagonal_summary(summary: dict[str, object]) -> None:
    print(f"path: {summary['path']}")
    print(f"natoms: {summary['natoms']}")
    print(f"nvib: {summary['nvib']}")
    print(f"linear: {int(bool(summary['linear']))}")
    for key in (
        "beq_MHz",
        "deltabvib_MHz",
        "deltabvib_harmonic_MHz",
        "deltabvib_coriolis_MHz",
        "deltabvib_anharmonic_MHz",
    ):
        values = summary[key]
        if not isinstance(values, list):
            continue
        print(f"{key}: " + " ".join(f"{float(value):.8f}" for value in values))
    print(f"semidiagonal_cubic_terms: {summary['semidiagonal_cubic_terms']}")


def _print_external_qm_status(status) -> None:
    print(f"program: {status.program}")
    print(f"status: {status.status}")
    print(f"workdir: {status.workdir}")
    print(f"output: {status.output_path}")
    if status.input_path is not None:
        print(f"input: {status.input_path}")
    if status.pid is not None:
        print(f"pid: {status.pid}")
    if status.exit_code is not None:
        print(f"exit_code: {status.exit_code}")
    print(f"normal_termination: {int(status.normal_termination)}")
    print(f"error_termination: {int(status.error_termination)}")
    print(f"message: {status.message}")


def _print_external_qm_run_result(result) -> None:
    print(f"program: {result.program}")
    print(f"input: {result.input_path}")
    print(f"output: {result.output_path}")
    print(f"executable: {result.executable}")
    if result.pid is not None:
        print(f"pid: {result.pid}")
    if result.exit_code is not None:
        print(f"exit_code: {result.exit_code}")
    if result.success is not None:
        print(f"success: {int(result.success)}")
    print(f"message: {result.message}")


def _add_xh_stretch_kwargs(args: argparse.Namespace, kwargs: dict[str, object]) -> None:
    local_bonds = _parse_local_xh_bonds(getattr(args, "local_xh_bond", ()))
    local_classes = tuple(getattr(args, "local_xh_class", ()) or ())
    policy = getattr(args, "xh_stretch_policy", None)
    if policy is None and (local_bonds or local_classes):
        policy = "local-selected"
    if policy is not None:
        kwargs["xh_stretch_policy"] = policy
    if local_bonds:
        kwargs["local_xh_bonds"] = local_bonds
    if local_classes:
        kwargs["local_xh_classes"] = local_classes


def _parse_local_xh_bonds(raw_bonds: list[str] | tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    pairs: list[tuple[int, int]] = []
    for raw in raw_bonds or ():
        for item in str(raw).replace(";", ",").split(","):
            text = item.strip()
            if not text:
                continue
            parts = re.split(r"[-:/]", text)
            if len(parts) != 2:
                raise SystemExit(f"invalid --local-xh-bond selector: {raw!r}")
            left, right = int(parts[0]), int(parts[1])
            pairs.append((left, right) if left <= right else (right, left))
    return tuple(dict.fromkeys(pairs))


def _is_link_command(args: argparse.Namespace) -> bool:
    return (args.command == "link" and args.link_command == "preprocess") or (
        args.command == "babel" and args.babel_command == "preprocess"
    )


def _is_smith_command(args: argparse.Namespace) -> bool:
    return args.command in {"gicforge", "smith", "SMITH"}




def _vpt2_vci_source(args) -> tuple[str, Path | None]:
    if getattr(args, "zaff_force_field", None) is not None:
        return "zaff_force_field", args.zaff_force_field
    if getattr(args, "xyzin", None) is not None:
        return "xyzin", args.xyzin
    if getattr(args, "fchk", None) is not None:
        return "fchk", args.fchk
    if getattr(args, "qff_file", None) is not None:
        return "qff_file", args.qff_file
    return "unknown", None




































def _link_scan_direction(
    xyzin: Path,
    kind: str,
    coordinate: str,
    *,
    retained_group: str = "C1",
):
    from matrix_link import (
        coordinate_direction_from_cartesian_vector,
        coordinate_direction_from_gic,
        coordinate_direction_from_pes_exploration_gic,
        coordinate_direction_from_normal_mode,
    )

    if kind == "sonic":
        try:
            parsed: str | int = int(coordinate)
        except ValueError:
            parsed = coordinate
        # A prepared optimization or Hessian contract already owns the exact
        # SONIC basis in which the requested displacement is defined.  Keep
        # that frozen basis whenever the requested coordinate belongs to it;
        # rebuilding an exploration chart here can silently reorder or rename
        # coordinates and therefore associate an energy with the wrong row.
        # Fall back to the subgroup-aware exploration chart only for a
        # coordinate that is genuinely absent from the frozen contract.
        try:
            return coordinate_direction_from_gic(xyzin, parsed)
        except ValueError:
            try:
                return coordinate_direction_from_pes_exploration_gic(
                    xyzin,
                    parsed,
                    retained_group=retained_group,
                )
            except ValueError as exploration_error:
                raise ValueError(
                    f"SONIC coordinate {coordinate!r} is absent from both the "
                    "frozen and exploration contracts"
                ) from exploration_error
    if kind == "normal-mode":
        return coordinate_direction_from_normal_mode(xyzin, int(coordinate))
    if kind == "cartesian":
        values = [float(item) for item in coordinate.replace(",", " ").split()]
        return coordinate_direction_from_cartesian_vector(values)
    raise ValueError(f"unsupported LINK scan coordinate kind: {kind}")
