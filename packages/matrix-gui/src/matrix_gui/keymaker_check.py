"""Read-only scientific checks launched from KEYMAKER."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from matrix_link import (
    DEFAULT_SYMMETRY_BREAKING_FREQUENCY_CUTOFF_CM,
    DEFAULT_SYMMETRY_BREAKING_MAX_DISPLACEMENT_ANGSTROM,
    QMScanBackend,
    SONIC_SYMMETRY_STABILITY_PROTOCOL,
    acquire_sonic_symmetry_curvature,
)

from .atomic_io import atomic_json_write


def write_standard_symmetry_check_request(
    source: Path | str,
    *,
    request_path: Path | str,
    options: Mapping[str, object],
    center_point_result: Path | str | None = None,
) -> Path:
    """Write the canonical Keymaker request for the pre-exploitation gate."""

    geometry = Path(source).expanduser().resolve()
    if not geometry.is_file():
        raise FileNotFoundError(f"symmetry-check geometry not found: {geometry}")
    target = Path(request_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_options = {
        "check": "curvature-by-symmetry",
        "stretch_step_angstrom": 0.01,
        "angular_step_radian": 0.01,
        "negative_frequency_cutoff_cm": (
            DEFAULT_SYMMETRY_BREAKING_FREQUENCY_CUTOFF_CM
        ),
        "symmetry_breaking_max_displacement_angstrom": (
            DEFAULT_SYMMETRY_BREAKING_MAX_DISPLACEMENT_ANGSTROM
        ),
        **dict(options),
    }
    inputs = [{"role": "definitive_geometry", "path": str(geometry)}]
    if center_point_result is not None:
        center = Path(center_point_result).expanduser().resolve()
        if not center.is_file():
            raise FileNotFoundError(f"center-point result not found: {center}")
        inputs.append({"role": "center_point_result", "path": str(center)})
    payload = {
        "schema": "matrix.keymaker.menu_request.v1",
        "contract_schema": "matrix.keymaker.menu_contract.v1",
        "pipeline_schema": "matrix.keymaker.five_menu_pipeline.v1",
        "menu": "check",
        "owner": "LINK/QM backend",
        "action": "keymaker.check.curvature_by_symmetry",
        "inputs": inputs,
        "options": resolved_options,
        "scientific_path": "check",
        "calculation_protocol": "optimization.minimum.v1",
        "expected_result": str(target.with_name("keymaker-result.json")),
        "protocol": SONIC_SYMMETRY_STABILITY_PROTOCOL,
    }
    atomic_json_write(target, payload, ensure_ascii=False)
    return target


def _input(request: Mapping[str, object], role: str) -> Path | None:
    for item in request.get("inputs", []):
        if isinstance(item, Mapping) and item.get("role") == role and item.get("path"):
            path = Path(str(item["path"])).expanduser().resolve()
            if path.is_file():
                return path
    return None


def run_check(request_path: Path | str) -> int:
    """Run a selected-irrep SONIC curvature check without a full Hessian."""

    request_file = Path(request_path).expanduser().resolve()
    request = json.loads(request_file.read_text(encoding="utf-8"))
    options = dict(request.get("options", {}))
    check = str(options.get("check", "symmetry-curvature")).strip().casefold()
    if check not in {"symmetry-curvature", "curvature-by-symmetry"}:
        raise ValueError(f"unsupported KEYMAKER check: {check}")
    source = _input(request, "definitive_geometry") or _input(request, "system_geometry")
    if source is None:
        raise FileNotFoundError("KEYMAKER symmetry check requires a definitive geometry")
    center = _input(request, "center_point_result")
    irreps = tuple(str(value) for value in options.get("irreps", ()))
    electronic_state = int(options.get("electronic_state", 0))
    state_tracking = str(
        options.get("state_tracking", "apoc" if electronic_state > 0 else "fixed_root")
    )
    backend = QMScanBackend(
        name=str(options.get("qm_program", "orca")),
        route=str(options.get("route", "")),
        method=str(options.get("method", "")),
        basis=str(options.get("basis", "")),
        charge=int(options.get("charge", 0)),
        multiplicity=int(options.get("multiplicity", 1)),
        executable=str(options.get("executable", "")) or None,
        processors=max(1, int(options.get("backend_threads", 1))),
        memory_gb=max(1, int(options.get("memory_gb", 8))),
        electronic_state=electronic_state,
        excited_states=(
            None
            if options.get("excited_states") is None
            else int(options["excited_states"])
        ),
        state_spin=str(options.get("state_spin", "singlet")),
        state_tracking=state_tracking,
        gradient_mode="analytic",
        reuse_density_projection=bool(options.get("reuse_density_projection", False)),
    )
    result = acquire_sonic_symmetry_curvature(
        source,
        run_dir=request_file.parent / "symmetry-curvature-check",
        backend=backend,
        irreps=irreps,
        workers=max(1, int(options.get("parallel_jobs", 1))),
        stretch_step_angstrom=float(options.get("stretch_step_angstrom", 0.01)),
        angular_step_radian=float(options.get("angular_step_radian", 0.01)),
        center_point_result=center,
        negative_frequency_cutoff_cm=float(
            options.get(
                "negative_frequency_cutoff_cm",
                DEFAULT_SYMMETRY_BREAKING_FREQUENCY_CUTOFF_CM,
            )
        ),
        symmetry_breaking_max_displacement_angstrom=float(
            options.get(
                "symmetry_breaking_max_displacement_angstrom",
                DEFAULT_SYMMETRY_BREAKING_MAX_DISPLACEMENT_ANGSTROM,
            )
        ),
    )
    result_path = Path(str(request["expected_result"])).expanduser().resolve()
    atomic_json_write(
        result_path,
        {
            "schema": "matrix.keymaker.menu_result.v1",
            "menu": "check",
            "status": "complete",
            "message": (
                f"Checked {', '.join(result['selected_irreps'])} curvature: "
                f"{result['negative_eigenvalue_count']} negative mode(s); "
                f"{result['next_protocol_stage']}."
            ),
            "outputs": [
                {"role": "symmetry_curvature", "path": str(result["result_path"])},
                *(
                    [
                        {
                            "role": "symmetry_lowered_seed_geometry",
                            "path": str(result["symmetry_breaking_seed"]),
                        }
                    ]
                    if result.get("symmetry_breaking_seed")
                    else []
                ),
            ],
            "protocol": SONIC_SYMMETRY_STABILITY_PROTOCOL,
            "decision": result["symmetry_stability"],
            "next_action": result["next_protocol_stage"],
            "options": options,
        },
        ensure_ascii=False,
    )
    return 0


__all__ = ["run_check", "write_standard_symmetry_check_request"]
