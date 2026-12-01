"""Operational services for the visual-first KEYMAKER Properties workspace."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .keymaker_operations import atomic_json_write


PROPERTY_BRANCH_FORMS: dict[str, dict[str, Any]] = {
    "rotational": {
        "label": "Rotational constants",
        "required_roles": ("PL1_geometries|validated_minimum|system_geometry",),
        "fields": ("temperature_k",),
    },
    "wms_rot": {
        "label": "WMS-Rot",
        "required_roles": (
            "rotational_constants|PL1_geometries|validated_minimum|system_geometry",
        ),
        "fields": (
            "hamiltonian",
            "reduction",
            "frequency_min_mhz",
            "frequency_max_mhz",
            "temperature_k",
        ),
    },
    "morpheus": {
        "label": "MORPHEUS",
        "required_roles": (
            "PL1_geometries|validated_minimum|system_geometry",
            "isotopologue_observations|morpheus_job|msr_input",
        ),
        "fields": ("final_validation", "leave_one_out", "multistart"),
    },
    "vibrational": {
        "label": "IR/Raman",
        "required_roles": ("PL1_geometries|validated_minimum|system_geometry",),
        "fields": ("temperature_k", "line_shape", "fwhm_cm1"),
    },
    "thermodynamics": {
        "label": "Thermodynamics",
        "required_roles": ("PL1_geometries|validated_minimum|system_geometry",),
        "fields": ("temperature_grid", "pressure_pa", "standard_state"),
    },
    "kinetics": {
        "label": "BANE · Kinetics",
        "required_roles": ("validated_minimum|system_geometry",),
        "fields": ("temperature_grid", "tunnelling", "rate_theory"),
    },
    "electronic_uv_vis": {
        "label": "UV-Vis",
        "required_roles": ("PL1_geometries|validated_minimum|system_geometry",),
        "fields": ("state_count", "line_shape", "fwhm_ev", "environment"),
    },
    "zaff_force_field": {
        "label": "ARCHITECT · ZAFF",
        "required_roles": ("definitive_geometry|validated_minimum|system_geometry",),
        "fields": ("training_fraction", "validation_fraction", "active_learning"),
    },
}


def validate_property_branch(
    branch: str,
    *,
    artifacts: Sequence[Mapping[str, Any]],
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return an immediate, branch-aware operational validation result."""

    if branch not in PROPERTY_BRANCH_FORMS:
        return {"valid": False, "missing": ["supported branch"], "warnings": []}
    roles = {str(item.get("role", "")) for item in artifacts}
    missing = []
    for requirement in PROPERTY_BRANCH_FORMS[branch]["required_roles"]:
        if not roles.intersection(requirement.split("|")):
            missing.append(requirement)
    values = dict(options or {})
    warnings = []
    if branch == "wms_rot":
        low = float(values.get("frequency_min_mhz", 0) or 0)
        high = float(values.get("frequency_max_mhz", 0) or 0)
        if high and high <= low:
            missing.append("frequency_max_mhz > frequency_min_mhz")
    if branch == "thermodynamics" and not values.get("temperature_grid"):
        warnings.append("default temperature grid will be used")
    if branch == "morpheus" and not values.get("final_validation", True):
        warnings.append("final MORPHEUS validation is disabled")
    return {
        "schema": "matrix.keymaker.property_branch_validation.v1",
        "branch": branch,
        "valid": not missing,
        "missing": missing,
        "warnings": warnings,
        "fields": list(PROPERTY_BRANCH_FORMS[branch]["fields"]),
    }


def provenance_graph(artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a compact artifact/tool dependency graph for interactive rendering."""

    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, str]] = []
    for index, raw in enumerate(artifacts):
        item = dict(raw)
        artifact_id = str(item.get("artifact_id", "") or f"artifact:{index}")
        producer = str(item.get("producer", "unknown"))
        producer_id = f"tool:{producer}"
        nodes.setdefault(
            producer_id,
            {"id": producer_id, "kind": "tool", "label": producer},
        )
        nodes[artifact_id] = {
            "id": artifact_id,
            "kind": "artifact",
            "label": str(item.get("role", Path(str(item.get("path", ""))).name)),
            "path": str(item.get("path", "")),
            "sha256": str(item.get("sha256", "")),
            "tool_version": str(item.get("tool_version", "")),
        }
        edges.append({"source": producer_id, "target": artifact_id, "kind": "produces"})
        for dependency in item.get("dependencies", []):
            dependency_id = str(dependency)
            nodes.setdefault(
                dependency_id,
                {"id": dependency_id, "kind": "artifact", "label": dependency_id},
            )
            edges.append(
                {"source": dependency_id, "target": artifact_id, "kind": "depends_on"}
            )
    return {
        "schema": "matrix.keymaker.provenance_graph.v1",
        "nodes": sorted(nodes.values(), key=lambda item: item["id"]),
        "edges": edges,
    }


def cache_impact(
    entries: Mapping[str, Mapping[str, Any]],
    *,
    changed_artifact_ids: Sequence[str] = (),
    changed_option_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Determine which cache entries are invalidated by declared changes."""

    changed_ids = {str(value) for value in changed_artifact_ids}
    changed_options = {str(value) for value in changed_option_keys}
    invalidated = []
    retained = []
    for fingerprint, raw in entries.items():
        item = dict(raw)
        dependencies = {str(value) for value in item.get("dependency_ids", [])}
        option_keys = {str(value) for value in item.get("option_keys", [])}
        reasons = []
        if dependencies.intersection(changed_ids):
            reasons.append("changed dependency")
        if option_keys.intersection(changed_options):
            reasons.append("changed option")
        target = invalidated if reasons else retained
        target.append({"fingerprint": fingerprint, "reasons": reasons})
    return {
        "schema": "matrix.keymaker.cache_impact.v1",
        "changed_artifact_ids": sorted(changed_ids),
        "changed_option_keys": sorted(changed_options),
        "invalidated": invalidated,
        "retained": retained,
    }


def diagnose_job(job: Mapping[str, Any], *, log_text: str = "") -> dict[str, Any]:
    """Translate a terminal background job into a compact recovery card."""

    status = str(job.get("status", ""))
    detail = str(job.get("progress_detail", ""))
    combined = f"{detail}\n{log_text[-12000:]}".casefold()
    category = "none"
    cause = "No failure detected."
    recovery = "No action required."
    patterns = (
        ("memory", r"out of memory|oom|cannot allocate", "Memory limit exceeded.", "Increase memory or reduce concurrency."),
        ("convergence", r"not converg|failed to converge|max(?:imum)? iterations", "The scientific tool did not converge.", "Restart from the last checkpoint with reviewed convergence controls."),
        ("input", r"invalid input|parse error|missing file|no such file", "An input or referenced file is invalid.", "Open the request and repair the highlighted input."),
        ("scheduler", r"timeout|walltime|queue|connection refused|ssh", "Execution target or walltime failed.", "Retry on an available target or request more walltime."),
    )
    if status in {"failed", "interrupted", "cancelled"}:
        category, cause, recovery = (
            "unknown",
            "The job ended without a recognized diagnostic.",
            "Inspect the final log lines and restart from the preserved request.",
        )
        for candidate, pattern, message, action in patterns:
            if re.search(pattern, combined):
                category, cause, recovery = candidate, message, action
                break
    return {
        "schema": "matrix.keymaker.failure_diagnostic.v1",
        "job_id": str(job.get("job_id", "")),
        "status": status,
        "category": category,
        "cause": cause,
        "recovery": recovery,
        "last_checkpoint": str(job.get("request", "")),
        "log_path": str(job.get("log_path", "")),
    }


def estimate_resources(
    action: str,
    *,
    input_count: int,
    options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a transparent operational estimate, never a scientific decision."""

    values = dict(options or {})
    scale = max(1, int(input_count))
    profiles = {
        "morpheus": (2, 4.0, 15, 0.5),
        "wmsrot": (1, 2.0, 2, 0.2),
        "thermo": (1, 2.0, 2, 0.2),
        "kinetics": (4, 8.0, 30, 1.0),
        "excited_states": (8, 24.0, 120, 5.0),
        "zaff": (8, 32.0, 180, 10.0),
        "sample": (8, 16.0, 120, 8.0),
        "optimiz": (8, 24.0, 180, 5.0),
    }
    selected = (2, 4.0, 10, 0.5)
    profile_name = "standard"
    for token, profile in profiles.items():
        if token in action.casefold():
            selected = profile
            profile_name = token
            break
    cpu, memory, minutes, disk = selected
    return {
        "schema": "matrix.keymaker.resource_estimate.v1",
        "profile": profile_name,
        "cpu_cores": int(values.get("cpu_cores", cpu)),
        "memory_gb": float(values.get("memory_gb", memory)),
        "walltime_minutes": int(minutes * (1 + 0.25 * (scale - 1))),
        "disk_gb": round(disk * scale, 2),
        "input_count": scale,
        "advisory_only": True,
        "confidence": "class estimate",
    }


def session_storyboard(
    menus: Mapping[str, Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Create the visual session sequence from registered outputs."""

    visual_suffixes = {".png", ".jpg", ".jpeg", ".svg", ".webp", ".pdf"}
    frames = []
    for menu, state in menus.items():
        menu_artifacts = [
            dict(item)
            for item in artifacts
            if str(item.get("menu", menu)) == menu
            and Path(str(item.get("path", ""))).suffix.casefold() in visual_suffixes
        ]
        frames.append(
            {
                "menu": menu,
                "status": str(state.get("status", "not_started")),
                "caption": str(state.get("message", "")),
                "visuals": menu_artifacts[:4],
            }
        )
    return {"schema": "matrix.keymaker.storyboard.v1", "frames": frames}


class OperationalPresetStore:
    """Persistent, editable operational presets scoped to one KEYMAKER session."""

    def __init__(self, root: Path | str) -> None:
        self.path = Path(root).expanduser().resolve() / "state" / "keymaker-presets.json"

    def snapshot(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": "matrix.keymaker.operational_presets.v1", "presets": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, name: str, *, branch: str, options: Mapping[str, Any]) -> dict[str, Any]:
        label = str(name).strip()
        if not label:
            raise ValueError("preset name is required")
        if branch not in PROPERTY_BRANCH_FORMS:
            raise ValueError("preset requires a supported Properties branch")
        payload = self.snapshot()
        records = [item for item in payload["presets"] if item["name"] != label]
        records.append(
            {
                "name": label,
                "branch": branch,
                "options": dict(options),
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        payload["presets"] = sorted(records, key=lambda item: item["name"].casefold())
        atomic_json_write(self.path, payload)
        return payload

    def delete(self, name: str) -> dict[str, Any]:
        payload = self.snapshot()
        payload["presets"] = [
            item for item in payload["presets"] if item["name"] != str(name)
        ]
        atomic_json_write(self.path, payload)
        return payload


def accessible_graphic_defaults() -> dict[str, Any]:
    return {
        "schema": "matrix.keymaker.graphic_accessibility.v1",
        "palette": "okabe-ito",
        "palette_hex": [
            "#0072B2",
            "#E69F00",
            "#009E73",
            "#D55E00",
            "#CC79A7",
            "#56B4E9",
            "#F0E442",
            "#000000",
        ],
        "require_visible_units": True,
        "require_alt_text": True,
        "prefer_svg": True,
        "print_safe": True,
    }


__all__ = [
    "OperationalPresetStore",
    "PROPERTY_BRANCH_FORMS",
    "accessible_graphic_defaults",
    "cache_impact",
    "diagnose_job",
    "estimate_resources",
    "provenance_graph",
    "session_storyboard",
    "validate_property_branch",
]
