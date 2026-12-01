"""Persistent bridge between declarative Keymaker plans and GUI tool actions."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping

from matrix_core import (
    ProvenanceLedger,
    WorkflowPlan,
    cancel_workflow_step,
    complete_workflow_step,
    confirm_workflow_step,
    fail_workflow_step,
    read_workflow_plan,
    restart_workflow_step,
    start_workflow_step,
    workflow_plan_path,
    workflow_step,
    workflow_step_readiness,
    write_workflow_plan,
)

from .actions import ToolAction
from .jobs import JobRecord, JobStatus
from .project import MatrixProjectState
from .atomic_io import atomic_json_write


JOB_BINDINGS_FILENAME = "gui-workflow-jobs.json"

_TOOL_ALIASES = {
    "gicforge": "smith",
    "qm_adapters": "qm",
    "vpt2_vci": "trinity",
    "dvr": "trinity",
    "gf": "trinity",
    "rovib": "rotational_spectroscopy",
    "thermo": "thermochemistry_kinetics",
    "kinetics": "bane",
}

_ACTION_ALIASES = {
    "import": "analyze",
    "reanalyze": "analyze",
    "perceive": "analyze",
    "prepare-reference": "analyze",
    "validate-ring-reconstruction": "analyze",
    "library-resolve": "library-resolve",
    "build-zaff": "build",
    "fit-r0": "fit",
    "isotopic-deltavib": "fit",
}

_PROVENANCE_EVENTS = {
    "workflow.step.confirmed": "authorization.granted",
    "workflow.step.restarted": "job.restarted",
    "workflow.step.cancelled": "job.cancelled",
    "workflow.step.started": "job.running",
    "workflow.step.completed": "workflow.completed",
    "workflow.step.failed": "workflow.failed",
    "workflow.running_steps.recovered": "job.failed",
}


@dataclass(frozen=True)
class WorkflowBinding:
    job_id: str
    step_id: str
    action: str


class WorkflowCoordinator:
    """Own workflow lifecycle transitions for one persistent GUI project.

    Scientific windows still build the commands.  The coordinator validates
    that a submitted action belongs to a ready workflow step, binds its job id,
    and records terminal state exactly once.
    """

    def __init__(self, project: MatrixProjectState) -> None:
        self.project = project
        self.plan: WorkflowPlan | None = None
        self.bindings: dict[str, WorkflowBinding] = {}
        if workflow_plan_path(project.workspace).is_file():
            self.plan = read_workflow_plan(project.workspace)
            self._load_bindings()

    @property
    def active(self) -> bool:
        return self.plan is not None

    def update_project(self, project: MatrixProjectState) -> None:
        self.project = project

    def confirm(self, step_id: str) -> WorkflowPlan:
        plan = self._require_plan()
        plan = confirm_workflow_step(plan, step_id)
        return self._save(plan, "workflow.step.confirmed", step_id)

    def restart(self, step_id: str) -> WorkflowPlan:
        plan = restart_workflow_step(self._require_plan(), step_id)
        return self._save(plan, "workflow.step.restarted", step_id)

    def cancel(self, step_id: str) -> WorkflowPlan:
        plan = cancel_workflow_step(self._require_plan(), step_id)
        return self._save(plan, "workflow.step.cancelled", step_id)

    def candidate_step(self, action: ToolAction) -> str | None:
        """Return the unique ready/confirmable step matching a GUI action."""
        if self.plan is None:
            return None
        action_name = str(action.request.parameters.get("action", "")).strip()
        action_tool = _canonical_tool(action.request.tool)
        candidates = []
        for step in self.plan.steps:
            if step.status not in {"ready", "awaiting_confirmation"}:
                continue
            if _canonical_tool(step.tool) != action_tool:
                continue
            expected = _canonical_action(step.action)
            actual = _canonical_action(action_name)
            if actual and expected != actual and expected not in actual and actual not in expected:
                continue
            candidates.append(step.id)
        return candidates[0] if len(candidates) == 1 else None

    def bind(self, action: ToolAction, record: JobRecord, *, step_id: str | None = None) -> str | None:
        """Bind a submitted job and transition the selected step to running."""
        if self.plan is None:
            return None
        selected = step_id or self.validate(action)
        if selected is None:
            return None
        readiness = workflow_step_readiness(self.plan, selected)
        if readiness.confirmation_required:
            raise PermissionError(f"workflow step {selected} requires explicit confirmation")
        if not readiness.ready:
            missing = (
                *readiness.missing_dependencies,
                *readiness.missing_sections,
                *readiness.missing_artifacts,
            )
            raise ValueError(
                f"workflow step {selected} is blocked"
                + (f": {', '.join(missing)}" if missing else "")
            )
        plan = start_workflow_step(self.plan, selected, run_id=record.job_id)
        action_name = str(action.request.parameters.get("action", ""))
        self.bindings[record.job_id] = WorkflowBinding(
            job_id=record.job_id,
            step_id=selected,
            action=action_name,
        )
        self._save_bindings()
        self._save(plan, "workflow.step.started", selected, {"job_id": record.job_id})
        return selected

    def validate(self, action: ToolAction, *, step_id: str | None = None) -> str | None:
        """Validate a prospective action before its subprocess is submitted."""
        if self.plan is None:
            return None
        selected = step_id or self.candidate_step(action)
        if selected is None:
            return None
        readiness = workflow_step_readiness(self.plan, selected)
        if readiness.confirmation_required:
            raise PermissionError(f"workflow step {selected} requires explicit confirmation")
        if not readiness.ready:
            missing = (
                *readiness.missing_dependencies,
                *readiness.missing_sections,
                *readiness.missing_artifacts,
            )
            raise ValueError(
                f"workflow step {selected} is blocked"
                + (f": {', '.join(missing)}" if missing else "")
            )
        return selected

    def finalize(self, record: JobRecord) -> str | None:
        """Apply one terminal job result to its workflow step exactly once."""
        binding = self.bindings.get(record.job_id)
        if binding is None or self.plan is None:
            return None
        step = workflow_step(self.plan, binding.step_id)
        if step.status != "running":
            return binding.step_id
        if record.status == JobStatus.COMPLETE:
            plan = complete_workflow_step(self.plan, binding.step_id)
            event = "workflow.step.completed"
            payload: Mapping[str, object] = {
                "job_id": record.job_id,
                "manifest": str(record.manifest_path),
            }
        elif record.status == JobStatus.CANCELLED:
            plan = cancel_workflow_step(self.plan, binding.step_id)
            event = "workflow.step.cancelled"
            payload = {"job_id": record.job_id}
        elif record.status == JobStatus.FAILED:
            plan = fail_workflow_step(
                self.plan,
                binding.step_id,
                error=record.message or f"job {record.job_id} failed",
            )
            event = "workflow.step.failed"
            payload = {"job_id": record.job_id, "error": record.message}
        else:
            return None
        self._save(plan, event, binding.step_id, payload)
        return binding.step_id

    def abandon_stale_running_steps(self) -> tuple[str, ...]:
        """Convert process-local running state left by a prior GUI into retryable failure."""
        if self.plan is None:
            return ()
        stale: list[str] = []
        plan = self.plan
        for step in plan.steps:
            if step.status != "running":
                continue
            plan = fail_workflow_step(
                plan,
                step.id,
                error="The previous GUI process ended before this job could be reconciled.",
            )
            stale.append(step.id)
        if stale:
            self._save(
                plan,
                "workflow.running_steps.recovered",
                "",
                {"steps": stale},
            )
        return tuple(stale)

    def _require_plan(self) -> WorkflowPlan:
        if self.plan is None:
            raise RuntimeError("this workspace has no Keymaker workflow plan")
        return self.plan

    def _save(
        self,
        plan: WorkflowPlan,
        event_type: str,
        step_id: str,
        payload: Mapping[str, object] | None = None,
    ) -> WorkflowPlan:
        self.plan = plan
        write_workflow_plan(plan, self.project.workspace)
        ProvenanceLedger(
            self.project.workspace,
            project_id=plan.project_id,
        ).append(
            _PROVENANCE_EVENTS[event_type],
            actor="matrix-gui",
            subject_id=step_id or plan.project_id,
            payload={"transition": event_type, **dict(payload or {})},
        )
        return plan

    @property
    def _bindings_path(self) -> Path:
        return self.project.workspace.state / JOB_BINDINGS_FILENAME

    def _load_bindings(self) -> None:
        path = self._bindings_path
        if not path.is_file():
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.bindings = {
            str(item["job_id"]): WorkflowBinding(
                job_id=str(item["job_id"]),
                step_id=str(item["step_id"]),
                action=str(item.get("action", "")),
            )
            for item in payload.get("bindings", ())
        }

    def _save_bindings(self) -> None:
        path = self._bindings_path
        atomic_json_write(
            path,
            {
                "schema": "matrix.gui.workflow-bindings.v1",
                "bindings": [
                    {"job_id": item.job_id, "step_id": item.step_id, "action": item.action}
                    for item in self.bindings.values()
                ],
            },
        )


def _canonical_tool(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    return _TOOL_ALIASES.get(normalized, normalized)


def _canonical_action(value: str) -> str:
    normalized = value.strip().lower().replace("_", "-")
    return _ACTION_ALIASES.get(normalized, normalized)
