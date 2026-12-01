from __future__ import annotations

"""Persistent Keymaker controller for hybrid DVR/GVPT2 spectroscopy."""

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path

from matrix_core import read_workflow_plan

from .actions import hybrid_vibrations_action
from .jobs import JobRecord, JobStatus, MatrixJobRunner
from .project import open_matrix_project
from .atomic_io import atomic_json_write


HYBRID_WORKFLOW_SCHEMA = "matrix.keymaker.hybrid-anharmonic.v1"


@dataclass(frozen=True)
class HybridAnharmonicSettings:
    fchk: str
    path_pairs: tuple[tuple[str, str], ...]
    anharmonic_log: str = ""
    dvr_levels: str = ""
    checkpoint: str = ""
    route: str = ""
    processors: int | None = None
    memory: str = ""
    minimum_principal_overlap: float = 0.90
    minimum_projection_gap: float = 0.10
    maximum_active_projection: float = 0.20
    minimum_tangent_singular_value: float = 1.0e-6
    maximum_mode_orthogonality_error: float = 1.0e-5

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "path_pairs",
            tuple((str(lower), str(upper)) for lower, upper in self.path_pairs),
        )
        if not self.path_pairs:
            raise ValueError("hybrid spectroscopy requires at least one path pair")


@dataclass(frozen=True)
class HybridAnharmonicState:
    phase: str = "ready"
    message: str = "Ready to validate the harmonic modes and large-amplitude path."
    active_job_id: str = ""
    report: str = ""
    csv_output: str = ""
    gaussian_input: str = ""
    settings: dict[str, object] | None = None
    schema: str = HYBRID_WORKFLOW_SCHEMA

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "HybridAnharmonicState":
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in raw.items() if key in known})


class HybridAnharmonicWorkflow:
    """Run or resume the provider-neutral hybrid spectroscopy backend for Keymaker.

    The controller accepts imported stationary/path artifacts as a restart point.
    They remain immutable inputs; partition, provider preparation and final
    assembly are repeatable jobs with a persistent scientific report.
    """

    def __init__(
        self,
        project_root: Path | str,
        *,
        runner: MatrixJobRunner | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.project = open_matrix_project(workdir=self.project_root)
        self.plan = read_workflow_plan(self.project.workspace)
        if self.plan.recipe_key != "hybrid_anharmonic_spectroscopy":
            raise ValueError(
                "The hybrid controller requires the hybrid_anharmonic_spectroscopy recipe"
            )
        self.runner = runner or MatrixJobRunner(max_workers=1)
        self._owns_runner = runner is None
        self.state_path = self.project.workspace.state / "hybrid-anharmonic.json"
        self.state = self._read_state()
        self._write_state()

    @property
    def active(self) -> bool:
        return bool(self.state.active_job_id)

    def start(self, settings: HybridAnharmonicSettings) -> JobRecord:
        if self.active:
            raise RuntimeError("a hybrid spectroscopy job is already active")
        output_dir = self.project.workspace.outputs / "hybrid-vibrations"
        output_dir.mkdir(parents=True, exist_ok=True)
        report = output_dir / "hybrid-vibrations.json"
        csv_output = output_dir / "hybrid-fundamentals.csv"
        gaussian_input = output_dir / "transverse-anharmonic.gjf"
        action = hybrid_vibrations_action(
            self.project,
            fchk=settings.fchk,
            path_pairs=settings.path_pairs,
            report=report,
            csv_output=csv_output if settings.anharmonic_log and settings.dvr_levels else None,
            anharmonic_log=settings.anharmonic_log or None,
            dvr_levels=settings.dvr_levels or None,
            gaussian_input=(
                gaussian_input if settings.checkpoint and settings.route else None
            ),
            checkpoint=settings.checkpoint,
            route=settings.route,
            processors=settings.processors,
            memory=settings.memory,
            minimum_principal_overlap=settings.minimum_principal_overlap,
            minimum_projection_gap=settings.minimum_projection_gap,
            maximum_active_projection=settings.maximum_active_projection,
            minimum_tangent_singular_value=settings.minimum_tangent_singular_value,
            maximum_mode_orthogonality_error=settings.maximum_mode_orthogonality_error,
        )
        record = self.runner.submit(action.request)
        self.state = HybridAnharmonicState(
            phase="running",
            message="TRINITY is validating the path partition and available spectral artifacts.",
            active_job_id=record.job_id,
            report=str(report),
            csv_output=str(csv_output),
            gaussian_input=str(gaussian_input),
            settings=asdict(settings),
        )
        self._write_state()
        return record

    def wait(self, timeout: float | None = None) -> HybridAnharmonicState:
        if not self.active:
            return self.state
        record = self.runner.wait(self.state.active_job_id, timeout=timeout)
        if record.status != JobStatus.COMPLETE:
            self.state = HybridAnharmonicState(
                phase="failed",
                message=record.message or "The hybrid spectroscopy backend failed.",
                report=self.state.report,
                csv_output=self.state.csv_output,
                gaussian_input=self.state.gaussian_input,
                settings=self.state.settings,
            )
            self._write_state()
            return self.state
        payload = json.loads(Path(self.state.report).read_text(encoding="utf-8"))
        complete = payload.get("status") == "complete"
        phase = "completed" if complete else "partitioned"
        message = (
            "Hybrid DVR/GVPT2 spectrum completed and validated."
            if complete
            else "Path partition validated; provider inputs or variational levels are still required."
        )
        self.state = HybridAnharmonicState(
            phase=phase,
            message=message,
            report=self.state.report,
            csv_output=self.state.csv_output,
            gaussian_input=self.state.gaussian_input,
            settings=self.state.settings,
        )
        self._write_state()
        return self.state

    def poll(self) -> HybridAnharmonicState:
        if not self.active:
            return self.state
        record = self.runner.record(self.state.active_job_id)
        if record.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
            return self.state
        return self.wait(timeout=0.0)

    def close(self) -> None:
        if self._owns_runner:
            self.runner.shutdown(wait=True)

    def _read_state(self) -> HybridAnharmonicState:
        if not self.state_path.is_file():
            return HybridAnharmonicState()
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        if raw.get("schema") != HYBRID_WORKFLOW_SCHEMA:
            raise ValueError("unsupported Keymaker hybrid spectroscopy state")
        state = HybridAnharmonicState.from_dict(raw)
        # A process-local job id cannot be resumed after Keymaker itself exits.
        if state.active_job_id:
            return HybridAnharmonicState(
                phase="ready",
                message="The previous monitor ended; rerun the deterministic stage from its saved inputs.",
                report=state.report,
                csv_output=state.csv_output,
                gaussian_input=state.gaussian_input,
                settings=state.settings,
            )
        return state

    def _write_state(self) -> None:
        atomic_json_write(self.state_path, asdict(self.state))
