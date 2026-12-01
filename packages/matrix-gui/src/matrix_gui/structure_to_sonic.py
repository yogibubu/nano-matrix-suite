"""Verified Keymaker orchestration for the ORACLE -> SMITH publication path.

This module owns no chemical algorithm.  It submits the existing ORACLE and
SMITH actions, verifies their versioned outputs, and advances the persistent
``matrix.workflow.v1`` plan only after those outputs are present and readable.
"""

from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, fields, replace
import json
from pathlib import Path
import shutil
import time

from matrix_core import (
    build_workflow_plan,
    complete_workflow_step,
    fail_workflow_step,
    read_workflow_plan,
    start_workflow_step,
    write_workflow_plan,
)

from .actions import oracle_import_action, oracle_smiles_import_action, smith_build_action
from .inspectors import inspect_oracle, inspect_smith
from .jobs import JobRecord, JobStatus, MatrixJobRunner
from .project import open_matrix_project
from .atomic_io import atomic_json_write


STRUCTURE_TO_SONIC_SCHEMA = "matrix.keymaker.structure_to_sonic.v1"
STRUCTURE_ARTIFACT = "matrix.input.structure.v1"
ORACLE_ARTIFACT = "matrix.xyz.primitives.v2"
SMITH_ARTIFACT = "oracle.gic.definition.v1"
DIAGNOSTICS_ARTIFACT = "matrix.smith.sonic_diagnostics.v2"
VISUALIZATION_ARTIFACT = "matrix.smith.sonic_visualization.v1"


@dataclass(frozen=True)
class StructureToSonicState:
    project_root: str
    phase: str = "waiting_for_source"
    source_kind: str = ""
    source: str = ""
    xyzin: str = ""
    oracle_report: str = ""
    oracle_human_report: str = ""
    topology_snapshot: str = ""
    diagnostics_directory: str = ""
    diagnostics_manifest: str = ""
    coordinate_report: str = ""
    aggregate_trajectory: str = ""
    active_step: str = ""
    active_job_id: str = ""
    message: str = "Choose a structure file or enter a SMILES string."
    last_error: str = ""
    schema: str = STRUCTURE_TO_SONIC_SCHEMA

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "StructureToSonicState":
        values: dict[str, str] = {}
        for item in fields(cls):
            if item.name in data:
                values[item.name] = str(data[item.name])
            elif item.default is not MISSING:
                values[item.name] = str(item.default)
            else:
                raise ValueError(f"structure-to-SONIC state lacks {item.name!r}")
        return cls(**values)


class StructureToSonicWorkflow:
    """Coordinate the first executable Keymaker scientific workflow."""

    def __init__(
        self,
        project_root: Path | str,
        *,
        runner: MatrixJobRunner | None = None,
        symmetrize_sonic: bool = True,
        symmetry_distance: float = 1.0e-3,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.project = open_matrix_project(workdir=self.project_root)
        self.runner = runner or MatrixJobRunner(max_workers=1)
        self.symmetrize_sonic = bool(symmetrize_sonic)
        self.symmetry_distance = float(symmetry_distance)
        self._owns_runner = runner is None
        self.state_path = self.project.workspace.state / "structure-to-sonic.json"
        self.plan = read_workflow_plan(self.project.workspace)
        if self.plan.recipe_key != "structure_to_sonic":
            raise ValueError(
                "The executable ORACLE -> SMITH path requires the structure_to_sonic recipe"
            )
        self.state = self._read_state() if self.state_path.is_file() else self._initial_state()
        self._write_state()

    @property
    def active(self) -> bool:
        return bool(self.state.active_job_id)

    @property
    def ready_to_visualize(self) -> bool:
        return self.state.phase in {"ready_to_visualize", "completed"}

    @property
    def xyzin(self) -> Path | None:
        return Path(self.state.xyzin) if self.state.xyzin else None

    def start_file(self, source: Path | str) -> JobRecord:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"structure file not found: {path}")
        imported = self._preserve_input(path)
        return self._start_oracle(source_kind="file", source=imported)

    def start_smiles(self, smiles: str) -> JobRecord:
        value = str(smiles).strip()
        if not value:
            raise ValueError("SMILES cannot be empty")
        return self._start_oracle(source_kind="smiles", source=value)

    def poll(self) -> StructureToSonicState:
        if not self.active:
            return self.state
        try:
            record = self.runner.record(self.state.active_job_id)
        except KeyError:
            return self._fail_active_step(
                "the recorded subprocess is no longer attached; restart the verified workflow"
            )
        if record.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
            detail = record.progress_detail.strip()
            message = f"{self.state.active_step}: {record.status.value}"
            if record.progress_total:
                message += f" ({record.progress_current}/{record.progress_total})"
            if detail:
                message += f" — {detail}"
            self._set_state(message=message)
            return self.state
        if record.status != JobStatus.COMPLETE:
            return self._fail_active_step(record.message or f"job ended as {record.status.value}")
        try:
            if self.state.active_step == "oracle_perception":
                return self._finish_oracle(record)
            if self.state.active_step == "smith_sonic":
                return self._finish_smith(record)
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            return self._fail_active_step(str(exc))
        return self._fail_active_step(f"unknown active workflow step {self.state.active_step!r}")

    def wait(self, *, timeout: float = 120.0, interval: float = 0.05) -> StructureToSonicState:
        deadline = time.monotonic() + float(timeout)
        while self.active and time.monotonic() < deadline:
            self.poll()
            if self.active:
                time.sleep(max(float(interval), 0.01))
        if self.active:
            raise TimeoutError(f"structure-to-SONIC workflow did not finish within {timeout:g} s")
        return self.state

    def mark_visualized(self) -> StructureToSonicState:
        if not self.ready_to_visualize:
            raise RuntimeError("SONIC diagnostics are not ready for visualization")
        step = next(item for item in self.plan.steps if item.id == "smith_visualize")
        if step.status != "completed":
            self.plan = start_workflow_step(
                self.plan,
                "smith_visualize",
                run_id="interactive-motion-viewer",
            )
            self.plan = complete_workflow_step(
                self.plan,
                "smith_visualize",
                produced_artifacts=(VISUALIZATION_ARTIFACT,),
            )
            write_workflow_plan(self.plan, self.project.workspace)
        self._set_state(
            phase="completed",
            message="ORACLE perception, SMITH construction and SONIC visualization completed.",
        )
        return self.state

    def close(self) -> None:
        if self._owns_runner:
            if self.active:
                self.runner.cancel(self.state.active_job_id)
            self.runner.shutdown(wait=False)

    def _start_oracle(self, *, source_kind: str, source: Path | str) -> JobRecord:
        if self.active:
            raise RuntimeError("a structure-to-SONIC job is already active")
        self.plan = build_workflow_plan(
            "structure_to_sonic",
            objective=self.plan.objective,
            project_id=self.plan.project_id,
            present_artifacts=(STRUCTURE_ARTIFACT,),
        )
        write_workflow_plan(self.plan, self.project.workspace)
        paths = self._output_paths()
        if source_kind == "smiles":
            action = oracle_smiles_import_action(
                self.project,
                str(source),
                paths["xyzin"],
                title=self.plan.project_id,
                report=paths["oracle_report"],
                human_report=paths["oracle_human_report"],
                topology_snapshot=paths["topology_snapshot"],
                cartesian_symmetrization="apply",
            )
            preserved_source = str(action.request.parameters["source"])
        else:
            preserved_source = str(Path(source).resolve())
            action = oracle_import_action(
                self.project,
                preserved_source,
                paths["xyzin"],
                source_kind="auto",
                report=paths["oracle_report"],
                human_report=paths["oracle_human_report"],
                topology_snapshot=paths["topology_snapshot"],
                symmetry_distance=self.symmetry_distance,
                cartesian_symmetrization="apply",
            )
        record = self.runner.submit(action.request)
        self.plan = start_workflow_step(
            self.plan,
            "oracle_perception",
            run_id=record.job_id,
        )
        write_workflow_plan(self.plan, self.project.workspace)
        self.state = StructureToSonicState(
            project_root=str(self.project_root),
            phase="oracle_running",
            source_kind=source_kind,
            source=preserved_source,
            xyzin=str(paths["xyzin"]),
            oracle_report=str(paths["oracle_report"]),
            oracle_human_report=str(paths["oracle_human_report"]),
            topology_snapshot=str(paths["topology_snapshot"]),
            diagnostics_directory=str(paths["diagnostics_directory"]),
            diagnostics_manifest=str(paths["diagnostics_manifest"]),
            coordinate_report=str(paths["coordinate_report"]),
            aggregate_trajectory=str(paths["aggregate_trajectory"]),
            active_step="oracle_perception",
            active_job_id=record.job_id,
            message="ORACLE is perceiving topology, symmetry, synthons and primitive coordinates.",
        )
        self._write_state()
        return record

    def _finish_oracle(self, _record: JobRecord) -> StructureToSonicState:
        xyzin = self._required_path(self.state.xyzin, "ORACLE enriched structure")
        for value, label in (
            (self.state.oracle_report, "ORACLE JSON report"),
            (self.state.oracle_human_report, "ORACLE human report"),
            (self.state.topology_snapshot, "ORACLE topology snapshot"),
        ):
            self._required_path(value, label)
        project = open_matrix_project(xyzin, workdir=self.project_root)
        required = {
            "BASIC",
            "SYMMETRY",
            "TOPOLOGY",
            "SYNTHONS",
            "PRIMITIVES",
            "ORACLE_SONIC_CONTRACT",
        }
        missing = sorted(required - set(project.sections))
        snapshot = inspect_oracle(xyzin)
        if missing:
            return self._fail_active_step(f"ORACLE output lacks sections: {', '.join(missing)}")
        if snapshot.atoms < 1 or not snapshot.point_group or not snapshot.primitives:
            return self._fail_active_step("ORACLE output failed the topology/PIC inspection gate")
        self.plan = complete_workflow_step(
            self.plan,
            "oracle_perception",
            produced_sections=project.sections,
            produced_artifacts=(ORACLE_ARTIFACT,),
        )
        write_workflow_plan(self.plan, self.project.workspace)
        action = smith_build_action(
            project,
            symmetrize=self.symmetrize_sonic,
            sycart=True,
            onic_orientation="SONIC",
            oracle_contract=True,
            diagnostics_directory=self.state.diagnostics_directory,
        )
        record = self.runner.submit(action.request)
        self.plan = start_workflow_step(self.plan, "smith_sonic", run_id=record.job_id)
        write_workflow_plan(self.plan, self.project.workspace)
        self._set_state(
            phase="smith_running",
            active_step="smith_sonic",
            active_job_id=record.job_id,
            message=(
                f"ORACLE verified {snapshot.atoms} atoms, {len(snapshot.bonds)} bonds and "
                f"{len(snapshot.rings)} rings ({snapshot.point_group}). SMITH is building SONICs."
            ),
        )
        return self.state

    def _finish_smith(self, _record: JobRecord) -> StructureToSonicState:
        xyzin = self._required_path(self.state.xyzin, "SMITH enriched structure")
        diagnostics = self._required_path(
            self.state.diagnostics_manifest,
            "SMITH diagnostics manifest",
        )
        self._required_path(self.state.coordinate_report, "SMITH coordinate report")
        self._required_path(self.state.aggregate_trajectory, "SMITH aggregate trajectory")
        payload = json.loads(diagnostics.read_text(encoding="utf-8"))
        snapshot = inspect_smith(xyzin)
        project = open_matrix_project(xyzin, workdir=self.project_root)
        if not snapshot.ready or snapshot.rank != snapshot.target_rank:
            return self._fail_active_step(
                f"SMITH rank gate failed: rank={snapshot.rank}, target={snapshot.target_rank}"
            )
        if not {"GIC", "SYCART"}.issubset(project.sections):
            return self._fail_active_step("SMITH output lacks GIC or SYCART")
        if int(payload.get("coordinate_count", -1)) != len(snapshot.gics):
            return self._fail_active_step("SMITH diagnostics do not cover every SONIC coordinate")
        self.plan = complete_workflow_step(
            self.plan,
            "smith_sonic",
            produced_sections=project.sections,
            produced_artifacts=(SMITH_ARTIFACT, DIAGNOSTICS_ARTIFACT),
        )
        write_workflow_plan(self.plan, self.project.workspace)
        self._set_state(
            phase="ready_to_visualize",
            active_step="",
            active_job_id="",
            message=(
                f"SMITH verified {len(snapshot.gics)} independent SONICs "
                f"(rank {snapshot.rank}/{snapshot.target_rank}). The human report, native "
                "xyzin and Cartesian motion trajectories are ready."
            ),
        )
        return self.state

    def _fail_active_step(self, error: str) -> StructureToSonicState:
        if self.state.active_step:
            self.plan = fail_workflow_step(self.plan, self.state.active_step, error=error)
            write_workflow_plan(self.plan, self.project.workspace)
        self._set_state(
            phase="failed",
            active_step="",
            active_job_id="",
            message=f"Workflow stopped: {error}",
            last_error=error,
        )
        return self.state

    def _initial_state(self) -> StructureToSonicState:
        paths = self._output_paths()
        return StructureToSonicState(
            project_root=str(self.project_root),
            xyzin=str(paths["xyzin"]),
            oracle_report=str(paths["oracle_report"]),
            oracle_human_report=str(paths["oracle_human_report"]),
            topology_snapshot=str(paths["topology_snapshot"]),
            diagnostics_directory=str(paths["diagnostics_directory"]),
            diagnostics_manifest=str(paths["diagnostics_manifest"]),
            coordinate_report=str(paths["coordinate_report"]),
            aggregate_trajectory=str(paths["aggregate_trajectory"]),
        )

    def _output_paths(self) -> dict[str, Path]:
        stem = self.plan.project_id
        # Keep the canonical SMITH location so the shared motion viewer can
        # discover the diagnostics from the xyzin alone.
        diagnostics = self.project.workspace.outputs / f"{stem}_sonic"
        return {
            "xyzin": self.project.workspace.outputs / f"{stem}.xyzin",
            "oracle_report": self.project.workspace.reports / "oracle-analysis.json",
            "oracle_human_report": self.project.workspace.reports / "oracle-analysis.txt",
            "topology_snapshot": self.project.workspace.reports / "oracle-topology.json",
            "diagnostics_directory": diagnostics,
            "diagnostics_manifest": diagnostics / "sonic_diagnostics.json",
            "coordinate_report": diagnostics / "sonic_coordinates.txt",
            "aggregate_trajectory": diagnostics / "sonic_motions.xyz",
        }

    def _preserve_input(self, source: Path) -> Path:
        destination = self.project.workspace.inputs / source.name
        if destination == source:
            return source
        if destination.exists():
            index = 2
            while True:
                candidate = destination.with_name(f"{destination.stem}-{index}{destination.suffix}")
                if not candidate.exists():
                    destination = candidate
                    break
                index += 1
        shutil.copy2(source, destination)
        return destination.resolve()

    def _read_state(self) -> StructureToSonicState:
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if payload.get("schema") != STRUCTURE_TO_SONIC_SCHEMA:
            raise ValueError("unsupported structure-to-SONIC state schema")
        return StructureToSonicState.from_dict(payload)

    def _set_state(self, **changes: str) -> None:
        self.state = replace(self.state, **changes)
        self._write_state()

    def _write_state(self) -> None:
        atomic_json_write(self.state_path, asdict(self.state))

    @staticmethod
    def _required_path(value: str, label: str) -> Path:
        path = Path(value)
        if not path.is_file():
            raise RuntimeError(f"{label} was not produced: {path}")
        return path
