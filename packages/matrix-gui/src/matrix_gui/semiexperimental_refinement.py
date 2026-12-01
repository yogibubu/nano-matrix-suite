"""Verified Keymaker orchestration for an MSR-to-MORPHEUS delivery.

The coordinator owns no fitting or coordinate algorithm.  It preserves and
validates the MSR input, submits MORPHEUS, and accepts the run only when the
versioned reliability and minimal-delivery contracts are complete.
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
from matrix_morpheus import is_msr_file, read_msr_input

from .actions import morpheus_msr_action
from .jobs import JobRecord, JobStatus, MatrixJobRunner
from .project import open_matrix_project
from .atomic_io import atomic_json_write


MSR_REFINEMENT_SCHEMA = "matrix.keymaker.msr_semiexperimental_refinement.v2"
MSR_INPUT_ARTIFACT = "matrix.input.msr.v1"
OBSERVATIONS_ARTIFACT = "matrix.morpheus.observations.v1"
REFINED_ARTIFACT = "matrix.morpheus.refined_structure.v1"
RELIABILITY_ARTIFACT = "matrix.morpheus.reliability.v1"
FIT_COMPARISON_ARTIFACT = "matrix.morpheus.fit_comparison.v1"
LATEX_ARTIFACT = "matrix.morpheus.coauthor_latex.v1"
PDF_ARTIFACT = "matrix.morpheus.coauthor_pdf.v1"
DELIVERY_FILES = frozenset(
    {
        "semiexp_geometry.xyz",
        "semiexp_geometry_safety.json",
        "semiexp_fit_comparison.json",
        "semiexp_manifest.json",
        "semiexp_report.html",
        "semiexp_results.tex",
        "semiexp_results.pdf",
    }
)


@dataclass(frozen=True)
class MsrRefinementState:
    project_root: str
    phase: str = "waiting_for_msr"
    source: str = ""
    preserved_input: str = ""
    xyzin: str = ""
    output_directory: str = ""
    geometry: str = ""
    html_report: str = ""
    latex_report: str = ""
    pdf_report: str = ""
    reliability: str = ""
    fit_comparison: str = ""
    manifest: str = ""
    input_copy: str = ""
    active_job_id: str = ""
    message: str = (
        "Choose the MSR file; KeyMaker will import, fit and validate it, then "
        "package a delivery when the geometry criteria pass."
    )
    last_error: str = ""
    schema: str = MSR_REFINEMENT_SCHEMA

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "MsrRefinementState":
        values: dict[str, str] = {}
        for item in fields(cls):
            if item.name in data:
                values[item.name] = str(data[item.name])
            elif item.default is not MISSING:
                values[item.name] = str(item.default)
            else:
                raise ValueError(f"MSR refinement state lacks {item.name!r}")
        return cls(**values)


class MsrRefinementWorkflow:
    def __init__(
        self,
        project_root: Path | str,
        *,
        runner: MatrixJobRunner | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.project = open_matrix_project(workdir=self.project_root)
        self.runner = runner or MatrixJobRunner(max_workers=1)
        self._owns_runner = runner is None
        self.state_path = self.project.workspace.state / "msr-semiexperimental-refinement.json"
        self.plan = read_workflow_plan(self.project.workspace)
        if self.plan.recipe_key != "msr_semiexperimental_refinement":
            raise ValueError("The MSR path requires the msr_semiexperimental_refinement recipe")
        self.state = self._read_state() if self.state_path.is_file() else self._initial_state()
        self._write_state()

    @property
    def active(self) -> bool:
        return bool(self.state.active_job_id)

    @property
    def completed(self) -> bool:
        return self.state.phase == "completed"

    def start(
        self,
        source: Path | str,
        *,
        fit_regularization_scale: float = 0.0,
        excluded_rotational_constants: tuple[str, ...] = (),
    ) -> JobRecord:
        if self.active:
            raise RuntimeError("an MSR refinement is already active")
        if float(fit_regularization_scale) < 0.0:
            raise ValueError("MSR fit regularization scale cannot be negative")
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MSR file not found: {path}")
        if not is_msr_file(path):
            raise ValueError(f"The selected file is not a recognizable MSR input: {path}")
        parsed = read_msr_input(path)
        if not parsed.observations:
            raise ValueError("The MSR input contains no isotopologue observations")
        preserved = self._preserve_input(path)
        paths = self._output_paths()
        self.plan = build_workflow_plan(
            "msr_semiexperimental_refinement",
            objective=self.plan.objective,
            project_id=self.plan.project_id,
            present_artifacts=(MSR_INPUT_ARTIFACT,),
        )
        self.plan = start_workflow_step(
            self.plan, "morpheus_import_msr", run_id="validated-msr-import"
        )
        self.plan = complete_workflow_step(
            self.plan,
            "morpheus_import_msr",
            produced_sections=("BASIC", "ISOTOPOLOGUES"),
            produced_artifacts=(OBSERVATIONS_ARTIFACT,),
        )
        action = morpheus_msr_action(
            self.project,
            msr=preserved,
            outdir=paths["output_directory"],
            xyzin=paths["xyzin"],
            fit_regularization_scale=float(fit_regularization_scale),
            excluded_rotational_constants=tuple(excluded_rotational_constants),
            explicit_model=bool(parsed.geometry.fixed_parameters),
            source_method=parsed.source_method,
        )
        record = self.runner.submit(action.request)
        self.plan = start_workflow_step(self.plan, "morpheus_refine", run_id=record.job_id)
        write_workflow_plan(self.plan, self.project.workspace)
        self.state = MsrRefinementState(
            project_root=str(self.project_root),
            phase="running",
            source=str(path),
            preserved_input=str(preserved),
            xyzin=str(paths["xyzin"]),
            output_directory=str(paths["output_directory"]),
            geometry=str(paths["geometry"]),
            html_report=str(paths["html_report"]),
            latex_report=str(paths["latex_report"]),
            pdf_report=str(paths["pdf_report"]),
            reliability=str(paths["reliability"]),
            fit_comparison=str(paths["fit_comparison"]),
            manifest=str(paths["manifest"]),
            input_copy=str(paths["output_directory"] / preserved.name),
            active_job_id=record.job_id,
            message=(
                f"Validated {len(parsed.observations)} isotopologues. MORPHEUS is running "
                "the SONIC/LINK refinement, the explicitly constrained comparison "
                "when requested, and the method-specific geometry review."
            ),
        )
        self._write_state()
        return record

    def poll(self) -> MsrRefinementState:
        if not self.active:
            return self.state
        record = self.runner.record(self.state.active_job_id)
        if record.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
            return self.state
        if record.status != JobStatus.COMPLETE:
            return self._fail(record.message or f"MORPHEUS ended as {record.status.value}")
        try:
            self._verify_delivery()
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            return self._fail(str(exc))
        self.plan = complete_workflow_step(
            self.plan,
            "morpheus_refine",
            produced_sections=("MORPHEUS",),
            produced_artifacts=(
                REFINED_ARTIFACT,
                RELIABILITY_ARTIFACT,
                FIT_COMPARISON_ARTIFACT,
                LATEX_ARTIFACT,
                PDF_ARTIFACT,
            ),
        )
        write_workflow_plan(self.plan, self.project.workspace)
        self._set_state(
            phase="completed",
            active_job_id="",
            message=(
                "MORPHEUS completed the reliable MSR contract. The delivery includes the "
                "free/constrained comparison, geometry, reliability, manifest, HTML, "
                "standalone LaTeX and its PDF."
            ),
        )
        return self.state

    def wait(self, *, timeout: float = 600.0, interval: float = 0.05) -> MsrRefinementState:
        deadline = time.monotonic() + float(timeout)
        while self.active and time.monotonic() < deadline:
            self.poll()
            if self.active:
                time.sleep(max(float(interval), 0.01))
        if self.active:
            raise TimeoutError(f"MSR refinement did not finish within {timeout:g} s")
        return self.state

    def close(self) -> None:
        if self._owns_runner:
            if self.active:
                self.runner.cancel(self.state.active_job_id)
            self.runner.shutdown(wait=False)

    def _verify_delivery(self) -> None:
        root = Path(self.state.output_directory)
        safety = json.loads(Path(self.state.reliability).read_text(encoding="utf-8"))
        if safety.get("policy") == "parameter_review_required":
            raise RuntimeError(
                "MORPHEUS fit completed; delivery awaits method- and parameter-specific "
                "geometry review. Inspect semiexp_geometry_safety.json and semiexp_report.html."
            )
        expected = set(DELIVERY_FILES)
        expected.add(Path(self.state.input_copy).name)
        actual = {item.name for item in root.iterdir()}
        if actual != expected:
            raise RuntimeError(
                "MORPHEUS delivery is not minimal: "
                f"expected {sorted(expected)}, found {sorted(actual)}"
            )
        if Path(self.state.input_copy).read_bytes() != Path(self.state.preserved_input).read_bytes():
            raise RuntimeError("MORPHEUS delivery does not preserve the exact MSR input")
        if safety.get("reliable") is not True:
            raise RuntimeError("MORPHEUS reliability gate did not pass")
        comparison = json.loads(Path(self.state.fit_comparison).read_text(encoding="utf-8"))
        if comparison.get("schema") != FIT_COMPARISON_ARTIFACT:
            raise RuntimeError("MORPHEUS fit-comparison contract is missing or unsupported")
        if not {"free_fit", "constrained_fit", "constraint_model"}.issubset(comparison):
            raise RuntimeError("MORPHEUS fit-comparison contract is incomplete")
        manifest = json.loads(Path(self.state.manifest).read_text(encoding="utf-8"))
        if manifest.get("parameters", {}).get("delivery_cleanup") != "reliable_result_minimal":
            raise RuntimeError("MORPHEUS manifest lacks the minimal-delivery contract")
        latex = Path(self.state.latex_report).read_text(encoding="utf-8").strip()
        if not latex.startswith("\\documentclass") or not latex.endswith("\\end{document}"):
            raise RuntimeError("MORPHEUS did not produce a standalone LaTeX document")
        pdf = Path(self.state.pdf_report)
        if not pdf.is_file() or not pdf.read_bytes().startswith(b"%PDF-"):
            raise RuntimeError("MORPHEUS did not compile the standalone LaTeX to a valid PDF")

    def _fail(self, error: str) -> MsrRefinementState:
        self.plan = fail_workflow_step(self.plan, "morpheus_refine", error=error)
        write_workflow_plan(self.plan, self.project.workspace)
        self._set_state(
            phase="failed",
            active_job_id="",
            message=f"MORPHEUS workflow stopped: {error}",
            last_error=error,
        )
        return self.state

    def _output_paths(self) -> dict[str, Path]:
        root = self.project.workspace.outputs / "morpheus"
        return {
            "xyzin": self.project.workspace.outputs / f"{self.plan.project_id}.xyzin",
            "output_directory": root,
            "geometry": root / "semiexp_geometry.xyz",
            "html_report": root / "semiexp_report.html",
            "latex_report": root / "semiexp_results.tex",
            "pdf_report": root / "semiexp_results.pdf",
            "reliability": root / "semiexp_geometry_safety.json",
            "fit_comparison": root / "semiexp_fit_comparison.json",
            "manifest": root / "semiexp_manifest.json",
        }

    def _initial_state(self) -> MsrRefinementState:
        paths = self._output_paths()
        return MsrRefinementState(
            project_root=str(self.project_root),
            xyzin=str(paths["xyzin"]),
            output_directory=str(paths["output_directory"]),
            geometry=str(paths["geometry"]),
            html_report=str(paths["html_report"]),
            latex_report=str(paths["latex_report"]),
            pdf_report=str(paths["pdf_report"]),
            reliability=str(paths["reliability"]),
            fit_comparison=str(paths["fit_comparison"]),
            manifest=str(paths["manifest"]),
            input_copy="",
        )

    def _preserve_input(self, source: Path) -> Path:
        destination = self.project.workspace.inputs / source.name
        if destination != source:
            if destination.exists():
                index = 2
                while destination.exists():
                    destination = destination.with_name(
                        f"{source.stem}-{index}{source.suffix}"
                    )
                    index += 1
            shutil.copy2(source, destination)
        return destination.resolve()

    def _read_state(self) -> MsrRefinementState:
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        schema = payload.get("schema")
        if schema not in {
            "matrix.keymaker.msr_semiexperimental_refinement.v1",
            MSR_REFINEMENT_SCHEMA,
        }:
            raise ValueError("unsupported MSR refinement state schema")
        if schema != MSR_REFINEMENT_SCHEMA:
            payload["schema"] = MSR_REFINEMENT_SCHEMA
            payload.setdefault(
                "fit_comparison",
                str(self._output_paths()["fit_comparison"]),
            )
        return MsrRefinementState.from_dict(payload)

    def _set_state(self, **changes: str) -> None:
        self.state = replace(self.state, **changes)
        self._write_state()

    def _write_state(self) -> None:
        atomic_json_write(self.state_path, asdict(self.state))
