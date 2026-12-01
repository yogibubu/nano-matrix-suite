from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
from typing import Mapping
import uuid

from matrix_core import ProvenanceLedger, WorkspaceLayout, build_run_manifest, sha256_file


MATRIX_PROGRESS_PREFIX = "MATRIX_PROGRESS "


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class JobRequest:
    tool: str
    command: tuple[str, ...]
    workspace: WorkspaceLayout
    xyzin: Path | None = None
    cwd: Path | None = None
    environment: Mapping[str, str] = field(default_factory=dict)
    parameters: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class JobRecord:
    job_id: str
    request: JobRequest
    status: JobStatus
    run_dir: Path
    log_path: Path
    manifest_path: Path
    returncode: int | None = None
    message: str = ""
    progress_current: int = 0
    progress_total: int = 0
    progress_detail: str = ""
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class MatrixJobRunner:
    """Small subprocess runner independent of Qt and suitable for GUI polling."""

    def __init__(self, *, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="matrix-gui"
        )
        self._lock = threading.RLock()
        self._records: dict[str, JobRecord] = {}
        self._futures: dict[str, Future[JobRecord]] = {}
        self._processes: dict[str, subprocess.Popen[str]] = {}

    def submit(self, request: JobRequest) -> JobRecord:
        if not request.command:
            raise ValueError("MATRIX GUI job command must not be empty")
        run_dir = request.workspace.new_run_dir(f"gui-{request.tool}")
        resolved_command = tuple(
            part.replace("{gui_job_dir}", str(run_dir)) for part in request.command
        )
        request = replace(request, command=resolved_command)
        job_id = uuid.uuid4().hex[:12]
        record = JobRecord(
            job_id=job_id,
            request=request,
            status=JobStatus.QUEUED,
            run_dir=run_dir,
            log_path=run_dir / "job.log",
            manifest_path=run_dir / "manifest.json",
        )
        with self._lock:
            self._records[job_id] = record
            self._write_manifest(record)
            self._record_provenance(record)
            self._futures[job_id] = self._executor.submit(self._execute, job_id)
        return record

    def record(self, job_id: str) -> JobRecord:
        with self._lock:
            return self._records[job_id]

    def records(self) -> tuple[JobRecord, ...]:
        with self._lock:
            return tuple(self._records.values())

    def wait(self, job_id: str, timeout: float | None = None) -> JobRecord:
        with self._lock:
            future = self._futures[job_id]
        return future.result(timeout=timeout)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            process = self._processes.get(job_id)
            future = self._futures.get(job_id)
            record = self._records[job_id]
        if process is not None and process.poll() is None:
            cancelled = replace(record, status=JobStatus.CANCELLED, message="cancelled by user")
            with self._lock:
                self._records[job_id] = cancelled
                self._write_manifest(cancelled)
                self._record_provenance(cancelled)
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                else:
                    process.terminate()
            except ProcessLookupError:
                pass
            return True
        if future is not None and future.cancel():
            cancelled = replace(
                record, status=JobStatus.CANCELLED, message="cancelled before start"
            )
            with self._lock:
                self._records[job_id] = cancelled
                self._write_manifest(cancelled)
                self._record_provenance(cancelled)
            return True
        return False

    def shutdown(self, *, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=False)

    def _execute(self, job_id: str) -> JobRecord:
        with self._lock:
            record = self._records[job_id]
            running = replace(record, status=JobStatus.RUNNING)
            self._records[job_id] = running
            self._write_manifest(running)
            self._record_provenance(running)
        request = running.request
        environment = os.environ.copy()
        environment.update({str(key): str(value) for key, value in request.environment.items()})
        try:
            with running.log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    list(request.command),
                    cwd=str(request.cwd or running.run_dir),
                    env=environment,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=(os.name == "posix"),
                )
                with self._lock:
                    self._processes[job_id] = process
                if process.stdout is None:
                    raise RuntimeError("MATRIX GUI job did not expose its output stream")
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    self._consume_progress(job_id, line)
                returncode = process.wait()
            with self._lock:
                cancelled = self._records[job_id].status == JobStatus.CANCELLED
            status = (
                JobStatus.CANCELLED
                if cancelled
                else JobStatus.COMPLETE
                if returncode == 0
                else JobStatus.FAILED
            )
            message = (
                "cancelled by user"
                if cancelled
                else ""
                if returncode == 0
                else f"command exited with status {returncode}"
            )
        except Exception as exc:
            returncode = None
            status = JobStatus.FAILED
            message = str(exc)
            running.log_path.write_text(message + "\n", encoding="utf-8")
        with self._lock:
            self._processes.pop(job_id, None)
            current = self._records[job_id]
            finished = replace(
                current,
                status=status,
                returncode=returncode,
                message=message,
            )
            self._records[job_id] = finished
            self._write_manifest(finished)
            self._record_provenance(finished)
        return finished

    def _consume_progress(self, job_id: str, line: str) -> None:
        if not line.startswith(MATRIX_PROGRESS_PREFIX):
            return
        try:
            payload = json.loads(line[len(MATRIX_PROGRESS_PREFIX) :])
            current = int(payload["current"])
            total = int(payload["total"])
            detail = str(payload.get("detail", ""))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return
        if current < 0 or total < 0 or current > total:
            return
        with self._lock:
            record = self._records[job_id]
            if record.status not in {JobStatus.RUNNING, JobStatus.QUEUED}:
                return
            self._records[job_id] = replace(
                record,
                progress_current=current,
                progress_total=total,
                progress_detail=detail,
            )

    def _write_manifest(self, record: JobRecord) -> None:
        inputs = {"xyzin": record.request.xyzin} if record.request.xyzin is not None else {}
        outputs = {"log": record.log_path} if record.log_path.is_file() else {}
        manifest = build_run_manifest(
            workflow=f"gui:{record.request.tool}",
            status=record.status.value,
            run_dir=record.run_dir,
            inputs=inputs,
            outputs=outputs,
            parameters=dict(record.request.parameters),
            backend={
                "kind": "subprocess",
                "returncode": record.returncode,
                "progress_current": record.progress_current,
                "progress_total": record.progress_total,
                "progress_detail": record.progress_detail,
            },
            messages=[record.message] if record.message else [],
            command=record.request.command,
        )
        manifest.write(record.manifest_path)

    def _record_provenance(self, record: JobRecord) -> None:
        event_type = {
            JobStatus.QUEUED: "job.queued",
            JobStatus.RUNNING: "job.running",
            JobStatus.COMPLETE: "job.completed",
            JobStatus.FAILED: "job.failed",
            JobStatus.CANCELLED: "job.cancelled",
        }[record.status]
        payload: dict[str, object] = {
            "tool": record.request.tool,
            "status": record.status.value,
            "run_directory": str(record.run_dir.relative_to(record.request.workspace.root)),
            "manifest": {
                "path": str(record.manifest_path.relative_to(record.request.workspace.root)),
                "schema": "oracle.run.v1",
                "sha256": sha256_file(record.manifest_path),
            },
        }
        if record.returncode is not None:
            payload["returncode"] = record.returncode
        if record.message:
            payload["message"] = record.message
        ProvenanceLedger(record.request.workspace).append(
            event_type,
            actor="matrix-job-runner",
            subject_id=record.job_id,
            payload=payload,
        )
