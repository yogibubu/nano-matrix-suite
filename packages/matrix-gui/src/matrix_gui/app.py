from __future__ import annotations

import argparse
from pathlib import Path
import sys

from matrix_core import (
    build_host_capability_snapshot,
    host_snapshot_json,
    package_registry_json,
    package_registry_lines,
)
from matrix_core.entrypoints import matrix_command

from .jobs import JobRequest, JobStatus, MatrixJobRunner
from .actions import ToolAction
from .project import MatrixProjectState, open_matrix_project
from .registry import (
    MatrixToolWindowSpec,
    matrix_tool_window,
    matrix_tool_windows,
    workflow_tool_window_key,
)
from .workflow_coordinator import WorkflowCoordinator
from .capabilities import load_runtime_capabilities
from .coverage import capability_coverage_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the MATRIX desktop shell")
    parser.add_argument(
        "tool",
        nargs="?",
        help=(
            "Open ORACLE, APOC, FRAGMENTS, SMITH, ARCHITECT, LINK, SENTINEL, "
            "MORPHEUS, TRINITY or a spectroscopy window"
        ),
    )
    parser.add_argument("xyzin", nargs="?", type=Path, help="Existing MATRIX enriched XYZ project")
    parser.add_argument("--workdir", type=Path, help="Workspace for runs, logs and reports")
    parser.add_argument(
        "--project-root",
        type=Path,
        help="Resume an existing persistent Keymaker project",
    )
    parser.add_argument(
        "--keymaker",
        action="store_true",
        help="Always open Keymaker in guided project mode",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Create the offscreen shell and exit immediately",
    )
    parser.add_argument(
        "--coverage-report",
        action="store_true",
        help="Audit tool-contract, workflow and GUI coverage, then exit",
    )
    parser.add_argument(
        "--package-registry",
        nargs="?",
        const="text",
        choices=("text", "json"),
        help="Print the canonical 35-package Keymaker registry, then exit",
    )
    parser.add_argument(
        "--host-snapshot-json",
        action="store_true",
        help="Print this node's package, program, ABI and resource snapshot, then exit",
    )
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.host_snapshot_json:
        environment = load_runtime_capabilities(args.workdir).environment
        print(host_snapshot_json(build_host_capability_snapshot(environment)))
        return 0
    if args.package_registry:
        if args.package_registry == "json":
            print(package_registry_json())
        else:
            print("package\tmode\tlayer\tcapabilities\texecutors")
            print("\n".join(package_registry_lines()))
        return 0
    if args.coverage_report:
        report = capability_coverage_report()
        print(report.summary)
        for issue in report.issues:
            print(f"- {issue.category} [{issue.key}]: {issue.message}")
        return 0 if report.complete else 2
    selected = None
    xyzin = args.xyzin
    if args.tool:
        try:
            selected = matrix_tool_window(args.tool)
        except KeyError:
            if xyzin is None and Path(args.tool).suffix.lower() in {".xyzin", ".xyz"}:
                xyzin = Path(args.tool)
            else:
                raise
    launch_keymaker = (
        args.keymaker or args.project_root is not None or (selected is None and xyzin is None)
    )
    project = None if launch_keymaker else open_matrix_project(xyzin, workdir=args.workdir)
    projects_dir = Path(args.workdir).expanduser().resolve() if args.workdir else Path.cwd()
    try:
        return _run_qt(
            project,
            selected_tool=selected,
            smoke_test=args.smoke_test,
            launch_keymaker=launch_keymaker,
            projects_dir=projects_dir,
            project_root=args.project_root,
        )
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("PySide6"):
            raise SystemExit(
                "PySide6 is not installed. Install the GUI extra with "
                "`pip install -e packages/matrix-gui[qt]`."
            ) from exc
        raise


def main() -> None:
    raise SystemExit(run(sys.argv[1:]))


def _run_qt(
    project: MatrixProjectState | None,
    *,
    selected_tool: MatrixToolWindowSpec | None = None,
    smoke_test: bool = False,
    launch_keymaker: bool = False,
    projects_dir: Path | None = None,
    project_root: Path | None = None,
) -> int:
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QIcon, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QSplitter,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QTextEdit,
        QTreeWidget,
        QTreeWidgetItem,
        QVBoxLayout,
        QWidget,
    )
    from .keymaker_window import KeymakerWindow
    from .windows import BaseToolWindow, _tool_logo_path, create_tool_window

    class MatrixShellWindow(QMainWindow):
        def __init__(self, state: MatrixProjectState) -> None:
            super().__init__()
            self.state = state
            self.capabilities = load_runtime_capabilities(state.workspace.root)
            self.runner = MatrixJobRunner(
                max_workers=self.capabilities.environment.local_limits.max_concurrent_jobs
            )
            self.tool_windows: dict[str, BaseToolWindow] = {}
            self.job_targets: dict[str, Path] = {}
            self.finalized_jobs: set[str] = set()
            self.workflow = WorkflowCoordinator(state)
            self.setWindowTitle("nano-Matrix")
            logo_path = _tool_logo_path("matrix")
            if logo_path.is_file():
                self.setWindowIcon(QIcon(str(logo_path)))
            self.resize(1180, 760)
            self._build_ui()
            self._refresh()
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._refresh_jobs)
            self.timer.start(400)

        def _build_ui(self) -> None:
            root = QWidget()
            self.setCentralWidget(root)
            layout = QVBoxLayout(root)
            header = QHBoxLayout()
            logo_path = _tool_logo_path("matrix")
            if logo_path.is_file():
                logo = QLabel()
                logo.setFixedSize(72, 72)
                logo.setPixmap(
                    QPixmap(str(logo_path)).scaled(
                        68, 68, Qt.KeepAspectRatio, Qt.SmoothTransformation
                    )
                )
                logo.setAlignment(Qt.AlignCenter)
                header.addWidget(logo)
            title = QLabel("nano-Matrix")
            title.setStyleSheet("font-size: 22px; font-weight: 600;")
            self.path_label = QLabel()
            self.path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            open_button = QPushButton("Open xyzin")
            open_button.clicked.connect(self._open_project)
            self.validate_button = QPushButton("Validate")
            self.validate_button.clicked.connect(self._validate_project)
            header.addWidget(title)
            header.addWidget(self.path_label, stretch=1)
            header.addWidget(open_button)
            header.addWidget(self.validate_button)
            layout.addLayout(header)

            splitter = QSplitter(Qt.Horizontal)
            self.tool_tree = QTreeWidget()
            self.tool_tree.setHeaderLabels(("Tool", "State"))
            self.tool_tree.itemDoubleClicked.connect(lambda *_args: self._open_selected_tool())
            splitter.addWidget(self.tool_tree)

            right_tabs = QTabWidget()
            project_tab = QWidget()
            project_layout = QVBoxLayout(project_tab)
            self.sections_table = QTableWidget(0, 2)
            self.sections_table.setHorizontalHeaderLabels(("Section", "Owner"))
            project_layout.addWidget(self.sections_table)
            self.details = QTextEdit()
            self.details.setReadOnly(True)
            project_layout.addWidget(self.details)
            open_tool_button = QPushButton("Open selected tool")
            open_tool_button.clicked.connect(self._open_selected_tool)
            project_layout.addWidget(open_tool_button)
            right_tabs.addTab(project_tab, "Project")

            jobs_tab = QWidget()
            jobs_layout = QVBoxLayout(jobs_tab)
            self.jobs_table = QTableWidget(0, 4)
            self.jobs_table.setHorizontalHeaderLabels(("Job", "Tool", "State", "Run directory"))
            self.jobs_table.itemSelectionChanged.connect(self._show_selected_job_log)
            self.job_log = QTextEdit()
            self.job_log.setReadOnly(True)
            jobs_layout.addWidget(self.jobs_table, stretch=2)
            jobs_layout.addWidget(self.job_log, stretch=1)
            right_tabs.addTab(jobs_tab, "Jobs / Logs")

            workflow_tab = QWidget()
            workflow_layout = QVBoxLayout(workflow_tab)
            self.workflow_summary = QLabel()
            self.workflow_summary.setWordWrap(True)
            workflow_layout.addWidget(self.workflow_summary)
            self.workflow_table = QTableWidget(0, 5)
            self.workflow_table.setHorizontalHeaderLabels(
                ("Step", "Tool", "Action", "State", "Attempts")
            )
            self.workflow_table.itemSelectionChanged.connect(self._update_workflow_buttons)
            workflow_layout.addWidget(self.workflow_table, stretch=1)
            workflow_actions = QHBoxLayout()
            self.workflow_confirm = QPushButton("Confirm selected step")
            self.workflow_confirm.clicked.connect(self._confirm_workflow_step)
            self.workflow_retry = QPushButton("Retry selected step")
            self.workflow_retry.clicked.connect(self._retry_workflow_step)
            self.workflow_open_tool = QPushButton("Open responsible tool")
            self.workflow_open_tool.clicked.connect(self._open_workflow_tool)
            self.workflow_recover = QPushButton("Recover stale runs")
            self.workflow_recover.clicked.connect(self._recover_stale_workflow_steps)
            workflow_actions.addWidget(self.workflow_confirm)
            workflow_actions.addWidget(self.workflow_retry)
            workflow_actions.addWidget(self.workflow_open_tool)
            workflow_actions.addWidget(self.workflow_recover)
            workflow_actions.addStretch(1)
            workflow_layout.addLayout(workflow_actions)
            right_tabs.addTab(workflow_tab, "Keymaker workflow")

            capability_tab = QWidget()
            capability_layout = QVBoxLayout(capability_tab)
            capability_summary = QLabel(self.capabilities.resource_summary)
            capability_summary.setWordWrap(True)
            capability_layout.addWidget(capability_summary)
            coverage = capability_coverage_report()
            coverage_summary = QLabel(coverage.summary)
            coverage_summary.setWordWrap(True)
            coverage_summary.setStyleSheet(
                "color: #2f6b3c;" if coverage.complete else "color: #9a5b00;"
            )
            capability_layout.addWidget(coverage_summary)
            self.capability_table = QTableWidget(0, 4)
            self.capability_table.setHorizontalHeaderLabels(
                ("Backend", "Local", "Remote machines", "Reason")
            )
            self.capability_table.setRowCount(len(self.capabilities.backends))
            for row, backend in enumerate(self.capabilities.backends):
                values = (
                    backend.key,
                    "yes" if backend.local else "no",
                    ", ".join(backend.remote_machines) or "none",
                    backend.reason,
                )
                for column, value in enumerate(values):
                    self.capability_table.setItem(row, column, QTableWidgetItem(value))
            self.capability_table.resizeColumnsToContents()
            capability_layout.addWidget(self.capability_table, stretch=1)
            right_tabs.addTab(capability_tab, "System capabilities")
            splitter.addWidget(right_tabs)
            splitter.setStretchFactor(0, 1)
            splitter.setStretchFactor(1, 3)
            layout.addWidget(splitter, stretch=1)

            self.tool_tree.currentItemChanged.connect(self._show_tool_details)

        def _open_project(self) -> None:
            path, _filter = QFileDialog.getOpenFileName(
                self,
                "Open MATRIX xyzin",
                str(self.state.xyzin.parent if self.state.xyzin else Path.cwd()),
                "MATRIX project (*.xyzin);;XYZ files (*.xyz);;All files (*)",
            )
            if not path:
                return
            try:
                self.state = open_matrix_project(path, workdir=self.state.workspace.root)
                self.workflow = WorkflowCoordinator(self.state)
            except Exception as exc:
                QMessageBox.critical(self, "Cannot open project", str(exc))
                return
            for window in self.tool_windows.values():
                window.close()
            self.tool_windows.clear()
            self._refresh()

        def _refresh(self) -> None:
            self.path_label.setText(
                str(self.state.xyzin)
                if self.state.xyzin
                else f"Workspace: {self.state.workspace.root}"
            )
            self.validate_button.setEnabled(self.state.xyzin is not None)
            self.tool_tree.clear()
            for spec in matrix_tool_windows():
                state = "ready" if self.state.ready(spec) else "needs input"
                item = QTreeWidgetItem((spec.title, state))
                item.setData(0, Qt.UserRole, spec.key)
                self.tool_tree.addTopLevelItem(item)
            self.tool_tree.resizeColumnToContents(0)
            owners = {
                section: spec.title
                for spec in matrix_tool_windows()
                for section in (*spec.owned_sections, *spec.compatibility_sections)
            }
            self.sections_table.setRowCount(len(self.state.sections))
            for row, section in enumerate(self.state.sections):
                self.sections_table.setItem(row, 0, QTableWidgetItem(section))
                self.sections_table.setItem(
                    row, 1, QTableWidgetItem(owners.get(section, "shared/adaptor"))
                )
            self.sections_table.resizeColumnsToContents()
            if self.tool_tree.topLevelItemCount():
                self.tool_tree.setCurrentItem(self.tool_tree.topLevelItem(0))
            self._refresh_workflow()

        def _selected_spec(self) -> MatrixToolWindowSpec | None:
            item = self.tool_tree.currentItem()
            if item is None:
                return None
            key = item.data(0, Qt.UserRole)
            return matrix_tool_window(str(key)) if key else None

        def _show_tool_details(self, *_args) -> None:
            spec = self._selected_spec()
            self.details.setPlainText(_tool_detail_text(spec, self.state) if spec else "")

        def _open_selected_tool(self) -> None:
            spec = self._selected_spec()
            if spec is None:
                return
            window = self.tool_windows.get(spec.key)
            if window is None:
                window = create_tool_window(
                    spec,
                    self.state,
                    self._submit_tool_action,
                    cancel_job=self.runner.cancel,
                    job_record=self.runner.record,
                    open_tool=lambda key: self.open_tool(matrix_tool_window(key)),
                )
                self.tool_windows[spec.key] = window
            window.show()
            window.raise_()
            window.activateWindow()

        def open_tool(self, spec: MatrixToolWindowSpec) -> None:
            for index in range(self.tool_tree.topLevelItemCount()):
                item = self.tool_tree.topLevelItem(index)
                if item.data(0, Qt.UserRole) == spec.key:
                    self.tool_tree.setCurrentItem(item)
                    break
            self._open_selected_tool()

        def _validate_project(self) -> None:
            if self.state.xyzin is None:
                return
            request = JobRequest(
                tool="oracle",
                command=(*matrix_command(), "validate", str(self.state.xyzin)),
                workspace=self.state.workspace,
                xyzin=self.state.xyzin,
                cwd=Path.cwd(),
                parameters={"action": "validate"},
            )
            self.runner.submit(request)
            self._refresh_jobs()

        def _submit_tool_action(self, action: ToolAction):
            try:
                step_id = self.workflow.validate(action)
            except (PermissionError, ValueError) as exc:
                QMessageBox.warning(self, "Workflow action blocked", str(exc))
                return None
            record = self.runner.submit(action.request)
            self.workflow.bind(action, record, step_id=step_id)
            if action.target_xyzin is not None:
                self.job_targets[record.job_id] = action.target_xyzin
            self._refresh_jobs()
            return record

        def _refresh_jobs(self) -> None:
            records = self.runner.records()
            self.jobs_table.setRowCount(len(records))
            for row, record in enumerate(records):
                status = record.status.value
                if record.progress_total and record.status == JobStatus.RUNNING:
                    status += f" {record.progress_current}/{record.progress_total}"
                representation = str(getattr(record, "representation_mode", "") or "")
                basin = str(getattr(record, "basin_id", "") or "")
                if representation:
                    status += f" · {representation}"
                if basin:
                    status += f" · basin={basin}"
                if bool(getattr(record, "fallback_used", False)):
                    status += " · FALLBACK"
                values = (record.job_id, record.request.tool, status, str(record.run_dir))
                for column, value in enumerate(values):
                    self.jobs_table.setItem(row, column, QTableWidgetItem(value))
            self.jobs_table.resizeColumnsToContents()
            refresh_project = False
            project_target = self.state.xyzin
            for record in records:
                if record.job_id in self.finalized_jobs:
                    continue
                if record.status not in {
                    JobStatus.COMPLETE,
                    JobStatus.FAILED,
                    JobStatus.CANCELLED,
                }:
                    continue
                self.finalized_jobs.add(record.job_id)
                self.workflow.finalize(record)
                if record.request.parameters.get("action") == "remote-qm-monitor":
                    engine = str(record.request.parameters.get("engine", "QM")).upper()
                    host = str(record.request.parameters.get("host", "oracle"))
                    QApplication.alert(self, 0)
                    if record.status == JobStatus.COMPLETE:
                        QMessageBox.information(
                            self,
                            f"{engine} calculation finished",
                            f"The remote calculation on {host} completed normally.\n\n"
                            f"Results were fetched automatically.\nLog: {record.log_path}",
                        )
                    elif record.status == JobStatus.FAILED:
                        QMessageBox.critical(
                            self,
                            f"{engine} calculation needs attention",
                            f"The remote monitor for {host} reported an error. The remote job "
                            f"may still be present.\n\nInspect: {record.log_path}",
                        )
                if record.status == JobStatus.COMPLETE:
                    target = self.job_targets.get(record.job_id, record.request.xyzin)
                    if target is not None and target.is_file():
                        project_target = target
                        refresh_project = True
            if refresh_project and project_target is not None:
                self.state = open_matrix_project(
                    project_target,
                    workdir=self.state.workspace.root,
                )
                self.workflow.update_project(self.state)
                for window in self.tool_windows.values():
                    window.update_project(self.state)
                self._refresh()
            if any(record.status in {JobStatus.COMPLETE, JobStatus.FAILED} for record in records):
                self._show_selected_job_log()
            self._refresh_workflow()

        def _selected_workflow_step_id(self) -> str | None:
            row = self.workflow_table.currentRow()
            if row < 0:
                return None
            item = self.workflow_table.item(row, 0)
            return str(item.data(Qt.UserRole)) if item is not None else None

        def _refresh_workflow(self) -> None:
            plan = self.workflow.plan
            if plan is None:
                self.workflow_summary.setText(
                    "This workspace has no Keymaker plan. Scientific tools remain available."
                )
                self.workflow_table.setRowCount(0)
                for button in (
                    self.workflow_confirm,
                    self.workflow_retry,
                    self.workflow_open_tool,
                    self.workflow_recover,
                ):
                    button.setEnabled(False)
                return
            self.workflow_summary.setText(
                f"{plan.recipe_title} · project {plan.project_id} · status {plan.status}"
            )
            self.workflow_table.setRowCount(len(plan.steps))
            for row, step in enumerate(plan.steps):
                values = (step.title, step.tool, step.action, step.status, str(step.attempts))
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if column == 0:
                        item.setData(Qt.UserRole, step.id)
                    self.workflow_table.setItem(row, column, item)
            self.workflow_table.resizeColumnsToContents()
            self._update_workflow_buttons()

        def _update_workflow_buttons(self) -> None:
            plan = self.workflow.plan
            if plan is None:
                return
            selected = self._selected_workflow_step_id()
            step = next((item for item in plan.steps if item.id == selected), None)
            self.workflow_confirm.setEnabled(
                step is not None
                and step.confirmation_policy != "none"
                and not step.confirmed
                and step.status in {"pending", "blocked", "ready", "awaiting_confirmation"}
            )
            self.workflow_retry.setEnabled(
                step is not None and step.status in {"failed", "cancelled"}
            )
            self.workflow_open_tool.setEnabled(step is not None)
            self.workflow_recover.setEnabled(any(item.status == "running" for item in plan.steps))

        def _confirm_workflow_step(self) -> None:
            step_id = self._selected_workflow_step_id()
            if step_id is None:
                return
            answer = QMessageBox.question(
                self,
                "Confirm workflow step",
                "Confirm this scientific or computational step? This records authorization "
                "but does not bypass any tool-level validation.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer == QMessageBox.Yes:
                self.workflow.confirm(step_id)
                self._refresh_workflow()

        def _retry_workflow_step(self) -> None:
            step_id = self._selected_workflow_step_id()
            if step_id is None:
                return
            try:
                self.workflow.restart(step_id)
            except ValueError as exc:
                QMessageBox.warning(self, "Cannot retry step", str(exc))
            self._refresh_workflow()

        def _open_workflow_tool(self) -> None:
            step_id = self._selected_workflow_step_id()
            plan = self.workflow.plan
            if step_id is None or plan is None:
                return
            step = next(item for item in plan.steps if item.id == step_id)
            try:
                self.open_tool(matrix_tool_window(workflow_tool_window_key(step.tool)))
            except KeyError as exc:
                QMessageBox.information(self, "No dedicated GUI", str(exc))

        def _recover_stale_workflow_steps(self) -> None:
            answer = QMessageBox.question(
                self,
                "Recover stale workflow runs",
                "Mark every persisted running step as interrupted and make it eligible for "
                "an explicit retry? Use this only when no corresponding calculation is active.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer == QMessageBox.Yes:
                self.workflow.abandon_stale_running_steps()
                self._refresh_workflow()

        def _show_selected_job_log(self) -> None:
            row = self.jobs_table.currentRow()
            records = self.runner.records()
            if row < 0 or row >= len(records):
                return
            path = records[row].log_path
            if path.is_file():
                self.job_log.setPlainText(path.read_text(encoding="utf-8", errors="replace"))

        def closeEvent(self, event) -> None:
            for record in self.runner.records():
                if record.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
                    self.runner.cancel(record.job_id)
            self.runner.shutdown(wait=False)
            super().closeEvent(event)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    scientific_windows: list[MatrixShellWindow] = []

    def open_scientific_workspace(
        root: Path,
        xyzin: Path | None = None,
        tool_key: str | None = None,
    ) -> None:
        state = open_matrix_project(xyzin, workdir=root)
        shell = MatrixShellWindow(state)
        scientific_windows.append(shell)
        shell.show()
        shell.raise_()
        shell.activateWindow()
        if tool_key is not None:
            QTimer.singleShot(
                0,
                lambda: shell.open_tool(matrix_tool_window(tool_key)),
            )

    if launch_keymaker:
        window = KeymakerWindow(
            projects_dir or Path.cwd(),
            open_project=lambda root, xyzin: open_scientific_workspace(root, xyzin),
            open_tool=open_scientific_workspace,
            project_root=project_root,
        )
    else:
        if project is None:
            raise RuntimeError("a MATRIX project is required for the scientific dashboard")
        window = MatrixShellWindow(project)
    window.show()
    if selected_tool is not None and isinstance(window, MatrixShellWindow):
        QTimer.singleShot(0, lambda: window.open_tool(selected_tool))
    if smoke_test:
        QTimer.singleShot(0, app.quit)
    return int(app.exec())


def _tool_detail_text(spec: MatrixToolWindowSpec, project: MatrixProjectState) -> str:
    missing = project.missing_sections(spec)
    primary = "matrix " + " ".join(spec.primary_command) if spec.primary_command else "none"
    compatibility = ["matrix " + " ".join(command) for command in spec.compatibility_commands]
    return "\n".join(
        (
            spec.description,
            "",
            f"Package ownership: {spec.package}",
            f"Required sections: {', '.join(spec.required_sections) or 'none'}",
            f"Missing sections: {', '.join(missing) or 'none'}",
            f"Owned sections: {', '.join(spec.owned_sections) or 'none'}",
            f"Compatibility sections: {', '.join(spec.compatibility_sections) or 'none'}",
            f"Primary command: {primary}",
            f"Compatibility commands: {', '.join(compatibility) or 'none'}",
            f"Implementation status: {spec.status}",
        )
    )


if __name__ == "__main__":
    main()
