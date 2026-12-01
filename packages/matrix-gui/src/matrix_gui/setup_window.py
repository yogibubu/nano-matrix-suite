"""Qt system-configuration wizard presented by Keymaker for ``matrix-set``."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWizard,
    QWizardPage,
)

from matrix_core.environment import (
    ExternalProgram,
    MachineLimits,
    MatrixEnvironment,
    RemoteMachine,
    resolve_program_path,
)


PROGRAM_COLUMNS = ("Use", "Program", "Kind", "Executable or application", "Detected")
REMOTE_COLUMNS = (
    "Use",
    "Name",
    "SSH host",
    "MATRIX checkout",
    "QM job root",
    "Runtime venv",
    "Runtime config",
    "Expected OS",
    "Expected architecture",
    "Expected Python ABI",
    "CPUs",
    "Memory GiB",
    "GPUs",
    "Neural engines",
    "Max jobs",
    "VPN",
    "QM codes",
    "Notes / queue limits",
)


class KeymakerSetupWizard(QWizard):
    """Collect a complete, reviewable execution capability profile."""

    def __init__(self, profile: MatrixEnvironment) -> None:
        super().__init__()
        self.initial_profile = profile
        self.result_profile: MatrixEnvironment | None = None
        self.setWindowTitle("MATRIX — Keymaker · System setup")
        self.setWizardStyle(QWizard.ModernStyle)
        self.resize(1120, 760)
        logo_path = Path(__file__).resolve().parent / "assets" / "keymaker.png"
        if logo_path.is_file():
            self.setWindowIcon(QIcon(str(logo_path)))
            self.setPixmap(QWizard.LogoPixmap, QPixmap(str(logo_path)).scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.setStyleSheet(
            "QWizard { background: #fbfaf6; }"
            "QWizardPage { background: #fbfaf6; }"
            "QLabel#oneLead { color: #0a3159; font-size: 16px; font-weight: 600; }"
            "QTableWidget { background: white; gridline-color: #ced9d9; }"
            "QHeaderView::section { background: #eaf1ef; color: #0a3159; padding: 5px; }"
        )
        self._add_paths_page()
        self._add_programs_page()
        self._add_resources_page()
        self._add_review_page()
        self.currentIdChanged.connect(self._refresh_review)

    def _add_paths_page(self) -> None:
        page = QWizardPage()
        page.setTitle("Where MATRIX lives")
        page.setSubTitle("Keymaker will configure the environment only; it will not start a project.")
        layout = QVBoxLayout(page)
        lead = QLabel(
            "First tell me where the MATRIX repository and the default project area reside. "
            "Both paths remain editable in the saved capability profile."
        )
        lead.setObjectName("oneLead")
        lead.setWordWrap(True)
        layout.addWidget(lead)
        form = QFormLayout()
        self.matrix_root = QLineEdit(self.initial_profile.matrix_root)
        form.addRow("MATRIX repository", self._path_row(self.matrix_root, "Choose MATRIX repository"))
        self.projects_root = QLineEdit(self.initial_profile.projects_root)
        form.addRow("Default projects directory", self._path_row(self.projects_root, "Choose project directory"))
        layout.addLayout(form)
        note = QLabel(
            "The repository must contain scripts/matrix_env.sh. The project directory will be "
            "created when configuration is saved if it does not already exist."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        self.addPage(page)

    def _path_row(self, field: QLineEdit, title: str):
        row = QHBoxLayout()
        row.addWidget(field, stretch=1)
        button = QPushButton("Choose…")

        def choose() -> None:
            selected = QFileDialog.getExistingDirectory(self, title, field.text())
            if selected:
                field.setText(selected)

        button.clicked.connect(choose)
        row.addWidget(button)
        return row

    def _add_programs_page(self) -> None:
        page = QWizardPage()
        page.setTitle("Scientific codes and molecular graphics")
        page.setSubTitle("Confirm automatic discoveries and specify installations that are not on PATH.")
        layout = QVBoxLayout(page)
        lead = QLabel(
            "Enable only programs that may actually be used. A configured path is checked before "
            "it is written into the MATRIX environment."
        )
        lead.setObjectName("oneLead")
        lead.setWordWrap(True)
        layout.addWidget(lead)
        self.programs = QTableWidget(len(self.initial_profile.programs), len(PROGRAM_COLUMNS))
        self.programs.setHorizontalHeaderLabels(PROGRAM_COLUMNS)
        self.programs.setSelectionBehavior(QAbstractItemView.SelectRows)
        for row, program in enumerate(self.initial_profile.programs):
            enabled = QTableWidgetItem()
            enabled.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
            enabled.setCheckState(Qt.Checked if program.enabled else Qt.Unchecked)
            enabled.setData(Qt.UserRole, program.key)
            self.programs.setItem(row, 0, enabled)
            label = QTableWidgetItem(program.label)
            label.setFlags(label.flags() & ~Qt.ItemIsEditable)
            self.programs.setItem(row, 1, label)
            category = QTableWidgetItem("QM" if program.category == "qm" else "Viewer")
            category.setFlags(category.flags() & ~Qt.ItemIsEditable)
            self.programs.setItem(row, 2, category)
            self.programs.setItem(row, 3, QTableWidgetItem(program.executable))
            status = QTableWidgetItem("yes" if program.available else "no")
            status.setFlags(status.flags() & ~Qt.ItemIsEditable)
            self.programs.setItem(row, 4, status)
        self.programs.resizeColumnsToContents()
        self.programs.horizontalHeader().setStretchLastSection(False)
        self.programs.setColumnWidth(3, 410)
        layout.addWidget(self.programs, stretch=1)
        buttons = QHBoxLayout()
        browse = QPushButton("Choose executable for selected row…")
        browse.clicked.connect(self._choose_program)
        detect = QPushButton("Recheck paths")
        detect.clicked.connect(self._recheck_programs)
        buttons.addWidget(browse)
        buttons.addWidget(detect)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.addPage(page)

    def _choose_program(self) -> None:
        row = self.programs.currentRow()
        if row < 0:
            return
        selected, _filter = QFileDialog.getOpenFileName(self, "Choose executable", str(Path.home()))
        if selected:
            self.programs.item(row, 3).setText(selected)
            self.programs.item(row, 0).setCheckState(Qt.Checked)
            self._recheck_programs()

    def _recheck_programs(self) -> None:
        for row in range(self.programs.rowCount()):
            value = self.programs.item(row, 3).text().strip()
            self.programs.item(row, 4).setText("yes" if resolve_program_path(value) else "no")

    def _add_resources_page(self) -> None:
        page = QWizardPage()
        page.setTitle("Machines and resource limits")
        page.setSubTitle("Record what Keymaker may propose; remote use still requires explicit authorization.")
        layout = QVBoxLayout(page)
        lead = QLabel(
            "Set conservative limits for this computer and list every remote machine that MATRIX "
            "may use. VPN-marked hosts will never be contacted without asking first."
        )
        lead.setObjectName("oneLead")
        lead.setWordWrap(True)
        layout.addWidget(lead)
        local_form = QFormLayout()
        local = self.initial_profile.local_limits
        self.local_processors = _integer_spin(1, 65536, local.processors)
        self.local_memory = _float_spin(0.1, 1_000_000.0, local.memory_gb)
        self.local_gpus = _integer_spin(0, 1024, local.gpu_count)
        self.local_neural_engines = _integer_spin(0, 1024, local.neural_engine_count)
        self.local_jobs = _integer_spin(1, 4096, local.max_concurrent_jobs)
        local_form.addRow("Local processors", self.local_processors)
        local_form.addRow("Local memory (GiB)", self.local_memory)
        local_form.addRow("Local GPUs", self.local_gpus)
        local_form.addRow("Local Neural Engines", self.local_neural_engines)
        local_form.addRow("Maximum local concurrent jobs", self.local_jobs)
        layout.addLayout(local_form)
        self.remotes = QTableWidget(0, len(REMOTE_COLUMNS))
        self.remotes.setHorizontalHeaderLabels(REMOTE_COLUMNS)
        self.remotes.setSelectionBehavior(QAbstractItemView.SelectRows)
        for machine in self.initial_profile.remote_machines:
            self._append_remote(machine)
        self.remotes.resizeColumnsToContents()
        self.remotes.setColumnWidth(2, 165)
        self.remotes.setColumnWidth(16, 150)
        self.remotes.setColumnWidth(17, 210)
        layout.addWidget(self.remotes, stretch=1)
        buttons = QHBoxLayout()
        add = QPushButton("Add machine")
        add.clicked.connect(lambda: self._append_remote(None))
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self._remove_remote)
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.addPage(page)

    def _append_remote(self, machine: RemoteMachine | None) -> None:
        row = self.remotes.rowCount()
        self.remotes.insertRow(row)
        values = (
            "yes" if machine is None or machine.enabled else "no",
            machine.name if machine else "machine",
            machine.host if machine else "user@host",
            machine.remote_root if machine else "~/MATRIX",
            machine.qm_root if machine else "~/MATRIX",
            machine.runtime_venv if machine else "~/.venvs/matrix",
            machine.runtime_config_dir if machine else "~/.config/matrix",
            machine.expected_operating_system if machine else "",
            machine.expected_architecture if machine else "",
            machine.expected_python_abi if machine else "",
            str(machine.limits.processors if machine else 1),
            str(machine.limits.memory_gb if machine else 1.0),
            str(machine.limits.gpu_count if machine else 0),
            str(machine.limits.neural_engine_count if machine else 0),
            str(machine.limits.max_concurrent_jobs if machine else 1),
            "yes" if machine and machine.requires_vpn else "no",
            ", ".join(machine.engines) if machine else "",
            machine.notes if machine else "",
        )
        for column, value in enumerate(values):
            self.remotes.setItem(row, column, QTableWidgetItem(value))

    def _remove_remote(self) -> None:
        rows = sorted({index.row() for index in self.remotes.selectedIndexes()}, reverse=True)
        for row in rows:
            self.remotes.removeRow(row)

    def _add_review_page(self) -> None:
        page = QWizardPage()
        page.setTitle("Review and save")
        page.setSubTitle("Keymaker will write the capability profile and then stop.")
        layout = QVBoxLayout(page)
        self.review = QLabel()
        self.review.setWordWrap(True)
        self.review.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.review.setStyleSheet("background: white; border: 1px solid #ced9d9; padding: 14px;")
        layout.addWidget(self.review)
        warning = QLabel(
            "Saving configuration does not launch calculations, connect to remote hosts or create "
            "a scientific project. Run matrix-run afterwards to enter project mode."
        )
        warning.setWordWrap(True)
        warning.setObjectName("oneLead")
        layout.addWidget(warning)
        layout.addStretch(1)
        self.addPage(page)

    def _refresh_review(self, _page_id: int) -> None:
        if not hasattr(self, "review"):
            return
        enabled_qm = []
        enabled_viewers = []
        for row in range(self.programs.rowCount()):
            if self.programs.item(row, 0).checkState() != Qt.Checked:
                continue
            target = enabled_qm if self.programs.item(row, 2).text() == "QM" else enabled_viewers
            target.append(self.programs.item(row, 1).text())
        self.review.setText(
            "\n".join(
                (
                    f"MATRIX repository: {self.matrix_root.text()}",
                    f"Projects: {self.projects_root.text()}",
                    f"QM codes: {', '.join(enabled_qm) or 'none'}",
                    f"Graphics: {', '.join(enabled_viewers) or 'none'}",
                    f"Local limits: {self.local_processors.value()} CPUs, "
                    f"{self.local_memory.value():g} GiB, {self.local_gpus.value()} GPUs, "
                    f"{self.local_neural_engines.value()} Neural Engines, "
                    f"{self.local_jobs.value()} concurrent jobs",
                    f"Remote machines: {self.remotes.rowCount()}",
                )
            )
        )

    def configured_profile(self) -> MatrixEnvironment:
        matrix_root = Path(self.matrix_root.text()).expanduser().resolve()
        projects_root = Path(self.projects_root.text()).expanduser().resolve()
        if not (matrix_root / "scripts" / "matrix_env.sh").is_file():
            raise ValueError(f"Not a MATRIX repository: {matrix_root}")
        projects_root.mkdir(parents=True, exist_ok=True)
        programs: list[ExternalProgram] = []
        initial = {program.key: program for program in self.initial_profile.programs}
        for row in range(self.programs.rowCount()):
            key = str(self.programs.item(row, 0).data(Qt.UserRole))
            executable = self.programs.item(row, 3).text().strip()
            enabled = self.programs.item(row, 0).checkState() == Qt.Checked
            if enabled and not resolve_program_path(executable):
                raise ValueError(f"Enabled program not found: {initial[key].label} — {executable}")
            programs.append(replace(initial[key], executable=executable, enabled=enabled))
        remotes = tuple(self._remote_from_row(row) for row in range(self.remotes.rowCount()))
        return replace(
            self.initial_profile,
            matrix_root=str(matrix_root),
            projects_root=str(projects_root),
            programs=tuple(programs),
            local_limits=MachineLimits(
                processors=self.local_processors.value(),
                memory_gb=self.local_memory.value(),
                gpu_count=self.local_gpus.value(),
                neural_engine_count=self.local_neural_engines.value(),
                max_concurrent_jobs=self.local_jobs.value(),
            ),
            remote_machines=remotes,
        )

    def _remote_from_row(self, row: int) -> RemoteMachine:
        values = [
            self.remotes.item(row, column).text().strip()
            for column in range(self.remotes.columnCount())
        ]
        try:
            limits = MachineLimits(
                processors=int(values[10]),
                memory_gb=float(values[11]),
                gpu_count=int(values[12]),
                neural_engine_count=int(values[13]),
                max_concurrent_jobs=int(values[14]),
            )
        except ValueError as exc:
            raise ValueError(f"Invalid resource limits for remote row {row + 1}") from exc
        return RemoteMachine(
            name=values[1],
            host=values[2],
            remote_root=values[3] or "~/MATRIX",
        qm_root=values[4] or "~/MATRIX",
            runtime_venv=values[5] or "~/.venvs/matrix",
            runtime_config_dir=values[6] or "~/.config/matrix",
            expected_operating_system=values[7],
            expected_architecture=values[8],
            expected_python_abi=values[9],
            enabled=_yes(values[0]),
            limits=limits,
            requires_vpn=_yes(values[15]),
            engines=tuple(part.strip() for part in values[16].split(",") if part.strip()),
            notes=values[17],
        )

    def accept(self) -> None:
        try:
            self.result_profile = self.configured_profile()
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Cannot save MATRIX configuration", str(exc))
            return
        super().accept()


def run_setup_wizard(profile: MatrixEnvironment) -> MatrixEnvironment | None:
    _application = QApplication.instance() or QApplication([])
    wizard = KeymakerSetupWizard(profile)
    if wizard.exec() != QWizard.Accepted:
        return None
    return wizard.result_profile


def _integer_spin(minimum: int, maximum: int, value: int) -> QSpinBox:
    field = QSpinBox()
    field.setRange(minimum, maximum)
    field.setValue(value)
    return field


def _float_spin(minimum: float, maximum: float, value: float) -> QDoubleSpinBox:
    field = QDoubleSpinBox()
    field.setRange(minimum, maximum)
    field.setDecimals(1)
    field.setValue(value)
    return field


def _yes(value: str) -> bool:
    return value.strip().casefold() in {"y", "yes", "s", "si", "sì", "true", "1", "on"}
