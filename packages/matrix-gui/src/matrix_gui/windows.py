from __future__ import annotations

import csv
import json
from pathlib import Path
import shlex
import shutil
from typing import Callable

from PySide6.QtCore import QElapsedTimer, QTimer, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSplitter,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .actions import (
    ToolAction,
    apoc_analyze_action,
    architect_build_action,
    architect_inspect_action,
    architect_library_action,
    architect_surface_fit_action,
    fragments_assemble_action,
    fragments_contract_action,
    link_mock_action,
    link_optimize_action,
    lock_spectral_fit_action,
    lock_lam_rotation_action,
    lock_qm_seed_action,
    lock_predict_action,
    lock_fields_action,
    lock_rovibronic_action,
    lock_effective_fit_action,
    lock_operator_manifest_action,
    lock_morpheus_handoff_action,
    morpheus_fit_action,
    rotational_analysis_action,
    rotational_spectrum_action,
    rovibrational_dos_action,
    single_reaction_kinetics_action,
    oracle_import_action,
    oracle_complete_report_action,
    oracle_refine_l1_action,
    oracle_reanalyze_action,
    oracle_remote_qm_monitor_action,
    oracle_smiles_import_action,
    oracle_validate_action,
    smith_build_action,
    smith_gaussian_input_action,
    smith_motions_action,
    sentinel_cycle_action,
    trinity_gf_action,
    trinity_vpt2_vci_action,
    thermochemistry_action,
    vibrational_dos_action,
    vibrational_spectrum_action,
)
from .atomic_io import atomic_json_write
from .inspectors import inspect_oracle, inspect_smith
from .dashboards import (
    DashboardTable,
    apoc_dashboard,
    architect_dashboard,
    sentinel_dashboard,
)
from .capabilities import RuntimeCapabilities, load_runtime_capabilities
from .jobs import JobStatus
from .molecule_viewer import launch_avogadro, molecule_png
from .project import MatrixProjectState
from .registry import MatrixToolWindowSpec
from .ui_audit import apply_window_locale


SubmitAction = Callable[[ToolAction], object]
CancelJob = Callable[[str], bool]
JobRecordLookup = Callable[[str], object]
OpenTool = Callable[[str], None]


def create_tool_window(
    spec: MatrixToolWindowSpec,
    state: MatrixProjectState,
    submit: SubmitAction,
    cancel_job: CancelJob | None = None,
    job_record: JobRecordLookup | None = None,
    open_tool: OpenTool | None = None,
    locale: str = "en",
) -> "BaseToolWindow":
    window_type = {
        "oracle": OracleWindow,
        "apoc": ApocWindow,
        "fragments": FragmentsWindow,
        "smith": SmithWindow,
        "architect": ArchitectWindow,
        "link": LinkWindow,
        "sentinel": SentinelWindow,
        "morpheus": MorpheusWindow,
        "trinity": TrinityWindow,
        "rotational_spectroscopy": RotationalSpectroscopyWindow,
        "vibrational_spectroscopy": VibrationalSpectroscopyWindow,
        "bane": BaneWindow,
        "thermochemistry_kinetics": ThermochemistryStateCountingWindow,
    }.get(spec.key, PlaceholderToolWindow)
    window = window_type(spec, state, submit)
    window.configure_job_control(cancel_job=cancel_job, job_record=job_record)
    window.open_tool_action = open_tool
    apply_window_locale(window, locale)
    return window


class BaseToolWindow(QMainWindow):
    def __init__(
        self, spec: MatrixToolWindowSpec, state: MatrixProjectState, submit: SubmitAction
    ) -> None:
        super().__init__()
        self.spec = spec
        self.state = state
        self.submit_action = submit
        self.cancel_job_action: CancelJob | None = None
        self.job_record_action: JobRecordLookup | None = None
        self.open_tool_action: OpenTool | None = None
        self.setWindowTitle(f"MATRIX — {spec.title}")
        logo_path = _tool_logo_path(spec.key)
        if logo_path.is_file():
            self.setWindowIcon(QIcon(str(logo_path)))
        self.resize(920, 680)

    def update_project(self, state: MatrixProjectState) -> None:
        self.state = state
        self.refresh()

    def refresh(self) -> None:
        pass

    def configure_job_control(
        self,
        *,
        cancel_job: CancelJob | None,
        job_record: JobRecordLookup | None,
    ) -> None:
        self.cancel_job_action = cancel_job
        self.job_record_action = job_record

    def submit(self, action: ToolAction) -> object | None:
        try:
            return self.submit_action(action)
        except Exception as exc:
            QMessageBox.critical(self, action.label, str(exc))
            return None

    def project_header(self, layout: QVBoxLayout) -> QLabel:
        row = QHBoxLayout()
        logo_path = _tool_logo_path(self.spec.key)
        if logo_path.is_file():
            logo = QLabel()
            logo.setFixedSize(68, 68)
            logo.setPixmap(
                QPixmap(str(logo_path)).scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
            logo.setAlignment(Qt.AlignCenter)
            row.addWidget(logo)
        title = QLabel(self.spec.title)
        title.setStyleSheet("font-size: 22px; font-weight: 600;")
        path = QLabel()
        path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(title)
        row.addWidget(path, stretch=1)
        layout.addLayout(row)
        return path


def _tool_logo_path(tool: str) -> Path:
    return Path(__file__).resolve().parent / "assets" / f"{tool.lower()}.png"


def _threshold_spinbox(value: float) -> QDoubleSpinBox:
    widget = QDoubleSpinBox()
    widget.setDecimals(4)
    widget.setRange(1.0e-4, 10.0)
    widget.setSingleStep(0.01)
    widget.setValue(float(value))
    return widget




def _populate_backend_combo(
    combo: QComboBox,
    capabilities: RuntimeCapabilities,
    *,
    include_auto: bool = False,
) -> None:
    combo.clear()
    if include_auto:
        combo.addItem("auto", "auto")
    for backend in capabilities.backends:
        combo.addItem(backend.key, backend.key)
        index = combo.count() - 1
        combo.setItemData(
            index,
            f"{backend.label}: {backend.reason}",
            Qt.ToolTipRole,
        )
        item = combo.model().item(index)
        if item is not None:
            item.setEnabled(backend.available)
    for index in range(combo.count()):
        item = combo.model().item(index)
        if item is None or item.isEnabled():
            combo.setCurrentIndex(index)
            break


class ArtifactDashboard(QWidget):
    """Reusable read-only table for one machine-readable scientific artifact."""

    def __init__(
        self,
        title: str,
        loader: Callable[[Path | str], DashboardTable],
        *,
        initial_path: Path | str = "",
    ) -> None:
        super().__init__()
        self.loader = loader
        layout = QVBoxLayout(self)
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel(title))
        self.source = QLineEdit(str(initial_path))
        source_row.addWidget(self.source, stretch=1)
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse)
        source_row.addWidget(browse)
        refresh = QPushButton("Refresh dashboard")
        refresh.clicked.connect(self.refresh_dashboard)
        source_row.addWidget(refresh)
        layout.addLayout(source_row)
        self.summary = QLabel("Select a persisted MATRIX JSON artifact.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = QTableWidget()
        layout.addWidget(self.table, stretch=1)

    def set_path(self, path: Path | str) -> None:
        self.source.setText(str(path))

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open MATRIX dashboard artifact",
            self.source.text() or str(Path.home()),
            "MATRIX JSON (*.json);;All files (*)",
        )
        if path:
            self.source.setText(path)
            self.refresh_dashboard()

    def refresh_dashboard(self) -> None:
        try:
            model = self.loader(self.source.text())
        except Exception as exc:
            QMessageBox.warning(self, "Dashboard unavailable", str(exc))
            return
        self.summary.setText(f"{model.title}\n{model.summary}")
        self.table.setColumnCount(len(model.columns))
        self.table.setHorizontalHeaderLabels(model.columns)
        self.table.setRowCount(len(model.rows))
        for row_index, row in enumerate(model.rows):
            for column, value in enumerate(row):
                self.table.setItem(row_index, column, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()


class OracleWindow(BaseToolWindow):
    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        self.capabilities = load_runtime_capabilities(state.workspace.root)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)

        workspace = QSplitter(Qt.Horizontal)
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)

        form = QFormLayout()
        source_row = QHBoxLayout()
        self.source = QLineEdit()
        self.source_browse = QPushButton("Browse")
        self.source_browse.clicked.connect(self._browse_source)
        source_row.addWidget(self.source)
        source_row.addWidget(self.source_browse)
        form.addRow("Molecular file", source_row)
        self.smiles = QLineEdit()
        self.smiles.setPlaceholderText("Type a SMILES, e.g. c1ccccc1")
        self.smiles.textEdited.connect(self._smiles_edited)
        form.addRow("SMILES", self.smiles)
        output_row = QHBoxLayout()
        self.output = QLineEdit()
        output_browse = QPushButton("Save as")
        output_browse.clicked.connect(self._browse_output)
        output_row.addWidget(self.output)
        output_row.addWidget(output_browse)
        form.addRow("Project xyzin", output_row)
        self.source_kind = QComboBox()
        self.source_kind.addItems(
            (
                "auto",
                "smiles",
                "xyz",
                "enriched_xyz",
                "gaussian",
                "fchk",
                "mol",
                "sdf",
                "mol2",
                "molpro",
                "mrcc",
                "orca",
            )
        )
        self.source_kind.currentTextChanged.connect(self._source_kind_changed)
        form.addRow("Source kind", self.source_kind)
        self.population_method = QComboBox()
        self.population_method.addItems(("auto", "matrix-gfn2", "matrix-spgfn2", "pbe0", "mp2"))
        self.population_method.setToolTip(
            "auto preserves existing populations; MATRIX-GFN2 supplies SCC charges, "
            "Mayer orders and restricted-orbital Mulliken spin populations. "
            "MATRIX-spGFN2 uses unrestricted collinear spin and supports ALPB and analytic derivatives."
        )
        form.addRow("Electronic populations", self.population_method)
        self.population_solver = QComboBox()
        self.population_solver.addItems(("auto", "diagonalization", "sparse-sp2", "sparse-eigsh"))
        form.addRow("Electronic density solver", self.population_solver)
        self.population_temperature = QDoubleSpinBox()
        self.population_temperature.setRange(0., 100000.)
        self.population_temperature.setValue(300.)
        form.addRow("Electronic temperature (K)", self.population_temperature)
        self.population_solvent = QLineEdit()
        self.population_solvent.setPlaceholderText("Gas phase; enter an ALPB solvent such as water")
        form.addRow("ALPB solvent", self.population_solvent)
        from matrix_gfn2.spin_profile import available_spin_profiles

        self.population_spin_profile = QComboBox()
        self.population_spin_profile.setEditable(True)
        self.population_spin_profile.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.population_spin_profile.addItem("Published atomic constants")
        self.population_spin_profile.addItems(available_spin_profiles())
        self.population_spin_profile.setToolTip(
            "Select a validated MATRIX-spGFN2 profile or enter a custom JSON path."
        )
        form.addRow("Spin parameter profile", self.population_spin_profile)
        self.population_stability = QCheckBox("Check local collinear spin stability")
        form.addRow("Spin diagnostics", self.population_stability)
        self.population_follow_instability = QCheckBox("Resolve local spin instability")
        form.addRow("Spin solution", self.population_follow_instability)
        self.population_recover_scf = QCheckBox("Recover difficult SCF within a bounded budget")
        form.addRow("SCF recovery", self.population_recover_scf)
        self.population_checkpoint_directory = QLineEdit()
        self.population_checkpoint_directory.setPlaceholderText("Default: configured ORACLE cache")
        form.addRow("Spin checkpoint directory", self.population_checkpoint_directory)

        self.population_basis = QLineEdit()
        self.population_basis.setPlaceholderText("Default PBE0 basis; explicit basis required for MP2")
        form.addRow("Population orbital basis", self.population_basis)
        self.population_charge = QLineEdit()
        self.population_charge.setPlaceholderText("Read from source; otherwise 0")
        form.addRow("Molecular charge", self.population_charge)
        self.population_multiplicity = QLineEdit()
        self.population_multiplicity.setPlaceholderText("Read from source; otherwise 1")
        form.addRow("Spin multiplicity", self.population_multiplicity)

        self.accepted_formats = QLabel(
            "Accepted input: XYZ/xyzin; typed SMILES or .smi/.smiles; MOL, SDF, MOL2; "
            "Gaussian input/log/FCHK; Molpro, MRCC and ORCA output. Auto detects by extension/content."
        )
        self.accepted_formats.setWordWrap(True)
        self.accepted_formats.setStyleSheet("color: #555; font-size: 11px;")
        form.addRow("Formats", self.accepted_formats)
        threshold_row = QHBoxLayout()
        self.distance = QDoubleSpinBox()
        self.distance.setDecimals(6)
        self.distance.setRange(1.0e-6, 1.0)
        self.distance.setValue(1.0e-3)
        self.inertia = QDoubleSpinBox()
        self.inertia.setDecimals(6)
        self.inertia.setRange(1.0e-6, 1.0)
        self.inertia.setValue(1.0e-3)
        self.rotation_order = QSpinBox()
        self.rotation_order.setRange(1, 20)
        self.rotation_order.setValue(6)
        threshold_row.addWidget(QLabel("distance Å"))
        threshold_row.addWidget(self.distance)
        threshold_row.addWidget(QLabel("inertia rel."))
        threshold_row.addWidget(self.inertia)
        threshold_row.addWidget(QLabel("max Cn"))
        threshold_row.addWidget(self.rotation_order)
        form.addRow("Symmetry thresholds", threshold_row)
        controls_layout.addLayout(form)

        buttons = QHBoxLayout()
        import_button = QPushButton("Import + perceive")
        import_button.clicked.connect(self._import)
        self.validate_button = QPushButton("Validate")
        self.validate_button.clicked.connect(self._validate)
        self.report_button = QPushButton("Complete ORACLE report")
        self.report_button.clicked.connect(self._report)
        self.reanalyze_button = QPushButton("Reanalyse topology")
        self.reanalyze_button.clicked.connect(self._reanalyze)
        buttons.addWidget(import_button)
        buttons.addWidget(self.validate_button)
        buttons.addWidget(self.report_button)
        buttons.addWidget(self.reanalyze_button)
        buttons.addStretch(1)
        controls_layout.addLayout(buttons)

        self.summary = QLabel()
        controls_layout.addWidget(self.summary)
        controls_layout.addStretch(1)
        workspace.addWidget(controls)

        viewer = QWidget()
        viewer_layout = QVBoxLayout(viewer)
        viewer_title = QLabel("Molecule — topological 2D view")
        viewer_title.setStyleSheet("font-size: 16px; font-weight: 600;")
        viewer_layout.addWidget(viewer_title)
        self.molecule_view = QLabel("Import a molecule to display it")
        self.molecule_view.setAlignment(Qt.AlignCenter)
        self.molecule_view.setMinimumSize(360, 280)
        self.molecule_view.setStyleSheet(
            "background: white; border: 1px solid #c9c9c9; border-radius: 4px; padding: 8px;"
        )
        viewer_layout.addWidget(self.molecule_view, stretch=1)
        viewer_buttons = QHBoxLayout()
        refresh_view = QPushButton("Refresh 2D")
        refresh_view.clicked.connect(self._refresh_preview)
        workflow = QLabel(
            "Avogadro workflow: open → edit/optimize → Save in Avogadro → "
            "import the optimized XYZ and rebuild ORACLE topology."
        )
        workflow.setWordWrap(True)
        workflow.setStyleSheet("color: #555; font-size: 11px;")
        viewer_layout.addWidget(workflow)
        self.avogadro_button = QPushButton("Open / optimize in Avogadro")
        self.avogadro_button.clicked.connect(self._open_avogadro)
        viewer_buttons.addWidget(refresh_view)
        viewer_buttons.addWidget(self.avogadro_button)
        viewer_layout.addLayout(viewer_buttons)
        avogadro_result_buttons = QHBoxLayout()
        self.import_avogadro_button = QPushButton("Import optimized + reanalyse")
        self.import_avogadro_button.clicked.connect(self._reimport_avogadro)
        self.save_avogadro_button = QPushButton("Save optimized XYZ as…")
        self.save_avogadro_button.clicked.connect(self._save_avogadro)
        avogadro_result_buttons.addWidget(self.import_avogadro_button)
        avogadro_result_buttons.addWidget(self.save_avogadro_button)
        viewer_layout.addLayout(avogadro_result_buttons)
        workspace.addWidget(viewer)
        workspace.setStretchFactor(0, 3)
        workspace.setStretchFactor(1, 2)
        layout.addWidget(workspace)

        tabs = QTabWidget()
        self.tabs = tabs
        self.bonds = QTableWidget()
        self.rings = QTableWidget()
        self.synthons = QTableWidget()
        self.primitives = QTableWidget()
        tabs.addTab(self.bonds, "Bonds")
        tabs.addTab(self.rings, "Rings")
        tabs.addTab(self.synthons, "Synthons")
        tabs.addTab(self.primitives, "Primitive coordinates")
        tabs.addTab(self._accuracy_ladder_tab(), "Structural improvement / ARCHITECT")
        tabs.addTab(self._remote_qm_tab(), "Remote QM — oracle")
        layout.addWidget(tabs, stretch=1)
        self.refresh()

    def _accuracy_ladder_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        explanation = QLabel(
            "ORACLE performs structural improvement in redundant PIC space. The current "
            "calibrated application combines the CV radial posterior correction with L1 "
            "conjugation and hydrogen-bond refinements, producing a fully reanalysed PL1 "
            "project while preserving the L1 input."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        refinement_form = QFormLayout()
        output_row = QHBoxLayout()
        self.refinement_output = QLineEdit()
        refinement_browse = QPushButton("Save as")
        refinement_browse.clicked.connect(self._browse_refinement_output)
        output_row.addWidget(self.refinement_output)
        output_row.addWidget(refinement_browse)
        refinement_form.addRow("PL1 output project", output_row)

        layers = QHBoxLayout()
        self.refinement_cv = QCheckBox("CV posterior")
        self.refinement_conjugation = QCheckBox("BL1 conjugation")
        self.refinement_hbond = QCheckBox("PL1 O–H···O(H)")
        for checkbox in (
            self.refinement_cv,
            self.refinement_conjugation,
            self.refinement_hbond,
        ):
            checkbox.setChecked(True)
            layers.addWidget(checkbox)
        layers.addStretch(1)
        refinement_form.addRow("Correction layers", layers)

        numerical = QHBoxLayout()
        self.refinement_cv_threshold = QDoubleSpinBox()
        self.refinement_cv_threshold.setDecimals(4)
        self.refinement_cv_threshold.setRange(0.0, 1.0)
        self.refinement_cv_threshold.setSingleStep(0.05)
        self.refinement_cv_threshold.setValue(0.9)
        self.refinement_tolerance = QDoubleSpinBox()
        self.refinement_tolerance.setDecimals(10)
        self.refinement_tolerance.setRange(1.0e-12, 1.0e-2)
        self.refinement_tolerance.setValue(1.0e-8)
        self.refinement_iterations = QSpinBox()
        self.refinement_iterations.setRange(1, 1000)
        self.refinement_iterations.setValue(50)
        numerical.addWidget(QLabel("CV locality threshold"))
        numerical.addWidget(self.refinement_cv_threshold)
        numerical.addWidget(QLabel("Residual tolerance"))
        numerical.addWidget(self.refinement_tolerance)
        numerical.addWidget(QLabel("Max iterations"))
        numerical.addWidget(self.refinement_iterations)
        refinement_form.addRow("Back-transformation", numerical)
        layout.addLayout(refinement_form)
        self.refinement_button = QPushButton("Create ORACLE PL1 project")
        self.refinement_button.clicked.connect(self._run_refinement)
        layout.addWidget(self.refinement_button)

        architect_title = QLabel("ARCHITECT/ZAFF hand-off")
        architect_title.setStyleSheet("font-size: 15px; font-weight: 600; margin-top: 10px;")
        layout.addWidget(architect_title)
        architect_explanation = QLabel(
            "ORACLE stops after perception, continuous descriptors, atom classes and the "
            "redundant PIC/B contract. Hessian reduction, non-bonded subtraction, coupling "
            "selection and ZAFF force-field construction are owned by ARCHITECT."
        )
        architect_explanation.setWordWrap(True)
        layout.addWidget(architect_explanation)
        architect_form = QFormLayout()
        self.architect_output = QLineEdit()
        self.architect_output.setPlaceholderText("ZAFF JSON output")
        self.architect_workers = QSpinBox()
        self.architect_workers.setRange(0, 256)
        self.architect_workers.setSpecialValueText("auto")
        output_row = QHBoxLayout()
        output_row.addWidget(self.architect_output)
        output_row.addWidget(QLabel("workers"))
        output_row.addWidget(self.architect_workers)
        architect_form.addRow("ARCHITECT output", output_row)
        layout.addLayout(architect_form)
        self.architect_button = QPushButton("Build ZAFF with ARCHITECT")
        self.architect_button.clicked.connect(self._run_architect)
        layout.addWidget(self.architect_button)
        self.accuracy_status = QLabel()
        self.accuracy_status.setWordWrap(True)
        layout.addWidget(self.accuracy_status)
        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(tab)
        return scroll

    def _remote_qm_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        explanation = QLabel(
            "Submit GDV32 (preferred), Gaussian 16 compatibility jobs or ORCA to "
            "a configured remote host through SSH. The remote process "
            "runs under nohup; MATRIX polls it periodically and fetches the native output "
            "when it finishes. The VPN is required for submit, polling and fetch, but not "
            "while the remote calculation itself is running."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        form = QFormLayout()
        self.remote_engine = QComboBox()
        for key in ("gdv", "orca", "g16"):
            if not self.capabilities.availability.remote_machines_for(key):
                continue
            label = "gdv32" if key == "gdv" else key
            self.remote_engine.addItem(label, key)
        self.remote_engine.currentTextChanged.connect(self._remote_engine_changed)
        form.addRow("Engine", self.remote_engine)
        input_row = QHBoxLayout()
        self.remote_input = QLineEdit()
        self.remote_input.setPlaceholderText("Gaussian .gjf/.com or ORCA .inp")
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse_remote_input)
        input_row.addWidget(self.remote_input)
        input_row.addWidget(browse)
        form.addRow("Input", input_row)
        self.remote_host = QComboBox()
        self.remote_host.setToolTip(
            "Logical machine name from the MATRIX environment; SSH aliases are resolved centrally"
        )
        form.addRow("Machine", self.remote_host)
        destination_row = QHBoxLayout()
        self.remote_destination = QLineEdit()
        destination_browse = QPushButton("Browse")
        destination_browse.clicked.connect(self._browse_remote_destination)
        destination_row.addWidget(self.remote_destination)
        destination_row.addWidget(destination_browse)
        form.addRow("Fetched results", destination_row)
        self.remote_poll_seconds = QSpinBox()
        self.remote_poll_seconds.setRange(5, 3600)
        self.remote_poll_seconds.setValue(60)
        self.remote_poll_seconds.setSuffix(" s")
        form.addRow("Status interval", self.remote_poll_seconds)
        self.remote_promote = QComboBox()
        self.remote_promote.addItems(("none", "auto"))
        self.remote_promote.setToolTip(
            "Auto imports final ORCA geometry; Gaussian logs remain available for explicit import."
        )
        form.addRow("Import result", self.remote_promote)
        layout.addLayout(form)
        self.remote_submit_button = QPushButton("Authorize, submit in background and monitor")
        self.remote_submit_button.clicked.connect(self._submit_remote_qm)
        layout.addWidget(self.remote_submit_button)
        self.remote_status = QLabel(
            "No remote job submitted. MATRIX will notify you when a monitored job finishes."
        )
        self.remote_status.setWordWrap(True)
        layout.addWidget(self.remote_status)
        layout.addStretch(1)
        self._remote_engine_changed(self.remote_engine.currentText())
        return tab

    def refresh(self) -> None:
        self.path_label.setText(str(self.state.xyzin or self.state.workspace.root))
        if self.state.xyzin is not None:
            self.output.setText(str(self.state.xyzin))
        elif not self.output.text():
            self.output.setText(str(self.state.workspace.root / "molecule.xyzin"))
        snapshot = inspect_oracle(self.state.xyzin)
        self.summary.setText(
            f"Atoms: {snapshot.atoms}    Point group: {snapshot.point_group or '—'}    "
            f"Bonds: {len(snapshot.bonds)}    Rings: {len(snapshot.rings)}"
        )
        _fill_table(self.bonds, ("Atom i", "Atom j"), snapshot.bonds)
        _fill_table(self.rings, ("Ring", "Size", "Atoms"), snapshot.rings)
        _fill_table(
            self.synthons,
            (
                "Atom",
                "Z",
                "Zeff",
                "Charge",
                "Covalency",
                "Deloc.",
                "Strain",
                "Sigma",
                "Pi",
                "Pi–Pi",
                "Signature",
            ),
            snapshot.synthons,
        )
        _fill_table(
            self.primitives,
            ("ID", "Kind", "Function", "Atoms", "Mode", "Reference", "Value"),
            snapshot.primitives,
        )
        enabled = self.state.xyzin is not None
        self.validate_button.setEnabled(enabled)
        self.report_button.setEnabled(enabled)
        self.reanalyze_button.setEnabled(enabled)
        self.avogadro_button.setEnabled(enabled)
        editable = self._avogadro_geometry_path()
        has_editable = editable is not None and editable.is_file()
        self.import_avogadro_button.setEnabled(has_editable)
        self.save_avogadro_button.setEnabled(has_editable)
        if not self.refinement_output.text().strip():
            stem = self.state.xyzin.stem if self.state.xyzin is not None else "molecule"
            self.refinement_output.setText(str(self.state.workspace.root / f"{stem}.pl1.xyzin"))
        refinement_ready = enabled and {"PRIMITIVES", "SYNTHONS"}.issubset(self.state.sections)
        architect_ready = refinement_ready and "CARTESIAN_HESSIAN" in self.state.sections
        self.refinement_button.setEnabled(refinement_ready)
        self.architect_button.setEnabled(architect_ready)
        if not self.architect_output.text().strip():
            stem = self.state.xyzin.stem if self.state.xyzin is not None else "molecule"
            self.architect_output.setText(
                str(self.state.workspace.reports / f"{stem}.zaff.json")
            )
        self.accuracy_status.setText(
            (
                "Structural improvement (current L1→PL1 model) is ready. "
                if refinement_ready
                else "Structural improvement requires an ORACLE project with #PRIMITIVES and #SYNTHONS. "
            )
            + (
                "The Cartesian Hessian is available for the ARCHITECT/ZAFF hand-off."
                if architect_ready
                else "ARCHITECT/ZAFF additionally requires #CARTESIAN_HESSIAN."
            )
        )
        if not self.remote_destination.text().strip():
            self.remote_destination.setText(str(self.state.workspace.root / "remote_qm_runs"))
        if not self.remote_input.text().strip():
            patterns = (
                ("*.gjf", "*.com")
                if self.remote_engine.currentText() in {"gdv32", "g16"}
                else ("*.inp",)
            )
            candidates = [
                path
                for directory in (self.state.workspace.reports, self.state.workspace.root)
                for pattern in patterns
                for path in directory.glob(pattern)
            ]
            if candidates:
                self.remote_input.setText(
                    str(max(candidates, key=lambda path: path.stat().st_mtime))
                )
        self._refresh_preview()

    def _browse_refinement_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Write ORACLE PL1 project",
            self.refinement_output.text(),
            "MATRIX xyzin (*.xyzin)",
        )
        if path:
            self.refinement_output.setText(path)

    def _run_refinement(self) -> None:
        try:
            action = oracle_refine_l1_action(
                self.state,
                self.refinement_output.text(),
                include_core_valence=self.refinement_cv.isChecked(),
                include_conjugation=self.refinement_conjugation.isChecked(),
                include_hydrogen_bonds=self.refinement_hbond.isChecked(),
                cv_weight_threshold=self.refinement_cv_threshold.value(),
                tolerance=self.refinement_tolerance.value(),
                max_iterations=self.refinement_iterations.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "ORACLE structural improvement", str(exc))
            return
        self.submit(action)

    def _run_architect(self) -> None:
        try:
            action = architect_build_action(
                self.state,
                self.architect_output.text(),
                workers=self.architect_workers.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "ARCHITECT/ZAFF", str(exc))
            return
        self.submit(action)

    def _remote_engine_changed(self, engine: str) -> None:
        if not hasattr(self, "remote_promote"):
            return
        self.remote_promote.setCurrentText("auto" if engine == "orca" else "none")
        backend = str(self.remote_engine.currentData() or engine).strip().casefold()
        machines = self.capabilities.availability.remote_machines_for(backend)
        selected = self.remote_host.currentText()
        self.remote_host.clear()
        self.remote_host.addItems(machines)
        if selected in machines:
            self.remote_host.setCurrentText(selected)

    def _browse_remote_input(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select remote QM input",
            str(Path.cwd()),
            "QM input (*.gjf *.com *.inp);;All files (*)",
        )
        if path:
            self.remote_input.setText(path)

    def _browse_remote_destination(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self,
            "Select directory for remote QM results",
            self.remote_destination.text() or str(self.state.workspace.root),
        )
        if path:
            self.remote_destination.setText(path)

    def _submit_remote_qm(self) -> None:
        engine = self.remote_engine.currentText()
        host = self.remote_host.currentText().strip()
        if not host:
            QMessageBox.warning(
                self,
                "Remote QM",
                f"No configured remote machine provides {engine}.",
            )
            return
        answer = QMessageBox.question(
            self,
            "Authorize remote QM job",
            f"This will submit a {engine} job via the configured SSH host '{host}'.\n\n"
            "Is the VPN active, and do you authorize submission now?\n\n"
            "After submission the calculation stays in the remote background. MATRIX "
            "will retry status checks if the VPN becomes temporarily unavailable.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            self.remote_status.setText("Submission cancelled: no remote connection was attempted.")
            return
        try:
            action = oracle_remote_qm_monitor_action(
                self.state,
                self.remote_input.text(),
                engine=engine,
                host=host,
                destination=self.remote_destination.text(),
                poll_seconds=self.remote_poll_seconds.value(),
                promote=self.remote_promote.currentText(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Remote QM", str(exc))
            return
        self.remote_status.setText(
            f"Submitting {engine} to {host}; monitoring continues in MATRIX Jobs / Logs."
        )
        self.submit(action)

    def _source_kind_changed(self, kind: str) -> None:
        is_smiles = kind == "smiles"
        self.source_browse.setEnabled(not is_smiles)
        self.source.setEnabled(not is_smiles)
        self.source.setPlaceholderText(
            "SMILES mode selected" if is_smiles else "Select a molecular file"
        )
        if is_smiles:
            self.distance.setValue(5.0e-2)

    def _smiles_edited(self, text: str) -> None:
        if text.strip() and self.source_kind.currentText() != "smiles":
            self.source_kind.setCurrentText("smiles")

    def _browse_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import molecular source",
            str(Path.cwd()),
            "Molecular structures (*.xyz *.xyzin *.smi *.smiles *.mol *.sdf *.mol2 "
            "*.gjf *.gau *.com *.fchk *.fch *.log *.out *.inp);;All files (*)",
        )
        if path:
            self.source.setText(path)
            if not self.output.text().strip():
                self.output.setText(str(Path(path).with_suffix(".xyzin")))

    def _browse_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Write MATRIX project", self.output.text(), "MATRIX xyzin (*.xyzin)"
        )
        if path:
            self.output.setText(path)

    def _selected_spin_profile(self) -> str | None:
        choice = self.population_spin_profile.currentText().strip()
        return None if choice == self.population_spin_profile.itemText(0) else choice or None

    def _import(self) -> None:
        try:
            if self.source_kind.currentText() == "smiles":
                action = oracle_smiles_import_action(
                    self.state,
                    self.smiles.text(),
                    self.output.text(),
                    symmetry_distance=self.distance.value(),
                    symmetry_inertia=self.inertia.value(),
                    max_rotation_order=self.rotation_order.value(),
                    population_method=self.population_method.currentText(),
                    population_basis=self.population_basis.text().strip() or None,
                    population_density_solver=self.population_solver.currentText(),
                    population_temperature=self.population_temperature.value(),
                    population_solvent=self.population_solvent.text().strip() or None,
                    population_spin_profile=self._selected_spin_profile(),
                    population_stability=self.population_stability.isChecked(),
                    population_follow_instability=self.population_follow_instability.isChecked(),
                    population_recover_scf=self.population_recover_scf.isChecked(),
                    population_checkpoint_directory=(Path(self.population_checkpoint_directory.text().strip())
                                                     if self.population_checkpoint_directory.text().strip() else None),
                    charge=int(self.population_charge.text()) if self.population_charge.text().strip() else None,
                    multiplicity=int(self.population_multiplicity.text()) if self.population_multiplicity.text().strip() else None,
                )
            else:
                action = oracle_import_action(
                    self.state,
                    self.source.text(),
                    self.output.text(),
                    source_kind=self.source_kind.currentText(),
                    symmetry_distance=self.distance.value(),
                    symmetry_inertia=self.inertia.value(),
                    max_rotation_order=self.rotation_order.value(),
                    population_method=self.population_method.currentText(),
                    population_basis=self.population_basis.text().strip() or None,
                    population_density_solver=self.population_solver.currentText(),
                    population_temperature=self.population_temperature.value(),
                    population_solvent=self.population_solvent.text().strip() or None,
                    population_spin_profile=self._selected_spin_profile(),
                    population_stability=self.population_stability.isChecked(),
                    population_follow_instability=self.population_follow_instability.isChecked(),
                    population_recover_scf=self.population_recover_scf.isChecked(),
                    population_checkpoint_directory=(Path(self.population_checkpoint_directory.text().strip())
                                                     if self.population_checkpoint_directory.text().strip() else None),
                    charge=int(self.population_charge.text()) if self.population_charge.text().strip() else None,
                    multiplicity=int(self.population_multiplicity.text()) if self.population_multiplicity.text().strip() else None,
                )
        except Exception as exc:
            QMessageBox.critical(self, "ORACLE import", str(exc))
            return
        self.submit(action)

    def _validate(self) -> None:
        self.submit(oracle_validate_action(self.state))

    def _report(self) -> None:
        self.submit(oracle_complete_report_action(self.state))

    def _reanalyze(self) -> None:
        try:
            action = oracle_reanalyze_action(
                self.state,
                symmetry_distance=self.distance.value(),
                symmetry_inertia=self.inertia.value(),
                max_rotation_order=self.rotation_order.value(),
                    population_method=self.population_method.currentText(),
                    population_basis=self.population_basis.text().strip() or None,
                    population_density_solver=self.population_solver.currentText(),
                    population_temperature=self.population_temperature.value(),
                    population_solvent=self.population_solvent.text().strip() or None,
                    population_spin_profile=self._selected_spin_profile(),
                    population_stability=self.population_stability.isChecked(),
                    population_follow_instability=self.population_follow_instability.isChecked(),
                    population_recover_scf=self.population_recover_scf.isChecked(),
                    population_checkpoint_directory=(Path(self.population_checkpoint_directory.text().strip())
                                                     if self.population_checkpoint_directory.text().strip() else None),
                    charge=int(self.population_charge.text()) if self.population_charge.text().strip() else None,
                    multiplicity=int(self.population_multiplicity.text()) if self.population_multiplicity.text().strip() else None,
            )
        except Exception as exc:
            QMessageBox.critical(self, "ORACLE reanalysis", str(exc))
            return
        self.submit(action)

    def _refresh_preview(self) -> None:
        if self.state.xyzin is None or not self.state.xyzin.is_file():
            self.molecule_view.setPixmap(QPixmap())
            self.molecule_view.setText("Import a molecule to display it")
            return
        try:
            data = molecule_png(self.state.xyzin)
        except Exception as exc:
            self.molecule_view.setPixmap(QPixmap())
            self.molecule_view.setText(f"2D view unavailable\n{exc}")
            return
        pixmap = QPixmap()
        if not data or not pixmap.loadFromData(data, "PNG"):
            self.molecule_view.setPixmap(QPixmap())
            self.molecule_view.setText("No topological 2D representation available")
            return
        self.molecule_view.setText("")
        self.molecule_view.setPixmap(
            pixmap.scaled(440, 330, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def _open_avogadro(self) -> None:
        if self.state.xyzin is None:
            return
        try:
            launch_avogadro(self.state.xyzin, self.state.workspace.root / "viewer")
            self.import_avogadro_button.setEnabled(True)
            self.save_avogadro_button.setEnabled(True)
        except Exception as exc:
            QMessageBox.critical(self, "Avogadro", str(exc))

    def _avogadro_geometry_path(self) -> Path | None:
        if self.state.xyzin is None:
            return None
        return self.state.workspace.root / "viewer" / f"{self.state.xyzin.stem}.avogadro.xyz"

    def _reimport_avogadro(self) -> None:
        source = self._avogadro_geometry_path()
        if source is None:
            return
        try:
            action = oracle_reanalyze_action(
                self.state,
                source,
                symmetry_distance=self.distance.value(),
                symmetry_inertia=self.inertia.value(),
                max_rotation_order=self.rotation_order.value(),
                    population_method=self.population_method.currentText(),
                    population_basis=self.population_basis.text().strip() or None,
                    population_density_solver=self.population_solver.currentText(),
                    population_temperature=self.population_temperature.value(),
                    population_solvent=self.population_solvent.text().strip() or None,
                    population_spin_profile=self._selected_spin_profile(),
                    population_stability=self.population_stability.isChecked(),
                    population_follow_instability=self.population_follow_instability.isChecked(),
                    population_recover_scf=self.population_recover_scf.isChecked(),
                    population_checkpoint_directory=(Path(self.population_checkpoint_directory.text().strip())
                                                     if self.population_checkpoint_directory.text().strip() else None),
                    charge=int(self.population_charge.text()) if self.population_charge.text().strip() else None,
                    multiplicity=int(self.population_multiplicity.text()) if self.population_multiplicity.text().strip() else None,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Import optimized geometry", str(exc))
            return
        self.submit(action)

    def _save_avogadro(self) -> None:
        source = self._avogadro_geometry_path()
        if source is None or not source.is_file():
            QMessageBox.warning(self, "Save optimized geometry", "No Avogadro XYZ is available.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save optimized Cartesian geometry",
            str(source.with_name(f"{source.stem}.optimized.xyz")),
            "XYZ geometry (*.xyz)",
        )
        if path:
            shutil.copyfile(source, Path(path).expanduser())


class SmithWindow(BaseToolWindow):
    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        self.motion_viewer = None
        self.motion_job_id: str | None = None
        self.motion_elapsed = QElapsedTimer()
        self.motion_job_timer = QTimer(self)
        self.motion_job_timer.setInterval(250)
        self.motion_job_timer.timeout.connect(self._poll_motion_job)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._coordinates_tab(), "Build ESALC")
        self.tabs.addTab(self._local_symmetry_tab(), "Local symmetry")
        self.tabs.addTab(self._motions_tab(), "Motions")
        self.tabs.addTab(self._gaussian_tab(), "Gaussian 16")
        layout.addWidget(self.tabs, stretch=1)
        self.refresh()

    def _coordinates_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        notice = QLabel(
            "SMITH consumes the ORACLE topology and constructs the frozen ESALC basis. "
            "The complete coordinate definition remains in the project xyzin."
        )
        notice.setWordWrap(True)
        layout.addWidget(notice)
        form = QFormLayout()
        self.symmetrize = QCheckBox("Symmetrize")
        self.symmetrize.setChecked(True)
        self.sycart = QCheckBox("SYCART")
        self.sycart.setChecked(True)
        self.local_salc = QCheckBox("Local pseudosymmetry (A1 first)")
        self.local_salc.setToolTip(
            "Build deterministic center/ring SALCs; exact molecular symmetry remains final."
        )
        switches = QHBoxLayout()
        switches.addWidget(self.symmetrize)
        switches.addWidget(self.sycart)
        switches.addWidget(self.local_salc)
        switches.addStretch(1)
        form.addRow("Coordinate contract", switches)
        self.fragment_mode = QComboBox()
        self.fragment_mode.addItems(("special-coordinates", "pseudo-bonds", "none"))
        form.addRow("Fragment coordinates", self.fragment_mode)
        self.xh_policy = QComboBox()
        self.xh_policy.addItems(("symmetrize", "local-all", "local-selected"))
        form.addRow("X–H stretches", self.xh_policy)
        self.local_zeff_tolerance = QDoubleSpinBox()
        self.local_zeff_tolerance.setDecimals(7)
        self.local_zeff_tolerance.setRange(1.0e-7, 1.0)
        self.local_zeff_tolerance.setValue(5.0e-4)
        form.addRow("Local Zeff tolerance", self.local_zeff_tolerance)
        self.local_distance_tolerance = QDoubleSpinBox()
        self.local_distance_tolerance.setDecimals(6)
        self.local_distance_tolerance.setRange(1.0e-6, 1.0)
        self.local_distance_tolerance.setValue(1.0e-3)
        self.local_distance_tolerance.setSuffix(" Å")
        form.addRow("Local distance tolerance", self.local_distance_tolerance)
        self.local_template_rms = QDoubleSpinBox()
        self.local_template_rms.setDecimals(4)
        self.local_template_rms.setRange(1.0e-4, 1.0)
        self.local_template_rms.setValue(0.12)
        form.addRow("Template RMS threshold", self.local_template_rms)
        self.local_template_margin = QDoubleSpinBox()
        self.local_template_margin.setDecimals(4)
        self.local_template_margin.setRange(0.0, 1.0)
        self.local_template_margin.setValue(0.02)
        form.addRow("Template ambiguity margin", self.local_template_margin)
        self.local_angle_class_tolerance = QDoubleSpinBox()
        self.local_angle_class_tolerance.setDecimals(4)
        self.local_angle_class_tolerance.setRange(1.0e-4, 1.0)
        self.local_angle_class_tolerance.setValue(0.02)
        form.addRow("Angular-class tolerance", self.local_angle_class_tolerance)
        layout.addLayout(form)
        self.build_button = QPushButton("Build / rebuild ESALC")
        self.build_button.clicked.connect(self._build)
        layout.addWidget(self.build_button)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.gics = QTableWidget()
        self.gics.setSelectionBehavior(QTableWidget.SelectRows)
        self.gics.setAlternatingRowColors(True)
        self.gics.cellDoubleClicked.connect(self._open_selected_sonic)
        layout.addWidget(self.gics, stretch=1)
        hint = QLabel("Double-click a ESALC row to open its Cartesian motion.")
        layout.addWidget(hint)
        return tab

    def _local_symmetry_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        notice = QLabel(
            "For every center or ring, SMITH records the ligand classes, local group, "
            "selected template, fit score and separation from the next template. "
            "The Sensitivity column warns when a small threshold change could alter the decision. "
            "AMBIGUOUS and OUT_OF_RANGE cases use the generic equivalence fallback. "
            "The resulting assignment is frozen in the ESALC contract used by LINK."
        )
        notice.setWordWrap(True)
        layout.addWidget(notice)
        self.local_domains = QTableWidget()
        self.local_domains.setSelectionBehavior(QTableWidget.SelectRows)
        self.local_domains.setAlternatingRowColors(True)
        layout.addWidget(self.local_domains, stretch=1)
        return tab

    def _motions_tab(self) -> QWidget:
        from matrix_smith import available_topology_workers

        tab = QWidget()
        layout = QVBoxLayout(tab)
        notice = QLabel(
            "The shared MATRIX Motions viewer animates individual ESALC displacements or "
            "normal modes. Normal modes are obtained from a mass-weighted Hessian and are "
            "therefore displayed in the common Cartesian vibrational space."
        )
        notice.setWordWrap(True)
        layout.addWidget(notice)
        self.motion_status = QLabel()
        self.motion_status.setWordWrap(True)
        layout.addWidget(self.motion_status)
        form = QFormLayout()
        self.viewer_source = QComboBox()
        self.viewer_source.addItem("SMITH ESALC coordinates", "sonic")
        self.viewer_source.addItem("Normal modes — Cartesian Hessian", "normal-cartesian")
        self.viewer_source.addItem("Normal modes — ESALC Hessian file", "normal-sonic")
        form.addRow("Open viewer with", self.viewer_source)
        self.motion_metric = QComboBox()
        self.motion_metric.addItem("Euclidean minimum norm", "euclidean")
        self.motion_metric.addItem("Mass-weighted minimum norm", "mass-weighted")
        form.addRow("ESALC Cartesian metric", self.motion_metric)
        self.motion_mass_source = QComboBox()
        self.motion_mass_source.addItem("Automatic (Hessian, otherwise average)", "auto")
        self.motion_mass_source.addItem("Average atomic masses", "average")
        self.motion_mass_source.addItem("Default spectroscopic isotopes", "default-isotope")
        self.motion_mass_source.addItem("Masses stored with Cartesian Hessian", "hessian")
        self.motion_mass_source.addItem("Named #ISOTOPOLOGUES record", "isotopologue")
        form.addRow("Mass provenance", self.motion_mass_source)
        self.motion_isotopologue_label = QLineEdit()
        self.motion_isotopologue_label.setPlaceholderText("e.g. parent or 13C1")
        form.addRow("Isotopologue label", self.motion_isotopologue_label)
        available_workers = available_topology_workers()
        self.motion_topology_workers = QSpinBox()
        self.motion_topology_workers.setRange(1, available_workers)
        self.motion_topology_workers.setValue(min(available_workers, 8))
        self.motion_topology_workers.setToolTip(
            "Independent ORACLE perceptions run in separate processes; output order is unchanged."
        )
        self.motion_auto_workers = QCheckBox("Automatic selection")
        self.motion_auto_workers.setChecked(True)
        self.motion_auto_workers.toggled.connect(self._update_motion_worker_controls)
        worker_row = QHBoxLayout()
        worker_row.addWidget(self.motion_auto_workers)
        worker_row.addWidget(self.motion_topology_workers)
        form.addRow(
            f"ORACLE perception processes ({available_workers} available)",
            worker_row,
        )
        self.motion_topology_cache = QCheckBox("Reuse verified perceptions and enable restart")
        self.motion_topology_cache.setChecked(True)
        form.addRow("ORACLE perception cache", self.motion_topology_cache)
        self.motion_metric.currentIndexChanged.connect(self._update_motion_mass_controls)
        self.motion_mass_source.currentIndexChanged.connect(self._update_motion_mass_controls)
        self._update_motion_mass_controls()
        self._update_motion_worker_controls()
        layout.addLayout(form)
        self.motion_progress = QProgressBar()
        self.motion_progress.setRange(0, 1)
        self.motion_progress.setValue(0)
        self.motion_progress.setFormat("Idle")
        layout.addWidget(self.motion_progress)
        self.motion_progress_detail = QLabel("No SMITH motion job is running.")
        self.motion_progress_detail.setWordWrap(True)
        layout.addWidget(self.motion_progress_detail)
        buttons = QHBoxLayout()
        self.regenerate_motions_button = QPushButton("Regenerate ESALC motions")
        self.regenerate_motions_button.clicked.connect(self._regenerate_motions)
        self.open_motions_button = QPushButton("Open MATRIX Motions")
        self.open_motions_button.clicked.connect(self._open_motions)
        self.cancel_motions_button = QPushButton("Cancel")
        self.cancel_motions_button.clicked.connect(self._cancel_motion_job)
        self.cancel_motions_button.setEnabled(False)
        buttons.addWidget(self.regenerate_motions_button)
        buttons.addWidget(self.open_motions_button)
        buttons.addWidget(self.cancel_motions_button)
        layout.addLayout(buttons)
        details = QLabel(
            "The viewer provides a ESALC/mode drop-down menu, continuous −Δ↔+Δ animation, "
            "Cartesian-vector arrows, a maximum-atom display amplitude in ångström, "
            "conditioning/localization diagnostics, ordered-ring highlighting, 3D rotation, "
            "zoom and export of the displayed XYZ geometry."
        )
        details.setWordWrap(True)
        layout.addWidget(details)
        layout.addStretch(1)
        return tab

    def _gaussian_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        notice = QLabel(
            "Export the current geometry and frozen ESALC contract as a Gaussian 16 "
            "ReadAllGIC optimization input."
        )
        notice.setWordWrap(True)
        layout.addWidget(notice)
        export = QFormLayout()
        output_row = QHBoxLayout()
        self.gaussian_output = QLineEdit()
        browse = QPushButton("Save as")
        browse.clicked.connect(self._browse_gaussian)
        output_row.addWidget(self.gaussian_output)
        output_row.addWidget(browse)
        export.addRow("Gaussian input", output_row)
        self.route = QLineEdit("#p B3LYP/def2SVP opt=(readallgic,calchffc)")
        export.addRow("Route", self.route)
        self.g16_export = QCheckBox(
            "Translate native out-of-plane coordinates and composite torsions for G16"
        )
        self.g16_export.setChecked(False)
        export.addRow("Export profile", self.g16_export)
        layout.addLayout(export)
        self.export_button = QPushButton("Write Gaussian input")
        self.export_button.clicked.connect(self._export)
        layout.addWidget(self.export_button)
        layout.addStretch(1)
        return tab

    def refresh(self) -> None:
        from matrix_smith import recommended_topology_workers

        self.path_label.setText(str(self.state.xyzin or "Open an ORACLE project first"))
        snapshot = inspect_smith(self.state.xyzin)
        recommended_workers = recommended_topology_workers(len(snapshot.gics))
        self.motion_auto_workers.setText(
            f"Automatic ({recommended_workers} recommended for {len(snapshot.gics)} ESALCs)"
        )
        self.summary.setText(
            (
                f"Point group: {snapshot.point_group}    Symmetry group: "
                f"{snapshot.symmetry_group}    Rank: {snapshot.rank}/{snapshot.target_rank}"
            )
            if snapshot.ready
            else snapshot.message
        )
        _fill_table(self.gics, ("ID", "Name", "Family", "Irrep"), snapshot.gics)
        _fill_table(
            self.local_domains,
            (
                "Domain",
                "Kind",
                "Group",
                "Template",
                "Status",
                "Score",
                "Margin",
                "Sensitivity",
                "Classes",
            ),
            snapshot.local_domains,
        )
        if self.state.xyzin is not None and not self.gaussian_output.text():
            self.gaussian_output.setText(
                str(self.state.workspace.reports / f"{self.state.xyzin.stem}_g16.gjf")
            )
        self.build_button.setEnabled(self.state.ready("smith"))
        self.export_button.setEnabled(snapshot.ready)
        self.regenerate_motions_button.setEnabled(snapshot.ready)
        self.open_motions_button.setEnabled(snapshot.ready)
        if self.state.xyzin is None:
            self.motion_status.setText("Open an ORACLE/SMITH project first.")
            return
        diagnostics = self.state.xyzin.parent / f"{self.state.xyzin.stem}_sonic"
        manifest = diagnostics / "sonic_diagnostics.json"
        sonic_state = (
            f"ESALC motion set: {manifest}"
            if manifest.is_file()
            else "ESALC motion set not generated yet; use Regenerate ESALC motions."
        )
        hessian_state = (
            "Cartesian Hessian available for normal modes."
            if "CARTESIAN_HESSIAN" in self.state.sections
            else "No #CARTESIAN_HESSIAN: normal modes require one or a ESALC Hessian file."
        )
        self.motion_status.setText(f"{sonic_state}\n{hessian_state}")

    def _build(self) -> None:
        try:
            action = smith_build_action(
                self.state,
                symmetrize=self.symmetrize.isChecked(),
                sycart=self.sycart.isChecked(),
                fragment_mode=self.fragment_mode.currentText(),
                xh_stretch_policy=self.xh_policy.currentText(),
                local_salc=self.local_salc.isChecked(),
                local_zeff_tolerance=self.local_zeff_tolerance.value(),
                local_distance_tolerance=self.local_distance_tolerance.value(),
                local_template_rms_threshold=self.local_template_rms.value(),
                local_template_margin=self.local_template_margin.value(),
                local_angle_class_tolerance=self.local_angle_class_tolerance.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "SMITH", str(exc))
            return
        self.submit(action)

    def _regenerate_motions(self) -> None:
        try:
            action = smith_motions_action(
                self.state,
                cartesian_metric=str(self.motion_metric.currentData()),
                mass_source=str(self.motion_mass_source.currentData()),
                isotopologue_label=self.motion_isotopologue_label.text().strip() or None,
                topology_workers=(
                    "auto"
                    if self.motion_auto_workers.isChecked()
                    else self.motion_topology_workers.value()
                ),
                use_topology_cache=self.motion_topology_cache.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "SMITH motions", str(exc))
            return
        record = self.submit(action)
        job_id = getattr(record, "job_id", None)
        if not job_id:
            return
        self.motion_job_id = str(job_id)
        self.motion_elapsed.start()
        self.motion_progress.setRange(0, 0)
        self.motion_progress.setFormat("Preparing ESALC motions…")
        self.motion_progress_detail.setText("Starting SMITH motion diagnostics.")
        self.regenerate_motions_button.setEnabled(False)
        self.cancel_motions_button.setEnabled(self.cancel_job_action is not None)
        self.motion_job_timer.start()

    def _update_motion_mass_controls(self) -> None:
        mass_weighted = self.motion_metric.currentData() == "mass-weighted"
        self.motion_mass_source.setEnabled(mass_weighted)
        self.motion_isotopologue_label.setEnabled(
            mass_weighted and self.motion_mass_source.currentData() in {"auto", "isotopologue"}
        )

    def _update_motion_worker_controls(self) -> None:
        self.motion_topology_workers.setEnabled(not self.motion_auto_workers.isChecked())

    def _cancel_motion_job(self) -> None:
        if self.motion_job_id is None or self.cancel_job_action is None:
            return
        if self.cancel_job_action(self.motion_job_id):
            self.motion_progress_detail.setText(
                "Cancellation requested; completed perceptions remain in the restart cache."
            )
            self.cancel_motions_button.setEnabled(False)

    def _poll_motion_job(self) -> None:
        if self.motion_job_id is None or self.job_record_action is None:
            self.motion_job_timer.stop()
            return
        try:
            record = self.job_record_action(self.motion_job_id)
        except Exception:
            return
        elapsed_seconds = max(0.0, self.motion_elapsed.elapsed() / 1000.0)
        current = int(getattr(record, "progress_current", 0))
        total = int(getattr(record, "progress_total", 0))
        detail = str(getattr(record, "progress_detail", "") or "Preparing perceptions")
        if total > 0:
            self.motion_progress.setRange(0, total)
            self.motion_progress.setValue(current)
            self.motion_progress.setFormat(f"ORACLE perceptions: {current}/{total}")
        else:
            self.motion_progress.setRange(0, 0)
            self.motion_progress.setFormat("Preparing ESALC motions…")
        self.motion_progress_detail.setText(f"{detail} — elapsed {elapsed_seconds:.1f} s")
        status = getattr(record, "status", None)
        if status not in {JobStatus.COMPLETE, JobStatus.FAILED, JobStatus.CANCELLED}:
            return
        self.motion_job_timer.stop()
        self.regenerate_motions_button.setEnabled(True)
        self.cancel_motions_button.setEnabled(False)
        if status == JobStatus.COMPLETE:
            self.motion_progress.setRange(0, max(total, 1))
            self.motion_progress.setValue(max(total, 1))
            self.motion_progress.setFormat(f"Complete: {total}/{total}" if total else "Complete")
            self.motion_progress_detail.setText(
                f"SMITH motion diagnostics completed in {elapsed_seconds:.1f} s."
            )
        elif status == JobStatus.CANCELLED:
            self.motion_progress.setFormat(
                f"Cancelled after {current}/{total}" if total else "Cancelled"
            )
            self.motion_progress_detail.setText(
                f"Cancelled after {elapsed_seconds:.1f} s; restart cache retained."
            )
        else:
            self.motion_progress.setFormat("Failed")
            self.motion_progress_detail.setText(
                f"SMITH motion diagnostics failed after {elapsed_seconds:.1f} s: "
                f"{getattr(record, 'message', '')}"
            )
        self.motion_job_id = None

    def _open_motions(self) -> None:
        self._show_motion_viewer(initial_index=max(self.gics.currentRow(), 0))

    def _open_selected_sonic(self, row: int, _column: int) -> None:
        self.viewer_source.setCurrentIndex(self.viewer_source.findData("sonic"))
        self.tabs.setCurrentIndex(1)
        self._show_motion_viewer(initial_index=row)

    def _show_motion_viewer(self, *, initial_index: int = 0) -> None:
        if self.state.xyzin is None:
            return
        try:
            from .motion_viewer import MotionViewerDialog

            self.motion_viewer = MotionViewerDialog(
                self.state.xyzin,
                self,
                initial_source=str(self.viewer_source.currentData()),
                initial_index=initial_index,
            )
            self.motion_viewer.show()
            self.motion_viewer.raise_()
        except Exception as exc:
            QMessageBox.critical(self, "MATRIX Motions", str(exc))

    def _browse_gaussian(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Write Gaussian input",
            self.gaussian_output.text(),
            "Gaussian input (*.gjf *.com)",
        )
        if path:
            self.gaussian_output.setText(path)

    def _export(self) -> None:
        try:
            action = smith_gaussian_input_action(
                self.state,
                self.gaussian_output.text(),
                route=self.route.text(),
                g16=self.g16_export.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "SMITH Gaussian export", str(exc))
            return
        self.submit(action)


class ArchitectWindow(BaseToolWindow):
    """ARCHITECT front end for ZAFF construction and analytic surface fits."""

    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        self.readiness = QLabel()
        self.readiness.setWordWrap(True)
        layout.addWidget(self.readiness)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_tab(), "Build ZAFF")
        self.tabs.addTab(self._library_tab(), "Shared library")
        self.tabs.addTab(self._surface_tab(), "Surface fitting")
        self.tabs.addTab(self._inspect_tab(), "Inspect / diagnostics")
        self.architect_dashboard = ArtifactDashboard(
            "ZAFF force field",
            architect_dashboard,
        )
        self.tabs.addTab(self.architect_dashboard, "Scientific dashboard")
        layout.addWidget(self.tabs, stretch=1)
        self.refresh()

    def _library_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(
            "Manage the shared, validated ZAFF force-field library used by LINK and "
            "Keymaker. Resolution reports the selected field or the explicit GFN-FF fallback."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        library_row = QHBoxLayout()
        self.zaff_library = QLineEdit(
            str(Path.home() / ".config" / "matrix" / "zaff-library.json")
        )
        library_button = QPushButton("Browse")
        library_button.clicked.connect(self._browse_zaff_library)
        library_row.addWidget(self.zaff_library)
        library_row.addWidget(library_button)
        form.addRow("Library manifest", library_row)
        field_row = QHBoxLayout()
        self.library_field = QLineEdit()
        field_button = QPushButton("Force field…")
        field_button.clicked.connect(self._browse_library_field)
        field_row.addWidget(self.library_field)
        field_row.addWidget(field_button)
        form.addRow("ZAFF field to add", field_row)
        geometry_row = QHBoxLayout()
        self.library_geometry = QLineEdit(str(self.state.xyzin or ""))
        geometry_button = QPushButton("Geometry…")
        geometry_button.clicked.connect(self._browse_library_geometry)
        geometry_row.addWidget(self.library_geometry)
        geometry_row.addWidget(geometry_button)
        form.addRow("Geometry to resolve", geometry_row)
        identity_row = QHBoxLayout()
        self.library_id = QLineEdit()
        self.library_id.setPlaceholderText("Optional stable entry id")
        self.library_charge = QSpinBox()
        self.library_charge.setRange(-20, 20)
        self.library_multiplicity = QSpinBox()
        self.library_multiplicity.setRange(1, 20)
        self.library_multiplicity.setValue(1)
        self.library_priority = QSpinBox()
        self.library_priority.setRange(-1000, 1000)
        identity_row.addWidget(self.library_id, stretch=1)
        identity_row.addWidget(QLabel("Charge"))
        identity_row.addWidget(self.library_charge)
        identity_row.addWidget(QLabel("Multiplicity"))
        identity_row.addWidget(self.library_multiplicity)
        identity_row.addWidget(QLabel("Priority"))
        identity_row.addWidget(self.library_priority)
        form.addRow("Entry metadata", identity_row)
        layout.addLayout(form)
        actions = QHBoxLayout()
        for label, operation in (
            ("Create", "create"), ("Add field", "add"),
            ("List", "list"), ("Resolve / fallback", "resolve"),
        ):
            button = QPushButton(label)
            button.clicked.connect(
                lambda _checked=False, selected=operation: self._run_library_action(selected)
            )
            actions.addWidget(button)
        actions.addStretch(1)
        layout.addLayout(actions)
        layout.addStretch(1)
        return tab

    def _build_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(
            "Compile a ZAFF force field from ORACLE primitives, synthons and a Cartesian "
            "Hessian. If a frozen SMITH GIC section is present, ARCHITECT compares PIC, "
            "local-ESALC and local-hybrid representations at equal error."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        output_row = QHBoxLayout()
        self.zaff_output = QLineEdit()
        output_button = QPushButton("Browse")
        output_button.clicked.connect(self._browse_zaff_output)
        output_row.addWidget(self.zaff_output)
        output_row.addWidget(output_button)
        form.addRow("ZAFF output", output_row)
        self.coupling_policy = QComboBox()
        self.coupling_policy.addItems(("hybrid", "exact", "refitted"))
        self.coupling_policy.setToolTip(
            "Hybrid protects exact QM diagonals and important couplings; exact never refits; "
            "refitted is the numerical control."
        )
        form.addRow("Coupling policy", self.coupling_policy)
        self.architect_workers = QSpinBox()
        self.architect_workers.setRange(0, 256)
        self.architect_workers.setValue(0)
        self.architect_workers.setSpecialValueText("automatic")
        form.addRow("Parallel workers", self.architect_workers)
        apoc_row = QHBoxLayout()
        self.architect_apoc_source = QLineEdit()
        self.architect_apoc_source.setPlaceholderText(
            "Optional QM output/FCHK/Molden source for CM5 and Mayer data"
        )
        apoc_button = QPushButton("Browse")
        apoc_button.clicked.connect(self._browse_architect_apoc_source)
        self.architect_apoc_format = QComboBox()
        self.architect_apoc_format.addItems(
            ("auto", "gaussian", "gaussian-fchk", "orca", "molden", "pyscf-output")
        )
        self.architect_apoc_grid = QSpinBox()
        self.architect_apoc_grid.setRange(1, 9)
        self.architect_apoc_grid.setValue(4)
        apoc_row.addWidget(self.architect_apoc_source, stretch=1)
        apoc_row.addWidget(apoc_button)
        apoc_row.addWidget(self.architect_apoc_format)
        apoc_row.addWidget(QLabel("Grid"))
        apoc_row.addWidget(self.architect_apoc_grid)
        form.addRow("APOC observables", apoc_row)
        nonbonded_row = QHBoxLayout()
        self.architect_nonbonded_cutoff = QDoubleSpinBox()
        self.architect_nonbonded_cutoff.setRange(0.1, 1000.0)
        self.architect_nonbonded_cutoff.setValue(12.0)
        self.architect_nonbonded_cutoff.setSuffix(" Å")
        self.architect_fmm_precision = QLineEdit("1e-10")
        self.architect_fmm_minimum_atoms = QSpinBox()
        self.architect_fmm_minimum_atoms.setRange(1, 10_000_000)
        self.architect_fmm_minimum_atoms.setValue(256)
        self.architect_width_scale = QDoubleSpinBox()
        self.architect_width_scale.setRange(0.01, 100.0)
        self.architect_width_scale.setValue(1.0)
        nonbonded_row.addWidget(QLabel("Cutoff"))
        nonbonded_row.addWidget(self.architect_nonbonded_cutoff)
        nonbonded_row.addWidget(QLabel("FMM precision"))
        nonbonded_row.addWidget(self.architect_fmm_precision)
        nonbonded_row.addWidget(QLabel("FMM from atoms"))
        nonbonded_row.addWidget(self.architect_fmm_minimum_atoms)
        nonbonded_row.addWidget(QLabel("Charge width"))
        nonbonded_row.addWidget(self.architect_width_scale)
        form.addRow("Regional / long range", nonbonded_row)
        self.protected_mixing = _threshold_spinbox(1.0)
        self.protected_second_order = _threshold_spinbox(0.10)
        self.protected_gap = _threshold_spinbox(0.10)
        form.addRow("Protected mixing threshold", self.protected_mixing)
        form.addRow("Protected second-order threshold", self.protected_second_order)
        form.addRow("Near-degenerate gap floor", self.protected_gap)
        switches = QHBoxLayout()
        self.subtract_electrostatic = QCheckBox("Subtract electrostatics")
        self.subtract_electrostatic.setChecked(True)
        self.subtract_vdw = QCheckBox("Subtract UFF van der Waals")
        self.subtract_vdw.setChecked(True)
        self.allow_inexact = QCheckBox("Allow inexact equilibrium")
        switches.addWidget(self.subtract_electrostatic)
        switches.addWidget(self.subtract_vdw)
        switches.addWidget(self.allow_inexact)
        switches.addStretch(1)
        form.addRow("Reference model", switches)
        layout.addLayout(form)
        self.build_zaff_button = QPushButton("Build ARCHITECT/ZAFF force field")
        self.build_zaff_button.clicked.connect(self._build_zaff)
        layout.addWidget(self.build_zaff_button)
        layout.addStretch(1)
        return tab

    def _surface_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(
            "Fit a weighted linear PES/residual surface or a scalar, vector or tensor "
            "property surface. Fixed QM coefficients and linear constraints remain exact; "
            "the result contains the complete SVD, residual and covariance audit."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.surface_kind = QComboBox()
        self.surface_kind.addItem("Energy / residual surface", False)
        self.surface_kind.addItem("Property surface (scalar/vector/tensor)", True)
        self.surface_kind.currentIndexChanged.connect(self._surface_kind_changed)
        form.addRow("Surface kind", self.surface_kind)
        problem_row = QHBoxLayout()
        self.surface_problem = QLineEdit()
        problem_button = QPushButton("Browse")
        problem_button.clicked.connect(self._browse_surface_problem)
        problem_row.addWidget(self.surface_problem)
        problem_row.addWidget(problem_button)
        form.addRow("Problem JSON", problem_row)
        result_row = QHBoxLayout()
        self.surface_output = QLineEdit()
        result_button = QPushButton("Browse")
        result_button.clicked.connect(self._browse_surface_output)
        result_row.addWidget(self.surface_output)
        result_row.addWidget(result_button)
        form.addRow("Result JSON", result_row)
        layout.addLayout(form)
        self.fit_surface_button = QPushButton("Fit ARCHITECT surface")
        self.fit_surface_button.clicked.connect(self._fit_surface)
        layout.addWidget(self.fit_surface_button)
        self.surface_contract = QTextEdit()
        self.surface_contract.setReadOnly(True)
        layout.addWidget(self.surface_contract, stretch=1)
        self._surface_kind_changed()
        return tab

    def _inspect_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()
        field_row = QHBoxLayout()
        self.inspect_field = QLineEdit()
        field_button = QPushButton("Browse")
        field_button.clicked.connect(self._browse_inspect_field)
        field_row.addWidget(self.inspect_field)
        field_row.addWidget(field_button)
        form.addRow("ZAFF force field", field_row)
        layout.addLayout(form)
        self.inspect_button = QPushButton("Validate and summarize ZAFF model")
        self.inspect_button.clicked.connect(self._inspect_zaff)
        layout.addWidget(self.inspect_button)
        details = QLabel(
            "The JSON summary is written to the shared job log. It reports the selected "
            "coordinate basis, zoom levels, parameter/coupling counts, spectral errors, "
            "functional forms and numerical fit diagnostics."
        )
        details.setWordWrap(True)
        layout.addWidget(details)
        layout.addStretch(1)
        return tab

    def refresh(self, *_args) -> None:
        self.path_label.setText(str(self.state.xyzin or "Open an ORACLE/SMITH project"))
        required = ("PRIMITIVES", "SYNTHONS", "CARTESIAN_HESSIAN")
        missing = tuple(section for section in required if section not in self.state.sections)
        optional = tuple(
            section for section in ("GIC", "SYCART", "ACCURACY_LADDER_REFINEMENT")
            if section in self.state.sections
        )
        self.readiness.setText(
            "ARCHITECT readiness — "
            f"required: {', '.join(required)}; "
            f"missing: {', '.join(missing) or 'none'}; "
            f"optional state: {', '.join(optional) or 'none'}"
        )
        self.build_zaff_button.setEnabled(self.state.xyzin is not None and not missing)
        stem = self.state.xyzin.stem if self.state.xyzin else "model"
        base = self.state.workspace.root / "architect"
        if not self.zaff_output.text():
            self.zaff_output.setText(str(base / f"{stem}.zaff.json"))
        if not self.inspect_field.text():
            self.inspect_field.setText(self.zaff_output.text())
        if not self.architect_dashboard.source.text():
            self.architect_dashboard.set_path(self.zaff_output.text())
        self.fit_surface_button.setEnabled(bool(self.surface_problem.text().strip()))
        self.inspect_button.setEnabled(bool(self.inspect_field.text().strip()))

    def _surface_kind_changed(self, *_args) -> None:
        property_surface = bool(self.surface_kind.currentData())
        schema = (
            "matrix.architect.property_surface.problem.v1"
            if property_surface
            else "matrix.architect.linear_fit.problem.v1"
        )
        description = (
            "Components share one analytic basis and may have local or cross-component "
            "constraints. Suitable for dipoles, polarizabilities and general tensors."
            if property_surface
            else "One weighted energy or residual surface with fixed coefficients and exact "
            "linear equalities."
        )
        self.surface_contract.setPlainText(f"Input schema: {schema}\n\n{description}")
        if self.surface_problem.text().strip() and not self.surface_output.text().strip():
            self._default_surface_output()

    def _browse_zaff_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save ZAFF force field", self.zaff_output.text(), "ZAFF JSON (*.json)"
        )
        if path:
            self.zaff_output.setText(path)
            if not self.inspect_field.text().strip():
                self.inspect_field.setText(path)

    def _browse_architect_apoc_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select APOC electronic source",
            str(self.state.workspace.root),
            "QM and wavefunction files (*);;All files (*)",
        )
        if path:
            self.architect_apoc_source.setText(path)

    def _browse_zaff_library(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Select ZAFF library manifest",
            self.zaff_library.text(),
            "JSON library (*.json);;All files (*)",
        )
        if path:
            self.zaff_library.setText(path)

    def _browse_library_field(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select compiled ZAFF force field",
            str(self.state.workspace.root),
            "ZAFF JSON (*.json);;All files (*)",
        )
        if path:
            self.library_field.setText(path)

    def _browse_library_geometry(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select geometry to resolve",
            str(self.state.xyzin or self.state.workspace.root),
            "Molecular structures (*.xyz *.xyzin);;All files (*)",
        )
        if path:
            self.library_geometry.setText(path)

    def _run_library_action(self, operation: str) -> None:
        try:
            action = architect_library_action(
                self.state,
                operation,
                library=self.zaff_library.text(),
                force_field=self.library_field.text() or None,
                geometry=self.library_geometry.text() or None,
                entry_id=self.library_id.text(),
                charge=self.library_charge.value(),
                multiplicity=self.library_multiplicity.value(),
                priority=self.library_priority.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, f"ZAFF library {operation}", str(exc))
            return
        self.submit(action)

    def _browse_surface_problem(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open ARCHITECT surface problem",
            str(self.state.workspace.root),
            "JSON problems (*.json);;All files (*)",
        )
        if path:
            self.surface_problem.setText(path)
            self._default_surface_output()
            self.fit_surface_button.setEnabled(True)

    def _default_surface_output(self) -> None:
        source = Path(self.surface_problem.text()).expanduser()
        suffix = "property-surface" if self.surface_kind.currentData() else "surface-fit"
        self.surface_output.setText(str(source.with_name(f"{source.stem}.{suffix}.json")))

    def _browse_surface_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save ARCHITECT surface result",
            self.surface_output.text(),
            "JSON result (*.json)",
        )
        if path:
            self.surface_output.setText(path)

    def _browse_inspect_field(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open ZAFF force field",
            self.inspect_field.text() or str(self.state.workspace.root),
            "ZAFF JSON (*.json);;All files (*)",
        )
        if path:
            self.inspect_field.setText(path)
            self.inspect_button.setEnabled(True)

    def _build_zaff(self) -> None:
        try:
            action = architect_build_action(
                self.state,
                self.zaff_output.text(),
                coupling_policy=self.coupling_policy.currentText(),
                workers=self.architect_workers.value(),
                subtract_electrostatic=self.subtract_electrostatic.isChecked(),
                subtract_uff_vdw=self.subtract_vdw.isChecked(),
                allow_inexact_equilibrium=self.allow_inexact.isChecked(),
                protected_mixing_threshold=self.protected_mixing.value(),
                protected_second_order_threshold=self.protected_second_order.value(),
                protected_gap_floor=self.protected_gap.value(),
                apoc_source=self.architect_apoc_source.text() or None,
                apoc_format=self.architect_apoc_format.currentText(),
                apoc_grid_level=self.architect_apoc_grid.value(),
                nonbonded_cutoff=self.architect_nonbonded_cutoff.value(),
                fmm_precision=float(self.architect_fmm_precision.text()),
                fmm_minimum_atoms=self.architect_fmm_minimum_atoms.value(),
                electrostatic_width_scale=self.architect_width_scale.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "ARCHITECT build", str(exc))
            return
        self.inspect_field.setText(self.zaff_output.text())
        self.architect_dashboard.set_path(self.zaff_output.text())
        self.submit(action)

    def _fit_surface(self) -> None:
        try:
            action = architect_surface_fit_action(
                self.state,
                self.surface_problem.text(),
                self.surface_output.text(),
                property_surface=bool(self.surface_kind.currentData()),
            )
        except Exception as exc:
            QMessageBox.critical(self, "ARCHITECT surface fit", str(exc))
            return
        self.submit(action)

    def _inspect_zaff(self) -> None:
        try:
            action = architect_inspect_action(self.state, self.inspect_field.text())
        except Exception as exc:
            QMessageBox.critical(self, "ARCHITECT inspect", str(exc))
            return
        self.submit(action)


class LinkWindow(BaseToolWindow):
    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        self.capabilities = load_runtime_capabilities(state.workspace.root)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        resources = QLabel(self.capabilities.resource_summary)
        resources.setWordWrap(True)
        layout.addWidget(resources)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._optimizer_tab(), "Geometry optimizer")
        self.tabs.addTab(self._sentinel_tab(), "SENTINEL protocol mock")
        layout.addWidget(self.tabs, stretch=1)
        self.refresh()

    def _optimizer_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        notice = QLabel(
            "LINK optimizes the structure in Cartesian or SMITH/ESALC coordinates. "
            "Choose the electronic-structure backend and its calculation keywords."
        )
        notice.setWordWrap(True)
        layout.addWidget(notice)
        form = QFormLayout()
        self.optimizer_backend = QComboBox()
        _populate_backend_combo(self.optimizer_backend, self.capabilities)
        self.optimizer_backend.currentTextChanged.connect(self._backend_changed)
        form.addRow("QM backend", self.optimizer_backend)
        self.optimizer_executable = QLineEdit()
        self.optimizer_executable.setPlaceholderText("Optional executable override")
        form.addRow("Executable", self.optimizer_executable)
        self.optimizer_method = QLineEdit("B3LYP")
        form.addRow("Method", self.optimizer_method)
        self.optimizer_basis = QLineEdit("def2-SVP")
        form.addRow("Basis", self.optimizer_basis)
        self.optimizer_route = QLineEdit()
        self.optimizer_route.setPlaceholderText(
            "Backend route/options; for Gaussian, e.g. #p B3LYP/def2SVP force"
        )
        form.addRow("Route / keywords", self.optimizer_route)
        self.optimizer_extra_args = QLineEdit()
        self.optimizer_extra_args.setPlaceholderText(
            "Additional backend command arguments, separated as shell words"
        )
        form.addRow("Extra arguments", self.optimizer_extra_args)
        self.optimizer_external_command = QLineEdit()
        self.optimizer_external_command.setPlaceholderText(
            "External evaluator template used instead of a built-in backend"
        )
        form.addRow("External command", self.optimizer_external_command)
        force_field_row = QHBoxLayout()
        self.optimizer_force_field = QLineEdit()
        self.optimizer_force_field.setPlaceholderText("Required for ARCHITECT/ZAFF")
        optimizer_force_field_browse = QPushButton("Browse")
        optimizer_force_field_browse.clicked.connect(self._browse_optimizer_force_field)
        force_field_row.addWidget(self.optimizer_force_field)
        force_field_row.addWidget(optimizer_force_field_browse)
        self.optimizer_force_field_browse = optimizer_force_field_browse
        form.addRow("ZAFF force field", force_field_row)

        electronic = QHBoxLayout()
        self.optimizer_charge = QSpinBox()
        self.optimizer_charge.setRange(-20, 20)
        self.optimizer_multiplicity = QSpinBox()
        self.optimizer_multiplicity.setRange(1, 20)
        self.optimizer_multiplicity.setValue(1)
        electronic.addWidget(QLabel("Charge"))
        electronic.addWidget(self.optimizer_charge)
        electronic.addWidget(QLabel("Multiplicity"))
        electronic.addWidget(self.optimizer_multiplicity)
        electronic.addStretch(1)
        form.addRow("Electronic state", electronic)

        self.optimizer_coordinate_kind = QComboBox()
        self.optimizer_coordinate_kind.addItems(("sonic", "cartesian"))
        self.optimizer_coordinate_kind.currentTextChanged.connect(
            lambda *_args: self._refresh_optimizer_readiness()
        )
        form.addRow("Optimization coordinates", self.optimizer_coordinate_kind)
        backtransform_row = QHBoxLayout()
        self.optimizer_backtransform_step = QDoubleSpinBox()
        self.optimizer_backtransform_step.setRange(0.01, 1.0)
        self.optimizer_backtransform_step.setDecimals(3)
        self.optimizer_backtransform_step.setSingleStep(0.02)
        self.optimizer_backtransform_step.setValue(0.12)
        self.optimizer_backtransform_substeps = QSpinBox()
        self.optimizer_backtransform_substeps.setRange(1, 256)
        self.optimizer_backtransform_substeps.setValue(32)
        backtransform_row.addWidget(QLabel("Ring/inversion step (rad)"))
        backtransform_row.addWidget(self.optimizer_backtransform_step)
        backtransform_row.addWidget(QLabel("maximum substeps"))
        backtransform_row.addWidget(self.optimizer_backtransform_substeps)
        backtransform_row.addStretch(1)
        form.addRow("Hybrid ESALC back-transform", backtransform_row)
        self.optimizer_coordinates = QLineEdit()
        self.optimizer_coordinates.setPlaceholderText(
            "Optional active ESALC labels, comma-separated; blank means full space"
        )
        form.addRow("Active ESALC subset", self.optimizer_coordinates)
        variable_row = QHBoxLayout()
        self.optimizer_variables = QLineEdit()
        optimizer_variable_browse = QPushButton("Browse")
        optimizer_variable_browse.clicked.connect(self._browse_optimizer_variables)
        variable_row.addWidget(self.optimizer_variables)
        variable_row.addWidget(optimizer_variable_browse)
        form.addRow("Active-variable JSON", variable_row)

        self.optimizer_run_dir = QLineEdit()
        form.addRow("Run directory", self.optimizer_run_dir)
        self.optimizer_output = QLineEdit()
        form.addRow("Optimized project", self.optimizer_output)
        optimizer_settings = QHBoxLayout()
        self.optimizer_max_steps = QSpinBox()
        self.optimizer_max_steps.setRange(1, 1000)
        self.optimizer_max_steps.setValue(50)
        self.optimizer_convergence = QComboBox()
        self.optimizer_convergence.addItems(("normal", "tight", "geometry-seed"))
        self.optimizer_resume = QCheckBox("Resume cached run")
        optimizer_settings.addWidget(QLabel("Maximum steps"))
        optimizer_settings.addWidget(self.optimizer_max_steps)
        optimizer_settings.addWidget(QLabel("Convergence"))
        optimizer_settings.addWidget(self.optimizer_convergence)
        optimizer_settings.addWidget(self.optimizer_resume)
        optimizer_settings.addStretch(1)
        form.addRow("Optimizer", optimizer_settings)
        self.optimizer_cv_exponential = QCheckBox(
            "Add ORACLE CV exponential energy, gradient and Hessian"
        )
        self.optimizer_cv_exponential.setToolTip(
            "LINK adds the differentiable CV_radial exponential pair field to every "
            "backend evaluation. This is distinct from ORACLE's posterior geometry correction."
        )
        self.optimizer_cv_exponential.toggled.connect(
            lambda *_args: self._refresh_optimizer_readiness()
        )
        form.addRow("Core–valence term", self.optimizer_cv_exponential)
        layout.addLayout(form)
        self.optimize_button = QPushButton("Run LINK geometry optimization")
        self.optimize_button.clicked.connect(self._run_optimization)
        layout.addWidget(self.optimize_button)
        self.optimizer_status = QLabel()
        self.optimizer_status.setWordWrap(True)
        layout.addWidget(self.optimizer_status)
        layout.addStretch(1)
        self._backend_changed(self.optimizer_backend.currentText())
        return tab

    def _sentinel_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        notice = QLabel(
            "This tab uses the deterministic SENTINEL mock. It exercises the frozen "
            "LINK protocol but contains no genetic algorithm."
        )
        notice.setWordWrap(True)
        layout.addWidget(notice)
        form = QFormLayout()
        self.mode = QComboBox()
        self.mode.addItems(("scan-1d", "scan-2d", "partial", "batch"))
        form.addRow("Mock workflow", self.mode)
        variable_row = QHBoxLayout()
        self.variables = QLineEdit()
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse_variables)
        variable_row.addWidget(self.variables)
        variable_row.addWidget(browse)
        form.addRow("Active-variable JSON", variable_row)
        self.coordinates = QLineEdit()
        self.coordinates.setPlaceholderText("Optional ESALC labels separated by commas")
        form.addRow("ESALC selection", self.coordinates)
        self.retained_group = QLineEdit("C1")
        self.retained_group.setPlaceholderText("C1 (minimum group along the complete PES)")
        form.addRow("Retained group", self.retained_group)
        self.protocol_run_dir = QLineEdit()
        form.addRow("Protocol run directory", self.protocol_run_dir)
        settings = QHBoxLayout()
        self.gradient = QCheckBox("Gradient")
        self.hessian = QCheckBox("Hessian")
        self.workers = QSpinBox()
        self.workers.setRange(1, 64)
        self.workers.setValue(2)
        self.resume = QCheckBox("Resume")
        settings.addWidget(QLabel("Energy always requested"))
        settings.addWidget(self.gradient)
        settings.addWidget(self.hessian)
        settings.addWidget(QLabel("Workers"))
        settings.addWidget(self.workers)
        settings.addWidget(self.resume)
        form.addRow("Evaluation", settings)
        layout.addLayout(form)
        self.mock_run_button = QPushButton("Run LINK ↔ mock SENTINEL")
        self.mock_run_button.clicked.connect(self._run_mock)
        layout.addWidget(self.mock_run_button)
        self.contract = QTextEdit()
        self.contract.setReadOnly(True)
        layout.addWidget(self.contract, stretch=1)
        return tab

    def refresh(self) -> None:
        self.path_label.setText(str(self.state.xyzin or "Open a SMITH project first"))
        if not self.optimizer_run_dir.text():
            self.optimizer_run_dir.setText(str(self.state.workspace.root / "link-optimization"))
        if not self.optimizer_output.text():
            stem = self.state.xyzin.stem if self.state.xyzin is not None else "molecule"
            self.optimizer_output.setText(
                str(self.state.workspace.root / f"{stem}.link-optimized.xyzin")
            )
        if not self.protocol_run_dir.text():
            self.protocol_run_dir.setText(str(self.state.workspace.root / "link-sentinel-run"))
        missing = self.state.missing_sections("link")
        self.contract.setPlainText(
            "LINK readiness\n\n"
            f"Project: {self.state.xyzin or 'none'}\n"
            f"Missing sections: {', '.join(missing) or 'none'}\n"
            "Protocol: matrix.link.sentinel.request/response.v1\n"
            "Evaluation owner: deterministic mock (driver)\n"
            "PES policy: transient ESALC retained group (default C1), separate exocyclic "
            "torsions, pointwise ORACLE symmetry and Cartesian projection\n"
            "Supported now: scan 1D/2D, partial active space, batch, restart"
        )
        self.mock_run_button.setEnabled(self.state.ready("link") and self.state.xyzin is not None)
        self._refresh_optimizer_readiness()

    def _backend_changed(self, backend: str) -> None:
        external = backend == "external"
        zaff = backend == "zaff"
        self.optimizer_external_command.setEnabled(external)
        self.optimizer_force_field.setEnabled(zaff)
        self.optimizer_force_field_browse.setEnabled(zaff)
        for widget in (
            self.optimizer_executable,
            self.optimizer_method,
            self.optimizer_basis,
            self.optimizer_route,
            self.optimizer_extra_args,
        ):
            widget.setEnabled(not external and not zaff)

    def _refresh_optimizer_readiness(self) -> None:
        if not hasattr(self, "optimize_button"):
            return
        has_project = self.state.xyzin is not None
        needs_gic = self.optimizer_coordinate_kind.currentText() == "sonic"
        needs_pic = self.optimizer_cv_exponential.isChecked()
        ready = (
            has_project
            and (not needs_gic or "GIC" in self.state.sections)
            and (not needs_pic or "PRIMITIVES" in self.state.sections)
        )
        self.optimize_button.setEnabled(ready)
        if ready:
            status = (
                "Ready for LINK optimization. CV exponential E/G/H will be added."
                if needs_pic
                else "Ready for LINK optimization. CV exponential field is disabled."
            )
            if needs_gic:
                status += (
                    " ESALC uses finite torsion/fragment predictors, a constrained "
                    "hard-coordinate corrector, and continuation for rings/inversions."
                )
        elif not has_project:
            status = "Open an ORACLE/SMITH project first."
        elif needs_gic and "GIC" not in self.state.sections:
            status = "Run SMITH first to create #GIC for ESALC optimization."
        else:
            status = "The CV exponential field requires ORACLE #PRIMITIVES."
        self.optimizer_status.setText(status)

    def _browse_variables(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select LINK active variables", str(Path.cwd()), "JSON (*.json)"
        )
        if path:
            self.variables.setText(path)

    def _browse_optimizer_variables(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select LINK optimizer active variables", str(Path.cwd()), "JSON (*.json)"
        )
        if path:
            self.optimizer_variables.setText(path)

    def _browse_optimizer_force_field(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select ARCHITECT/ZAFF force field", str(Path.cwd()), "JSON (*.json)"
        )
        if path:
            self.optimizer_force_field.setText(path)

    def _run_mock(self) -> None:
        properties = ["energy"]
        if self.gradient.isChecked():
            properties.append("gradient")
        if self.hessian.isChecked():
            properties.append("hessian")
        variables = self.variables.text().strip() or None
        coordinates = tuple(
            item.strip() for item in self.coordinates.text().split(",") if item.strip()
        )
        try:
            action = link_mock_action(
                self.state,
                mode=self.mode.currentText(),
                variables=variables,
                coordinates=coordinates,
                requested_properties=properties,
                batch_workers=self.workers.value(),
                resume=self.resume.isChecked(),
                workflow_run_dir=self.protocol_run_dir.text(),
                retained_group=self.retained_group.text(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LINK", str(exc))
            return
        self.submit(action)

    def _run_optimization(self) -> None:
        coordinates = tuple(
            item.strip() for item in self.optimizer_coordinates.text().split(",") if item.strip()
        )
        variables = self.optimizer_variables.text().strip() or None
        try:
            extra_args = tuple(shlex.split(self.optimizer_extra_args.text()))
            action = link_optimize_action(
                self.state,
                backend=self.optimizer_backend.currentText(),
                run_dir=self.optimizer_run_dir.text(),
                optimized_xyzin=self.optimizer_output.text(),
                method=self.optimizer_method.text(),
                basis=self.optimizer_basis.text(),
                route=self.optimizer_route.text(),
                extra_args=extra_args,
                engine_command=self.optimizer_external_command.text(),
                executable=self.optimizer_executable.text(),
                force_field=self.optimizer_force_field.text().strip() or None,
                charge=self.optimizer_charge.value(),
                multiplicity=self.optimizer_multiplicity.value(),
                coordinate_kind=self.optimizer_coordinate_kind.currentText(),
                coordinates=coordinates,
                variables=variables,
                max_steps=self.optimizer_max_steps.value(),
                convergence=self.optimizer_convergence.currentText(),
                resume=self.optimizer_resume.isChecked(),
                core_valence_exponential=self.optimizer_cv_exponential.isChecked(),
                backtransform_continuation_step=self.optimizer_backtransform_step.value(),
                backtransform_max_substeps=self.optimizer_backtransform_substeps.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LINK optimization", str(exc))
            return
        self.submit(action)


class MorpheusWindow(BaseToolWindow):
    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        description = QLabel(
            "MORPHEUS consumes isotopologue observations and optionally the frozen SMITH "
            "coordinate model. Fit options are serialized into the shared job manifest."
        )
        description.setWordWrap(True)
        layout.addWidget(description)
        form = QFormLayout()
        observations_row = QHBoxLayout()
        self.observations = QLineEdit()
        self.observations.setPlaceholderText(
            "Optional LOCK multi-isotopologue handoff JSON"
        )
        observations_browse = QPushButton("Choose…")
        observations_browse.clicked.connect(self._browse_observations)
        self.observations.textChanged.connect(self.refresh)
        observations_row.addWidget(self.observations)
        observations_row.addWidget(observations_browse)
        form.addRow("External observations", observations_row)
        output_row = QHBoxLayout()
        self.outdir = QLineEdit()
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse_outdir)
        output_row.addWidget(self.outdir)
        output_row.addWidget(browse)
        form.addRow("Fit directory", output_row)
        self.coordinate_model = QComboBox()
        self.coordinate_model.addItems(("gic", "cartesian_symmetry"))
        self.coordinate_model.currentTextChanged.connect(self.refresh)
        form.addRow("Coordinate model", self.coordinate_model)
        self.robust_loss = QComboBox()
        self.robust_loss.addItems(("none", "huber", "soft_l1", "cauchy"))
        form.addRow("Robust loss", self.robust_loss)
        self.fixed = QLineEdit()
        self.fixed.setPlaceholderText("Optional comma-separated GIC patterns")
        form.addRow("Fixed coordinates", self.fixed)
        choices = QHBoxLayout()
        self.fix_hydrogens = QCheckBox("Fix hydrogens")
        self.leave_one_out = QCheckBox("Leave-one-out")
        self.final_validation = QCheckBox("Final validation")
        choices.addWidget(self.fix_hydrogens)
        choices.addWidget(self.leave_one_out)
        choices.addWidget(self.final_validation)
        form.addRow("Diagnostics", choices)
        layout.addLayout(form)
        self.run_button = QPushButton("Run MORPHEUS fit")
        self.run_button.clicked.connect(self._run)
        layout.addWidget(self.run_button)
        self.status = QTextEdit()
        self.status.setReadOnly(True)
        result_tabs = QTabWidget()
        result_tabs.addTab(self.status, "Readiness")
        results = QWidget()
        results_layout = QVBoxLayout(results)
        reload_results = QPushButton("Reload MORPHEUS results")
        reload_results.clicked.connect(self._load_results)
        results_layout.addWidget(reload_results)
        self.result_table = QTableWidget()
        results_layout.addWidget(self.result_table, 1)
        self.result_plot = QLabel("Run MORPHEUS to generate the isotopologue plot.")
        self.result_plot.setAlignment(Qt.AlignCenter)
        self.result_plot.setMinimumHeight(260)
        results_layout.addWidget(self.result_plot, 1)
        result_tabs.addTab(results, "Results")
        layout.addWidget(result_tabs, stretch=1)
        self.refresh()

    def refresh(self, *_args) -> None:
        self.path_label.setText(str(self.state.xyzin or "Open a project with isotopologues"))
        if not self.outdir.text():
            self.outdir.setText(str(self.state.workspace.root / "morpheus-fit"))
        if not self.observations.text():
            candidate = self.state.workspace.reports / "morpheus_observations.json"
            if candidate.is_file():
                self.observations.setText(str(candidate))
        external = Path(self.observations.text()).expanduser().is_file()
        required = [] if external else ["ISOTOPOLOGUES"]
        if self.coordinate_model.currentText() == "gic":
            required.append("GIC")
        missing = [section for section in required if section not in self.state.sections]
        self.status.setPlainText(
            "MORPHEUS readiness\n\n"
            f"Required: {', '.join(required)}\n"
            f"Missing: {', '.join(missing) or 'none'}\n"
            f"LOCK handoff: {'ready' if external else 'not selected'}\n"
            f"Existing MORPHEUS result: {'yes' if 'MORPHEUS' in self.state.sections else 'no'}"
        )
        self.run_button.setEnabled(self.state.xyzin is not None and not missing)
        self._load_results()

    def _load_results(self) -> None:
        outdir = Path(self.outdir.text()).expanduser()
        table_path = outdir / "semiexp_rotational_constants.csv"
        plot_path = outdir / "semiexp_rotational_constants.svg"
        self.result_table.clear()
        if table_path.is_file():
            with table_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            if rows:
                self.result_table.setColumnCount(len(rows[0]))
                self.result_table.setHorizontalHeaderLabels(rows[0])
                self.result_table.setRowCount(len(rows) - 1)
                for row_index, row in enumerate(rows[1:]):
                    for column, value in enumerate(row):
                        self.result_table.setItem(row_index, column, QTableWidgetItem(value))
                self.result_table.resizeColumnsToContents()
        if plot_path.is_file():
            pixmap = QPixmap(str(plot_path))
            if not pixmap.isNull():
                self.result_plot.setText("")
                self.result_plot.setPixmap(
                    pixmap.scaled(820, 360, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
                return
        self.result_plot.setPixmap(QPixmap())
        self.result_plot.setText("Run MORPHEUS to generate the isotopologue plot.")

    def _browse_outdir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "MORPHEUS fit directory", self.outdir.text())
        if path:
            self.outdir.setText(path)

    def _browse_observations(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose LOCK/MORPHEUS observations",
            str(self.state.workspace.reports),
            "MORPHEUS observations (*.json *.csv *.toml);;All files (*)",
        )
        if path:
            self.observations.setText(path)

    def _run(self) -> None:
        try:
            action = morpheus_fit_action(
                self.state,
                outdir=self.outdir.text(),
                observations=self.observations.text() or None,
                coordinate_model=self.coordinate_model.currentText(),
                robust_loss=self.robust_loss.currentText(),
                fixed=self.fixed.text(),
                fix_hydrogens=self.fix_hydrogens.isChecked(),
                leave_one_out=self.leave_one_out.isChecked(),
                final_validation=self.final_validation.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "MORPHEUS", str(exc))
            return
        self.submit(action)


class TrinityWindow(BaseToolWindow):
    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        self.readiness = QLabel()
        layout.addWidget(self.readiness)
        tabs = QTabWidget()
        tabs.addTab(self._build_gf_tab(), "Harmonic GF / scaling")
        tabs.addTab(self._build_vpt_tab(), "VPT2 / VCI")
        layout.addWidget(tabs, stretch=1)
        self.refresh()

    def _build_gf_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()
        self.gf_report = QLineEdit()
        self.gf_csv = QLineEdit()
        self.scale_file = QLineEdit()
        form.addRow("Report", self.gf_report)
        form.addRow("CSV directory", self.gf_csv)
        form.addRow("Optional scaling file", self.scale_file)
        options = QHBoxLayout()
        self.gf_local = QCheckBox("Local force field")
        self.gf_symmetry = QCheckBox("Symmetry blocks")
        self.gf_symmetry.setChecked(True)
        self.gf_preview = QCheckBox("Scaling preview only")
        options.addWidget(self.gf_local)
        options.addWidget(self.gf_symmetry)
        options.addWidget(self.gf_preview)
        form.addRow("Options", options)
        layout.addLayout(form)
        self.gf_button = QPushButton("Run TRINITY harmonic")
        self.gf_button.clicked.connect(self._run_gf)
        layout.addWidget(self.gf_button)
        return tab

    def _build_vpt_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()
        self.vpt_run_dir = QLineEdit()
        self.max_quanta = QSpinBox()
        self.max_quanta.setRange(1, 20)
        self.max_quanta.setValue(4)
        self.roots = QSpinBox()
        self.roots.setRange(1, 1000)
        self.roots.setValue(20)
        self.vci_method = QComboBox()
        self.vci_method.addItems(("davidson", "dense"))
        form.addRow("Run directory", self.vpt_run_dir)
        form.addRow("Maximum quanta", self.max_quanta)
        form.addRow("Roots", self.roots)
        form.addRow("VCI method", self.vci_method)
        layout.addLayout(form)
        self.vpt_button = QPushButton("Run TRINITY VPT2/VCI")
        self.vpt_button.clicked.connect(self._run_vpt)
        layout.addWidget(self.vpt_button)
        return tab

    def refresh(self) -> None:
        self.path_label.setText(str(self.state.xyzin or "Open a SMITH/QM project first"))
        if not self.gf_report.text():
            self.gf_report.setText(str(self.state.workspace.reports / "trinity_gf.txt"))
        if not self.gf_csv.text():
            self.gf_csv.setText(str(self.state.workspace.reports / "trinity_gf_csv"))
        if not self.vpt_run_dir.text():
            self.vpt_run_dir.setText(str(self.state.workspace.root / "trinity-vpt2-vci"))
        gf_missing = [
            section
            for section in ("GIC", "CARTESIAN_HESSIAN")
            if section not in self.state.sections
        ]
        vpt_missing = [section for section in ("QFF",) if section not in self.state.sections]
        self.readiness.setText(
            f"GF/PED missing: {', '.join(gf_missing) or 'none'}    "
            f"VPT2/VCI missing: {', '.join(vpt_missing) or 'none'}"
        )
        self.gf_button.setEnabled(self.state.xyzin is not None and not gf_missing)
        self.vpt_button.setEnabled(self.state.xyzin is not None and not vpt_missing)

    def _run_gf(self) -> None:
        try:
            action = trinity_gf_action(
                self.state,
                report=self.gf_report.text(),
                csv_dir=self.gf_csv.text(),
                scale_file=self.scale_file.text() or None,
                local=self.gf_local.isChecked(),
                symmetry_blocks=self.gf_symmetry.isChecked(),
                scale_preview=self.gf_preview.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "TRINITY GF/PED", str(exc))
            return
        self.submit(action)

    def _run_vpt(self) -> None:
        try:
            action = trinity_vpt2_vci_action(
                self.state,
                run_dir=self.vpt_run_dir.text(),
                max_quanta=self.max_quanta.value(),
                roots=self.roots.value(),
                method=self.vci_method.currentText(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "TRINITY VPT2/VCI", str(exc))
            return
        self.submit(action)


class RotationalSpectroscopyWindow(BaseToolWindow):
    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        self.resize(1280, 820)
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        brand = QLabel("LOCK STUDIO")
        brand.setObjectName("lockStudioBrand")
        subtitle = QLabel(
            "Prepare  •  Simulate  •  Assign  •  Fit  •  Interpret"
        )
        subtitle.setObjectName("lockStudioSubtitle")
        root_layout.addWidget(brand)
        root_layout.addWidget(subtitle)
        workspace = QSplitter(Qt.Horizontal)
        controls = QWidget()
        layout = QVBoxLayout(controls)
        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        preview_title = QLabel("Spectrum and residuals")
        preview_title.setObjectName("lockStudioPreviewTitle")
        self.preview_image = QLabel(
            "Run a simulation or fit to display the generated plot here."
        )
        self.preview_image.setAlignment(Qt.AlignCenter)
        self.preview_image.setMinimumSize(420, 360)
        self.preview_image.setWordWrap(True)
        self.preview_path = QLabel()
        self.preview_path.setWordWrap(True)
        self.preview_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.preview_reload = QPushButton("Reload latest plot")
        self.preview_reload.clicked.connect(self._refresh_preview)
        preview_layout.addWidget(preview_title)
        preview_layout.addWidget(self.preview_image, 1)
        preview_layout.addWidget(self.preview_path)
        preview_layout.addWidget(self.preview_reload)
        workspace.addWidget(controls)
        workspace.addWidget(preview)
        workspace.setSizes((760, 500))
        root_layout.addWidget(workspace, 1)
        self.setStyleSheet(
            "QLabel#lockStudioBrand { font-size: 24px; font-weight: 700; color: #123b57; }"
            "QLabel#lockStudioSubtitle { color: #287d7a; font-size: 13px; padding-bottom: 5px; }"
            "QLabel#lockStudioPreviewTitle { font-size: 16px; font-weight: 600; color: #123b57; }"
            "QGroupBox { font-weight: 600; }"
            "QTabWidget::pane { border: 1px solid #b8c6cc; border-radius: 4px; }"
        )
        self.path_label = self.project_header(layout)
        self.readiness = QLabel()
        layout.addWidget(self.readiness)
        form = QFormLayout()
        self.report = QLineEdit()
        self.csv = QLineEdit()
        self.plot = QLineEdit()
        self.table = QLineEdit()
        self.j_min = QSpinBox()
        self.j_min.setRange(0, 999)
        self.j_max = QSpinBox()
        self.j_max.setRange(0, 999)
        self.j_max.setValue(30)
        self.fwhm = QDoubleSpinBox()
        self.fwhm.setRange(0.0, 1.0e6)
        self.fwhm.setSuffix(" MHz")
        self.vibrational = QCheckBox("Use vibin for QCENT/Coriolis when available")
        self.vibrational.setChecked(True)
        form.addRow("Analysis report", self.report)
        form.addRow("Line-list CSV", self.csv)
        form.addRow("Spectrum plot", self.plot)
        form.addRow("LaTeX table", self.table)
        form.addRow("J minimum", self.j_min)
        form.addRow("J maximum", self.j_max)
        form.addRow("Broadening FWHM", self.fwhm)
        form.addRow("Corrections", self.vibrational)
        layout.addLayout(form)
        buttons = QHBoxLayout()
        self.analysis_button = QPushButton("Compute constants from geometry")
        self.analysis_button.clicked.connect(self._analyze)
        self.spectrum_button = QPushButton("Simulate spectrum")
        self.spectrum_button.clicked.connect(self._spectrum)
        buttons.addWidget(self.analysis_button)
        buttons.addWidget(self.spectrum_button)
        layout.addLayout(buttons)
        fit_box = QGroupBox("Assigned-spectrum fit")
        fit_layout = QVBoxLayout(fit_box)
        fit_form = QFormLayout()
        self.fit_lines = QLineEdit()
        self.fit_lines.setPlaceholderText("Assigned CSV/TSV, JSON, or SPFIT .lin")
        choose_lines = QPushButton("Choose…")
        choose_lines.clicked.connect(self._choose_fit_lines)
        line_row = QHBoxLayout()
        line_row.addWidget(self.fit_lines)
        line_row.addWidget(choose_lines)
        self.fit_model = QLineEdit()
        self.fit_model.setPlaceholderText("Optional spin/hyperfine JSON")
        choose_model = QPushButton("Choose…")
        choose_model.clicked.connect(self._choose_fit_model)
        model_row = QHBoxLayout()
        model_row.addWidget(self.fit_model)
        model_row.addWidget(choose_model)
        self.fit_vary = QLineEdit("A, B, C")
        self.fit_vary.setPlaceholderText("A, B, C, DJ, EPS, aF:H, chi_aa:14N")
        self.fit_result = QLineEdit()
        self.fit_xyzin = QLineEdit()
        self.fit_catalog = QLineEdit()
        self.fit_plot = QLineEdit()
        self.fit_robust = QCheckBox("Use robust soft-L1 residuals")
        fit_form.addRow("Assigned lines", line_row)
        fit_form.addRow("Spin model", model_row)
        fit_form.addRow("Vary", self.fit_vary)
        fit_form.addRow("Fit report", self.fit_result)
        fit_form.addRow("Fitted project", self.fit_xyzin)
        fit_form.addRow("Observed/calculated table", self.fit_catalog)
        fit_form.addRow("Residual plot", self.fit_plot)
        fit_form.addRow("Outliers", self.fit_robust)
        fit_layout.addLayout(fit_form)
        self.fit_button = QPushButton("Fit spectrum with LOCK")
        self.fit_button.clicked.connect(self._fit_spectrum)
        self.fit_lines.textChanged.connect(
            lambda text: self.fit_button.setEnabled(
                self.state.xyzin is not None
                and "ROTATIONAL" in self.state.sections
                and bool(text.strip())
            )
        )
        fit_layout.addWidget(self.fit_button)
        tabs = QTabWidget()

        project_box = QWidget()
        project_layout = QVBoxLayout(project_box)
        project_source = QHBoxLayout()
        self.lock_project = QLineEdit()
        self.lock_project.setPlaceholderText("Versioned explore/refine/validate LOCK project")
        project_reload = QPushButton("Load scientific status")
        project_reload.clicked.connect(self._load_lock_project)
        project_source.addWidget(self.lock_project, 1)
        project_source.addWidget(project_reload)
        project_layout.addLayout(project_source)
        self.lock_stage_summary = QLabel(
            "Create or load a LOCK project to inspect scientific readiness."
        )
        self.lock_stage_summary.setWordWrap(True)
        project_layout.addWidget(self.lock_stage_summary)
        self.lock_stage_gates = QTableWidget(0, 3)
        self.lock_stage_gates.setHorizontalHeaderLabels(("Gate", "Status", "Meaning"))
        project_layout.addWidget(self.lock_stage_gates, 1)
        self.lock_qm_shifts = QTableWidget(0, 5)
        self.lock_qm_shifts.setHorizontalHeaderLabels(
            ("Parameter", "QM", "Fitted", "Shift / sigma", "Information source")
        )
        project_layout.addWidget(self.lock_qm_shifts, 1)
        tabs.addTab(project_box, "Scientific workflow")

        model_box = QWidget()
        model_layout = QVBoxLayout(model_box)
        self.model_capabilities = QLabel()
        self.model_capabilities.setWordWrap(True)
        model_layout.addWidget(self.model_capabilities)
        model_form = QFormLayout()
        self.model_manifest = QLineEdit()
        self.model_audit = QLineEdit()
        self.model_reference_j = QSpinBox()
        self.model_reference_j.setRange(0, 999)
        self.model_reference_j.setValue(4)
        model_form.addRow("Operator manifest", self.model_manifest)
        model_form.addRow("Compilation audit", self.model_audit)
        model_form.addRow("Audit reference J", self.model_reference_j)
        model_layout.addLayout(model_form)
        model_actions = QHBoxLayout()
        self.model_compile_button = QPushButton("Derive and compile model")
        self.model_compile_button.clicked.connect(self._compile_operator_manifest)
        self.model_reload_button = QPushButton("Reload model tree")
        self.model_reload_button.clicked.connect(self._load_operator_manifest)
        model_actions.addWidget(self.model_compile_button)
        model_actions.addWidget(self.model_reload_button)
        model_actions.addStretch(1)
        model_layout.addLayout(model_actions)
        self.model_tree = QTreeWidget()
        self.model_tree.setHeaderLabels(("Operator", "Parameter", "Value", "Unit", "Source"))
        self.model_tree.setAlternatingRowColors(True)
        model_layout.addWidget(self.model_tree, 1)
        tabs.addTab(model_box, "Model")
        tabs.addTab(fit_box, "Assign and fit")
        from .lock_assignment_panel import LockAssignmentPanel
        self.assignment_review_panel = LockAssignmentPanel(self.state, self.submit)
        assignment_scroll = QScrollArea()
        assignment_scroll.setWidgetResizable(True)
        assignment_scroll.setWidget(self.assignment_review_panel)
        tabs.addTab(assignment_scroll, "Assignment review")

        diagnostics_box = QWidget()
        diagnostics_layout = QVBoxLayout(diagnostics_box)
        diagnostics_source_row = QHBoxLayout()
        self.diagnostics_source = QLineEdit()
        self.diagnostics_source.setPlaceholderText("LOCK fit-result JSON")
        diagnostics_reload = QPushButton("Load fit diagnostics")
        diagnostics_reload.clicked.connect(self._load_fit_diagnostics)
        diagnostics_source_row.addWidget(self.diagnostics_source, 1)
        diagnostics_source_row.addWidget(diagnostics_reload)
        diagnostics_layout.addLayout(diagnostics_source_row)
        self.diagnostics_summary = QLabel(
            "Load a fit report to inspect rank, correlations, uncertainty and outliers."
        )
        self.diagnostics_summary.setWordWrap(True)
        diagnostics_layout.addWidget(self.diagnostics_summary)
        self.diagnostics_variables = QTableWidget()
        self.diagnostics_variables.setColumnCount(5)
        self.diagnostics_variables.setHorizontalHeaderLabels(
            ("Parameter", "Initial", "Fitted", "Standard error", "Active bound")
        )
        diagnostics_layout.addWidget(self.diagnostics_variables, 1)
        self.diagnostics_outliers = QTableWidget()
        self.diagnostics_outliers.setColumnCount(4)
        self.diagnostics_outliers.setHorizontalHeaderLabels(
            ("Line", "Observed / MHz", "Residual / MHz", "Standardized residual")
        )
        diagnostics_layout.addWidget(self.diagnostics_outliers, 1)
        tabs.addTab(diagnostics_box, "Diagnostics")

        lam_box = QWidget()
        lam_layout = QFormLayout(lam_box)
        self.lam_surface = QLineEdit()
        self.lam_surface.setPlaceholderText("TRINITY/LOCK surface NPZ (one to four LAMs)")
        self.lam_result = QLineEdit()
        self.lam_lines = QLineEdit()
        self.lam_jmax = QSpinBox()
        self.lam_jmax.setRange(1, 999)
        self.lam_jmax.setValue(10)
        self.lam_states = QSpinBox()
        self.lam_states.setRange(1, 9999)
        self.lam_states.setValue(18)
        self.lam_levels = QSpinBox()
        self.lam_levels.setRange(1, 99999)
        self.lam_levels.setValue(128)
        self.lam_workers = QSpinBox()
        self.lam_workers.setRange(1, 256)
        self.lam_workers.setValue(2)
        self.lam_qm_seed = QLineEdit()
        self.lam_qm_seed.setPlaceholderText("QM seed JSON with soft predicates")
        self.lam_qm_observations = QLineEdit()
        self.lam_qm_observations.setPlaceholderText("Assigned lines JSON")
        self.lam_qm_request = QLineEdit()
        self.lam_validation_fraction = QDoubleSpinBox()
        self.lam_validation_fraction.setRange(0.0, 0.95)
        self.lam_validation_fraction.setSingleStep(0.05)
        self.lam_validation_fraction.setValue(0.2)
        lam_layout.addRow("LAM surface", self.lam_surface)
        lam_layout.addRow("Levels report", self.lam_result)
        lam_layout.addRow("Transition CSV", self.lam_lines)
        lam_layout.addRow("J maximum", self.lam_jmax)
        lam_layout.addRow("Contracted LAM states", self.lam_states)
        lam_layout.addRow("Levels per J", self.lam_levels)
        lam_layout.addRow("Parallel workers", self.lam_workers)
        lam_layout.addRow("QM seed and predicates", self.lam_qm_seed)
        lam_layout.addRow("QM refinement lines", self.lam_qm_observations)
        lam_layout.addRow("Generated fit request", self.lam_qm_request)
        lam_layout.addRow("Blind validation fraction", self.lam_validation_fraction)
        self.lam_qm_button = QPushButton("Build fit from QM predicates")
        self.lam_qm_button.clicked.connect(self._run_qm_seed)
        lam_layout.addRow(self.lam_qm_button)
        self.lam_button = QPushButton("Solve LAM–rotation with LOCK")
        self.lam_button.clicked.connect(self._run_lam_rotation)
        lam_layout.addRow(self.lam_button)
        tabs.addTab(lam_box, "LAM / internal rotors")

        prediction_box = QWidget()
        prediction_layout = QFormLayout(prediction_box)
        self.predict_fit = QLineEdit()
        self.predict_fit.setPlaceholderText("LOCK fit-result JSON")
        self.predict_result = QLineEdit()
        self.predict_lines = QLineEdit()
        self.predict_dipole = QLineEdit("1.0, 0.0, 0.0")
        self.predict_temperature = QDoubleSpinBox()
        self.predict_temperature.setRange(0.001, 10000.0)
        self.predict_temperature.setValue(300.0)
        self.predict_temperature.setSuffix(" K")
        self.predict_nmax = QSpinBox()
        self.predict_nmax.setRange(0, 999)
        self.predict_nmax.setValue(10)
        prediction_layout.addRow("Fit report", self.predict_fit)
        prediction_layout.addRow("Prediction report", self.predict_result)
        prediction_layout.addRow("Line-list CSV", self.predict_lines)
        prediction_layout.addRow("Dipole a,b,c / D", self.predict_dipole)
        prediction_layout.addRow("Temperature", self.predict_temperature)
        prediction_layout.addRow("N maximum", self.predict_nmax)
        self.predict_button = QPushButton("Build predictive catalog")
        self.predict_button.clicked.connect(self._run_prediction)
        prediction_layout.addRow(self.predict_button)
        tabs.addTab(prediction_box, "Catalog and intensities")

        advanced_box = QWidget()
        advanced_layout = QFormLayout(advanced_box)
        self.advanced_model = QLineEdit()
        self.advanced_model.setPlaceholderText("Spin, field, or rovibronic model JSON")
        self.advanced_request = QLineEdit()
        self.advanced_request.setPlaceholderText("Effective-fit request JSON")
        self.advanced_result = QLineEdit()
        self.advanced_lines = QLineEdit()
        self.advanced_fitted_model = QLineEdit()
        self.advanced_electric = QDoubleSpinBox()
        self.advanced_electric.setRange(-1.0e9, 1.0e9)
        self.advanced_electric.setSuffix(" V/cm")
        self.advanced_magnetic = QDoubleSpinBox()
        self.advanced_magnetic.setRange(-1.0e4, 1.0e4)
        self.advanced_magnetic.setDecimals(6)
        self.advanced_magnetic.setSuffix(" T")
        advanced_layout.addRow("Model", self.advanced_model)
        advanced_layout.addRow("Fit request", self.advanced_request)
        advanced_layout.addRow("Result", self.advanced_result)
        advanced_layout.addRow("Line-list CSV", self.advanced_lines)
        advanced_layout.addRow("Fitted model", self.advanced_fitted_model)
        advanced_layout.addRow("Electric field", self.advanced_electric)
        advanced_layout.addRow("Magnetic field", self.advanced_magnetic)
        advanced_buttons = QHBoxLayout()
        self.fields_button = QPushButton("Stark/Zeeman")
        self.fields_button.clicked.connect(self._run_fields)
        self.rovibronic_button = QPushButton("Rovibronic")
        self.rovibronic_button.clicked.connect(self._run_rovibronic)
        self.effective_fit_button = QPushButton("Fit effective model")
        self.effective_fit_button.clicked.connect(self._run_effective_fit)
        advanced_buttons.addWidget(self.fields_button)
        advanced_buttons.addWidget(self.rovibronic_button)
        advanced_buttons.addWidget(self.effective_fit_button)
        advanced_layout.addRow(advanced_buttons)
        tabs.addTab(advanced_box, "Spin / fields / rovibronic")

        morpheus_box = QWidget()
        morpheus_layout = QVBoxLayout(morpheus_box)
        morpheus_note = QLabel(
            "Collect independent LOCK fits for the parent and substituted isotopologues. "
            "The handoff propagates A/B/C uncertainties and preserves their full covariance."
        )
        morpheus_note.setWordWrap(True)
        morpheus_layout.addWidget(morpheus_note)
        self.morpheus_table = QTableWidget(0, 10)
        self.morpheus_table.setHorizontalHeaderLabels((
            "Label", "LOCK fit result", "Substitutions JSON",
            "ΔA vib / MHz", "ΔB vib / MHz", "ΔC vib / MHz", "Correction source",
            "σA override", "σB override", "σC override",
        ))
        self.morpheus_table.setSelectionBehavior(QTableWidget.SelectRows)
        morpheus_layout.addWidget(self.morpheus_table, 1)
        morpheus_buttons = QHBoxLayout()
        add_isotopologue = QPushButton("Add LOCK fit…")
        add_isotopologue.clicked.connect(self._add_morpheus_fit)
        remove_isotopologue = QPushButton("Remove selected")
        remove_isotopologue.clicked.connect(self._remove_morpheus_fits)
        morpheus_buttons.addWidget(add_isotopologue)
        morpheus_buttons.addWidget(remove_isotopologue)
        morpheus_buttons.addStretch(1)
        morpheus_layout.addLayout(morpheus_buttons)
        morpheus_form = QFormLayout()
        self.morpheus_request = QLineEdit()
        self.morpheus_observations = QLineEdit()
        morpheus_form.addRow("Handoff request", self.morpheus_request)
        morpheus_form.addRow("MORPHEUS observations", self.morpheus_observations)
        morpheus_layout.addLayout(morpheus_form)
        self.morpheus_build_button = QPushButton("Build MORPHEUS dataset")
        self.morpheus_build_button.clicked.connect(self._build_morpheus_handoff)
        self.morpheus_open_button = QPushButton("Open MORPHEUS")
        self.morpheus_open_button.clicked.connect(self._open_morpheus)
        morpheus_final_buttons = QHBoxLayout()
        morpheus_final_buttons.addWidget(self.morpheus_build_button)
        morpheus_final_buttons.addWidget(self.morpheus_open_button)
        morpheus_layout.addLayout(morpheus_final_buttons)
        tabs.addTab(morpheus_box, "MORPHEUS")
        layout.addWidget(tabs)
        layout.addStretch(1)
        self.refresh()

    def refresh(self) -> None:
        self.path_label.setText(str(self.state.xyzin or "Open a MATRIX project first"))
        reports = self.state.workspace.reports
        self.assignment_review_panel.state = self.state
        if not self.report.text():
            self.report.setText(str(reports / "rotational.report"))
        if not self.csv.text():
            self.csv.setText(str(reports / "rotational_spectrum.csv"))
        if not self.plot.text():
            self.plot.setText(str(reports / "rotational_spectrum.svg"))
        if not self.table.text():
            self.table.setText(str(reports / "rotational_spectrum.tex"))
        if not self.fit_result.text():
            self.fit_result.setText(str(reports / "lock_fit.json"))
        if not self.fit_xyzin.text():
            self.fit_xyzin.setText(str(self.state.workspace.root / "lock-fitted.xyzin"))
        if not self.fit_catalog.text():
            self.fit_catalog.setText(str(reports / "lock_fit_catalog.csv"))
        if not self.fit_plot.text():
            self.fit_plot.setText(str(reports / "lock_fit_residuals.svg"))
        if not self.diagnostics_source.text():
            self.diagnostics_source.setText(self.fit_result.text())
        if not self.model_manifest.text():
            self.model_manifest.setText(str(reports / "lock_operator_manifest.json"))
        if not self.model_audit.text():
            self.model_audit.setText(str(reports / "lock_operator_manifest_audit.json"))
        if not self.lock_project.text():
            self.lock_project.setText(str(reports / "lock_project.json"))
        if not self.predict_result.text():
            self.predict_result.setText(str(reports / "lock_prediction.json"))
        if not self.predict_lines.text():
            self.predict_lines.setText(str(reports / "lock_prediction.csv"))
        if not self.lam_result.text():
            self.lam_result.setText(str(reports / "lock_lam_levels.json"))
        if not self.lam_lines.text():
            self.lam_lines.setText(str(reports / "lock_lam_lines.csv"))
        if not self.lam_qm_request.text():
            self.lam_qm_request.setText(str(reports / "lock_qm_fit_request.json"))
        if not self.advanced_result.text():
            self.advanced_result.setText(str(reports / "lock_advanced.json"))
        if not self.advanced_lines.text():
            self.advanced_lines.setText(str(reports / "lock_advanced_lines.csv"))
        if not self.advanced_fitted_model.text():
            self.advanced_fitted_model.setText(str(reports / "lock_fitted_model.json"))
        if not self.morpheus_request.text():
            self.morpheus_request.setText(str(reports / "lock_morpheus_handoff_request.json"))
        if not self.morpheus_observations.text():
            self.morpheus_observations.setText(str(reports / "morpheus_observations.json"))
        has_basic = "BASIC" in self.state.sections
        has_rot = "ROTATIONAL" in self.state.sections
        self.readiness.setText(
            f"Geometry/BASIC: {'ready' if has_basic else 'missing'}    "
            f"Rotational constants: {'ready' if has_rot else 'compute first'}"
        )
        self.analysis_button.setEnabled(self.state.xyzin is not None and has_basic)
        self.spectrum_button.setEnabled(self.state.xyzin is not None and has_rot)
        self.fit_button.setEnabled(
            self.state.xyzin is not None and has_rot and bool(self.fit_lines.text().strip())
        )
        self.fields_button.setEnabled(self.state.xyzin is not None and has_rot)
        self.model_compile_button.setEnabled(self.state.xyzin is not None and has_rot)
        capabilities = [
            f"rigid rotation: {'ready' if has_rot else 'missing #ROTATIONAL'}",
            "Watson distortion: inferred from declared constants",
            f"LAM/DVR: {'available' if 'DVR' in self.state.sections else 'attach a LOCK surface'}",
            f"spin/hyperfine: {'available' if 'SPIN_HYPERFINE' in self.state.sections else 'optional model'}",
            "fields and rovibronic terms: optional model artifacts",
        ]
        self.model_capabilities.setText("  •  ".join(capabilities))
        self._load_operator_manifest()
        self._load_lock_project()
        self._refresh_preview()

    def _load_lock_project(self) -> None:
        self.lock_stage_gates.setRowCount(0)
        self.lock_qm_shifts.setRowCount(0)
        path = Path(self.lock_project.text()).expanduser()
        if not path.is_file():
            self.lock_stage_summary.setText(
                "No staged project yet. Start with exploration; refinement will reuse "
                "the same states, assignments and parameter identities."
            )
            return
        try:
            from matrix_rovib import build_lock_studio_dashboard, read_staged_project

            project = read_staged_project(path)
            artifacts = project.get("stages", [])[-1].get("artifacts", {}) \
                if project.get("stages") else {}

            def load_artifact(name):
                value = artifacts.get(name)
                if not value:
                    return None
                artifact_path = Path(str(value)).expanduser()
                if not artifact_path.is_absolute():
                    artifact_path = path.parent / artifact_path
                return json.loads(artifact_path.read_text(encoding="utf-8")) \
                    if artifact_path.is_file() else None

            dashboard = build_lock_studio_dashboard(
                project,
                qm_parameter_graph=load_artifact("qm_parameter_graph"),
                model_selection=load_artifact("model_selection"),
                resource_plan=load_artifact("resource_plan"),
                surface_qualification=load_artifact("surface_qualification"),
            )
        except (OSError, ValueError, ImportError, json.JSONDecodeError) as exc:
            self.lock_stage_summary.setText(f"Cannot load LOCK scientific project: {exc}")
            return
        promotion = dashboard.get("promotion") or {}
        self.lock_stage_summary.setText(
            f"Stage: {dashboard['stage']} — {dashboard['stage_description']}\n"
            f"Selected model: {dashboard['model'].get('selected') or 'not selected'}; "
            f"ready for next stage: {'yes' if dashboard['ready_for_next_stage'] else 'no'}"
        )
        checks = promotion.get("checks", {})
        self.lock_stage_gates.setRowCount(len(checks))
        for row, (name, passed) in enumerate(checks.items()):
            values = (name, "passed" if passed else "blocking", name.replace("_", " "))
            for column, value in enumerate(values):
                self.lock_stage_gates.setItem(row, column, QTableWidgetItem(str(value)))
        parameters = dashboard.get("parameters", [])
        self.lock_qm_shifts.setRowCount(len(parameters))
        for row, item in enumerate(parameters):
            values = (
                item.get("path", ""), item.get("qm_value", ""),
                item.get("fitted_value", ""), item.get("shift_over_qm_sigma", ""),
                item.get("information_source", ""),
            )
            for column, value in enumerate(values):
                self.lock_qm_shifts.setItem(row, column, QTableWidgetItem(str(value)))
        self.lock_stage_gates.resizeColumnsToContents()
        self.lock_qm_shifts.resizeColumnsToContents()

    def _compile_operator_manifest(self) -> None:
        try:
            action = lock_operator_manifest_action(
                self.state,
                manifest=self.model_manifest.text(),
                audit=self.model_audit.text(),
                reference_j=self.model_reference_j.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LOCK operator model", str(exc))
            return
        self.submit(action)

    def _open_morpheus(self) -> None:
        if self.open_tool_action is None:
            QMessageBox.information(
                self, "LOCK to MORPHEUS", "Open MORPHEUS from the MATRIX tool list."
            )
            return
        self.open_tool_action("morpheus")

    def _load_operator_manifest(self) -> None:
        self.model_tree.clear()
        path = Path(self.model_manifest.text()).expanduser()
        if not path.is_file():
            self.model_tree.addTopLevelItem(
                QTreeWidgetItem(("No compiled manifest yet", "", "", "", ""))
            )
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.model_tree.addTopLevelItem(
                QTreeWidgetItem((f"Cannot read manifest: {exc}", "", "", "", ""))
            )
            return
        parameters = {
            str(item.get("name", "")): item
            for item in payload.get("parameters", [])
            if isinstance(item, dict)
        }
        families: dict[str, QTreeWidgetItem] = {}
        for term in payload.get("terms", []):
            if not isinstance(term, dict):
                continue
            label = str(term.get("label", ""))
            family = "Rigid rotation"
            for token in ("quartic", "sextic", "octic"):
                if token in label.casefold():
                    family = f"Watson {token}"
                    break
            parent = families.get(family)
            if parent is None:
                parent = QTreeWidgetItem((family, "", "", "", ""))
                families[family] = parent
                self.model_tree.addTopLevelItem(parent)
            name = str(term.get("parameter", ""))
            parameter = parameters.get(name, {})
            parent.addChild(QTreeWidgetItem((
                label,
                name,
                str(parameter.get("value", "")),
                str(parameter.get("unit", "")),
                str(parameter.get("source", "")),
            )))
        self.model_tree.expandAll()
        for column in range(self.model_tree.columnCount()):
            self.model_tree.resizeColumnToContents(column)

    def _load_fit_diagnostics(self) -> None:
        path = Path(self.diagnostics_source.text()).expanduser()
        self.diagnostics_variables.setRowCount(0)
        self.diagnostics_outliers.setRowCount(0)
        if not path.is_file():
            self.diagnostics_summary.setText(f"Fit report not found: {path}")
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.diagnostics_summary.setText(f"Cannot read fit diagnostics: {exc}")
            return
        identification = payload.get("identifiability", {})
        metrics = payload.get("metrics", {})
        rank = identification.get("augmented", identification.get("rank", {}))
        if isinstance(rank, dict):
            rank_text = f"{rank.get('rank', '?')}/{rank.get('column_count', '?')}"
        else:
            rank_text = str(rank or "?")
        correlations = identification.get("high_correlations", [])
        selection = payload.get("automatic_model_selection", {})
        selected_model = (
            selection.get("selected", "unavailable")
            if isinstance(selection, dict) else "unavailable"
        )
        uncertainty = payload.get("uncertainty_analysis", {})
        experimental_uncertainty = (
            uncertainty.get("experimental_only", {})
            if isinstance(uncertainty, dict) else {}
        )
        uncertainty_rank = (
            experimental_uncertainty.get("rank", "?")
            if isinstance(experimental_uncertainty, dict) else "?"
        )
        self.diagnostics_summary.setText(
            f"Status: {payload.get('status', 'unknown')}    "
            f"RMS: {metrics.get('rms_residual_MHz', metrics.get('training_rms_residual_MHz', '?'))} MHz    "
            f"Rank: {rank_text}    High correlations: {len(correlations)}\n"
            f"Automatic hierarchy: {selected_model}    "
            f"Experimental uncertainty rank: {uncertainty_rank}"
        )
        variables = [item for item in payload.get("variables", []) if isinstance(item, dict)]
        self.diagnostics_variables.setRowCount(len(variables))
        for row, item in enumerate(variables):
            values = (
                item.get("name", ""), item.get("initial", ""), item.get("value", ""),
                item.get("standard_error", ""), item.get("active_bound", ""),
            )
            for column, value in enumerate(values):
                self.diagnostics_variables.setItem(row, column, QTableWidgetItem(str(value)))
        comparisons = [
            item for item in payload.get("comparisons", [])
            if isinstance(item, dict) and (
                item.get("outlier") or abs(float(item.get("standardized_residual", 0.0))) >= 3.0
            )
        ]
        self.diagnostics_outliers.setRowCount(len(comparisons))
        for row, item in enumerate(comparisons):
            values = (
                item.get("label", ""), item.get("observed_MHz", ""),
                item.get("calculated_minus_observed_MHz", ""),
                item.get("standardized_residual", ""),
            )
            for column, value in enumerate(values):
                self.diagnostics_outliers.setItem(row, column, QTableWidgetItem(str(value)))
        self.diagnostics_variables.resizeColumnsToContents()
        self.diagnostics_outliers.resizeColumnsToContents()

    def _refresh_preview(self) -> None:
        candidates = (
            Path(self.fit_plot.text()).expanduser(),
            Path(self.plot.text()).expanduser(),
        )
        selected = next((path for path in candidates if path.is_file()), None)
        if selected is None:
            self.preview_image.setPixmap(QPixmap())
            self.preview_image.setText(
                "Run a simulation or fit to display the generated plot here."
            )
            self.preview_path.clear()
            return
        pixmap = QPixmap(str(selected))
        if pixmap.isNull():
            self.preview_image.setPixmap(QPixmap())
            self.preview_image.setText(
                "The result exists but Qt cannot preview this graphics format."
            )
        else:
            self.preview_image.setText("")
            self.preview_image.setPixmap(
                pixmap.scaled(520, 560, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        self.preview_path.setText(str(selected))

    def _analyze(self) -> None:
        try:
            action = rotational_analysis_action(
                self.state,
                report=self.report.text(),
                vibrational_analysis=self.vibrational.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Rotational analysis", str(exc))
            return
        self.submit(action)

    def _spectrum(self) -> None:
        try:
            action = rotational_spectrum_action(
                self.state,
                csv=self.csv.text(),
                plot=self.plot.text(),
                table=self.table.text(),
                j_min=self.j_min.value(),
                j_max=self.j_max.value(),
                fwhm_mhz=self.fwhm.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Rotational spectrum", str(exc))
            return
        self.submit(action)

    def _choose_fit_lines(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose assigned spectrum",
            str(self.state.workspace.root),
            "Assigned spectra (*.csv *.tsv *.json *.lin);;All files (*)",
        )
        if path:
            self.fit_lines.setText(path)
            self.refresh()

    def _choose_fit_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose LOCK spin model",
            str(self.state.workspace.root),
            "LOCK spin models (*.json);;All files (*)",
        )
        if path:
            self.fit_model.setText(path)

    def _fit_spectrum(self) -> None:
        try:
            action = lock_spectral_fit_action(
                self.state,
                lines=self.fit_lines.text(),
                vary=self.fit_vary.text(),
                result=self.fit_result.text(),
                fitted_xyzin=self.fit_xyzin.text(),
                catalog=self.fit_catalog.text(),
                plot=self.fit_plot.text(),
                model=self.fit_model.text() or None,
                robust=self.fit_robust.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LOCK spectral fit", str(exc))
            return
        self.submit(action)

    @staticmethod
    def _dipole_components(text: str) -> tuple[float, float, float]:
        values = tuple(float(item.strip()) for item in text.replace(";", ",").split(","))
        if len(values) != 3:
            raise ValueError("enter three comma-separated dipole components")
        return values  # type: ignore[return-value]

    def _run_prediction(self) -> None:
        try:
            action = lock_predict_action(
                self.state, fit_result=self.predict_fit.text(),
                result=self.predict_result.text(), lines=self.predict_lines.text(),
                dipole_debye=self._dipole_components(self.predict_dipole.text()),
                temperature_k=self.predict_temperature.value(), n_max=self.predict_nmax.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LOCK prediction", str(exc))
            return
        self.submit(action)

    def _run_lam_rotation(self) -> None:
        try:
            action = lock_lam_rotation_action(
                self.state,
                surface=self.lam_surface.text(),
                result=self.lam_result.text(),
                lines=self.lam_lines.text(),
                j_max=self.lam_jmax.value(),
                lam_states=self.lam_states.value(),
                levels_per_j=self.lam_levels.value(),
                workers=self.lam_workers.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LOCK LAM–rotation", str(exc))
            return
        self.submit(action)

    def _run_qm_seed(self) -> None:
        try:
            action = lock_qm_seed_action(
                self.state, seed=self.lam_qm_seed.text(),
                observations=self.lam_qm_observations.text(),
                request=self.lam_qm_request.text(), lam_states=self.lam_states.value(),
                validation_fraction=self.lam_validation_fraction.value(),
                workers=self.lam_workers.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LOCK QM predicates", str(exc))
            return
        self.submit(action)

    def _run_fields(self) -> None:
        try:
            action = lock_fields_action(
                self.state, model=self.advanced_model.text() or None,
                result=self.advanced_result.text(), lines=self.advanced_lines.text(),
                dipole_debye=self._dipole_components(self.predict_dipole.text()),
                electric_field_v_cm=self.advanced_electric.value(),
                magnetic_field_t=self.advanced_magnetic.value(),
                temperature_k=self.predict_temperature.value(), n_max=self.predict_nmax.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LOCK fields", str(exc))
            return
        self.submit(action)

    def _run_rovibronic(self) -> None:
        try:
            action = lock_rovibronic_action(
                self.state, model=self.advanced_model.text(),
                result=self.advanced_result.text(), lines=self.advanced_lines.text(),
                j_max=float(self.predict_nmax.value()),
                temperature_k=self.predict_temperature.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LOCK rovibronic", str(exc))
            return
        self.submit(action)

    def _run_effective_fit(self) -> None:
        try:
            action = lock_effective_fit_action(
                self.state, model=self.advanced_model.text(),
                fit_request=self.advanced_request.text(), result=self.advanced_result.text(),
                fitted_model=self.advanced_fitted_model.text(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LOCK effective fit", str(exc))
            return
        self.submit(action)

    def _add_morpheus_fit(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Choose native LOCK fit results",
            str(self.state.workspace.reports),
            "LOCK fit results (*.json);;All files (*)",
        )
        for raw_path in paths:
            path = Path(raw_path)
            row = self.morpheus_table.rowCount()
            self.morpheus_table.insertRow(row)
            values = (
                path.stem, str(path), "{}", "0", "0", "0", "explicit zero",
                "", "", "",
            )
            for column, value in enumerate(values):
                self.morpheus_table.setItem(row, column, QTableWidgetItem(value))
        self.morpheus_table.resizeColumnsToContents()

    def _remove_morpheus_fits(self) -> None:
        rows = sorted({item.row() for item in self.morpheus_table.selectedItems()}, reverse=True)
        for row in rows:
            self.morpheus_table.removeRow(row)

    def _build_morpheus_handoff(self) -> None:
        try:
            isotopologues = []
            labels: set[str] = set()
            for row in range(self.morpheus_table.rowCount()):
                cells = [
                    self.morpheus_table.item(row, column)
                    for column in range(self.morpheus_table.columnCount())
                ]
                values = ["" if cell is None else cell.text().strip() for cell in cells]
                label, fit_result, substitutions = values[:3]
                if not label or label in labels:
                    raise ValueError("isotopologue labels must be nonempty and unique")
                labels.add(label)
                parsed_substitutions = json.loads(substitutions or "{}")
                correction = {
                    "delta_A_MHz": float(values[3]),
                    "delta_B_MHz": float(values[4]),
                    "delta_C_MHz": float(values[5]),
                    "source": values[6] or "explicit zero",
                    "convention": "subtract",
                }
                isotopologues.append({
                    "label": label,
                    "fit_result": fit_result,
                    "substitutions": parsed_substitutions,
                    "vibrational_correction": correction,
                })
                sigma_values = values[7:10]
                if any(sigma_values):
                    if not all(sigma_values):
                        raise ValueError(
                            f"{label}: provide all three sigma overrides or leave all blank"
                        )
                    isotopologues[-1]["sigma_MHz"] = {
                        f"{axis}_MHz": float(value)
                        for axis, value in zip("ABC", sigma_values, strict=True)
                    }
            if not isotopologues:
                raise ValueError("add at least one LOCK isotopologue fit")
            request_path = atomic_json_write(
                self.morpheus_request.text(),
                {
                    "schema": "matrix.lock.morpheus_handoff_request.v1",
                    "isotopologues": isotopologues,
                },
            )
            action = lock_morpheus_handoff_action(
                self.state,
                request=request_path,
                observations=self.morpheus_observations.text(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "LOCK to MORPHEUS", str(exc))
            return
        self.submit(action)


class VibrationalSpectroscopyWindow(BaseToolWindow):
    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        self.readiness = QLabel()
        layout.addWidget(self.readiness)
        form = QFormLayout()
        self.observable = QComboBox()
        self.observable.addItems(("IR", "RAMAN", "VCD", "ROA"))
        self.source = QComboBox()
        self.source.addItems(("harmonic", "anharmonic"))
        self.csv = QLineEdit()
        self.plot = QLineEdit()
        self.fwhm = QDoubleSpinBox()
        self.fwhm.setRange(0.001, 1000.0)
        self.fwhm.setValue(10.0)
        self.fwhm.setSuffix(" cm⁻¹")
        form.addRow("Observable", self.observable)
        form.addRow("Frequency source", self.source)
        form.addRow("Spectrum CSV", self.csv)
        form.addRow("Spectrum plot", self.plot)
        form.addRow("Broadening FWHM", self.fwhm)
        layout.addLayout(form)
        self.run_button = QPushButton("Build vibrational spectrum")
        self.run_button.clicked.connect(self._run)
        layout.addWidget(self.run_button)
        layout.addStretch(1)
        self.refresh()

    def refresh(self) -> None:
        self.path_label.setText(str(self.state.xyzin or "Open a MATRIX project first"))
        reports = self.state.workspace.reports
        if not self.csv.text():
            self.csv.setText(str(reports / "vibrational_spectrum.csv"))
        if not self.plot.text():
            self.plot.setText(str(reports / "vibrational_spectrum.svg"))
        ready = "VIBRATIONAL" in self.state.sections
        self.readiness.setText(f"Vibrational data: {'ready' if ready else 'missing'}")
        self.run_button.setEnabled(self.state.xyzin is not None and ready)

    def _run(self) -> None:
        try:
            action = vibrational_spectrum_action(
                self.state,
                csv=self.csv.text(),
                plot=self.plot.text(),
                observable=self.observable.currentText(),
                source=self.source.currentText(),
                fwhm_cm1=self.fwhm.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Vibrational spectrum", str(exc))
            return
        self.submit(action)


class BaneWindow(BaseToolWindow):
    """Prepared-request front end to the three existing kinetic owners."""

    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        form = QFormLayout()
        self.branch = QComboBox()
        for label, key in (("A — Activated reactions", "A"),
                           ("B — Barrierless capture", "B"),
                           ("N — Reaction networks", "N")):
            self.branch.addItem(label, key)
        self.request_path = QLineEdit()
        self.output_path = QLineEdit()
        form.addRow("Kinetic model", self.branch)
        form.addRow("Input request", self.request_path)
        form.addRow("Output result", self.output_path)
        layout.addLayout(form)
        buttons = QHBoxLayout()
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse)
        execute = QPushButton("Run BANE")
        execute.clicked.connect(self._run)
        buttons.addWidget(browse)
        buttons.addWidget(execute)
        layout.addLayout(buttons)
        layout.addStretch(1)
        self.refresh()

    def refresh(self) -> None:
        self.path_label.setText(str(self.state.xyzin or "Open a MATRIX project first"))
        if not self.output_path.text():
            self.output_path.setText(str(self.state.workspace.reports / "bane-result.json"))

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "BANE input", "", "Molecular requests (*.json *.xyzin);;All files (*)")
        if path:
            self.request_path.setText(path)

    def _run(self) -> None:
        from .actions import bane_action
        try:
            action = bane_action(self.state, branch=self.branch.currentData(),
                request=self.request_path.text(), output=self.output_path.text())
        except Exception as exc:
            QMessageBox.critical(self, "BANE", str(exc))
            return
        self.submit(action)


class ThermochemistryStateCountingWindow(BaseToolWindow):
    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        self.readiness = QLabel()
        layout.addWidget(self.readiness)
        form = QFormLayout()
        self.thermo_report = QLineEdit()
        self.vib_dos = QLineEdit()
        self.rovib_dos = QLineEdit()
        self.rot_dos = QLineEdit()
        self.q_out = QLineEdit()
        self.number_out = QLineEdit()
        self.vmax = QSpinBox()
        self.vmax.setRange(1, 100)
        self.vmax.setValue(6)
        self.emax = QDoubleSpinBox()
        self.emax.setRange(1.0, 1.0e7)
        self.emax.setValue(8000.0)
        self.emax.setSuffix(" cm⁻¹")
        self.bin_width = QDoubleSpinBox()
        self.bin_width.setRange(0.001, 1.0e5)
        self.bin_width.setValue(50.0)
        self.bin_width.setSuffix(" cm⁻¹")
        self.ts_xyzin = QLineEdit()
        self.ts_dos = QLineEdit()
        self.barrier = QDoubleSpinBox()
        self.barrier.setRange(0.0, 1.0e7)
        self.barrier.setSuffix(" cm⁻¹ (E₀)")
        self.path_degeneracy = QDoubleSpinBox()
        self.path_degeneracy.setRange(0.001, 1.0e6)
        self.path_degeneracy.setValue(1.0)
        self.tunneling = QComboBox()
        self.tunneling.addItems(("none", "wigner"))
        self.imaginary_frequency = QDoubleSpinBox()
        self.imaginary_frequency.setRange(0.0, 1.0e5)
        self.imaginary_frequency.setSuffix(" cm⁻¹")
        self.rrkm_out = QLineEdit()
        self.kinetics_manifest = QLineEdit()
        self.kinetics_report = QLineEdit()
        form.addRow("Thermochemistry report", self.thermo_report)
        form.addRow("Vibrational DOS", self.vib_dos)
        form.addRow("Rovibrational DOS", self.rovib_dos)
        form.addRow("Rotational DOS", self.rot_dos)
        form.addRow("Partition functions", self.q_out)
        form.addRow("Cumulative N(E)", self.number_out)
        form.addRow("Maximum quanta/mode", self.vmax)
        form.addRow("Maximum energy", self.emax)
        form.addRow("Energy bin", self.bin_width)
        form.addRow("Transition-state xyzin", self.ts_xyzin)
        form.addRow("Transition-state DOS", self.ts_dos)
        form.addRow("Forward barrier", self.barrier)
        form.addRow("Reaction-path degeneracy", self.path_degeneracy)
        form.addRow("Canonical tunneling", self.tunneling)
        form.addRow("Imaginary frequency", self.imaginary_frequency)
        form.addRow("RRKM table", self.rrkm_out)
        form.addRow("Kinetics network manifest", self.kinetics_manifest)
        form.addRow("Kinetics report", self.kinetics_report)
        layout.addLayout(form)
        buttons = QHBoxLayout()
        self.thermo_button = QPushButton("Thermochemistry")
        self.thermo_button.clicked.connect(self._thermo)
        self.vib_button = QPushButton("Vibrational DOS / N(E)")
        self.vib_button.clicked.connect(self._vib)
        self.rovib_button = QPushButton("Rovibrational DOS / N(E)")
        self.rovib_button.clicked.connect(self._rovib)
        self.kinetics_button = QPushButton("Single-reaction TST / RRKM")
        self.kinetics_button.clicked.connect(self._kinetics)
        buttons.addWidget(self.thermo_button)
        buttons.addWidget(self.vib_button)
        buttons.addWidget(self.rovib_button)
        buttons.addWidget(self.kinetics_button)
        layout.addLayout(buttons)
        layout.addStretch(1)
        self.refresh()

    def refresh(self) -> None:
        self.path_label.setText(str(self.state.xyzin or "Open a MATRIX project first"))
        reports = self.state.workspace.reports
        defaults = (
            (self.thermo_report, "thermo.report"),
            (self.vib_dos, "dos_vib.dat"),
            (self.rovib_dos, "dos_rovib.dat"),
            (self.rot_dos, "dos_rot.dat"),
            (self.q_out, "rovib_qt.dat"),
            (self.number_out, "n_rovib.dat"),
            (self.rrkm_out, "R1.rrkm.csv"),
            (self.kinetics_manifest, "network-1.kinetics.json"),
            (self.kinetics_report, "R1.kinetics.report"),
        )
        for field, name in defaults:
            if not field.text():
                field.setText(str(reports / name))
        has_basic = "BASIC" in self.state.sections
        has_vib = "VIBRATIONAL" in self.state.sections
        has_rot = "ROTATIONAL" in self.state.sections
        self.readiness.setText(
            f"BASIC: {'ready' if has_basic else 'missing'}    "
            f"VIBRATIONAL: {'ready' if has_vib else 'missing'}    "
            f"ROTATIONAL: {'ready' if has_rot else 'missing'}"
        )
        self.thermo_button.setEnabled(self.state.xyzin is not None and has_basic)
        self.vib_button.setEnabled(self.state.xyzin is not None and has_vib)
        self.rovib_button.setEnabled(self.state.xyzin is not None and has_vib and has_rot)
        self.kinetics_button.setEnabled(self.state.xyzin is not None and has_vib)

    def _thermo(self) -> None:
        try:
            action = thermochemistry_action(self.state, report=self.thermo_report.text())
        except Exception as exc:
            QMessageBox.critical(self, "Thermochemistry", str(exc))
            return
        self.submit(action)

    def _vib(self) -> None:
        try:
            action = vibrational_dos_action(
                self.state,
                out=self.vib_dos.text(),
                q_out=self.q_out.text(),
                number_out=self.number_out.text(),
                vmax=self.vmax.value(),
                emax_cm1=self.emax.value(),
                bin_cm1=self.bin_width.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Vibrational state counting", str(exc))
            return
        self.submit(action)

    def _rovib(self) -> None:
        try:
            action = rovibrational_dos_action(
                self.state,
                out=self.rovib_dos.text(),
                rot_out=self.rot_dos.text(),
                q_out=self.q_out.text(),
                number_out=self.number_out.text(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Rovibrational state counting", str(exc))
            return
        self.submit(action)

    def _kinetics(self) -> None:
        try:
            action = single_reaction_kinetics_action(
                self.state,
                transition_state_xyzin=self.ts_xyzin.text(),
                reactant_dos=self.rovib_dos.text(),
                transition_state_dos=self.ts_dos.text(),
                barrier_cm1=self.barrier.value(),
                rrkm_out=self.rrkm_out.text(),
                manifest=self.kinetics_manifest.text(),
                report=self.kinetics_report.text(),
                path_degeneracy=self.path_degeneracy.value(),
                tunneling=self.tunneling.currentText(),
                imaginary_frequency_cm1=(
                    self.imaginary_frequency.value()
                    if self.imaginary_frequency.value() > 0.0
                    else None
                ),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Single-reaction TST/RRKM", str(exc))
            return
        self.submit(action)


class ApocWindow(BaseToolWindow):
    """GUI for backend-independent electronic observables and population contracts."""

    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        note = QLabel(
            "APOC auto-detects Gaussian/GDV, FCHK, ORCA, Molden and structured PySCF "
            "sources, then writes CM5 charges and Mayer bond orders to the shared contract."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        source_row = QHBoxLayout()
        self.source = QLineEdit()
        source_button = QPushButton("Browse")
        source_button.clicked.connect(self._browse_source)
        source_row.addWidget(self.source)
        source_row.addWidget(source_button)
        form.addRow("QM source", source_row)
        self.source_format = QComboBox()
        self.source_format.addItems(
            ("auto", "gaussian", "gaussian-fchk", "orca", "molden", "pyscf-output")
        )
        form.addRow("Format", self.source_format)
        output_row = QHBoxLayout()
        self.output = QLineEdit()
        output_button = QPushButton("Save report…")
        output_button.clicked.connect(self._browse_output)
        output_row.addWidget(self.output)
        output_row.addWidget(output_button)
        form.addRow("JSON report", output_row)
        settings = QHBoxLayout()
        self.grid_level = QSpinBox()
        self.grid_level.setRange(1, 9)
        self.grid_level.setValue(4)
        self.charge = QSpinBox()
        self.charge.setRange(-20, 20)
        settings.addWidget(QLabel("Grid level"))
        settings.addWidget(self.grid_level)
        settings.addWidget(QLabel("Charge"))
        settings.addWidget(self.charge)
        settings.addStretch(1)
        form.addRow("Analysis", settings)
        layout.addLayout(form)
        run = QPushButton("Analyze and attach APOC contract")
        run.clicked.connect(self._run)
        layout.addWidget(run)
        self.apoc_dashboard = ArtifactDashboard(
            "APOC JSON analysis",
            apoc_dashboard,
        )
        layout.addWidget(self.apoc_dashboard, stretch=1)
        self.refresh()

    def refresh(self, *_args) -> None:
        self.path_label.setText(str(self.state.xyzin or "No xyzin open; report-only mode"))
        if not self.output.text().strip():
            self.output.setText(str(self.state.workspace.reports / "apoc-analysis.json"))
        self.apoc_dashboard.set_path(self.output.text())

    def _browse_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select QM source", str(self.state.workspace.root), "QM files (*);;All files (*)"
        )
        if path:
            self.source.setText(path)

    def _browse_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save APOC report", self.output.text(), "JSON report (*.json)"
        )
        if path:
            self.output.setText(path)

    def _run(self) -> None:
        try:
            action = apoc_analyze_action(
                self.state,
                self.source.text(),
                source_format=self.source_format.currentText(),
                output=self.output.text() or None,
                grid_level=self.grid_level.value(),
                charge=self.charge.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "APOC analysis", str(exc))
            return
        self.apoc_dashboard.set_path(self.output.text())
        self.submit(action)


class FragmentsWindow(BaseToolWindow):
    """GUI for the shared fragment contract and overlap assembly."""

    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        tabs = QTabWidget()
        tabs.addTab(self._contract_tab(), "Project contract")
        tabs.addTab(self._assembly_tab(), "Overlap assembly")
        layout.addWidget(tabs)
        self.refresh()

    def _contract_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        note = QLabel(
            "Plan or build topology-backed fragments, add virtual interaction centres, "
            "or freeze fragment charge and multiplicity as ID:CHARGE:MULTIPLICITY."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.fragment_states = QLineEdit()
        self.fragment_states.setPlaceholderText("F001:0:1, F002:-1:2")
        layout.addWidget(self.fragment_states)
        actions = QHBoxLayout()
        for label, operation in (
            ("Plan", "plan"), ("Build", "build"), ("Interaction centres", "centers"),
            ("Set electronic states", "set-state"),
        ):
            button = QPushButton(label)
            button.clicked.connect(
                lambda _checked=False, selected=operation: self._run_contract(selected)
            )
            actions.addWidget(button)
        layout.addLayout(actions)
        layout.addStretch(1)
        return tab

    def _assembly_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()
        self.target_smiles = QLineEdit()
        form.addRow("Target SMILES", self.target_smiles)
        self.fragment_files = QLineEdit()
        self.fragment_files.setPlaceholderText("Semicolon-separated XYZ fragment files")
        browse = QPushButton("Choose fragments…")
        browse.clicked.connect(self._browse_fragments)
        fragment_row = QHBoxLayout()
        fragment_row.addWidget(self.fragment_files)
        fragment_row.addWidget(browse)
        form.addRow("Fragments", fragment_row)
        output_row = QHBoxLayout()
        self.assembly_output = QLineEdit(
            str(self.state.workspace.outputs / "assembled.xyz")
        )
        output_button = QPushButton("Save as…")
        output_button.clicked.connect(self._browse_assembly_output)
        output_row.addWidget(self.assembly_output)
        output_row.addWidget(output_button)
        form.addRow("Output geometry", output_row)
        settings = QHBoxLayout()
        self.assembly_workers = QSpinBox()
        self.assembly_workers.setRange(0, 256)
        self.assembly_workers.setSpecialValueText("automatic")
        self.assembly_beam = QSpinBox()
        self.assembly_beam.setRange(1, 4096)
        self.assembly_beam.setValue(64)
        self.assembly_strict = QCheckBox("Strict quality gates")
        self.assembly_common = QCheckBox("Extract common subgraphs")
        settings.addWidget(QLabel("Workers"))
        settings.addWidget(self.assembly_workers)
        settings.addWidget(QLabel("Beam width"))
        settings.addWidget(self.assembly_beam)
        settings.addWidget(self.assembly_strict)
        settings.addWidget(self.assembly_common)
        form.addRow("Search", settings)
        layout.addLayout(form)
        run = QPushButton("Assemble overlapping fragments")
        run.clicked.connect(self._run_assembly)
        layout.addWidget(run)
        layout.addStretch(1)
        return tab

    def refresh(self, *_args) -> None:
        self.path_label.setText(str(self.state.xyzin or "No xyzin open"))

    def _run_contract(self, operation: str) -> None:
        states = tuple(
            item.strip()
            for item in self.fragment_states.text().replace(";", ",").split(",")
            if item.strip()
        )
        try:
            action = fragments_contract_action(
                self.state, operation, electronic_states=states
            )
        except Exception as exc:
            QMessageBox.critical(self, f"FRAGMENTS {operation}", str(exc))
            return
        self.submit(action)

    def _browse_fragments(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select overlapping fragments", str(self.state.workspace.root),
            "XYZ geometries (*.xyz *.xyzin);;All files (*)",
        )
        if paths:
            self.fragment_files.setText(";".join(paths))

    def _browse_assembly_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save assembled geometry", self.assembly_output.text(), "XYZ geometry (*.xyz)"
        )
        if path:
            self.assembly_output.setText(path)

    def _run_assembly(self) -> None:
        fragments = tuple(
            item.strip() for item in self.fragment_files.text().split(";") if item.strip()
        )
        try:
            action = fragments_assemble_action(
                self.state,
                self.target_smiles.text(),
                self.assembly_output.text(),
                fragments=fragments,
                workers=self.assembly_workers.value(),
                beam_width=self.assembly_beam.value(),
                strict_quality=self.assembly_strict.isChecked(),
                extract_common_subgraphs=self.assembly_common.isChecked(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "FRAGMENTS overlap assembly", str(exc))
            return
        self.submit(action)


class SentinelWindow(BaseToolWindow):
    """GUI for a restartable LINK–SENTINEL protocol cycle."""

    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        note = QLabel(
            "Run a restartable sampling cycle from a LINK–SENTINEL v1 request. "
            "The JSON configuration selects sequential, genetic or Monte Carlo policy."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self.request_path = QLineEdit()
        self.response_path = QLineEdit(
            str(self.state.workspace.outputs / "sentinel-response.json")
        )
        self.config_path = QLineEdit()
        self.state_dir = QLineEdit(
            str(self.state.workspace.state / "sentinel")
        )
        for label, widget, mode in (
            ("LINK request", self.request_path, "open"),
            ("SENTINEL configuration", self.config_path, "open"),
            ("Response", self.response_path, "save"),
            ("Restart state directory", self.state_dir, "directory"),
        ):
            row = QHBoxLayout()
            row.addWidget(widget)
            button = QPushButton("Browse")
            button.clicked.connect(
                lambda _checked=False, selected=widget, selected_mode=mode:
                self._browse(selected, selected_mode)
            )
            row.addWidget(button)
            form.addRow(label, row)
        self.calculator_id = QLineEdit("link-default")
        form.addRow("Calculator id", self.calculator_id)
        layout.addLayout(form)
        run = QPushButton("Run SENTINEL sampling cycle")
        run.clicked.connect(self._run)
        layout.addWidget(run)
        self.sentinel_dashboard = ArtifactDashboard(
            "SENTINEL response / conformer ensemble",
            sentinel_dashboard,
            initial_path=self.response_path.text(),
        )
        layout.addWidget(self.sentinel_dashboard, stretch=1)
        self.refresh()

    def refresh(self, *_args) -> None:
        self.path_label.setText(str(self.state.xyzin or "Open a ESALC/LINK project"))

    def _browse(self, widget: QLineEdit, mode: str) -> None:
        if mode == "directory":
            path = QFileDialog.getExistingDirectory(
                self, "Select restart state directory", widget.text()
            )
        elif mode == "save":
            path, _ = QFileDialog.getSaveFileName(
                self, "Save SENTINEL response", widget.text(), "JSON (*.json)"
            )
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select SENTINEL input", str(self.state.workspace.root),
                "JSON (*.json);;All files (*)",
            )
        if path:
            widget.setText(path)

    def _run(self) -> None:
        try:
            action = sentinel_cycle_action(
                self.state,
                self.request_path.text(),
                self.response_path.text(),
                self.config_path.text(),
                state_dir=self.state_dir.text() or None,
                calculator_id=self.calculator_id.text(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "SENTINEL sampling", str(exc))
            return
        self.sentinel_dashboard.set_path(self.response_path.text())
        self.submit(action)


class PlaceholderToolWindow(BaseToolWindow):
    def __init__(self, spec, state, submit) -> None:
        super().__init__(spec, state, submit)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        self.path_label = self.project_header(layout)
        description = QLabel(spec.description)
        description.setWordWrap(True)
        layout.addWidget(description)
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        layout.addWidget(self.details)
        self.refresh()

    def refresh(self) -> None:
        self.path_label.setText(str(self.state.xyzin or self.state.workspace.root))
        self.details.setPlainText(
            "This tool window remains behind the stabilized shared shell.\n\n"
            f"Required sections: {', '.join(self.spec.required_sections) or 'none'}\n"
            f"Missing sections: {', '.join(self.state.missing_sections(self.spec)) or 'none'}"
        )


def _fill_table(table: QTableWidget, columns, rows) -> None:
    table.setColumnCount(len(columns))
    table.setHorizontalHeaderLabels(tuple(columns))
    table.setRowCount(len(rows))
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            table.setItem(row_index, column_index, QTableWidgetItem(str(value)))
    table.resizeColumnsToContents()
