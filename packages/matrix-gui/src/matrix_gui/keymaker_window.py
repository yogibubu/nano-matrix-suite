"""Qt avatar window for the conversational MATRIX entry point."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon, QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .motion_viewer import MotionViewerDialog
from .optimization_monitor import OptimizationMonitorDialog
from .owner_engines.geometry_optimization import (
    GeometryOptimizationState,
    GeometryOptimizationWorkflow,
    LinkOptimizationSettings,
)
from matrix_qm import BasisSetConfirmationRequired
from .hybrid_anharmonic import (
    HybridAnharmonicSettings,
    HybridAnharmonicState,
    HybridAnharmonicWorkflow,
)
from .structure_to_sonic import StructureToSonicState, StructureToSonicWorkflow
from .semiexperimental_refinement import MsrRefinementState, MsrRefinementWorkflow
from .owner_engines.ring_reconstruction import RingReconstructionSettings, RingReconstructionWorkflow
from .keymaker import KeymakerSession, end_to_end_workflow_catalog, suggested_workflow_request
from .registry import requested_tool_window_key, workflow_tool_window_key
from .capabilities import runtime_capabilities_from_environment
from matrix_core import (
    authorize_calculation_launch,
    calculation_launch_plan_lines,
)


OpenProject = Callable[[Path, Path | None], None]
OpenTool = Callable[[Path, Path | None, str], None]


class KeymakerWindow(QMainWindow):
    def __init__(
        self,
        base_dir: Path | str,
        *,
        open_project: OpenProject,
        open_tool: OpenTool | None = None,
        project_root: Path | str | None = None,
    ) -> None:
        super().__init__()
        self.session = (
            KeymakerSession.resume(project_root)
            if project_root is not None
            else KeymakerSession(Path(base_dir))
        )
        self.open_project_callback = open_project
        self.open_tool_callback = open_tool
        assert self.session.environment is not None
        self.runtime_capabilities = runtime_capabilities_from_environment(self.session.environment)
        self.history: list[str] = []
        self.structure_workflow: StructureToSonicWorkflow | None = None
        self.geometry_workflow: GeometryOptimizationWorkflow | None = None
        self.msr_workflow: MsrRefinementWorkflow | None = None
        self.hybrid_workflow: HybridAnharmonicWorkflow | None = None
        self.ring_project_root: Path | None = None
        self.motion_viewer: MotionViewerDialog | None = None
        self.optimization_monitor: OptimizationMonitorDialog | None = None
        self.setWindowTitle("MATRIX — Keymaker")
        logo_path = Path(__file__).resolve().parent / "assets" / "keymaker.png"
        if logo_path.is_file():
            self.setWindowIcon(QIcon(str(logo_path)))
        self.resize(980, 820)
        self._build_ui(logo_path)
        self.workflow_timer = QTimer(self)
        self.workflow_timer.setInterval(250)
        self.workflow_timer.timeout.connect(self._poll_structure_workflow)
        self.optimization_timer = QTimer(self)
        self.optimization_timer.setInterval(250)
        self.optimization_timer.timeout.connect(self._poll_geometry_workflow)
        self.msr_timer = QTimer(self)
        self.msr_timer.setInterval(250)
        self.msr_timer.timeout.connect(self._poll_msr_workflow)
        self.hybrid_timer = QTimer(self)
        self.hybrid_timer.setInterval(250)
        self.hybrid_timer.timeout.connect(self._poll_hybrid_workflow)
        self._append("Keymaker", self.session.opening_message)
        self._append("Keymaker", self.session.prompt)
        if self.session.project_root is not None:
            self._restore_resumed_session()

    def _build_ui(self, logo_path: Path) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)

        header = QHBoxLayout()
        avatar = QLabel()
        avatar.setFixedSize(96, 96)
        if logo_path.is_file():
            avatar.setPixmap(
                QPixmap(str(logo_path)).scaled(88, 88, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        avatar.setAlignment(Qt.AlignCenter)
        header.addWidget(avatar)
        identity = QLabel("Keymaker\nYour conversational guide through MATRIX")
        identity.setStyleSheet("font-size: 22px; font-weight: 600;")
        header.addWidget(identity, stretch=1)
        self.stage_label = QLabel("Interview · scientific objective")
        self.stage_label.setStyleSheet("color: #366b73; font-weight: 600;")
        header.addWidget(self.stage_label)
        layout.addLayout(header)

        location = QHBoxLayout()
        location.addWidget(QLabel("Projects folder"))
        self.base_dir = QLineEdit(str(self.session.base_dir))
        location.addWidget(self.base_dir, stretch=1)
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._choose_base_dir)
        location.addWidget(browse)
        resume = QPushButton("Resume project…")
        resume.clicked.connect(self._resume_project)
        location.addWidget(resume)
        layout.addLayout(location)

        workflow_catalog = QGroupBox("Available end-to-end workflows")
        workflow_catalog_layout = QVBoxLayout(workflow_catalog)
        workflow_catalog_row = QHBoxLayout()
        self.end_to_end_workflow = QComboBox()
        for key, title, description in end_to_end_workflow_catalog():
            self.end_to_end_workflow.addItem(title, key)
            self.end_to_end_workflow.setItemData(
                self.end_to_end_workflow.count() - 1,
                description,
                Qt.ToolTipRole,
            )
        workflow_catalog_row.addWidget(self.end_to_end_workflow, stretch=1)
        suggest_request = QPushButton("Suggest editable request")
        suggest_request.clicked.connect(self._suggest_workflow_request)
        workflow_catalog_row.addWidget(suggest_request)
        workflow_catalog_layout.addLayout(workflow_catalog_row)
        self.end_to_end_description = QLabel()
        self.end_to_end_description.setWordWrap(True)
        workflow_catalog_layout.addWidget(self.end_to_end_description)
        self.end_to_end_workflow.currentIndexChanged.connect(self._render_end_to_end_description)
        self._render_end_to_end_description()
        layout.addWidget(workflow_catalog)

        self.plan_box = QGroupBox("Auditable workflow plan")
        plan_layout = QVBoxLayout(self.plan_box)
        self.plan_summary = QLabel()
        self.plan_summary.setWordWrap(True)
        plan_layout.addWidget(self.plan_summary)
        self.plan_table = QTableWidget(0, 4)
        self.plan_table.setHorizontalHeaderLabels(("Step", "Tool", "Action", "State"))
        self.plan_table.setEditTriggers(QTableWidget.NoEditTriggers)
        plan_layout.addWidget(self.plan_table)
        plan_actions = QHBoxLayout()
        self.open_plan_tool_button = QPushButton("Open selected scientific panel")
        self.open_plan_tool_button.clicked.connect(self._open_selected_plan_tool)
        self.open_plan_tool_button.setEnabled(False)
        plan_actions.addWidget(self.open_plan_tool_button)
        plan_actions.addStretch(1)
        plan_layout.addLayout(plan_actions)
        self.plan_table.itemSelectionChanged.connect(
            lambda: self.open_plan_tool_button.setEnabled(
                self.open_tool_callback is not None and self.plan_table.currentRow() >= 0
            )
        )
        plan_note = QLabel(
            "Dedicated executable panels appear below when available. Every other recipe "
            "remains fully represented here and opens the corresponding scientific GUIs "
            "through the shared project workspace."
        )
        plan_note.setWordWrap(True)
        plan_layout.addWidget(plan_note)
        self.plan_box.setVisible(False)
        layout.addWidget(self.plan_box)

        self.chat = QTextEdit()
        self.chat.setReadOnly(True)
        self.chat.setStyleSheet(
            "QTextEdit { background: #fbfcfc; border: 1px solid #b8c7c9; "
            "border-radius: 6px; padding: 10px; font-size: 14px; }"
        )
        layout.addWidget(self.chat, stretch=1)

        entry = QHBoxLayout()
        self.message = QLineEdit()
        self.message.setPlaceholderText("Answer Keymaker in your own words…")
        self.message.returnPressed.connect(self._send)
        entry.addWidget(self.message, stretch=1)
        send = QPushButton("Send")
        send.clicked.connect(self._send)
        entry.addWidget(send)
        layout.addLayout(entry)

        self.workflow_box = QGroupBox("First scientific workflow · ORACLE → SMITH")
        workflow_layout = QVBoxLayout(self.workflow_box)
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Structure file"))
        self.structure_source = QLineEdit()
        self.structure_source.setPlaceholderText("XYZ, SDF, MOL, MOL2, PDB, CIF, Gaussian…")
        source_row.addWidget(self.structure_source, stretch=1)
        choose_source = QPushButton("Choose…")
        choose_source.clicked.connect(self._choose_structure_source)
        source_row.addWidget(choose_source)
        workflow_layout.addLayout(source_row)
        smiles_row = QHBoxLayout()
        smiles_row.addWidget(QLabel("or SMILES"))
        self.smiles_source = QLineEdit()
        self.smiles_source.setPlaceholderText("For example: O=C(O)O")
        self.smiles_source.returnPressed.connect(self._run_structure_workflow)
        smiles_row.addWidget(self.smiles_source, stretch=1)
        workflow_layout.addLayout(smiles_row)
        action_row = QHBoxLayout()
        self.workflow_run_button = QPushButton("Perceive and build ESALCs")
        self.workflow_run_button.clicked.connect(self._run_structure_workflow)
        action_row.addWidget(self.workflow_run_button)
        self.workflow_progress = QProgressBar()
        self.workflow_progress.setRange(0, 0)
        self.workflow_progress.setVisible(False)
        action_row.addWidget(self.workflow_progress, stretch=1)
        self.view_sonic_button = QPushButton("View ESALC motions")
        self.view_sonic_button.setEnabled(False)
        self.view_sonic_button.clicked.connect(self._view_sonic_motions)
        action_row.addWidget(self.view_sonic_button)
        workflow_layout.addLayout(action_row)
        self.workflow_status = QLabel("Choose one molecular structure or enter one SMILES string.")
        self.workflow_status.setWordWrap(True)
        self.workflow_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        workflow_layout.addWidget(self.workflow_status)
        self.workflow_box.setVisible(False)
        layout.addWidget(self.workflow_box)

        self.ring_box = QGroupBox("Complete ring reconstruction · ORACLE → SMITH → ORACLE")
        ring_layout = QVBoxLayout(self.ring_box)
        ring_source_row = QHBoxLayout()
        ring_source_row.addWidget(QLabel("Structure file"))
        self.ring_structure = QLineEdit()
        self.ring_structure.setPlaceholderText("XYZ, SDF, MOL, SMILES file, QM output…")
        ring_source_row.addWidget(self.ring_structure, stretch=1)
        choose_ring_source = QPushButton("Choose…")
        choose_ring_source.clicked.connect(self._choose_ring_source)
        ring_source_row.addWidget(choose_ring_source)
        ring_layout.addLayout(ring_source_row)
        ring_target_form = QFormLayout()
        self.ring_index = QSpinBox()
        self.ring_index.setRange(1, 999)
        ring_target_form.addRow("ORACLE ring index", self.ring_index)
        self.ring_target_cp = QLineEdit()
        self.ring_target_cp.setPlaceholderText(
            "Complete N-3 Cartesian Cremer-Pople vector, e.g. 0.42, -0.11, 0.36"
        )
        self.ring_target_cp.returnPressed.connect(self._run_ring_reconstruction)
        ring_target_form.addRow("Target CP / Å", self.ring_target_cp)
        self.ring_angle_weights = QLineEdit()
        self.ring_angle_weights.setPlaceholderText(
            "Optional: one positive valence-angle weight per ring atom"
        )
        ring_target_form.addRow("Angle weights", self.ring_angle_weights)
        ring_layout.addLayout(ring_target_form)
        self.ring_run_button = QPushButton(
            "Detach, reconstruct, reposition and validate complete molecule"
        )
        self.ring_run_button.clicked.connect(self._run_ring_reconstruction)
        ring_layout.addWidget(self.ring_run_button)
        self.ring_status = QLabel(
            "Keymaker will preserve component rigidity and reject any changed bond graph."
        )
        self.ring_status.setWordWrap(True)
        self.ring_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        ring_layout.addWidget(self.ring_status)
        self.ring_box.setVisible(False)
        layout.addWidget(self.ring_box)

        self.optimization_box = QGroupBox("Geometry optimization · ORACLE → SMITH → LINK → ORACLE")
        optimization_layout = QVBoxLayout(self.optimization_box)
        self.optimization_resources = QLabel(self.runtime_capabilities.resource_summary)
        self.optimization_resources.setWordWrap(True)
        optimization_layout.addWidget(self.optimization_resources)
        optimization_source = QHBoxLayout()
        optimization_source.addWidget(QLabel("Structure file"))
        self.optimization_structure = QLineEdit()
        self.optimization_structure.setPlaceholderText("XYZ, SDF, MOL, PDB, Gaussian…")
        optimization_source.addWidget(self.optimization_structure, stretch=1)
        choose_optimization_source = QPushButton("Choose…")
        choose_optimization_source.clicked.connect(self._choose_optimization_source)
        optimization_source.addWidget(choose_optimization_source)
        optimization_layout.addLayout(optimization_source)
        optimization_smiles = QHBoxLayout()
        optimization_smiles.addWidget(QLabel("or SMILES"))
        self.optimization_smiles = QLineEdit()
        optimization_smiles.addWidget(self.optimization_smiles, stretch=1)
        optimization_layout.addLayout(optimization_smiles)
        optimization_form = QFormLayout()
        composite_row = QHBoxLayout()
        self.optimization_composite_method = QComboBox()
        self.optimization_composite_method.addItem("Standard (non-composite)", "")
        self.optimization_composite_method.addItem(
            "L2-F12 · canonical CCSD(T*)-F12b/CABS + explicit CV",
            "pcs2-molpro",
        )
        self.optimization_composite_method.addItem(
            "L2_lite-F12 · canonical CCSD(T*)-F12b/CABS + empirical CV",
            "l2-lite-f12-molpro",
        )
        self.optimization_composite_method.addItem(
            "FPA_lite · MP2/CBS[T,Q] + [CCSD(T)-MP2]/DZ + empirical CV",
            "l2fpa-lite-molpro",
        )
        self.optimization_composite_method.addItem(
            "cheap_lite · CCSD(T)/TZ + MP2/CBS[T,Q]-MP2/TZ + empirical CV",
            "cheap-lite-molpro",
        )
        self.optimization_composite_method.addItem(
            "PL2_lite-MP2(TZ/QZ) · PNO correction + MP2/QZ + empirical CV",
            "pl2-lite-mp2-molpro",
        )
        self.optimization_composite_method.addItem(
            "PL2_lite-F12 · PNO-LCCSD(T*)-F12b/CABS + empirical CV",
            "pl2-lite-f12-molpro",
        )
        self.optimization_composite_method.addItem(
            "L2_lite-DB · canonical correction + density-based completion + empirical CV",
            "l2-lite-db-molpro",
        )
        self.optimization_composite_method.addItem(
            "PL2_lite-DB · PNO correction + density-based completion + empirical CV",
            "pl2-lite-db-molpro",
        )
        self.optimization_composite_implementation = QComboBox()
        self.optimization_composite_method.currentIndexChanged.connect(
            self._optimization_composite_changed
        )
        self.optimization_composite_implementation.currentIndexChanged.connect(
            self._optimization_composite_changed
        )
        composite_row.addWidget(self.optimization_composite_method)
        composite_row.addWidget(self.optimization_composite_implementation)
        optimization_form.addRow("Composite methods", composite_row)
        backend_row = QHBoxLayout()
        self.optimization_backend = QComboBox()
        self.optimization_backend.addItem("auto")
        for backend in self.runtime_capabilities.backends:
            self.optimization_backend.addItem(backend.key)
            index = self.optimization_backend.count() - 1
            self.optimization_backend.setItemData(
                index,
                f"{backend.label}: {backend.reason}",
                Qt.ToolTipRole,
            )
            item = self.optimization_backend.model().item(index)
            if item is not None:
                item.setEnabled(backend.available)
        self.optimization_backend.currentTextChanged.connect(self._optimization_backend_changed)
        self.optimization_method = QLineEdit("B3LYP")
        self.optimization_basis = QLineEdit("def2-SVP")
        backend_row.addWidget(self.optimization_backend)
        backend_row.addWidget(QLabel("Method"))
        backend_row.addWidget(self.optimization_method)
        backend_row.addWidget(QLabel("Basis"))
        backend_row.addWidget(self.optimization_basis)
        optimization_form.addRow("E/G/H backend", backend_row)
        self.optimization_route = QLineEdit()
        self.optimization_route.setPlaceholderText("Backend route or additional keywords")
        optimization_form.addRow("Keywords", self.optimization_route)
        gradient_row = QHBoxLayout()
        self.optimization_gradient_mode = QComboBox()
        self.optimization_gradient_mode.addItems(("analytic", "numerical", "cartesian-numerical"))
        self.optimization_gradient_mode.currentTextChanged.connect(
            self._optimization_gradient_mode_changed
        )
        self.optimization_gradient_step = QDoubleSpinBox()
        self.optimization_gradient_step.setDecimals(6)
        self.optimization_gradient_step.setRange(1.0e-6, 0.1)
        self.optimization_gradient_step.setValue(1.0e-3)
        self.optimization_gradient_step.setSuffix(" bohr")
        self.optimization_gradient_stencil = QComboBox()
        self.optimization_gradient_stencil.addItems(("central", "forward"))
        self.optimization_backend_threads = QSpinBox()
        self.optimization_backend_threads.setRange(1, 256)
        self.optimization_backend_threads.setValue(4)
        self.optimization_backend_workers = QSpinBox()
        self.optimization_backend_workers.setRange(0, 256)
        self.optimization_backend_workers.setSpecialValueText("Auto")
        self.optimization_backend_workers.setValue(0)
        self.optimization_backend_memory = QSpinBox()
        self.optimization_backend_memory.setRange(1, 65536)
        local_memory = float(self.runtime_capabilities.environment.local_limits.memory_gb)
        local_job_limit = int(
            self.runtime_capabilities.environment.local_limits.max_concurrent_jobs
        )
        self.optimization_backend_memory.setValue(
            max(1, min(32, int(local_memory // max(1, local_job_limit))))
        )
        self.optimization_backend_memory.setSuffix(" GB/job")
        gradient_row.addWidget(self.optimization_gradient_mode)
        gradient_row.addWidget(QLabel("Step"))
        gradient_row.addWidget(self.optimization_gradient_step)
        gradient_row.addWidget(self.optimization_gradient_stencil)
        gradient_row.addWidget(QLabel("Threads/job"))
        gradient_row.addWidget(self.optimization_backend_threads)
        gradient_row.addWidget(QLabel("Parallel jobs"))
        gradient_row.addWidget(self.optimization_backend_workers)
        gradient_row.addWidget(QLabel("Maximum memory"))
        gradient_row.addWidget(self.optimization_backend_memory)
        optimization_form.addRow("Gradient", gradient_row)
        self.optimization_external_command = QLineEdit()
        self.optimization_external_command.setPlaceholderText(
            "Evaluator template containing {xyz}, {result} and optionally {index}"
        )
        optimization_form.addRow("External evaluator", self.optimization_external_command)
        force_field_row = QHBoxLayout()
        self.optimization_force_field = QLineEdit()
        self.optimization_force_field.setPlaceholderText("Optional explicit field override")
        choose_force_field = QPushButton("Choose…")
        choose_force_field.clicked.connect(self._choose_optimization_force_field)
        force_field_row.addWidget(self.optimization_force_field)
        force_field_row.addWidget(choose_force_field)
        self.optimization_force_field_row = force_field_row
        self.optimization_force_field_button = choose_force_field
        optimization_form.addRow("ZAFF force field", force_field_row)
        library_row = QHBoxLayout()
        self.optimization_zaff_library = QLineEdit()
        self.optimization_zaff_library.setPlaceholderText(
            "Optional library manifest; otherwise MATRIX_ZAFF_LIBRARY/default"
        )
        choose_library = QPushButton("Choose…")
        choose_library.clicked.connect(self._choose_optimization_zaff_library)
        library_row.addWidget(self.optimization_zaff_library)
        library_row.addWidget(choose_library)
        self.optimization_zaff_library_button = choose_library
        optimization_form.addRow("ZAFF library", library_row)
        execution_row = QHBoxLayout()
        self.optimization_execution = QComboBox()
        self.optimization_execution.addItems(("local", "remote"))
        self.optimization_execution.currentTextChanged.connect(self._optimization_execution_changed)
        self.optimization_remote = QComboBox()
        for machine in self.runtime_capabilities.availability.remote_machines_for():
            self.optimization_remote.addItem(machine, machine)
        execution_row.addWidget(self.optimization_execution)
        execution_row.addWidget(QLabel("Machine"))
        execution_row.addWidget(self.optimization_remote, stretch=1)
        optimization_form.addRow("Execution", execution_row)
        coordinate_row = QHBoxLayout()
        self.optimization_scope = QComboBox()
        self.optimization_scope.addItems(
            ("totally symmetric ESALC", "full ESALC", "partial ESALC", "Cartesian")
        )
        self.optimization_scope.currentTextChanged.connect(self._optimization_scope_changed)
        self.optimization_coordinates = QLineEdit()
        self.optimization_coordinates.setPlaceholderText("Active ESALC labels, comma-separated")
        self.optimization_variables = QLineEdit()
        self.optimization_variables.setPlaceholderText("Optional active-variable JSON")
        choose_variables = QPushButton("Variables…")
        choose_variables.clicked.connect(self._choose_optimization_variables)
        coordinate_row.addWidget(self.optimization_scope)
        coordinate_row.addWidget(self.optimization_coordinates, stretch=1)
        coordinate_row.addWidget(self.optimization_variables, stretch=1)
        coordinate_row.addWidget(choose_variables)
        self.optimization_variables_button = choose_variables
        optimization_form.addRow("Optimization space", coordinate_row)
        electronic_row = QHBoxLayout()
        self.optimization_charge = QSpinBox()
        self.optimization_charge.setRange(-20, 20)
        self.optimization_multiplicity = QSpinBox()
        self.optimization_multiplicity.setRange(1, 20)
        self.optimization_multiplicity.setValue(1)
        self.optimization_max_steps = QSpinBox()
        self.optimization_max_steps.setRange(1, 1000)
        self.optimization_max_steps.setValue(50)
        self.optimization_convergence = QComboBox()
        self.optimization_convergence.addItems(("normal", "tight", "geometry-seed"))
        self.optimization_stationary_point = QComboBox()
        self.optimization_stationary_point.addItem("minimum", "minimum")
        self.optimization_stationary_point.addItem("transition state", "transition_state")
        electronic_row.addWidget(QLabel("Charge"))
        electronic_row.addWidget(self.optimization_charge)
        electronic_row.addWidget(QLabel("Multiplicity"))
        electronic_row.addWidget(self.optimization_multiplicity)
        electronic_row.addWidget(QLabel("Maximum steps"))
        electronic_row.addWidget(self.optimization_max_steps)
        electronic_row.addWidget(self.optimization_convergence)
        electronic_row.addWidget(self.optimization_stationary_point)
        optimization_form.addRow("Calculation", electronic_row)
        optimizer_row = QHBoxLayout()
        self.optimization_step_model = QComboBox()
        self.optimization_step_model.addItem("dense RFO", "dense_rfo")
        self.optimization_step_model.addItem(
            "quadraticized RFO (ESALC)", "quadraticized_rfo"
        )
        self.optimization_step_model.addItem("L-BFGS", "lbfgs")
        self.optimization_step_model.addItem("automatic", "auto")
        self.optimization_step_model.currentIndexChanged.connect(
            self._optimization_step_model_changed
        )
        self.optimization_lbfgs_history = QSpinBox()
        self.optimization_lbfgs_history.setRange(1, 100)
        self.optimization_lbfgs_history.setValue(36)
        self.optimization_lbfgs_min_rank = QSpinBox()
        self.optimization_lbfgs_min_rank.setRange(1, 1000000)
        self.optimization_lbfgs_min_rank.setValue(512)
        self.optimization_lbfgs_memory = QDoubleSpinBox()
        self.optimization_lbfgs_memory.setRange(0.001, 1048576.0)
        self.optimization_lbfgs_memory.setValue(256.0)
        self.optimization_lbfgs_memory.setSuffix(" MiB")
        self.optimization_checkpoint_interval = QSpinBox()
        self.optimization_checkpoint_interval.setRange(1, 1000)
        self.optimization_checkpoint_interval.setValue(10)
        self.optimization_fixed_atoms = QLineEdit()
        self.optimization_fixed_atoms.setPlaceholderText("Fixed atoms, one-based: 1, 4, 8")
        self.optimization_chart_lifecycle = QCheckBox("Dynamic chart lifecycle")
        self.optimization_chart_lifecycle.setChecked(True)
        optimizer_row.addWidget(self.optimization_step_model)
        optimizer_row.addWidget(QLabel("History"))
        optimizer_row.addWidget(self.optimization_lbfgs_history)
        optimizer_row.addWidget(QLabel("Minimum rank"))
        optimizer_row.addWidget(self.optimization_lbfgs_min_rank)
        optimizer_row.addWidget(QLabel("Dense limit"))
        optimizer_row.addWidget(self.optimization_lbfgs_memory)
        optimizer_row.addWidget(QLabel("Checkpoint"))
        optimizer_row.addWidget(self.optimization_checkpoint_interval)
        optimizer_row.addWidget(self.optimization_fixed_atoms, stretch=1)
        optimizer_row.addWidget(self.optimization_chart_lifecycle)
        optimization_form.addRow("Large molecules", optimizer_row)
        state_row = QHBoxLayout()
        self.optimization_electronic_state = QSpinBox()
        self.optimization_electronic_state.setRange(0, 99)
        self.optimization_excited_states = QSpinBox()
        self.optimization_excited_states.setRange(1, 99)
        self.optimization_excited_states.setValue(3)
        self.optimization_state_spin = QComboBox()
        self.optimization_state_spin.addItems(("singlet", "triplet"))
        self.optimization_freeze_core = QCheckBox("Frozen core")
        state_row.addWidget(QLabel("Root (0 = ground)"))
        state_row.addWidget(self.optimization_electronic_state)
        state_row.addWidget(QLabel("Computed roots"))
        state_row.addWidget(self.optimization_excited_states)
        state_row.addWidget(self.optimization_state_spin)
        state_row.addWidget(self.optimization_freeze_core)
        optimization_form.addRow("Electronic state", state_row)
        optimization_layout.addLayout(optimization_form)
        optimization_action = QHBoxLayout()
        self.optimization_run_button = QPushButton("Prepare topology and ESALCs")
        self.optimization_run_button.clicked.connect(self._run_geometry_workflow)
        optimization_action.addWidget(self.optimization_run_button)
        self.optimization_monitor_button = QPushButton("Open optimization monitor")
        self.optimization_monitor_button.clicked.connect(self._open_optimization_monitor)
        self.optimization_monitor_button.setEnabled(False)
        optimization_action.addWidget(self.optimization_monitor_button)
        self.optimization_progress = QProgressBar()
        self.optimization_progress.setRange(0, 0)
        self.optimization_progress.setVisible(False)
        optimization_action.addWidget(self.optimization_progress, stretch=1)
        optimization_layout.addLayout(optimization_action)
        self.optimization_status = QLabel("Choose the molecular source and backend settings.")
        self.optimization_status.setWordWrap(True)
        self.optimization_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        optimization_layout.addWidget(self.optimization_status)
        self.optimization_box.setVisible(False)
        layout.addWidget(self.optimization_box)
        self._optimization_backend_changed(self.optimization_backend.currentText())
        self._optimization_composite_changed()
        self._optimization_gradient_mode_changed(self.optimization_gradient_mode.currentText())
        self._optimization_step_model_changed(self.optimization_step_model.currentIndex())
        self._optimization_execution_changed(self.optimization_execution.currentText())
        self._optimization_scope_changed(self.optimization_scope.currentText())

        self.msr_box = QGroupBox("MSR → MORPHEUS → geometry review and delivery")
        msr_layout = QVBoxLayout(self.msr_box)
        msr_source_row = QHBoxLayout()
        msr_source_row.addWidget(QLabel("MSR file"))
        self.msr_source = QLineEdit()
        self.msr_source.setPlaceholderText("Legacy .msr, .msr.inp or MSR-formatted .inp")
        msr_source_row.addWidget(self.msr_source, stretch=1)
        choose_msr = QPushButton("Choose…")
        choose_msr.clicked.connect(self._choose_msr_source)
        msr_source_row.addWidget(choose_msr)
        msr_layout.addLayout(msr_source_row)
        msr_model_row = QHBoxLayout()
        self.msr_regularization_scale = QDoubleSpinBox()
        self.msr_regularization_scale.setRange(0.0, 100.0)
        self.msr_regularization_scale.setDecimals(3)
        self.msr_regularization_scale.setSingleStep(0.25)
        self.msr_regularization_scale.setSpecialValueText("free fit only")
        self.msr_excluded_constants = QLineEdit()
        self.msr_excluded_constants.setPlaceholderText(
            "Explicit exclusions, e.g. iso_004:A, iso_004:B, iso_004:C"
        )
        msr_model_row.addWidget(QLabel("Soft-coordinate prior scale"))
        msr_model_row.addWidget(self.msr_regularization_scale)
        msr_model_row.addWidget(QLabel("Excluded constants"))
        msr_model_row.addWidget(self.msr_excluded_constants, stretch=1)
        msr_layout.addLayout(msr_model_row)
        msr_action_row = QHBoxLayout()
        self.msr_run_button = QPushButton("Run MORPHEUS fit and delivery checks")
        self.msr_run_button.clicked.connect(self._run_msr_workflow)
        msr_action_row.addWidget(self.msr_run_button)
        self.msr_progress = QProgressBar()
        self.msr_progress.setRange(0, 0)
        self.msr_progress.setVisible(False)
        msr_action_row.addWidget(self.msr_progress, stretch=1)
        msr_layout.addLayout(msr_action_row)
        self.msr_status = QLabel(
            "Choose the MSR file. Keymaker will import, fit, validate, clean and package it."
        )
        self.msr_status.setWordWrap(True)
        self.msr_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        msr_layout.addWidget(self.msr_status)
        self.msr_box.setVisible(False)
        layout.addWidget(self.msr_box)

        self.hybrid_box = QGroupBox("Hybrid spectroscopy · path DVR/VCI + transverse GVPT2")
        hybrid_layout = QFormLayout(self.hybrid_box)
        self.hybrid_fchk = QLineEdit()
        self.hybrid_fchk.setPlaceholderText("Stationary-point harmonic .fchk")
        hybrid_layout.addRow("Harmonic FCHK", self.hybrid_fchk)
        self.hybrid_lower = QLineEdit()
        self.hybrid_lower.setPlaceholderText("Lower flank; separate multiple files with semicolons")
        hybrid_layout.addRow("Lower path flank(s)", self.hybrid_lower)
        self.hybrid_upper = QLineEdit()
        self.hybrid_upper.setPlaceholderText("Upper flank; same order as lower files")
        hybrid_layout.addRow("Upper path flank(s)", self.hybrid_upper)
        self.hybrid_anharmonic_log = QLineEdit()
        self.hybrid_anharmonic_log.setPlaceholderText("Optional completed selective Gaussian log")
        hybrid_layout.addRow("Transverse GVPT2", self.hybrid_anharmonic_log)
        self.hybrid_dvr_levels = QLineEdit()
        self.hybrid_dvr_levels.setPlaceholderText("Optional DVR/VCI level CSV")
        hybrid_layout.addRow("Variational levels", self.hybrid_dvr_levels)
        self.hybrid_checkpoint = QLineEdit()
        self.hybrid_checkpoint.setPlaceholderText("Checkpoint name for generated Gaussian input")
        hybrid_layout.addRow("Gaussian checkpoint", self.hybrid_checkpoint)
        self.hybrid_route = QLineEdit()
        self.hybrid_route.setPlaceholderText(
            "Electronic model/state route; omit Freq, Geom and Guess"
        )
        hybrid_layout.addRow("Gaussian route", self.hybrid_route)
        hybrid_action = QHBoxLayout()
        self.hybrid_run_button = QPushButton("Validate partition / assemble spectrum")
        self.hybrid_run_button.clicked.connect(self._run_hybrid_workflow)
        hybrid_action.addWidget(self.hybrid_run_button)
        self.hybrid_progress = QProgressBar()
        self.hybrid_progress.setRange(0, 0)
        self.hybrid_progress.setVisible(False)
        hybrid_action.addWidget(self.hybrid_progress, stretch=1)
        hybrid_layout.addRow(hybrid_action)
        self.hybrid_status = QLabel(
            "Choose the stationary Hessian and flanking path geometries. Keymaker will "
            "stop on an ambiguous or contaminated partition."
        )
        self.hybrid_status.setWordWrap(True)
        self.hybrid_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        hybrid_layout.addRow(self.hybrid_status)
        self.hybrid_box.setVisible(False)
        layout.addWidget(self.hybrid_box)

        footer = QHBoxLayout()
        self.project_label = QLabel("No project created yet")
        self.project_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        footer.addWidget(self.project_label, stretch=1)
        self.open_button = QPushButton("Open scientific workspace")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self._open_project)
        footer.addWidget(self.open_button)
        self.open_lock_studio_button = QPushButton("Open LOCK Studio")
        self.open_lock_studio_button.setEnabled(False)
        self.open_lock_studio_button.clicked.connect(self._open_lock_studio)
        footer.addWidget(self.open_lock_studio_button)
        layout.addLayout(footer)

    def _choose_base_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Choose MATRIX projects folder", self.base_dir.text()
        )
        if path:
            self.base_dir.setText(path)

    def _resume_project(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self,
            "Resume a Keymaker project",
            self.base_dir.text() or str(Path.home()),
        )
        if not path:
            return
        try:
            self.session = KeymakerSession.resume(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            QMessageBox.critical(self, "Cannot resume project", str(exc))
            return
        self._restore_resumed_session()

    def _restore_resumed_session(self) -> None:
        assert self.session.project_root is not None
        self.history = [
            f"{'Keymaker' if item.get('role') == 'assistant' else 'You'}\n{item.get('text', '')}"
            for item in self.session.transcript
        ]
        self.chat.setPlainText("\n\n".join(self.history))
        self.base_dir.setText(str(self.session.base_dir))
        self.base_dir.setEnabled(False)
        self.project_label.setText(str(self.session.project_root))
        self.open_button.setEnabled(True)
        self.open_lock_studio_button.setEnabled(self.open_tool_callback is not None)
        self.stage_label.setText(self._stage_text(self.session.stage))
        self._refresh_capability_controls()
        self._activate_executable_workflow(self.session.project_root)

    def _refresh_capability_controls(self) -> None:
        assert self.session.environment is not None
        self.runtime_capabilities = runtime_capabilities_from_environment(self.session.environment)
        self.optimization_resources.setText(self.runtime_capabilities.resource_summary)
        selected = self.optimization_backend.currentText()
        self.optimization_backend.blockSignals(True)
        self.optimization_backend.clear()
        self.optimization_backend.addItem("auto")
        for backend in self.runtime_capabilities.backends:
            self.optimization_backend.addItem(backend.key)
            index = self.optimization_backend.count() - 1
            self.optimization_backend.setItemData(
                index, f"{backend.label}: {backend.reason}", Qt.ToolTipRole
            )
            item = self.optimization_backend.model().item(index)
            if item is not None:
                item.setEnabled(backend.available)
        index = self.optimization_backend.findText(selected)
        self.optimization_backend.setCurrentIndex(max(0, index))
        self.optimization_backend.blockSignals(False)
        self._optimization_backend_changed(self.optimization_backend.currentText())
        self._optimization_composite_changed()

    def _render_end_to_end_description(self, _index: int = -1) -> None:
        self.end_to_end_description.setText(
            str(self.end_to_end_workflow.currentData(Qt.ToolTipRole) or "")
        )

    def _suggest_workflow_request(self) -> None:
        recipe = str(self.end_to_end_workflow.currentData() or "")
        try:
            request = suggested_workflow_request(recipe)
        except ValueError as exc:
            QMessageBox.warning(self, "Workflow unavailable", str(exc))
            return
        self.message.setText(request)
        self.message.setFocus()
        self._append(
            "Keymaker",
            "I prepared an editable request for the selected workflow. Replace the "
            "bracketed fields and review every scientific choice before sending it.",
        )

    def _send(self) -> None:
        text = self.message.text().strip()
        if not text:
            return
        requested_tool = requested_tool_window_key(text)
        if requested_tool is not None:
            self._append("You", text)
            self.message.clear()
            if self.session.project_root is None:
                self._append(
                    "Keymaker",
                    "Open or create a MATRIX project first; I will then open LOCK Studio "
                    "with that project and its current xyzin.",
                )
                return
            if self.open_tool_callback is None:
                self._append("Keymaker", "LOCK Studio is unavailable in this KEYMAKER host.")
                return
            self._open_lock_studio()
            self._append("Keymaker", "LOCK Studio opened with the current project.")
            return
        if self.session.project_root is None:
            try:
                self.session.set_base_dir(self.base_dir.text())
            except (OSError, RuntimeError, ValueError) as exc:
                self._append("Keymaker", str(exc))
                return
        self._append("You", text)
        self.message.clear()
        reply = self.session.answer(text)
        self._append("Keymaker", reply.text)
        self.stage_label.setText(self._stage_text(reply.stage))
        if reply.project_root is not None:
            self.project_label.setText(str(reply.project_root))
            self.open_button.setEnabled(True)
            self.open_lock_studio_button.setEnabled(self.open_tool_callback is not None)
            self.base_dir.setEnabled(False)
            self._activate_executable_workflow(reply.project_root)

    def _activate_executable_workflow(self, project_root: Path) -> None:
        if self.session.workflow_plan is None:
            return
        self._render_workflow_plan()
        recipe = self.session.workflow_plan.recipe_key
        self.workflow_box.setVisible(recipe == "structure_to_sonic")
        self.ring_box.setVisible(recipe == "ring_reconstruction")
        self.optimization_box.setVisible(recipe == "geometry_optimization")
        self.msr_box.setVisible(recipe == "msr_semiexperimental_refinement")
        self.hybrid_box.setVisible(recipe == "hybrid_anharmonic_spectroscopy")
        try:
            if recipe == "structure_to_sonic":
                self.structure_workflow = StructureToSonicWorkflow(project_root)
                self._render_structure_state(self.structure_workflow.state)
            elif recipe == "geometry_optimization":
                self.geometry_workflow = GeometryOptimizationWorkflow(project_root)
                self._render_geometry_state(self.geometry_workflow.state)
            elif recipe == "msr_semiexperimental_refinement":
                self.msr_workflow = MsrRefinementWorkflow(project_root)
                self._render_msr_state(self.msr_workflow.state)
            elif recipe == "hybrid_anharmonic_spectroscopy":
                self.hybrid_workflow = HybridAnharmonicWorkflow(project_root)
                self._render_hybrid_state(self.hybrid_workflow.state)
            elif recipe == "ring_reconstruction":
                self.ring_project_root = project_root
                self.ring_status.setText(
                    "Choose the complete molecular structure, ring index and N-3 CP target."
                )
        except (OSError, RuntimeError, ValueError) as exc:
            self._append("Keymaker", f"I could not initialize the executable workflow: {exc}")

    def _render_workflow_plan(self) -> None:
        plan = self.session.workflow_plan
        if plan is None:
            self.plan_box.setVisible(False)
            return
        self.plan_summary.setText(
            f"{plan.recipe_title} · {len(plan.steps)} verified step(s) · "
            "execution remains blocked until each required confirmation is recorded."
        )
        self.plan_table.setRowCount(len(plan.steps))
        for row, step in enumerate(plan.steps):
            values = (step.title, step.tool, step.action, step.status)
            for column, value in enumerate(values):
                self.plan_table.setItem(row, column, QTableWidgetItem(str(value)))
        self.plan_table.resizeColumnsToContents()
        if plan.steps:
            self.plan_table.selectRow(
                next(
                    (
                        index
                        for index, step in enumerate(plan.steps)
                        if step.status not in {"completed", "cancelled"}
                    ),
                    0,
                )
            )
        self.plan_box.setVisible(True)

    def _open_selected_plan_tool(self) -> None:
        plan = self.session.workflow_plan
        row = self.plan_table.currentRow()
        if plan is None or row < 0 or row >= len(plan.steps) or self.open_tool_callback is None:
            return
        step = plan.steps[row]
        try:
            tool_key = workflow_tool_window_key(step.tool)
        except KeyError as exc:
            QMessageBox.information(self, "No scientific panel", str(exc))
            return
        assert self.session.project_root is not None
        xyzin = self._current_xyzin()
        self.open_tool_callback(self.session.project_root, xyzin, tool_key)

    def _choose_structure_source(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose a molecular structure",
            str(Path.home()),
            (
                "Molecular structures (*.xyz *.xyzin *.sdf *.mol *.mol2 *.pdb *.cif "
                "*.gjf *.com *.log *.out);;All files (*)"
            ),
        )
        if path:
            self.structure_source.setText(path)
            self.smiles_source.clear()

    def _choose_ring_source(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose a complete substituted-ring structure",
            str(Path.home()),
            (
                "Molecular structures (*.xyz *.xyzin *.smi *.smiles *.sdf *.mol *.mol2 "
                "*.pdb *.cif *.gjf *.com *.log *.out);;All files (*)"
            ),
        )
        if path:
            self.ring_structure.setText(path)

    def _run_ring_reconstruction(self) -> None:
        source = self.ring_structure.text().strip()
        if not source or self.ring_project_root is None:
            QMessageBox.warning(
                self,
                "Incomplete ring reconstruction",
                "Choose a complete molecular structure first.",
            )
            return
        try:
            target = tuple(
                float(value) for value in self.ring_target_cp.text().replace(",", " ").split()
            )
            weights = tuple(
                float(value) for value in self.ring_angle_weights.text().replace(",", " ").split()
            )
            if not target:
                raise ValueError("The complete N-3 CP target is required")
            state = RingReconstructionWorkflow().run(
                RingReconstructionSettings(
                    source=Path(source),
                    target_cp_components=target,
                    output_dir=self.ring_project_root / "outputs" / "ring_reconstruction",
                    ring_index=self.ring_index.value() - 1,
                    angle_weights=weights,
                )
            )
        except (OSError, RuntimeError, ValueError, IndexError) as exc:
            QMessageBox.critical(self, "Ring reconstruction failed", str(exc))
            return
        outcome = "accepted" if state.accepted else "rejected by ORACLE validation"
        self.ring_status.setText(
            f"Complete reconstruction {outcome}.\nGeometry: {state.output_geometry}"
            f"\nAudit manifest: {state.manifest}"
        )
        if state.accepted:
            QMessageBox.information(
                self,
                "Complete ring reconstruction accepted",
                f"The complete molecular graph was preserved.\n\n{state.output_geometry}",
            )
        else:
            QMessageBox.warning(
                self,
                "Ring reconstruction rejected",
                "The result was written for audit, but it failed a frozen acceptance gate.",
            )

    def _choose_optimization_source(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose a molecular structure for LINK",
            str(Path.home()),
            "Molecular structures (*.xyz *.xyzin *.sdf *.mol *.mol2 *.pdb *.cif *.gjf *.com *.log *.out);;All files (*)",
        )
        if path:
            self.optimization_structure.setText(path)
            self.optimization_smiles.clear()

    def _choose_msr_source(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose the legacy MSR input",
            str(Path.home()),
            "MSR inputs (*.msr *.inp);;All files (*)",
        )
        if path:
            self.msr_source.setText(path)

    def _choose_optimization_force_field(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose an ARCHITECT/ZAFF force field",
            str(Path.home()),
            "ZAFF JSON (*.json);;All files (*)",
        )
        if path:
            self.optimization_force_field.setText(path)

    def _choose_optimization_zaff_library(self) -> None:
        path, _selected = QFileDialog.getOpenFileName(
            self,
            "Choose ZAFF library manifest",
            str(Path.home()),
            "JSON (*.json);;All files (*)",
        )
        if path:
            self.optimization_zaff_library.setText(path)

    def _choose_optimization_variables(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose LINK active variables",
            str(Path.home()),
            "JSON (*.json);;All files (*)",
        )
        if path:
            self.optimization_variables.setText(path)
            self.optimization_coordinates.clear()

    def _optimization_backend_changed(self, backend: str) -> None:
        if str(self.optimization_composite_method.currentData() or ""):
            return
        external = backend == "external"
        zaff = backend == "zaff"
        self.optimization_external_command.setEnabled(external)
        self.optimization_force_field.setEnabled(zaff)
        self.optimization_force_field_button.setEnabled(zaff)
        self.optimization_zaff_library.setEnabled(zaff)
        self.optimization_zaff_library_button.setEnabled(zaff)
        for widget in (self.optimization_method, self.optimization_basis, self.optimization_route):
            widget.setEnabled(not external and not zaff)
        self.optimization_gradient_mode.setEnabled(True)
        selected_machine = str(self.optimization_remote.currentData() or "")
        self.optimization_remote.clear()
        machines = self.runtime_capabilities.availability.remote_machines_for(
            "" if backend == "auto" else backend
        )
        for machine in machines:
            self.optimization_remote.addItem(machine, machine)
        selected_index = self.optimization_remote.findData(selected_machine)
        if selected_index >= 0:
            self.optimization_remote.setCurrentIndex(selected_index)
        self.optimization_execution.model().item(1).setEnabled(bool(machines))
        if not machines and self.optimization_execution.currentText() == "remote":
            self.optimization_execution.setCurrentText("local")
        self._optimization_gradient_mode_changed(self.optimization_gradient_mode.currentText())

    def _optimization_composite_changed(self, _index: int = -1) -> None:
        from .composite_menu import resolve_keymaker_composite_selection

        method = str(self.optimization_composite_method.currentData() or "")
        implementation_options = {
            "l2-mp2": (
                ("G16.C02 (default)", "g16-c02"),
                ("CFOUR · analytic", "analytic-cfour"),
                ("MOLPRO · analytic", "analytic-molpro"),
            ),
            "l2-f12": (
                ("ORCA (default)", "canonical-orca"),
                ("MOLPRO · CCSD(T*)-F12b", "canonical-molpro"),
            ),
            "pl2-f12": (
                ("DLPNO · ORCA (default)", "dlpno-orca"),
                ("PNO · MOLPRO", "pno-molpro"),
            ),
        }.get(method, ())
        previous = str(self.optimization_composite_implementation.currentData() or "")
        self.optimization_composite_implementation.blockSignals(True)
        self.optimization_composite_implementation.clear()
        for label, value in implementation_options:
            self.optimization_composite_implementation.addItem(label, value)
        previous_index = self.optimization_composite_implementation.findData(previous)
        if previous_index >= 0:
            self.optimization_composite_implementation.setCurrentIndex(previous_index)
        self.optimization_composite_implementation.blockSignals(False)
        has_implementations = bool(implementation_options)
        self.optimization_composite_implementation.setVisible(has_implementations)
        self.optimization_composite_implementation.setEnabled(has_implementations)
        selection = resolve_keymaker_composite_selection(
            method,
            (
                str(self.optimization_composite_implementation.currentData() or "")
                if has_implementations
                else ""
            ),
        )
        composite = selection is not None
        self.optimization_backend.setEnabled(not composite)
        self.optimization_scope.setEnabled(not composite)
        self.optimization_coordinates.setEnabled(not composite)
        self.optimization_variables.setEnabled(not composite)
        self.optimization_variables_button.setEnabled(not composite)
        self.optimization_fixed_atoms.setEnabled(not composite)
        for widget in (self.optimization_method, self.optimization_basis, self.optimization_route):
            widget.setEnabled(not composite)
        for widget in (
            self.optimization_gradient_mode,
            self.optimization_gradient_step,
            self.optimization_gradient_stencil,
        ):
            widget.setEnabled(not composite)
        if selection is None:
            self._optimization_backend_changed(self.optimization_backend.currentText())
            return
        backend_index = self.optimization_backend.findText(selection.program)
        if backend_index >= 0:
            self.optimization_backend.setCurrentIndex(backend_index)
        self.optimization_method.setText(selection.model)
        self.optimization_basis.setText(selection.basis)
        self.optimization_route.clear()
        if self.optimization_gradient_mode.findText(selection.gradient_mode) < 0:
            self.optimization_gradient_mode.addItem(selection.gradient_mode)
        self.optimization_gradient_mode.setCurrentText(selection.gradient_mode)
        self.optimization_gradient_step.setValue(selection.numerical_gradient_step_bohr)
        self.optimization_gradient_stencil.setCurrentText(selection.numerical_gradient_stencil)

    def _optimization_gradient_mode_changed(self, mode: str) -> None:
        enabled = mode == "numerical"
        self.optimization_gradient_step.setEnabled(enabled)
        self.optimization_gradient_stencil.setEnabled(enabled)
        self.optimization_backend_workers.setEnabled(True)

    def _optimization_step_model_changed(self, _index: int) -> None:
        # Matrix-free L-BFGS now supports accepted-state SMITH refreshes: the
        # tangent Hessian action is transported and GDIIS/L-BFGS history is
        # reset at each chart epoch. Keep the lifecycle option available for
        # both dense RFO and limited-memory ESALC optimization.
        self.optimization_chart_lifecycle.setEnabled(True)

    def _optimization_execution_changed(self, execution: str) -> None:
        self.optimization_remote.setEnabled(execution == "remote")

    def _optimization_scope_changed(self, scope: str) -> None:
        partial = scope == "partial ESALC"
        self.optimization_coordinates.setEnabled(partial)
        self.optimization_variables.setEnabled(partial)
        self.optimization_variables_button.setEnabled(partial)

    def _run_geometry_workflow(self) -> None:
        workflow = self.geometry_workflow
        if workflow is None:
            return
        if workflow.awaiting_confirmation:
            try:
                settings = self._geometry_settings()
                settings = workflow.prepare_qm_settings(settings)
            except BasisSetConfirmationRequired as exc:
                answer = QMessageBox.question(
                    self,
                    "Basis Set Exchange download required",
                    f"{exc}\n\nDownload and cache this basis automatically?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    self.optimization_status.setText(
                        "Basis Set Exchange download was not authorized; no calculation was started."
                    )
                    return
                try:
                    settings = replace(settings, basis_download_confirmed=True)
                    settings = workflow.prepare_qm_settings(settings)
                except (OSError, RuntimeError, ValueError) as retry_exc:
                    QMessageBox.critical(self, "Basis set unavailable", str(retry_exc))
                    return
            except (OSError, RuntimeError, ValueError) as exc:
                QMessageBox.critical(self, "Invalid LINK settings", str(exc))
                return
            try:
                prepared_launch = workflow.prepare_link_calculation(settings)
            except (OSError, RuntimeError, ValueError) as exc:
                QMessageBox.critical(self, "Invalid calculation launch plan", str(exc))
                return
            settings = prepared_launch.settings
            location = settings.remote_host if settings.execution == "remote" else "this machine"
            vpn = (
                "\n\nEnsure the required VPN is active before continuing."
                if settings.execution == "remote"
                else ""
            )
            launch_summary = "\n".join(calculation_launch_plan_lines(prepared_launch.launch_plan))
            answer = QMessageBox.question(
                self,
                "Authorize LINK calculation",
                (
                    f"Run LINK/{settings.backend} with {settings.method}/{settings.basis} "
                    f"on {location}? This may be computationally costly.\n\n"
                    f"{settings.backend_reason}"
                    f"\n\n{launch_summary}"
                    + (
                        f"\nBasis Set Exchange artifact: {settings.basis_file}"
                        if settings.basis_file
                        else ""
                    )
                    + vpn
                ),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                workflow.deny_link()
                self.optimization_status.setText(
                    "LINK was not authorized; no backend or remote connection was started."
                )
                return
            try:
                authorization = authorize_calculation_launch(
                    prepared_launch.launch_plan,
                    approved_plan_sha256=prepared_launch.launch_plan.sha256,
                    authorized_by="keymaker-user",
                )
                workflow.authorize_link(prepared_launch, authorization)
            except (OSError, RuntimeError, ValueError) as exc:
                QMessageBox.critical(self, "LINK could not start", str(exc))
                return
            self.optimization_timer.start()
            self._render_geometry_state(workflow.state)
            return
        structure = self.optimization_structure.text().strip()
        smiles = self.optimization_smiles.text().strip()
        if bool(structure) == bool(smiles):
            QMessageBox.warning(
                self,
                "Choose one molecular source",
                "Select one structure file or enter one SMILES string, but not both.",
            )
            return
        try:
            if structure:
                workflow.start_file(
                    structure,
                    stationary_point=str(self.optimization_stationary_point.currentData()),
                )
            else:
                workflow.start_smiles(
                    smiles,
                    stationary_point=str(self.optimization_stationary_point.currentData()),
                )
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.critical(self, "Workflow could not start", str(exc))
            return
        self.optimization_timer.start()
        self._render_geometry_state(workflow.state)

    def _geometry_settings(self) -> LinkOptimizationSettings:
        execution = self.optimization_execution.currentText()
        remote_host = ""
        remote_root = "~/MATRIX"
        if execution == "remote":
            if self.optimization_remote.currentIndex() < 0 or self.session.environment is None:
                raise ValueError("No enabled remote machine is configured by matrix-build")
            selected = str(self.optimization_remote.currentData())
            machine = next(
                (
                    item
                    for item in self.session.environment.remote_machines
                    if item.enabled and item.name == selected
                ),
                None,
            )
            if machine is None:
                raise ValueError("The selected remote machine is no longer configured")
            remote_host = machine.host
            remote_root = machine.remote_root
        scope = self.optimization_scope.currentText()
        coordinate_kind = "cartesian" if scope == "Cartesian" else "sonic"
        coordinates = tuple(
            item.strip() for item in self.optimization_coordinates.text().split(",") if item.strip()
        )
        variables = self.optimization_variables.text().strip()
        fixed_atom_text = self.optimization_fixed_atoms.text().replace(",", " ")
        fixed_atoms = tuple(int(value) for value in fixed_atom_text.split())
        if any(index <= 0 for index in fixed_atoms) or len(set(fixed_atoms)) != len(fixed_atoms):
            raise ValueError("Fixed atoms must be unique one-based indices")
        if scope == "partial ESALC" and bool(coordinates) == bool(variables):
            raise ValueError(
                "Partial optimization needs either active ESALC labels or one variable JSON"
            )
        if scope == "totally symmetric ESALC":
            from matrix_smith import read_gic_definition_from_xyzin
            from matrix_smith.symmetry_labels import total_symmetric_irrep

            prepared = Path(self.geometry_workflow.state.prepared_xyzin)
            definition = read_gic_definition_from_xyzin(prepared)
            totally_symmetric = total_symmetric_irrep(definition.point_group)
            coordinates = tuple(
                gic.name or gic.identifier
                for gic in definition.gics
                if gic.irrep == totally_symmetric
            )
            if not coordinates:
                raise ValueError("The frozen ESALC contract has no totally symmetric coordinates")
            variables = ""
        elif scope != "partial ESALC":
            coordinates = ()
            variables = ""
        from .composite_menu import resolve_keymaker_composite_selection

        composite = resolve_keymaker_composite_selection(
            str(self.optimization_composite_method.currentData() or ""),
            (
                str(self.optimization_composite_implementation.currentData() or "")
                if str(self.optimization_composite_method.currentData() or "")
                in {"l2-mp2", "l2-f12", "pl2-f12"}
                else ""
            ),
        )
        if composite is not None:
            coordinate_kind = "sonic"
            coordinates = ()
            variables = ""
            fixed_atoms = ()
        return LinkOptimizationSettings(
            stationary_point=str(self.optimization_stationary_point.currentData()),
            backend=(composite.selector if composite is not None else self.optimization_backend.currentText()),
            method=(composite.model if composite is not None else self.optimization_method.text().strip()),
            basis=(composite.basis if composite is not None else self.optimization_basis.text().strip()),
            route=("" if composite is not None else self.optimization_route.text().strip()),
            engine_command=("" if composite is not None else self.optimization_external_command.text().strip()),
            force_field=("" if composite is not None else self.optimization_force_field.text().strip()),
            zaff_library=("" if composite is not None else self.optimization_zaff_library.text().strip()),
            execution=execution,
            remote_host=remote_host,
            remote_root=remote_root,
            charge=self.optimization_charge.value(),
            multiplicity=self.optimization_multiplicity.value(),
            electronic_state=self.optimization_electronic_state.value(),
            excited_states=self.optimization_excited_states.value(),
            state_spin=self.optimization_state_spin.currentText(),
            freeze_core=(False if composite is not None else self.optimization_freeze_core.isChecked()),
            coordinate_kind=coordinate_kind,
            coordinates=coordinates,
            variables=variables,
            fixed_atoms=fixed_atoms,
            step_model=str(self.optimization_step_model.currentData()),
            lbfgs_history=self.optimization_lbfgs_history.value(),
            lbfgs_min_active_coordinates=self.optimization_lbfgs_min_rank.value(),
            lbfgs_dense_memory_limit_mb=self.optimization_lbfgs_memory.value(),
            optimizer_checkpoint_interval=self.optimization_checkpoint_interval.value(),
            chart_lifecycle=self.optimization_chart_lifecycle.isChecked(),
            max_steps=self.optimization_max_steps.value(),
            convergence=self.optimization_convergence.currentText(),
            core_valence_exponential=(
                composite.core_valence_exponential if composite is not None else False
            ),
            gradient_mode=(composite.gradient_mode if composite is not None else self.optimization_gradient_mode.currentText()),
            numerical_gradient_step_bohr=(composite.numerical_gradient_step_bohr if composite is not None else self.optimization_gradient_step.value()),
            numerical_gradient_stencil=(composite.numerical_gradient_stencil if composite is not None else self.optimization_gradient_stencil.currentText()),
            backend_workers=self.optimization_backend_threads.value(),
            fd_parallel_workers=self.optimization_backend_workers.value(),
            backend_memory_gb=self.optimization_backend_memory.value(),
        )

    def _poll_geometry_workflow(self) -> None:
        workflow = self.geometry_workflow
        if workflow is None:
            self.optimization_timer.stop()
            return
        was_active = workflow.active
        state = workflow.poll()
        self._render_geometry_state(state)
        if not workflow.active:
            self.optimization_timer.stop()
            if state.phase == "failed":
                QMessageBox.critical(self, "Geometry workflow stopped", state.last_error)
            elif was_active and state.phase == "completed":
                QMessageBox.information(
                    self,
                    "LINK optimization completed",
                    f"{state.message}\n\nFinal project: {state.optimized_xyzin}",
                )

    def _open_optimization_monitor(self) -> None:
        workflow = self.geometry_workflow
        if workflow is None or not workflow.state.link_run_directory:
            return
        if self.optimization_monitor is None:
            self.optimization_monitor = OptimizationMonitorDialog(
                workflow.state.link_run_directory,
                settings=workflow.state.settings,
                parent=self,
            )
        else:
            self.optimization_monitor.run_dir = Path(workflow.state.link_run_directory)
            self.optimization_monitor.settings = dict(workflow.state.settings)
            self.optimization_monitor.refresh()
        self.optimization_monitor.show()
        self.optimization_monitor.raise_()
        self.optimization_monitor.activateWindow()

    def _render_geometry_state(self, state: GeometryOptimizationState) -> None:
        active = bool(state.active_job_id)
        source_enabled = not active and state.phase not in {
            "awaiting_link_confirmation",
            "completed",
        }
        self.optimization_structure.setEnabled(source_enabled)
        self.optimization_smiles.setEnabled(source_enabled)
        self.optimization_stationary_point.setEnabled(source_enabled)
        self.optimization_run_button.setEnabled(not active and state.phase != "completed")
        self.optimization_progress.setVisible(active)
        self.optimization_monitor_button.setEnabled(bool(state.link_run_directory))
        if state.phase == "awaiting_link_confirmation":
            self.optimization_run_button.setText("Authorize and run LINK optimization")
        elif state.phase == "completed":
            self.optimization_run_button.setText("Optimization completed")
        else:
            self.optimization_run_button.setText("Prepare topology and ESALCs")
        self.optimization_status.setText(state.message)

    def _run_structure_workflow(self) -> None:
        workflow = self.structure_workflow
        if workflow is None:
            return
        structure = self.structure_source.text().strip()
        smiles = self.smiles_source.text().strip()
        if bool(structure) == bool(smiles):
            QMessageBox.warning(
                self,
                "Choose one molecular source",
                "Select one structure file or enter one SMILES string, but not both.",
            )
            return
        try:
            if structure:
                workflow.start_file(structure)
            else:
                workflow.start_smiles(smiles)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.critical(self, "Workflow could not start", str(exc))
            return
        self.workflow_timer.start()
        self._render_structure_state(workflow.state)

    def _poll_structure_workflow(self) -> None:
        workflow = self.structure_workflow
        if workflow is None:
            self.workflow_timer.stop()
            return
        state = workflow.poll()
        self._render_structure_state(state)
        if not workflow.active:
            self.workflow_timer.stop()
            if state.phase == "failed":
                QMessageBox.critical(self, "ORACLE → SMITH stopped", state.last_error)

    def _render_structure_state(self, state: StructureToSonicState) -> None:
        active = bool(state.active_job_id)
        self.structure_source.setEnabled(not active)
        self.smiles_source.setEnabled(not active)
        self.workflow_run_button.setEnabled(not active)
        self.workflow_progress.setVisible(active)
        self.view_sonic_button.setEnabled(state.phase in {"ready_to_visualize", "completed"})
        message = state.message
        if state.phase in {"ready_to_visualize", "completed"}:
            message += f"\nNative project: {state.xyzin}\nHuman report: {state.coordinate_report}"
        self.workflow_status.setText(message)

    def _run_msr_workflow(self) -> None:
        workflow = self.msr_workflow
        if workflow is None:
            return
        source = self.msr_source.text().strip()
        if not source:
            QMessageBox.warning(self, "Choose an MSR file", "Select the legacy MSR input first.")
            return
        try:
            exclusions = tuple(
                item.strip()
                for item in self.msr_excluded_constants.text().replace(";", ",").split(",")
                if item.strip()
            )
            workflow.start(
                source,
                fit_regularization_scale=float(self.msr_regularization_scale.value()),
                excluded_rotational_constants=exclusions,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.critical(self, "MORPHEUS workflow could not start", str(exc))
            return
        self.msr_timer.start()
        self._render_msr_state(workflow.state)

    def _poll_msr_workflow(self) -> None:
        workflow = self.msr_workflow
        if workflow is None:
            self.msr_timer.stop()
            return
        was_active = workflow.active
        state = workflow.poll()
        self._render_msr_state(state)
        if not workflow.active:
            self.msr_timer.stop()
            if state.phase == "failed":
                QMessageBox.critical(self, "MSR → MORPHEUS stopped", state.last_error)
            elif was_active and state.phase == "completed":
                QMessageBox.information(
                    self,
                    "Reliable semiexperimental structure completed",
                    f"{state.message}\n\nLaTeX: {state.latex_report}",
                )

    def _render_msr_state(self, state: MsrRefinementState) -> None:
        active = bool(state.active_job_id)
        self.msr_source.setEnabled(not active and state.phase != "completed")
        self.msr_regularization_scale.setEnabled(not active and state.phase != "completed")
        self.msr_excluded_constants.setEnabled(not active and state.phase != "completed")
        self.msr_run_button.setEnabled(not active and state.phase != "completed")
        self.msr_progress.setVisible(active)
        self.msr_run_button.setText(
            "Reliable MORPHEUS contract completed"
            if state.phase == "completed"
            else "Run MORPHEUS fit and delivery checks"
        )
        message = state.message
        if state.phase == "completed":
            message += (
                f"\nGeometry: {state.geometry}\nLaTeX: {state.latex_report}"
                f"\nPDF: {state.pdf_report}\nReliability: {state.reliability}"
                f"\nFree/constrained comparison: {state.fit_comparison}"
            )
        self.msr_status.setText(message)

    def _run_hybrid_workflow(self) -> None:
        workflow = self.hybrid_workflow
        if workflow is None:
            return
        lower = tuple(item.strip() for item in self.hybrid_lower.text().split(";") if item.strip())
        upper = tuple(item.strip() for item in self.hybrid_upper.text().split(";") if item.strip())
        if not self.hybrid_fchk.text().strip() or not lower or len(lower) != len(upper):
            QMessageBox.warning(
                self,
                "Incomplete path definition",
                "Provide one FCHK and equally many lower and upper path flanks.",
            )
            return
        try:
            workflow.start(
                HybridAnharmonicSettings(
                    fchk=self.hybrid_fchk.text().strip(),
                    path_pairs=tuple(zip(lower, upper, strict=True)),
                    anharmonic_log=self.hybrid_anharmonic_log.text().strip(),
                    dvr_levels=self.hybrid_dvr_levels.text().strip(),
                    checkpoint=self.hybrid_checkpoint.text().strip(),
                    route=self.hybrid_route.text().strip(),
                )
            )
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.critical(self, "Hybrid spectroscopy could not start", str(exc))
            return
        self.hybrid_timer.start()
        self._render_hybrid_state(workflow.state)

    def _poll_hybrid_workflow(self) -> None:
        workflow = self.hybrid_workflow
        if workflow is None:
            self.hybrid_timer.stop()
            return
        was_active = workflow.active
        state = workflow.poll()
        self._render_hybrid_state(state)
        if not workflow.active:
            self.hybrid_timer.stop()
            if state.phase == "failed":
                QMessageBox.critical(self, "Hybrid DVR/GVPT2 stopped", state.message)
            elif was_active and state.phase == "completed":
                QMessageBox.information(
                    self,
                    "Hybrid spectrum completed",
                    f"{state.message}\n\nReport: {state.report}",
                )

    def _render_hybrid_state(self, state: HybridAnharmonicState) -> None:
        active = bool(state.active_job_id)
        for widget in (
            self.hybrid_fchk,
            self.hybrid_lower,
            self.hybrid_upper,
            self.hybrid_anharmonic_log,
            self.hybrid_dvr_levels,
            self.hybrid_checkpoint,
            self.hybrid_route,
        ):
            widget.setEnabled(not active)
        self.hybrid_run_button.setEnabled(not active)
        self.hybrid_progress.setVisible(active)
        message = state.message
        if state.report:
            message += f"\nScientific report: {state.report}"
        if state.phase == "partitioned" and state.gaussian_input:
            message += f"\nPrepared transverse input: {state.gaussian_input}"
        self.hybrid_status.setText(message)

    def _view_sonic_motions(self) -> None:
        workflow = self.structure_workflow
        if workflow is None or workflow.xyzin is None or not workflow.ready_to_visualize:
            return
        try:
            self.motion_viewer = MotionViewerDialog(workflow.xyzin, self)
            workflow.mark_visualized()
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.critical(self, "Cannot open ESALC motions", str(exc))
            return
        self._render_structure_state(workflow.state)
        self.motion_viewer.show()
        self.motion_viewer.raise_()
        self.motion_viewer.activateWindow()

    def _append(self, speaker: str, text: str) -> None:
        self.history.append(f"{speaker}\n{text}")
        self.chat.setPlainText("\n\n".join(self.history))
        cursor = self.chat.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.chat.setTextCursor(cursor)

    def _open_project(self) -> None:
        if self.session.project_root is not None:
            self.open_project_callback(self.session.project_root, self._current_xyzin())

    def _open_lock_studio(self) -> None:
        if self.session.project_root is not None and self.open_tool_callback is not None:
            self.open_tool_callback(
                self.session.project_root,
                self._current_xyzin(),
                "rotational_spectroscopy",
            )

    def _current_xyzin(self) -> Path | None:
        if self.geometry_workflow is not None and self.geometry_workflow.completed:
            return self.geometry_workflow.final_xyzin
        if self.msr_workflow is not None and self.msr_workflow.completed:
            return Path(self.msr_workflow.state.xyzin)
        if self.structure_workflow is not None and self.structure_workflow.ready_to_visualize:
            return self.structure_workflow.xyzin
        if self.session.project_root is not None:
            candidates = sorted(self.session.project_root.rglob("*.xyzin"))
            if candidates:
                return candidates[-1]
        return None

    def closeEvent(self, event) -> None:
        self.workflow_timer.stop()
        self.optimization_timer.stop()
        self.msr_timer.stop()
        self.hybrid_timer.stop()
        if self.structure_workflow is not None:
            self.structure_workflow.close()
        if self.geometry_workflow is not None:
            self.geometry_workflow.close()
        if self.msr_workflow is not None:
            self.msr_workflow.close()
        if self.hybrid_workflow is not None:
            self.hybrid_workflow.close()
        super().closeEvent(event)

    @staticmethod
    def _stage_text(stage: str) -> str:
        if stage == "guide":
            return "Guided project · auditable phases"
        if stage == "complete":
            return "Guided project · ready for review"
        return f"Interview · {stage.replace('_', ' ')}"
