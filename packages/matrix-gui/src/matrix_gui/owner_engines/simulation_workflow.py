"""Conversational KEYMAKER simulation workflow.

This module owns the presentation-neutral state machine shared by the chat and
the Simulation panel.  Scientific work is represented by versioned requests;
SENTINEL, MIFUNE, CYPHER, LINK and ORACLE remain the owners of calculation,
clustering, optimization and PL1 refinement respectively.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import html
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping

from matrix_chem import read_xyz_atoms_coords, write_xyz
from matrix_chem.topology.elements import atomic_symbol
from matrix_core.workspace import slugify
from matrix_oracle import (
    plan_overlapping_population_fragments,
    standard_cm5_mayer_request,
)
from matrix_qm import GDV_L1_BASIS, GDV_L1_CHECKPOINT_ROUTE, GDV_L1_METHOD
from matrix_switch import NameResolutionError, parse_smiles, write_smiles

from ..molecule_commands import build_smiles_artifacts, resolve_name_to_smiles
from .simulation_boundary import resolve_boundary_contract
from ..atomic_io import atomic_json_write


SIMULATION_SESSION_SCHEMA = "matrix.keymaker.simulation_session.v1"
SIMULATION_REQUEST_SCHEMA = "matrix.keymaker.simulation_request.v1"
L0_METHOD = "B3LYP-6-31+G*+D3BJ"
L1_METHOD = f"{GDV_L1_METHOD}/{GDV_L1_BASIS}"
POPULATION_PROFILE = "ORACLE-CM5-MAYER-L0"
POPULATION_METHOD = "PBE0/def2-TZVP"


def perception_exploration_exploitation_protocol() -> dict[str, Any]:
    """Return KEYMAKER's shared staged search-and-refinement contract."""

    from matrix_core import calculation_execution_directive

    initial_hessian = calculation_execution_directive(
        "gaussian.initial_hessian.owner_selected.v1"
    )

    return {
        "schema": "matrix.keymaker.perception_exploration_exploitation.v1",
        "perception": {
            "owner": "ORACLE",
            "operations": [
                "molecular identity and topology",
                "symmetry, rings, synthons and chemically active sites",
                "CM5 charges and Mayer bond orders when required",
                "experiment-dependent continuous descriptors",
            ],
        },
        "exploration": {
            "owners": {
                "GENETIC_ALGORITHM": "SENTINEL",
                "MONTE_CARLO": "SENTINEL",
                "MOLECULAR_DYNAMICS": "MIFUNE",
                "structural_reduction": "CYPHER",
            },
            "initial_population_providers": [
                "random/hypercube",
                "scan",
                "docking",
                "experiment-guided sites",
                "orientation-stratified hybrid",
            ],
            "low_cost_model": "GFN-FF",
            "gfnff_geometry_optimization_before_l0": False,
            "retention": (
                "physical-energy and optional continuous experimental Pareto "
                "objectives with permutation-aware structural diversity"
            ),
        },
        "exploitation": {
            "owner": "shared geometry workflow coordinated by KEYMAKER",
            "sequence": [
                {
                    "stage": "L0_SINGLE_POINT",
                    "method": L0_METHOD,
                    "geometry": "untouched exploration candidate",
                    "purpose": "electronic-energy ranking",
                    "selection_after": {
                        "criterion": "relative L0 single-point energy",
                        "energy_window_kcal_mol": "request-defined",
                        "maximum_optimizations": ("optional explicit resource ceiling; no default"),
                        "queue_cardinality": "energy-dependent",
                    },
                },
                {
                    "stage": "L0_OPTIMIZATION",
                    "method": L0_METHOD,
                    "selection": (
                        "all candidates inside the declared L0 single-point energy window"
                    ),
                    "initial_hessian": initial_hessian.keyword,
                    "initial_hessian_directive": initial_hessian.directive_id,
                },
                {
                    "stage": "L0_STRUCTURAL_REDUCTION",
                    "owner": "CYPHER",
                    "criterion": "permutation-aware all-atom RMSD",
                },
                {
                    "stage": "L1_ENERGY_WINDOW",
                    "relative_energy_kcal_mol": 5.0,
                    "apply_after": "L0 structural reduction",
                },
                {
                    "stage": "L0_HARMONIC",
                    "method": L0_METHOD,
                    "acceptance": "all harmonic frequencies strictly positive",
                    "checkpoint_contains": ["L0 geometry", "L0 Hessian"],
                },
                {
                    "stage": "L1_OPTIMIZATION",
                    "method": L1_METHOD,
                    "initial_geometry": "L0 harmonic checkpoint",
                    "initial_hessian": "L0 harmonic checkpoint",
                    "gdv_route": GDV_L1_CHECKPOINT_ROUTE,
                    "fallback": (
                        f"{initial_hessian.keyword} only when "
                        f"{initial_hessian.allowed_conditions[1]}"
                    ),
                    "initial_hessian_directive": initial_hessian.directive_id,
                },
                {
                    "stage": "PL1",
                    "owner": "ORACLE",
                    "kind": "posterior-refinement",
                    "apply_after": "completed L1 optimization",
                },
                {
                    "stage": "L0_GVPT2",
                    "method": L0_METHOD,
                    "requires": "positive-frequency L0 minimum",
                    "products": [
                        "anharmonic frequencies",
                        "vibrational corrections to rotational constants",
                    ],
                    "execution_priority": "after L1 optimization and PL1",
                    "checkpoint_policy": (
                        "work on a copy; preserve the original harmonic checkpoint"
                    ),
                },
            ],
            "writer_policy": initial_hessian.writer_policy,
            "forbidden_initial_hessian_keywords": list(
                initial_hessian.forbidden_keywords
            ),
        },
    }


_SAMPLERS = {
    "GA": "GENETIC_ALGORITHM",
    "MC": "MONTE_CARLO",
    "MD": "MOLECULAR_DYNAMICS",
}
_DEFAULTS: dict[str, dict[str, Any]] = {
    "GENETIC_ALGORITHM": {
        "acceleration": "AUTO",
        "energy_level": "GFN-FF",
        "population_size": 64,
        "offspring_size": 64,
        "generations": 100,
        "islands": 4,
        "maximum_evaluations": 6400,
        "migration_interval": 10,
        "seed": 61453,
    },
    "MONTE_CARLO": {
        "acceleration": "AUTO",
        "energy_level": "GFN-FF",
        "steps": 10000,
        "walkers": 1,
        "temperature_kelvin": 298.15,
        "proposal_scale": 0.05,
        "seed": 61453,
    },
    "MOLECULAR_DYNAMICS": {
        "acceleration": "AUTO",
        "energy_level": "ZAFF",
        "steps": 100000,
        "timestep_femtosecond": 0.5,
        "temperature_kelvin": 298.15,
        "ensemble": "NVT",
        "connectivity_events": "OFF",
        "sample_every": 100,
        "checkpoint_every_steps": 500,
        "friction_per_femtosecond": 0.01,
        "pressure_atm": 1.0,
        "surface_tension_millinewton_per_meter": 0.0,
        "cell_move_every_steps": 10,
        "cell_equilibration_steps": 200,
        "maximum_log_volume_step": 0.002,
        "maximum_log_shape_step": 0.002,
        "shape_move_probability": 0.5,
        "target_volume_acceptance": 0.44,
        "target_shape_acceptance": 0.35,
        "charge_coupling": "OFF",
        "qm_charge_backend": "MATRIX-GFN2",
        "solvent_charge_response": "LOCAL_HBOND_CLOSED_FORM",
        "boundary_charge_correction": "ELLIPSOIDAL_MISSING_COORDINATION_C2",
        "charge_update_every_steps": 1,
        "charge_scf_tolerance_e": 1.0e-7,
        "charge_scf_maximum_iterations": 100,
        "charge_scf_mixing": 0.5,
        "charge_frequency_per_femtosecond": 0.25,
        "charge_friction_per_femtosecond": 0.05,
        "charge_fictitious_mass": 1000.0,
        "charge_temperature_kelvin": 1.0,
        "seed": 61453,
    },
}


def _electrostatic_coupling_contract(
    parameters: Mapping[str, Any],
    boundary: Mapping[str, Any],
    molecules: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Freeze the selectable QM/MM--ASC charge-update policy for owner engines."""

    mode = str(parameters.get("charge_coupling", "OFF")).strip().upper()
    if mode == "OFF":
        return {
            "schema": "matrix.keymaker.electrostatic_coupling.v1",
            "mode": "OFF",
        }
    if mode not in {"SCF", "EXTENDED_LAGRANGIAN"}:
        raise ValueError("charge_coupling must be OFF, SCF, or EXTENDED_LAGRANGIAN")
    if boundary.get("kind") == "none":
        raise ValueError("QM/MM--ASC charge coupling requires a sphere or ellipsoid boundary")
    if not molecules:
        raise ValueError("QM/MM--ASC charge coupling requires a solute molecule")
    charge = int(molecules[0].get("charge", 0))
    contract: dict[str, Any] = {
        "schema": "matrix.keymaker.electrostatic_coupling.v1",
        "mode": mode,
        "qm_region": {
            "selection": "first-molecule-type-first-instance",
            "molecule_index": 0,
            "total_charge_e": charge,
        },
        "qm_charge_update": {
            "backend": str(parameters.get("qm_charge_backend", "MATRIX-GFN2")),
            "execution": "resident-in-process",
            "population_export": "EVERY_POINT",
            "apoc_contract": "CM5_WHEN_DENSITY_AVAILABLE_OTHERWISE_BACKEND_CHARGES",
            "interval_steps": int(parameters.get("charge_update_every_steps", 1)),
        },
        "mm_response": {
            "model": str(
                parameters.get("solvent_charge_response", "LOCAL_HBOND_CLOSED_FORM")
            ),
            "fragment_charge_constraint": "EXACT",
            "qm_mm_charge_transfer": "PROJECT_TO_ZERO",
        },
        "boundary_response": {
            "model": str(
                parameters.get(
                    "boundary_charge_correction",
                    "ELLIPSOIDAL_MISSING_COORDINATION_C2",
                )
            ),
            "same_contract_for_teacher_and_runtime": True,
        },
        "asc": {
            "geometry_signature": str(
                dict(boundary.get("checkpoint_policy", {})).get(
                    "boundary_signature", ""
                )
            ),
            "coupling": "SOLUTE_PLUS_POLARIZED_MM",
        },
    }
    if mode == "SCF":
        contract["propagation"] = {
            "kind": "FITTED_CHARGE_MACROITERATION",
            "tolerance_e": float(parameters.get("charge_scf_tolerance_e", 1.0e-7)),
            "maximum_iterations": int(
                parameters.get("charge_scf_maximum_iterations", 100)
            ),
            "mixing": float(parameters.get("charge_scf_mixing", 0.5)),
        }
    else:
        contract["propagation"] = {
            "kind": "CONSTRAINED_EXTENDED_LAGRANGIAN_BAOAB",
            "frequency_per_femtosecond": float(
                parameters.get("charge_frequency_per_femtosecond", 0.25)
            ),
            "friction_per_femtosecond": float(
                parameters.get("charge_friction_per_femtosecond", 0.05)
            ),
            "fictitious_mass": float(parameters.get("charge_fictitious_mass", 1000.0)),
            "temperature_kelvin": float(
                parameters.get("charge_temperature_kelvin", 1.0)
            ),
            "update_hook": "MIFUNE_ON_STEP_COMPLETE",
        }
    return contract


def _default_parameters(sampler: str, molecule_count: int) -> dict[str, Any]:
    """Return scalable defaults without encoding any molecule-specific case."""

    defaults = dict(_DEFAULTS[sampler])
    if sampler != "GENETIC_ALGORITHM" or molecule_count <= 1:
        return defaults
    movable_fragments = max(1, int(molecule_count) - 1)
    islands = max(2, min(4, movable_fragments))
    population = 32
    generations = min(100, 30 + 10 * movable_fragments)
    defaults.update(
        {
            "population_size": population,
            "offspring_size": population,
            "generations": generations,
            "islands": islands,
            "maximum_evaluations": islands * population * (generations + 1),
            "migration_interval": 10,
        }
    )
    return defaults


@dataclass
class SimulationMolecule:
    label: str
    count: int = 1
    role: str = "auto"
    smiles: str = ""
    charge: int = 0
    multiplicity: int = 1
    source: str = ""
    preparation: str = ""
    xyz_path: str = ""
    svg_path: str = ""
    depiction_svg: str = ""
    cm5_status: str = ""
    mayer_status: str = ""
    preparation_path: str = ""
    observables_path: str = ""


@dataclass
class SimulationSession:
    schema: str = SIMULATION_SESSION_SCHEMA
    stage: str = "idle"
    sampler: str = ""
    molecule_count: int = 0
    molecules: list[SimulationMolecule] = field(default_factory=list)
    boundary: dict[str, Any] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    parameter_schema: list[dict[str, Any]] = field(default_factory=list)
    coordinates: list[dict[str, Any]] = field(default_factory=list)
    coordinate_structure: dict[str, Any] = field(default_factory=dict)
    search_mode: str = ""
    execution_mode: str = ""
    execution_reason: str = ""
    estimated_cost_units: float = 0.0
    structures_produced: int = 0
    clusters: list[dict[str, Any]] = field(default_factory=list)
    postoptimization_reduction: dict[str, Any] = field(default_factory=dict)
    convergence_diagnostics: dict[str, Any] = field(default_factory=dict)
    analysis_path: str = ""
    optimization_request_path: str = ""
    medoid_optimization: str = ""
    request_path: str = ""
    report_tex: str = ""
    report_pdf: str = ""
    report_manifest: str = ""
    export_path: str = ""
    job: dict[str, Any] = field(default_factory=dict)
    job_queue: list[dict[str, Any]] = field(default_factory=list)
    adapter: dict[str, Any] = field(default_factory=dict)
    cost_estimate: dict[str, Any] = field(default_factory=dict)
    execution_target: dict[str, Any] = field(default_factory=dict)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def simulation_intent(text: str) -> str | None:
    """Recognize an explicit natural-language GA, MC or MD request."""

    normalized = " ".join(str(text).upper().replace("-", " ").split())
    if re.search(
        r"\b(MICROSOLVAT(?:A|E|O|AZIONE)?|SOLVATA(?:RE|ZAFFE)?|"
        r"CLUSTER\s+DI\s+SOLVENTE)\b",
        normalized,
    ):
        return _SAMPLERS["GA"]
    if not re.search(r"\b(SIMULAZIONE|SIMULATION|SIMULA|RUN)\b", normalized):
        return None
    match = re.search(
        r"\b(GA|MC|MD|GENETIC(?: ALGORITHM)?|MONTE CARLO|MOLECULAR DYNAMICS|DINAMICA MOLECOLARE)\b",
        normalized,
    )
    if match is None:
        return ""
    value = match.group(1)
    if value.startswith("GENETIC"):
        return _SAMPLERS["GA"]
    if value == "MONTE CARLO":
        return _SAMPLERS["MC"]
    if value in {"MOLECULAR DYNAMICS", "DINAMICA MOLECOLARE"}:
        return _SAMPLERS["MD"]
    return _SAMPLERS[value]


class KeymakerSimulationWorkflow:
    """Persistent simulation interview and request compiler."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.session_dir = self.root / "keymaker-simulations"
        self.state_path = self.session_dir / "current-session.json"
        self.state = self._read() if self.state_path.is_file() else SimulationSession()
        self._recover_persisted_job()

    def reset(self, sampler: str = "") -> SimulationSession:
        normalized = _normalize_sampler(sampler) if sampler else ""
        self.state = SimulationSession(
            stage="molecule_count" if normalized else "sampler",
            sampler=normalized,
            message=(
                "Quante molecole contiene il sistema e quali sono? "
                "Puoi indicare anche le molteplicità, per esempio: "
                "`3 molecole: 2 acqua e 1 metanolo`."
                if normalized
                else "Quale simulazione vuoi eseguire: GA, MC o MD?"
            ),
        )
        self._write()
        return self.state

    def snapshot(self) -> dict[str, Any]:
        self._sync_molecular_preparations()
        from ..simulation_queue import SimulationQueue

        self.state.job_queue = SimulationQueue(
            self.session_dir / "simulation-queue.json"
        ).reconcile()
        if self.state.job.get("status_path"):
            from ..simulation_execution import recover_simulation_job

            try:
                latest = recover_simulation_job(self.state.job["status_path"])
            except (OSError, ValueError, json.JSONDecodeError):
                pass
            else:
                latest["status_path"] = self.state.job["status_path"]
                self.state.job = latest
                self.state.structures_produced = int(latest.get("structures_produced", 0))
                if latest.get("status") == "complete" and self.state.stage == "running":
                    output = str(latest.get("output", ""))
                    if output:
                        self._ingest_analysis(output)
                    else:
                        self.state.stage = "analysis_ready"
                        self.state.message = (
                            "La simulazione in background è terminata senza un archivio "
                            "analizzabile."
                        )
                        self._write()
                elif latest.get("status") == "interrupted":
                    self.state.stage = "interrupted"
                    self.state.message = str(latest.get("message", "simulazione interrotta"))
                    self._write()
        return self.state.to_dict()

    def answer(self, text: str) -> dict[str, Any] | None:
        intent = simulation_intent(text)
        if intent is not None and self.state.stage in {"idle", "complete", "failed"}:
            state = self.reset(intent) if intent else self.reset()
            return {"text": state.message, "kind": "simulation", "simulation": self.snapshot()}
        if self.state.stage == "idle":
            return None
        value = " ".join(str(text).strip().split())
        if not value:
            raise ValueError("simulation answer cannot be empty")
        handler = getattr(self, f"_answer_{self.state.stage}", None)
        if handler is None:
            return None
        handler(value)
        self._write()
        return {
            "text": self.state.message,
            "kind": "simulation",
            "simulation": self.snapshot(),
        }

    def update(self, action: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Apply one explicit panel action to the same conversational state."""

        if action == "start":
            self.reset(str(payload.get("sampler", "")))
        elif action == "molecules":
            self._set_molecules(
                int(payload.get("molecule_count", 0)),
                list(payload.get("molecules", [])),
            )
        elif action == "confirm_molecules":
            self._confirm_molecules(bool(payload.get("confirmed", False)))
        elif action == "boundary":
            self._set_boundary(payload)
        elif action == "parameters":
            self._set_parameters(payload)
        elif action == "refresh_preparation":
            self._refresh_preparation()
        elif action == "coordinates":
            self._set_coordinates(payload)
        elif action == "launch":
            self._compile_request()
        elif action == "execute":
            self._execute(payload)
        elif action == "retry_job":
            self._retry_interrupted_job()
        elif action == "queue_cancel":
            self._queue_cancel(str(payload.get("id", "")))
        elif action == "queue_retry":
            self._queue_retry(str(payload.get("id", "")))
        elif action == "queue_start":
            self._queue_start(
                str(payload.get("id", "")),
                approved_plan_sha256=str(payload.get("approved_plan_sha256", "")),
            )
        elif action == "analysis":
            self._ingest_analysis(str(payload.get("path", "")))
        elif action == "acknowledge":
            self._acknowledge()
        elif action == "medoid_optimization":
            self._set_medoid_optimization(
                str(payload.get("level", "none")),
                report_destination=str(payload.get("report_destination", "")),
            )
        elif action == "finalize":
            self._finalize(
                list(payload.get("results", [])),
                report_destination=str(payload.get("report_destination", "")),
            )
        elif action == "finalize_file":
            self._finalize_file(
                str(payload.get("path", "")),
                report_destination=str(payload.get("report_destination", "")),
            )
        elif action == "export":
            self._export(str(payload.get("destination", "")))
        elif action == "reset":
            self.state = SimulationSession()
        else:
            raise ValueError(f"unknown simulation action: {action}")
        self._write()
        return self.snapshot()

    def _acknowledge(self) -> None:
        status_path = str(self.state.job.get("status_path", ""))
        if not status_path:
            return
        from ..simulation_execution import acknowledge_notification

        latest = acknowledge_notification(status_path)
        latest["status_path"] = status_path
        self.state.job = latest

    def _recover_persisted_job(self) -> None:
        status_path = str(self.state.job.get("status_path", ""))
        if not status_path:
            return
        from ..simulation_execution import recover_simulation_job

        try:
            latest = recover_simulation_job(status_path)
        except (OSError, ValueError, json.JSONDecodeError):
            return
        latest["status_path"] = status_path
        self.state.job = latest
        if latest.get("status") == "interrupted":
            self.state.stage = "interrupted"
            self.state.message = str(latest.get("message", "simulazione interrotta"))
            self._write()

    def _retry_interrupted_job(self) -> None:
        if self.state.stage != "interrupted":
            raise ValueError("only an interrupted simulation can be retried")
        attempt = int(self.state.job.get("attempt", 1) or 1) + 1
        self.state.stage = "prepared"
        self._execute({"attempt": attempt})
        self.state.job["resumed_from_interruption"] = True

    def _execute(self, payload: Mapping[str, Any]) -> None:
        if self.state.stage not in {"prepared", "awaiting_authorization"}:
            raise ValueError("simulation request must be prepared before execution")
        from ..simulation_execution import launch_simulation_job
        from ..simulation_adapters import (
            adapter_command_for_request,
            write_adapter_plan,
        )

        adapter, command = adapter_command_for_request(self.state.request_path)
        self.state.adapter = adapter.to_dict()
        write_adapter_plan(self.state.request_path, adapter)
        authorization = self._simulation_launch_authorization(
            Path(self.state.request_path),
            tuple(command),
            payload,
        )
        if authorization is None:
            return
        foreground = self.state.execution_mode == "foreground"
        from ..simulation_queue import SimulationQueue

        queue = SimulationQueue(self.session_dir / "simulation-queue.json")
        entry = queue.update(
            self.state.request_path,
            status="starting",
            message="avvio del backend",
        )
        job = launch_simulation_job(
            self.state.request_path,
            command,
            foreground=foreground,
            attempt=int(payload.get("attempt", 1)),
            authorization=authorization,
        )
        status_path = str(Path(self.state.request_path).parent / "simulation-job.json")
        job["status_path"] = status_path
        self.state.job = job
        queue.update(
            entry["id"],
            status=str(job.get("status", "running")),
            message=str(job.get("message", "")),
        )
        if job.get("status") == "complete" and job.get("output"):
            self._ingest_analysis(str(job["output"]))
        else:
            self.state.stage = "running"
            self.state.message = (
                "Simulazione avviata in background; puoi continuare a usare KEYMAKER."
            )

    def _queue_cancel(self, identifier: str) -> None:
        from ..simulation_queue import SimulationQueue

        SimulationQueue(self.session_dir / "simulation-queue.json").cancel(identifier)
        self.state.message = "Job rimosso dalla coda prima dell'avvio."

    def _queue_retry(self, identifier: str) -> None:
        from ..simulation_queue import SimulationQueue

        SimulationQueue(self.session_dir / "simulation-queue.json").retry(identifier)
        self.state.message = "Job reinserito in coda con un nuovo tentativo."

    def _queue_start(
        self,
        identifier: str,
        *,
        approved_plan_sha256: str = "",
    ) -> None:
        from ..simulation_adapters import adapter_command_for_request, write_adapter_plan
        from ..simulation_execution import launch_simulation_job
        from ..simulation_queue import SimulationQueue

        queue = SimulationQueue(self.session_dir / "simulation-queue.json")
        runnable = queue.next_runnable()
        if runnable is None or runnable["id"] != identifier:
            raise ValueError("il job non è il prossimo eseguibile per la capacità disponibile")
        request = Path(runnable["request"])
        adapter, command = adapter_command_for_request(request)
        write_adapter_plan(request, adapter)
        authorization = self._simulation_launch_authorization(
            request,
            tuple(command),
            {"approved_plan_sha256": approved_plan_sha256},
        )
        if authorization is None:
            queue.update(
                identifier,
                status="awaiting_authorization",
                message="piano esatto in attesa di autorizzazione",
            )
            return
        queue.update(identifier, status="starting", message="avvio del backend")
        job = launch_simulation_job(
            request,
            command,
            foreground=False,
            attempt=int(runnable.get("attempt", 1)),
            authorization=authorization,
        )
        job["status_path"] = str(request.parent / "simulation-job.json")
        queue.update(identifier, status="running", message="backend attivo")
        if str(request) == self.state.request_path:
            self.state.adapter = adapter.to_dict()
            self.state.job = job
            self.state.stage = "running"
        self.state.message = (
            f"Job {identifier[:8]} avviato in background; la coda continuerà "
            "a conservarne stato, progressi e tentativi."
        )

    def _simulation_launch_authorization(
        self,
        request: Path,
        command: tuple[str, ...],
        payload: Mapping[str, Any],
    ) -> object | None:
        """Stage or authorize one immutable simulation-adapter launch."""

        from matrix_core import (
            CalculationResources,
            authorize_calculation_launch,
            calculation_launch_plan_lines,
        )
        from ..calculation_gateway import (
            authorize_gateway_environment,
            prepare_gateway_command,
        )

        request_payload = json.loads(request.read_text(encoding="utf-8"))
        protocol_id = str(request_payload.get("calculation_protocol", "")).strip()
        if not protocol_id:
            raise ValueError("simulation request has no calculation protocol")
        target = request_payload.get("execution", {}).get("target", {})
        if not isinstance(target, Mapping):
            target = {}
        prepared = prepare_gateway_command(
            protocol=protocol_id,
            command=command,
            backend=str(request_payload.get("sampler", "simulation")),
            input_path=request,
            resources=CalculationResources(
                process_count=1,
                threads_per_process=max(1, int(target.get("processors", 1) or 1)),
                memory_per_job_gb=max(0.1, float(target.get("memory_gb", 1.0) or 1.0)),
            ),
            host=str(target.get("host") or target.get("name") or "KEYMAKER host"),
            workdir=request.parent,
        )
        plan_path = request.with_name("calculation-launch-plan.json")
        atomic_json_write(plan_path, prepared.launch_plan.to_dict(), ensure_ascii=False)
        digest = str(payload.get("approved_plan_sha256", "")).strip().lower()
        if not digest:
            self.state.stage = "awaiting_authorization"
            self.state.job = {
                "status": "awaiting_authorization",
                "calculation_protocol": prepared.protocol_id,
                "plan_sha256": prepared.launch_plan.sha256,
                "plan_path": str(plan_path),
                "summary": list(calculation_launch_plan_lines(prepared.launch_plan)),
            }
            self.state.message = (
                "Il piano di simulazione esatto è pronto ma non autorizzato: "
                f"{prepared.launch_plan.sha256}."
            )
            return None
        launch_authorization = authorize_calculation_launch(
            prepared.launch_plan,
            approved_plan_sha256=digest,
            authorized_by="keymaker-user",
        )
        return authorize_gateway_environment(
            prepared,
            launch_authorization,
            bundle_path=request.with_name("calculation-authorization-bundle.json"),
        )

    def _answer_sampler(self, value: str) -> None:
        self.state.sampler = _normalize_sampler(value)
        self.state.stage = "molecule_count"
        self.state.message = (
            "Quante molecole contiene il sistema e quali sono? "
            "Esempio: `3 molecole: 2 acqua e 1 metanolo`."
        )

    def _answer_molecule_count(self, value: str) -> None:
        count, specs = _parse_molecule_statement(value)
        self._set_molecules(count, specs)

    def _answer_molecule_review(self, value: str) -> None:
        self._confirm_molecules(_affirmative(value))

    def _answer_boundary(self, value: str) -> None:
        normalized = value.casefold()
        if any(marker in normalized for marker in ("nessun", "isolat", "vuoto", "no npbc")):
            self._set_boundary({"kind": "none"})
            return
        if "sfer" in normalized:
            self._set_boundary({"kind": "sphere", "auto_dimensions": True})
            return
        if "elliss" in normalized or "ellipsoid" in normalized:
            self._set_boundary({"kind": "ellipsoid", "auto_dimensions": True})
            return
        raise ValueError("scegli NPBC assente, sfera CPCM o ellissoide CPCM")

    def _answer_parameters(self, value: str) -> None:
        if not _affirmative(value):
            raise ValueError("modifica i parametri nel pannello Simulazione e poi confermali")
        self._set_parameters({"accept_defaults": True})

    def _answer_coordinates(self, value: str) -> None:
        if not _affirmative(value):
            raise ValueError("seleziona singolarmente diedri e puckering nel pannello Simulazione")
        self._set_coordinates({"accepted": [item["id"] for item in self.state.coordinates]})

    def _answer_ready(self, value: str) -> None:
        if not _affirmative(value):
            self.state.message = "La simulazione resta pronta ma non è stata avviata."
            return
        self._compile_request()

    def _answer_medoid_optimization(self, value: str) -> None:
        normalized = value.upper().replace(" ", "")
        level = "L1" if "L1" in normalized else "L0" if "L0" in normalized else "none"
        self._set_medoid_optimization(level)

    def _set_molecules(self, molecule_count: int, raw_specs: list[Any]) -> None:
        if molecule_count < 1:
            raise ValueError("il numero totale di molecole deve essere positivo")
        specs = [_coerce_spec(item) for item in raw_specs]
        if not specs:
            raise ValueError("indica almeno una specie molecolare")
        if sum(int(item["count"]) for item in specs) != molecule_count:
            raise ValueError("la somma delle molteplicità non coincide col numero di molecole")
        molecules = [self._prepare_molecule(item) for item in specs]
        from .simulation_preparation import start_preparation

        for molecule in molecules:
            if not _preparation_complete(molecule):
                start_preparation(molecule.preparation_path)
        self.state.molecule_count = molecule_count
        self.state.molecules = molecules
        self.state.search_mode = (
            "conformational_search"
            if molecule_count == 1
            else "rigid_intramolecular_minimum_search"
        )
        self._update_execution_policy()
        self.state.stage = "molecule_review"
        library_count = sum(item.source.startswith("MATRIX resident") for item in molecules)
        l0_count = len(molecules) - library_count
        self.state.message = (
            f"Ho preparato {len(molecules)} specie per {molecule_count} unità totali: "
            f"{library_count} dalla libreria residente e {l0_count} da preparare a {L0_METHOD}. "
            "Le figure sono disponibili nel pannello. Posso proseguire?"
        )

    def _prepare_molecule(self, spec: Mapping[str, Any]) -> SimulationMolecule:
        label = str(spec.get("label", "")).strip()
        smiles = str(spec.get("smiles", "")).strip()
        resident = _resident_structure(label)
        if resident is not None:
            smiles = str(resident["smiles"])
            source = str(resident["source"])
            resident_observables = bool(resident.get("cm5_charges_e"))
            preparation = (
                "library"
                if resident_observables
                else "library geometry; CM5/Mayer single point required"
            )
            cm5_status = "resident" if resident_observables else "requested on resident geometry"
            mayer_status = "resident" if resident_observables else "requested on resident geometry"
        else:
            if not smiles:
                resolution = resolve_name_to_smiles(label)
                smiles = resolution.smiles
                source = resolution.source
            else:
                smiles = write_smiles(parse_smiles(smiles))
                source = "user SMILES"
            preparation = f"L0 optimization required: {L0_METHOD}"
            cm5_status = f"requested with {POPULATION_PROFILE} on L0 geometry"
            mayer_status = f"requested with {POPULATION_PROFILE} on L0 geometry"
        artifacts_root = self.session_dir / "molecules"
        _smi, xyz, svg = build_smiles_artifacts(
            smiles,
            workspace=artifacts_root,
            title=label,
        )
        preparation_path = xyz.parent / "preparation-request.json"
        observables_path = xyz.parent / "cm5-mayer.json"
        if resident is not None:
            atoms = tuple(atomic_symbol(int(value)) for value in resident["atomic_numbers"])
            write_xyz(
                xyz,
                atoms,
                resident["coordinates_angstrom"],
                comment=f"{label}; MATRIX resident library geometry",
            )
            if resident_observables:
                observables = {
                    "schema": "matrix.keymaker.cm5_mayer.v1",
                    "source": source,
                    "level": str(resident["cm5_level"]),
                    "cm5_charges_e": list(resident["cm5_charges_e"]),
                    "mayer_bond_orders": [
                        [int(left), int(right), float(order)]
                        for left, right, order in resident["bonds"]
                    ],
                }
                atomic_json_write(observables_path, observables)
                request = {
                    "schema": "matrix.keymaker.molecule_preparation.v1",
                    "status": "complete",
                    "source": source,
                    "geometry": str(xyz),
                    "observables": str(observables_path),
                    "optimization": "not-required-resident-structure",
                }
            else:
                population_request = standard_cm5_mayer_request(
                    accuracy_level="L0",
                    atomic_numbers=resident["atomic_numbers"],
                )
                population_request["profile"] = POPULATION_PROFILE
                population_request["geometry_source"] = "RESIDENT_LIBRARY_GEOMETRY"
                request = {
                    "schema": "matrix.keymaker.molecule_preparation.v1",
                    "status": "pending",
                    "source": source,
                    "geometry": str(xyz),
                    "optimization": "not-required-resident-structure",
                    "population": population_request,
                    "output": str(observables_path),
                }
        else:
            graph = parse_smiles(smiles)
            numbers = tuple(_atomic_number_from_symbol(atom.symbol) for atom in graph.atoms)
            population_request = standard_cm5_mayer_request(
                accuracy_level="L0",
                atomic_numbers=numbers,
            )
            population_request["profile"] = POPULATION_PROFILE
            population_request["geometry_source"] = "L0_OPTIMIZED_GEOMETRY"
            population_request["optimization_level"] = {
                "label": "L0",
                "method": L0_METHOD,
            }
            fragmentation = _population_fragmentation_contract(graph)
            request = {
                "schema": "matrix.keymaker.molecule_preparation.v1",
                "status": "pending",
                "source": source,
                "geometry_input": str(xyz),
                "optimization": {
                    "workflow": "matrix_gui.owner_engines.geometry_optimization",
                    "level": "L0",
                    "method": L0_METHOD,
                },
                "fragmentation": fragmentation,
                "population": population_request,
                "output": str(observables_path),
            }
        atomic_json_write(preparation_path, request)
        return SimulationMolecule(
            label=label,
            count=int(spec.get("count", 1)),
            role=str(spec.get("role", "auto")).strip().lower() or "auto",
            smiles=smiles,
            charge=int(spec.get("charge", 0)),
            multiplicity=int(spec.get("multiplicity", 1)),
            source=f"MATRIX resident {source}" if preparation == "library" else source,
            preparation=preparation,
            xyz_path=str(xyz),
            svg_path=str(svg),
            depiction_svg=svg.read_text(encoding="utf-8"),
            cm5_status=cm5_status,
            mayer_status=mayer_status,
            preparation_path=str(preparation_path),
            observables_path=(str(observables_path) if observables_path.is_file() else ""),
        )

    def _confirm_molecules(self, confirmed: bool) -> None:
        if not confirmed:
            self.state.stage = "molecule_count"
            self.state.message = "Indica nuovamente numero, specie e molteplicità."
            return
        self.state.stage = "boundary"
        self.state.message = (
            "Vuoi il sistema isolato senza NPBC oppure un confinamento CPCM "
            "sferico o ellissoidale? Le dimensioni CPCM saranno stimate "
            "automaticamente dall’inviluppo molecolare."
        )

    def _set_boundary(self, payload: Mapping[str, Any]) -> None:
        kind = str(payload.get("kind", "")).strip().lower()
        if kind not in {"none", "sphere", "ellipsoid"}:
            raise ValueError("boundary kind must be none, sphere, or ellipsoid")
        boundary: dict[str, Any] = {
            "kind": kind,
            "model": "isolated" if kind == "none" else "CPCM",
        }
        if kind != "none":
            boundary.update(
                {
                    "auto_dimensions": bool(payload.get("auto_dimensions", True)),
                    "padding_angstrom": float(payload.get("padding_angstrom", 4.0)),
                    "solvent_shell_count": int(payload.get("solvent_shell_count", 2)),
                    "end_clearance_angstrom": float(
                        payload.get("end_clearance_angstrom", 1.0)
                    ),
                    "packing_seed": int(payload.get("packing_seed", 61453)),
                    "solvent": str(payload.get("solvent", "water")),
                    "dielectric": payload.get("dielectric", "from-solvent-library"),
                    "safety_clearance_bohr": float(payload.get("safety_clearance_bohr", 1.0e-6)),
                    "constraint_safety_fraction": float(
                        payload.get("constraint_safety_fraction", 5.0e-4)
                    ),
                    "restitution": float(payload.get("restitution", 1.0)),
                    "maximum_collisions_per_drift": int(
                        payload.get("maximum_collisions_per_drift", 8)
                    ),
                    "allow_legacy_checkpoint_upgrade": bool(
                        payload.get(
                            "allow_reflecting_boundary_upgrade",
                            payload.get("allow_legacy_checkpoint_upgrade", False),
                        )
                    ),
                }
            )
        self.state.boundary = boundary
        self.state.parameters = _default_parameters(self.state.sampler, self.state.molecule_count)
        from ..simulation_parameters import parameter_schema

        self.state.parameter_schema = parameter_schema(self.state.sampler)
        self.state.stage = "parameters"
        self.state.message = (
            f"Parametri proposti: {json.dumps(self.state.parameters, ensure_ascii=False)}. "
            "Vanno bene?"
        )

    def _set_parameters(self, payload: Mapping[str, Any]) -> None:
        accepted = bool(payload.get("accept_defaults", False))
        supplied = payload.get("values", {})
        if supplied and not isinstance(supplied, Mapping):
            raise ValueError("simulation parameter values must be an object")
        from ..simulation_parameters import validate_parameters

        defaults = _default_parameters(self.state.sampler, self.state.molecule_count)
        parameters = validate_parameters(
            self.state.sampler,
            dict(supplied) if supplied else {},
            defaults=defaults,
        )
        if (
            self.state.sampler == "MOLECULAR_DYNAMICS"
            and parameters.get("connectivity_events") == "ON"
            and self.state.molecule_count != 1
        ):
            raise ValueError("gli eventi di connettività richiedono una sola molecola flessibile")
        if not accepted and not supplied:
            raise ValueError("provide changed values or accept the defaults")
        self.state.parameters = parameters
        self._update_execution_policy()
        if self.state.molecule_count == 1:
            if not _preparation_complete(self.state.molecules[0]):
                self.state.coordinates = []
                self.state.stage = "preparation_pending"
                self.state.message = (
                    "La preparazione L0 e CM5/Mayer deve terminare prima di "
                    "definire le coordinate. Quando è completa, aggiorna la "
                    "preparazione: ORACLE analizzerà la geometria effettiva e "
                    "SMITH produrrà le caselle SONIC definitive."
                )
            else:
                self._resolve_single_molecule_coordinates()
        else:
            self.state.coordinates = []
            self.state.stage = "ready"
            self.state.message = (
                "La ricerca userà pose intermolecolari mantenendo fissa la geometria "
                "intramolecolare. Posso avviare la simulazione?"
            )

    def _refresh_preparation(self) -> None:
        if self.state.stage != "preparation_pending":
            raise ValueError("molecular preparation is not awaiting refresh")
        molecule = self.state.molecules[0]
        if not _preparation_complete(molecule):
            raise ValueError("la preparazione L0/CM5/Mayer non è ancora completa")
        self._resolve_single_molecule_coordinates()

    def _sync_molecular_preparations(self) -> None:
        from .simulation_preparation import recover_preparation

        changed = False
        for molecule in self.state.molecules:
            if not molecule.preparation_path or _preparation_complete(molecule):
                continue
            try:
                status = recover_preparation(molecule.preparation_path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            changed = True
            if status.get("status") == "complete":
                request = json.loads(Path(molecule.preparation_path).read_text(encoding="utf-8"))
                molecule.xyz_path = str(
                    request.get("optimized_geometry") or request.get("geometry")
                )
                molecule.observables_path = str(request.get("observables", ""))
                molecule.preparation = f"complete: {L0_METHOD}"
                molecule.cm5_status = f"complete: {POPULATION_PROFILE}"
                molecule.mayer_status = f"complete: {POPULATION_PROFILE}"
        if (
            self.state.stage == "preparation_pending"
            and self.state.molecules
            and all(_preparation_complete(item) for item in self.state.molecules)
        ):
            self._resolve_single_molecule_coordinates()
            changed = True
        if changed:
            self._write()

    def _resolve_single_molecule_coordinates(self) -> None:
        molecule = self.state.molecules[0]
        self.state.coordinates = _definitive_coordinates(molecule)
        request = json.loads(Path(molecule.preparation_path).read_text(encoding="utf-8"))
        geometry = Path(str(request.get("optimized_geometry") or request.get("geometry")))
        elements, values, _comment = read_xyz_atoms_coords(geometry)
        self.state.coordinate_structure = {
            "elements": list(elements),
            "coordinates_angstrom": values.tolist(),
            "geometry": str(geometry.resolve()),
        }
        self.state.stage = "coordinates"
        self.state.message = (
            "Seleziona singolarmente i diedri e le coordinate di puckering "
            "da variare. Le caselle derivano dalla geometria preparata, "
            "dall’analisi ORACLE e dagli identificatori canonici SMITH/SONIC."
        )

    def _set_coordinates(self, payload: Mapping[str, Any]) -> None:
        accepted = {str(value) for value in payload.get("accepted", [])}
        known = {item["id"] for item in self.state.coordinates}
        if not accepted <= known:
            raise ValueError("unknown torsion or puckering coordinate")
        for item in self.state.coordinates:
            item["selected"] = item["id"] in accepted
        if known and not accepted:
            raise ValueError("select at least one conformational coordinate")
        self.state.stage = "ready"
        self.state.message = (
            f"Hai selezionato {len(accepted)} coordinate conformazionali"
            f"{' (la molecola non ha coordinate variabili)' if not known else ''}. "
            "Posso avviare la simulazione?"
        )

    def _compile_request(self) -> None:
        if self.state.stage != "ready":
            raise ValueError("the simulation interview is not ready")
        self._schedule_execution()
        job_name = slugify(f"{self.state.sampler}-{self.state.molecule_count}-molecules")
        run_dir = _unused_directory(self.session_dir / "runs" / job_name)
        run_dir.mkdir(parents=True)
        molecule_records = [asdict(item) for item in self.state.molecules]
        boundary_record = resolve_boundary_contract(
            self.state.boundary,
            molecule_records,
            self.state.sampler,
        )
        request = {
            "schema": SIMULATION_REQUEST_SCHEMA,
            "calculation_protocol": _simulation_calculation_protocol(self.state.sampler),
            "sampler": self.state.sampler,
            "molecule_count": self.state.molecule_count,
            "molecules": molecule_records,
            "preparation": {
                "library_precedence": ["ZAFF", "resident-solvent-reference"],
                "fallback_level": {"label": "L0", "method": L0_METHOD},
                "fragmentation": "backend-cost-and-capability",
                "required_observables": ["CM5_CHARGES", "MAYER_BOND_ORDERS"],
                "population_policy": {
                    "profile": POPULATION_PROFILE,
                    "method": POPULATION_METHOD,
                    "geometry_source": "L0_OPTIMIZED_GEOMETRY",
                    "relationship_to_geometry_level": ("separate-single-point-population-profile"),
                    "resident_data": ("reuse-with-original-provenance-no-level-relabeling"),
                },
            },
            "boundary": boundary_record,
            "parameters": self.state.parameters,
            "evaluation": _evaluation_contract(str(self.state.parameters["energy_level"])),
            "electrostatic_coupling": _electrostatic_coupling_contract(
                self.state.parameters,
                boundary_record,
                molecule_records,
            ),
            "search": {
                "mode": self.state.search_mode,
                "coordinates": [item for item in self.state.coordinates if item.get("selected")],
                "intramolecular_geometry": (
                    "variable" if self.state.molecule_count == 1 else "fixed"
                ),
                "pose_policy": {
                    "translation_coordinates": "spherical-shell",
                    "centroid_distance_bounds_angstrom": [2.6, 5.2],
                    "direction_measure": "uniform-solid-angle",
                    "rotation_coordinates": "exponential-map",
                    "maximum_rotation_degrees": 118.0,
                    "large_rotation_mapping": "smooth-radial-saturation",
                },
            },
            "analysis": {
                "backend": "CYPHER",
                "connectivity_events": {
                    "enabled": (
                        self.state.sampler == "MOLECULAR_DYNAMICS"
                        and self.state.parameters.get("connectivity_events") == "ON"
                    ),
                },
                "cluster_representative": "medoid",
                "structural_reduction": {
                    "owner": "CYPHER",
                    "stage": "post-window-candidate-reduction",
                    "producer": {
                        "GENETIC_ALGORITHM": "SENTINEL",
                        "MONTE_CARLO": "SENTINEL",
                        "MOLECULAR_DYNAMICS": "MIFUNE",
                    }[self.state.sampler],
                },
                "candidate_selection": {
                    "method": "pose_hybrid",
                    "source": "full-evaluated-archive",
                    "energy_window_kcal_mol": 10.0,
                    "maximum_candidates": 32,
                    "retain": [
                        "global-pareto-members",
                        "objective-extrema",
                        "geometry-diverse-low-energy-poses",
                    ],
                    "rmsd_threshold_angstrom": 0.30,
                    "permutation_aware": True,
                },
                "gfn2_refinement": {
                    "enabled": True,
                    "backend": "xTB",
                    "level": "GFN2-xTB",
                    "route": "--gfn 2 --opt",
                    "maximum_candidates": 32,
                    "postoptimization_rmsd_threshold_angstrom": 0.30,
                    "representative": "lowest-energy-member",
                    "permutation_aware": True,
                    "apply_postoptimization_energy_window": False,
                },
                "l0_candidate_selection": {
                    "source": "nonredundant-GFN2-xTB-minima",
                    "ranking": "GFN2-xTB-relative-energy",
                    "apply_gfn2_energy_window": False,
                    "policy": "retain-all-permutation-unique-minima",
                    "apply_before": "L0",
                },
                "live_counters": ["structures_produced", "accepted", "best_energy"],
                "pareto_objectives": [
                    {
                        "name": "physical-energy",
                        "source": "physical-energy",
                        "sense": "minimize",
                        "scale": 1.0,
                    },
                    {
                        "name": "hydrogen-bond-network",
                        "source": "feature:continuous-hydrogen-bond-coordination",
                        "sense": "maximize",
                        "scale": 1.0,
                    },
                    {
                        "name": "aromatic-hydrogen-bond-network",
                        "source": ("feature:continuous-aromatic-hydrogen-bond-coordination"),
                        "sense": "maximize",
                        "scale": 1.0,
                        "activation": "when-aromatic-rings-are-present",
                    },
                ],
            },
            "execution": {
                "mode": self.state.execution_mode,
                "reason": self.state.execution_reason,
                "estimated_cost_units": self.state.estimated_cost_units,
                "cost_estimate": self.state.cost_estimate,
                "target": self.state.execution_target,
                "notify_on_completion": self.state.execution_mode == "background",
                "auto_background_on_cost": True,
                "adapter_selection": {
                    "policy": "automatic-scientific-owner",
                    "GENETIC_ALGORITHM": "SENTINEL",
                    "MONTE_CARLO": "SENTINEL",
                    "MOLECULAR_DYNAMICS": "MIFUNE",
                    "energy_and_geometry_owner": "LINK/ZAFF",
                    "synthetic_results_allowed": False,
                },
            },
            "medoid_optimization": {
                "shared_workflow": "matrix_gui.owner_engines.geometry_optimization",
                "choices": {
                    "L0": [L0_METHOD],
                    "L1": [
                        L0_METHOD,
                        "L0 harmonic minimum validation",
                        L1_METHOD,
                        "ORACLE PL1 posterior refinement",
                        "L0 GVPT2 spectroscopy",
                    ],
                },
                "perception_exploration_exploitation": (
                    perception_exploration_exploitation_protocol()
                ),
            },
            "report": {
                "formats": ["latex", "pdf"],
                "destination": str(Path.home() / "Desktop"),
                "destination_policy": "keymaker-execution-host-local-desktop",
            },
        }
        target = run_dir / "simulation-request.json"
        atomic_json_write(target, request, ensure_ascii=False)
        self.state.request_path = str(target)
        from ..simulation_queue import SimulationQueue

        queue = SimulationQueue(self.session_dir / "simulation-queue.json")
        queue.enqueue(
            target,
            sampler=self.state.sampler,
            execution_target=self.state.execution_target,
        )
        self.state.job_queue = queue.entries()
        self.state.stage = "prepared"
        self.state.message = (
            f"Richiesta verificabile preparata per esecuzione {self.state.execution_mode}: "
            f"{target}. Destinazione: "
            f"{self.state.execution_target.get('name', 'KEYMAKER host')}. "
            "Il contatore partirà quando il backend prende in carico il job."
        )

    def _schedule_execution(self) -> None:
        from ..capabilities import load_runtime_capabilities
        from ..simulation_scheduler import (
            choose_execution_target,
            configured_machine_probes,
        )
        from ..simulation_hardware import choose_simulation_hardware

        capabilities = load_runtime_capabilities(self.root)
        advertised_capabilities = {
            capability
            for package in capabilities.packages
            if package.local_ready
            for capability in package.contract.capabilities
        }
        if capabilities.environment.local_limits.gpu_count < 1:
            advertised_capabilities.discard("GPU_DYNAMICS_ACCELERATION")
        if capabilities.environment.local_limits.neural_engine_count < 1:
            advertised_capabilities.discard("NEURAL_ENGINE_DYNAMICS_ACCELERATION")
        remotes = configured_machine_probes(capabilities.environment, self.root)
        hardware = choose_simulation_hardware(
            self.state.parameters.get("acceleration", "AUTO"),
            sampler=self.state.sampler,
            capabilities=advertised_capabilities
            | {
                capability
                for remote in remotes
                for capability in remote.capabilities
            },
        )
        limits = capabilities.environment.local_limits
        active_jobs = 0
        for path in self.session_dir.glob("runs/*/simulation-job.json"):
            try:
                status = json.loads(path.read_text(encoding="utf-8")).get("status")
            except (OSError, json.JSONDecodeError):
                continue
            active_jobs += int(status in {"queued", "running"})
        target = choose_execution_target(
            self.state.cost_estimate,
            execution_mode=self.state.execution_mode,
            local_processors=limits.processors,
            local_memory_gb=limits.memory_gb,
            local_active_jobs=active_jobs,
            local_max_concurrent_jobs=limits.max_concurrent_jobs,
            remotes=remotes,
            local_capabilities=tuple(sorted(advertised_capabilities)),
            required_capabilities=((hardware.capability,) if hardware.capability else ()),
        )
        self.state.execution_target = target.to_dict()
        self.state.execution_target["hardware"] = hardware.to_dict()

    def _update_execution_policy(self) -> None:
        atom_units = 0
        preparation_count = 0
        for molecule in self.state.molecules:
            atom_units += len(parse_smiles(molecule.smiles).atoms) * molecule.count
            if molecule.preparation.startswith("L0 optimization"):
                preparation_count += 1
        effort = self.state.parameters.get(
            "maximum_evaluations",
            self.state.parameters.get("steps", 1000),
        )
        from ..simulation_cost import estimate_simulation_cost

        estimate = estimate_simulation_cost(
            self.session_dir,
            sampler=self.state.sampler,
            atom_units=atom_units,
            molecular_units=self.state.molecule_count,
            preparation_count=preparation_count,
            effort=effort,
            coordinate_count=len(self.state.coordinates),
        )
        self.state.cost_estimate = estimate.to_dict()
        self.state.estimated_cost_units = estimate.work_units
        expensive = estimate.upper_seconds > estimate.foreground_limit_seconds
        self.state.execution_mode = (
            "background" if self.state.molecule_count > 3 or expensive else "foreground"
        )
        if self.state.molecule_count > 3:
            self.state.execution_reason = "more-than-three-molecular-units"
        elif expensive:
            self.state.execution_reason = "calibrated-runtime-threshold"
        else:
            self.state.execution_reason = "small-system-interactive-default"

    def _ingest_analysis(self, path: str) -> None:
        source = Path(path).expanduser().resolve()
        from .exploration_view import analyze_exploration_archive

        result = analyze_exploration_archive(source)
        from .simulation_diagnostics import analyze_convergence

        self.state.convergence_diagnostics = analyze_convergence(source)
        self.state.analysis_path = str(source)
        self.state.structures_produced = int(result["sample_count"])
        self.state.clusters = list(result["medoids"])
        elapsed = float(self.state.job.get("elapsed_seconds", 0.0) or 0.0)
        if elapsed > 0 and self.state.cost_estimate:
            from ..simulation_cost import record_cost_observation

            record_cost_observation(
                self.session_dir,
                request_path=self.state.request_path,
                sampler=self.state.sampler,
                work_units=float(self.state.cost_estimate["work_units"]),
                elapsed_seconds=elapsed,
            )
        self.state.stage = "medoid_optimization"
        self.state.message = (
            f"La simulazione ha prodotto {result['sample_count']} strutture e "
            f"CYPHER le ha ridotte a {result['structurally_unique_count']} "
            f"famiglie strutturali e ha trovato "
            f"{result['cluster_count']} cluster. "
            "Diagnostica: "
            f"{self.state.convergence_diagnostics['verdict']}. "
            "Vuoi ottimizzare i medoidi? Propongo L0 oppure L1 "
            "(L0 → L1 → PL1)."
        )

    def _set_medoid_optimization(
        self,
        level: str,
        *,
        report_destination: str = "",
    ) -> None:
        normalized = str(level).strip().upper()
        if normalized not in {"NONE", "L0", "L1"}:
            raise ValueError("medoid optimization must be none, L0, or L1")
        self.state.medoid_optimization = normalized.lower() if normalized == "NONE" else normalized
        if normalized == "NONE":
            self._write_report(report_destination)
            return
        backend_validation: dict[str, Any] = {}
        if normalized == "L1":
            from .geometry_optimization import validate_optimization_level

            validation = validate_optimization_level("L1")
            backend_validation = validation.to_dict()
            if not validation.available:
                self.state.stage = "optimization_unavailable"
                self.state.message = (
                    f"L1 non è disponibile: {validation.reason}. "
                    "Puoi scegliere L0 o concludere senza ottimizzazione."
                )
                return
        request = {
            "schema": "matrix.keymaker.medoid_optimization_request.v1",
            "source_simulation_request": self.state.request_path,
            "analysis": self.state.analysis_path,
            "medoids": self.state.clusters,
            "shared_workflow": "matrix_gui.owner_engines.geometry_optimization",
            "backend_validation": backend_validation,
            "perception_exploration_exploitation": (perception_exploration_exploitation_protocol()),
            "post_stage_analysis": {
                "owner": "CYPHER",
                "operation": "permutation-aware-structural-reduction",
                "rmsd_threshold_angstrom": 0.35,
                "equivalent_terminal_atoms": "infer-from-covalent-graph",
                "equivalent_fragments": "infer-from-molecular-identity",
                "hydrogen_bond_descriptor": (
                    "continuous; never used as a hard topological partition"
                ),
                "apply_after": ["L0", "L1", "PL1"],
            },
            "sequence": (
                [{"stage": "L0_OPTIMIZATION", "level": "L0", "method": L0_METHOD}]
                if normalized == "L0"
                else perception_exploration_exploitation_protocol()["exploitation"]["sequence"]
            ),
        }
        target = Path(self.state.request_path).parent / "medoid-optimization-request.json"
        atomic_json_write(target, request, ensure_ascii=False)
        self.state.optimization_request_path = str(target)
        self.state.stage = "optimization_prepared"
        self.state.message = (
            f"Preparato il workflow condiviso di ottimizzazione dei medoidi: {target}."
        )

    def _finalize(
        self,
        results: list[Any],
        *,
        report_destination: str = "",
    ) -> None:
        if self.state.stage not in {"medoid_optimization", "optimization_prepared"}:
            raise ValueError("simulation is not ready for final reporting")
        if results:
            normalized: list[dict[str, Any]] = []
            for value in results:
                if not isinstance(value, Mapping):
                    raise ValueError("each medoid result must be an object")
                normalized.append(dict(value))
            from matrix_cypher import reduce_optimized_structure_records

            reduction = reduce_optimized_structure_records(
                normalized,
                [asdict(molecule) for molecule in self.state.molecules],
                rmsd_threshold_angstrom=0.35,
            )
            self.state.clusters = [dict(item) for item in reduction.records]
            self.state.postoptimization_reduction = {
                "owner": "CYPHER",
                "applied": reduction.applied,
                "original_count": reduction.original_count,
                "unique_count": reduction.unique_count,
                "duplicate_count": reduction.original_count - reduction.unique_count,
                "rmsd_threshold_angstrom": reduction.rmsd_threshold_angstrom,
                "reason": reduction.reason,
            }
        self._write_report(report_destination)

    def _finalize_file(self, path: str, *, report_destination: str = "") -> None:
        source = Path(path).expanduser().resolve()
        payload = json.loads(source.read_text(encoding="utf-8"))
        results = payload.get("results") if isinstance(payload, Mapping) else None
        if not isinstance(results, list):
            raise ValueError("medoid optimization result must contain a results list")
        self._finalize(results, report_destination=report_destination)

    def _export(self, destination: str) -> None:
        from ..simulation_export import export_simulation_project

        root = Path(destination).expanduser().resolve() if destination else Path.home() / "Desktop"
        self.state.export_path = str(
            export_simulation_project(
                self.state.to_dict(),
                session_state_path=self.state_path,
                destination=root,
            )
        )
        self.state.message = f"Progetto autosufficiente esportato: {self.state.export_path}."

    def _write_report(self, destination: str) -> None:
        root = (
            Path(destination).expanduser().resolve() if destination else (Path.home() / "Desktop")
        )
        artifacts = _write_rich_report(root, self.state)
        self.state.report_tex = str(artifacts["tex"])
        self.state.report_pdf = str(artifacts["pdf"])
        self.state.report_manifest = str(artifacts["manifest"])
        self.state.stage = "complete"
        self.state.message = (
            f"Report completato: {artifacts['tex']}, {artifacts['pdf']} e {artifacts['manifest']}."
        )

    def _read(self) -> SimulationSession:
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if payload.get("schema") != SIMULATION_SESSION_SCHEMA:
            raise ValueError("unsupported KEYMAKER simulation session")
        payload["molecules"] = [SimulationMolecule(**item) for item in payload.get("molecules", [])]
        return SimulationSession(**payload)

    def _write(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_write(self.state_path, self.state.to_dict(), ensure_ascii=False)


def _normalize_sampler(value: str) -> str:
    normalized = str(value).strip().upper().replace("-", " ").replace("_", " ")
    aliases = {
        "GA": "GENETIC_ALGORITHM",
        "GENETIC": "GENETIC_ALGORITHM",
        "GENETIC ALGORITHM": "GENETIC_ALGORITHM",
        "MC": "MONTE_CARLO",
        "MONTE CARLO": "MONTE_CARLO",
        "MD": "MOLECULAR_DYNAMICS",
        "MOLECULAR DYNAMICS": "MOLECULAR_DYNAMICS",
        "DINAMICA MOLECOLARE": "MOLECULAR_DYNAMICS",
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError("scegli GA, MC o MD") from exc


def _simulation_calculation_protocol(sampler: str) -> str:
    return {
        "GENETIC_ALGORITHM": "sampling.conformer.v1",
        "MONTE_CARLO": "sampling.monte_carlo.v1",
        "MOLECULAR_DYNAMICS": "sampling.molecular_dynamics.v1",
    }[_normalize_sampler(sampler)]


def _evaluation_contract(level: str) -> dict[str, Any]:
    normalized = str(level).strip()
    if normalized == "GFN-FF":
        return {
            "level": normalized,
            "owner": "LINK",
            "backend": "xTB",
            "route": "--gfnff",
            "properties": ["energy"],
        }
    if normalized == "GFN2-xTB":
        return {
            "level": normalized,
            "owner": "LINK",
            "backend": "xTB",
            "route": "--gfn 2",
            "properties": ["energy"],
        }
    if normalized == "ZAFF":
        return {
            "level": normalized,
            "owner": "ZAFF",
            "backend": "resident-potential",
            "properties": ["energy", "gradient"],
        }
    raise ValueError(f"unsupported simulation energy level: {level}")


def _parse_molecule_statement(value: str) -> tuple[int, list[dict[str, Any]]]:
    match = re.search(r"\b(\d+)\s*(?:molecol\w*)?\s*[:;,]?\s*(.*)", value, re.I)
    if match is None:
        raise ValueError("indica il numero totale e le specie molecolari")
    count = int(match.group(1))
    remainder = match.group(2).strip()
    remainder = re.sub(r"^(?:molecol\w*)?\s*[:;,]?\s*", "", remainder, flags=re.I)
    parts = [
        item.strip(" .")
        for item in re.split(r"\s*(?:,|;|\be\b|\band\b|\+)\s*", remainder, flags=re.I)
        if item.strip(" .")
    ]
    specs: list[dict[str, Any]] = []
    for part in parts:
        item = re.match(r"(?:(\d+)\s*(?:x\s*)?)?(.+)", part)
        assert item is not None
        specs.append({"count": int(item.group(1) or 1), "label": item.group(2).strip()})
    return count, specs


def _coerce_spec(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        return {"label": value.strip(), "count": 1}
    if not isinstance(value, Mapping):
        raise ValueError("each molecule must be a name/SMILES object")
    label = str(value.get("label") or value.get("name") or value.get("smiles") or "").strip()
    if not label:
        raise ValueError("each molecular species needs a label or SMILES")
    count = int(value.get("count", 1))
    if count < 1:
        raise ValueError("molecular multiplicity must be positive")
    return {
        "label": label,
        "count": count,
        "smiles": str(value.get("smiles", "")).strip(),
        "charge": int(value.get("charge", 0)),
        "multiplicity": int(value.get("multiplicity", 1)),
        "role": str(value.get("role", "auto")).strip().lower() or "auto",
    }


def _resident_structure(label: str) -> dict[str, Any] | None:
    aliases = {
        "imidazolo": "imidazole",
        "metanolo": "methanol",
        "acetonitrilo": "acetonitrile",
        "acetonitrile": "acetonitrile",
        "cloroformio": "chloroform",
        "tetracloruro di carbonio": "carbon_tetrachloride",
    }
    requested = aliases.get(label.strip().casefold(), label)
    if str(requested).strip().casefold() in {"water", "acqua", "h2o"}:
        from matrix_zaff.tip3p_fb import tip3p_fb_parameters

        water = tip3p_fb_parameters()
        coordinates = water.reference_geometry_bohr() / 1.8897261254578281
        return {
            "smiles": "O",
            "source": "ZAFF resident TIP3P-FB water geometry",
            "atomic_numbers": [8, 1, 1],
            "coordinates_angstrom": coordinates.tolist(),
        }
    try:
        from matrix_zaff.solvent_library import glob_solvent_model

        model = glob_solvent_model(requested)
    except (ImportError, KeyError, ValueError):
        try:
            from matrix_morpheus import load_se_reference_library
            from matrix_switch import resolve_name

            normalized = str(requested).strip().casefold().replace(" ", "_")
            reference = next(
                item
                for item in load_se_reference_library()
                if normalized in {item.slug.casefold(), item.name.casefold().replace(" ", "_")}
            )
            atoms, coordinates, _comment = read_xyz_atoms_coords(reference.path)
            resolution = resolve_name(str(requested), allow_remote=False)
            return {
                "smiles": resolution.smiles,
                "source": f"MORPHEUS resident SE geometry:{reference.slug}",
                "atomic_numbers": [_atomic_number_from_symbol(symbol) for symbol in atoms],
                "coordinates_angstrom": coordinates.tolist(),
            }
        except (ImportError, KeyError, NameResolutionError, StopIteration, ValueError):
            return None
    force_field = model.with_cm5_charges()
    return {
        "smiles": str(model.record["canonical_smiles"]),
        "source": f"ZAFF solvent library:{model.name}",
        "atomic_numbers": force_field.atomic_numbers.tolist(),
        "coordinates_angstrom": model.reference_coordinates_angstrom.tolist(),
        "cm5_charges_e": force_field.cm5_charges_e.tolist(),
        "cm5_level": force_field.provenance["cm5_level"],
        "bonds": list(force_field.bonds),
    }


def _atomic_number_from_symbol(symbol: str) -> int:
    from matrix_chem.topology.elements import atomic_number

    value = atomic_number(symbol)
    if value is None or value < 1:
        raise ValueError(f"unknown element in molecular preparation: {symbol}")
    return int(value)


def _write_rich_report(
    root: Path,
    state: SimulationSession,
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    report_dir = _unused_directory(root / "MATRIX-simulation-report")
    report_dir.mkdir()
    tex = report_dir / "matrix-simulation-report.tex"
    pdf = tex.with_suffix(".pdf")
    manifest = report_dir / "matrix-simulation-report.json"
    figures = _write_medoid_figure_pdfs(report_dir, state.clusters)
    created = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    source_artifacts = _report_artifact_records(state)
    target = state.execution_target
    estimate = state.cost_estimate
    molecule_rows = [
        " & ".join(
            (
                str(item.count),
                _latex(item.label),
                rf"\texttt{{{_latex(item.smiles)}}}",
                f"{item.charge}/{item.multiplicity}",
                _latex(item.source),
                _latex(item.preparation),
            )
        )
        + r" \\"
        for item in state.molecules
    ]
    parameter_rows = [
        rf"\texttt{{{_latex(str(key))}}} & {_latex(str(value))} \\"
        for key, value in sorted(state.parameters.items())
    ]
    coordinate_rows = [
        " & ".join(
            (
                rf"\texttt{{{_latex(str(item.get('id', '')))}}}",
                _latex(str(item.get("kind", ""))),
                _latex(str(item.get("label", ""))),
            )
        )
        + r" \\"
        for item in state.coordinates
        if item.get("selected")
    ]
    cluster_rows = [
        " & ".join(
            _latex(str(item.get(key, "-")))
            for key in ("cluster", "population", "sample_index", "energy")
        )
        + r" \\"
        for item in state.clusters
    ]
    provenance_rows = [
        " & ".join(
            (
                _latex(record["role"]),
                _latex(Path(record["path"]).name),
                rf"\texttt{{{record['sha256'][:16]}}}",
            )
        )
        + r" \\"
        for record in source_artifacts
    ]
    diagnostics = state.convergence_diagnostics
    diagnostic_rows = [
        rf"\texttt{{{_latex(str(key))}}} & {_latex(str(value))} \\"
        for key, value in diagnostics.get("metrics", {}).items()
    ]
    coordinate_section = (
        [
            r"\subsection{Selected conformational coordinates}",
            r"\begin{longtable}{@{}p{3.2cm}p{2.2cm}p{8.0cm}@{}}",
            r"\toprule SONIC ID & Kind & Definition \\ \midrule",
            *coordinate_rows,
            r"\bottomrule",
            r"\end{longtable}",
        ]
        if coordinate_rows
        else []
    )
    figure_section: list[str] = []
    if figures:
        figure_section.append(r"\section{Medoid structures}")
        for cluster, filename in figures:
            figure_section.extend(
                (
                    r"\begin{figure}[H]",
                    r"\centering",
                    rf"\includegraphics[width=0.46\linewidth]{{{_latex(filename)}}}",
                    rf"\caption{{Projected structure of cluster {_latex(str(cluster))} medoid.}}",
                    r"\end{figure}",
                )
            )
    body = "\n".join(
        [
            r"\documentclass[11pt]{article}",
            r"\usepackage[a4paper,margin=2.1cm,headheight=15pt]{geometry}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{lmodern}",
            r"\usepackage{booktabs}",
            r"\usepackage{longtable}",
            r"\usepackage{tabularx}",
            r"\usepackage{graphicx}",
            r"\usepackage{float}",
            r"\usepackage{xcolor}",
            r"\usepackage{hyperref}",
            r"\usepackage{fancyhdr}",
            r"\definecolor{matrixblue}{HTML}{174B67}",
            r"\hypersetup{colorlinks=true,linkcolor=matrixblue,urlcolor=matrixblue}",
            r"\pagestyle{fancy}",
            r"\fancyhf{}",
            r"\lhead{\textsc{nano-Matrix KEYMAKER}}",
            r"\rhead{Simulation report}",
            r"\cfoot{\thepage}",
            r"\setlength{\parindent}{0pt}",
            r"\setlength{\parskip}{5pt}",
            r"\title{\textcolor{matrixblue}{nano-Matrix KEYMAKER}\\Simulation Report}",
            r"\author{nano-Matrix scientific orchestration}",
            rf"\date{{{_latex(created)}}}",
            r"\begin{document}",
            r"\maketitle",
            r"\section{Executive summary}",
            r"\begin{tabularx}{\linewidth}{@{}lX@{}}",
            r"\toprule",
            rf"Sampler & \texttt{{{_latex(state.sampler)}}} \\",
            rf"Search & \texttt{{{_latex(state.search_mode)}}} \\",
            rf"Structures / clusters & {state.structures_produced} / {len(state.clusters)} \\",
            rf"Medoid optimization & {_latex(state.medoid_optimization or 'none')} \\",
            rf"Post-optimization reduction & "
            rf"{_latex(_postoptimization_summary(state.postoptimization_reduction))} \\",
            rf"Execution host & {_latex(str(target.get('name', 'KEYMAKER host')))} \\",
            rf"Execution mode & {_latex(state.execution_mode)} \\",
            rf"Elapsed time & {_latex(_format_seconds(state.job.get('elapsed_seconds')))} \\",
            rf"Report policy & \texttt{{{_latex(str(target.get('report_location', 'keymaker-execution-host-local-desktop')))}}} \\",
            r"\bottomrule",
            r"\end{tabularx}",
            r"\section{Molecular system}",
            r"\small",
            r"\begin{longtable}{@{}r p{2.0cm} p{2.7cm} c p{3.0cm} p{3.5cm}@{}}",
            r"\toprule Count & Label & SMILES & $q$/mult. & Source & Preparation \\ \midrule",
            r"\endfirsthead",
            r"\toprule Count & Label & SMILES & $q$/mult. & Source & Preparation \\ \midrule",
            r"\endhead",
            *molecule_rows,
            r"\bottomrule",
            r"\end{longtable}",
            r"\normalsize",
            r"\section{Scientific protocol}",
            r"\begin{tabularx}{\linewidth}{@{}lX@{}}",
            r"\toprule",
            rf"Boundary & {_latex(_boundary_summary(state.boundary))} \\",
            rf"L0 geometry & {_latex(L0_METHOD)} \\",
            rf"L1 geometry & {_latex(L1_METHOD)} \\",
            r"PL1 & ORACLE posterior refinement of the completed L1 geometry \\",
            rf"Population & {_latex(POPULATION_PROFILE)}: {_latex(POPULATION_METHOD)} on L0 geometry \\",
            rf"Coordinate contract & {_latex('ORACLE/SMITH/SONIC definitive' if coordinate_rows else 'fixed intramolecular geometry')} \\",
            r"\bottomrule",
            r"\end{tabularx}",
            r"\subsection{Sampler parameters}",
            r"\begin{tabular}{@{}ll@{}}",
            r"\toprule Parameter & Value \\ \midrule",
            *parameter_rows,
            r"\bottomrule",
            r"\end{tabular}",
            *coordinate_section,
            r"\section{Execution and cost model}",
            r"\begin{tabularx}{\linewidth}{@{}lX@{}}",
            r"\toprule",
            rf"Target decision & {_latex(str(target.get('reason', 'local execution')))} \\",
            rf"Predicted time & {_format_seconds(estimate.get('predicted_seconds'))} "
            rf"(interval {_format_seconds(estimate.get('lower_seconds'))} to "
            rf"{_format_seconds(estimate.get('upper_seconds'))}) \\",
            rf"Cost model & {_latex(str(estimate.get('model', 'not recorded')))}; "
            rf"{int(estimate.get('calibration_samples', 0) or 0)} local samples \\",
            rf"Adapter owner & {_latex(str(state.adapter.get('owner', 'not recorded')))} \\",
            rf"Job status & {_latex(str(state.job.get('status', 'imported archive')))} \\",
            r"\bottomrule",
            r"\end{tabularx}",
            r"\section{Convergence diagnostics}",
            rf"Verdict: \texttt{{{_latex(str(diagnostics.get('verdict', 'not evaluated')))}}}.",
            r"\begin{tabular}{@{}ll@{}}",
            r"\toprule Metric & Value \\ \midrule",
            *diagnostic_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\smallskip",
            _latex(str(diagnostics.get("interpretation", "not evaluated"))),
            r"\section{CYPHER cluster medoids}",
            r"\begin{longtable}{rrrr}",
            r"\toprule Cluster & Population & Sample & Energy (reported) \\ \midrule",
            *cluster_rows,
            r"\bottomrule",
            r"\end{longtable}",
            *figure_section,
            r"\clearpage",
            r"\thispagestyle{fancy}",
            r"\section{Provenance and integrity}",
            r"Every digest below is SHA-256. Full paths and values are stored "
            r"in \texttt{matrix-simulation-report.json}.",
            r"\small",
            r"\begin{longtable}{@{}p{4.2cm}p{6.8cm}p{3.0cm}@{}}",
            r"\toprule Role & File & SHA-256 prefix \\ \midrule",
            *provenance_rows,
            r"\bottomrule",
            r"\end{longtable}",
            r"\normalsize",
            r"\section{Interpretation note}",
            r"Cluster populations describe the sampled ensemble and depend on the "
            r"chosen sampler, coordinates, boundary conditions, and convergence. "
            r"No unverified electronic result is inferred by KEYMAKER.",
            r"\end{document}",
            "",
        ]
    )
    tex.write_text(body, encoding="utf-8")
    compiler = shutil.which("latexmk")
    if compiler is not None:
        completed = subprocess.run(
            (
                compiler,
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                tex.name,
            ),
            cwd=report_dir,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if completed.returncode != 0 or not pdf.is_file():
            (report_dir / "latex-build.log").write_text(
                completed.stdout,
                encoding="utf-8",
            )
            _write_portable_pdf(pdf, state)
    else:
        _write_portable_pdf(pdf, state)
    report_artifacts = [
        _artifact_record("latex", tex),
        _artifact_record("pdf", pdf),
        *[
            _artifact_record(f"medoid-{cluster}-figure", report_dir / filename)
            for cluster, filename in figures
        ],
    ]
    payload = {
        "schema": "matrix.keymaker.simulation_report.v2",
        "created_at_utc": created,
        "sampler": state.sampler,
        "molecules": [asdict(item) for item in state.molecules],
        "boundary": state.boundary,
        "parameters": state.parameters,
        "coordinates": [item for item in state.coordinates if item.get("selected")],
        "execution": {
            "mode": state.execution_mode,
            "target": state.execution_target,
            "cost_estimate": state.cost_estimate,
            "adapter": state.adapter,
            "job": state.job,
        },
        "methods": {
            "L0": L0_METHOD,
            "L1": L1_METHOD,
            "PL1": "ORACLE posterior refinement",
            "population_profile": POPULATION_PROFILE,
            "population_method": POPULATION_METHOD,
        },
        "clusters": state.clusters,
        "postoptimization_reduction": state.postoptimization_reduction,
        "convergence_diagnostics": state.convergence_diagnostics,
        "source_artifacts": source_artifacts,
        "report_artifacts": report_artifacts,
    }
    atomic_json_write(manifest, payload, ensure_ascii=False)
    return {"tex": tex, "pdf": pdf, "manifest": manifest}


def _report_artifact_records(state: SimulationSession) -> list[dict[str, str]]:
    candidates = (
        ("simulation request", state.request_path),
        ("CYPHER analysis archive", state.analysis_path),
        ("medoid optimization request", state.optimization_request_path),
        ("simulation job status", str(state.job.get("status_path", ""))),
    )
    return [
        _artifact_record(role, Path(path))
        for role, path in candidates
        if path and Path(path).is_file()
    ]


def _artifact_record(role: str, path: Path) -> dict[str, str]:
    resolved = path.expanduser().resolve()
    return {
        "role": role,
        "path": str(resolved),
        "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
    }


def _boundary_summary(boundary: Mapping[str, Any]) -> str:
    kind = str(boundary.get("kind", "none"))
    if kind == "none":
        return "isolated system; no NPBC"
    return (
        f"{kind} CPCM; solvent={boundary.get('solvent', 'water')}; "
        f"automatic dimensions; padding={boundary.get('padding_angstrom', 4.0)} A"
    )


def _postoptimization_summary(reduction: Mapping[str, Any]) -> str:
    if not reduction:
        return "not requested"
    if not bool(reduction.get("applied", False)):
        return f"not applied ({reduction.get('reason', 'missing geometries')})"
    return (
        f"CYPHER {reduction.get('original_count', 0)} -> "
        f"{reduction.get('unique_count', 0)} at "
        f"{float(reduction.get('rmsd_threshold_angstrom', 0.35)):.2f} A"
    )


def _format_seconds(value: Any) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return "not recorded"
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes)} min {remainder:.1f} s"


def _write_medoid_figure_pdfs(
    report_dir: Path,
    clusters: list[dict[str, Any]],
) -> list[tuple[Any, str]]:
    try:
        from reportlab.lib.colors import Color, HexColor
        from reportlab.pdfgen.canvas import Canvas
    except ImportError:
        return []
    colors = {
        "H": HexColor("#E8ECEF"),
        "C": HexColor("#34495E"),
        "N": HexColor("#3978D2"),
        "O": HexColor("#D84B4B"),
        "F": HexColor("#58B86C"),
        "P": HexColor("#E18B36"),
        "S": HexColor("#DFC64A"),
        "Cl": HexColor("#54B66B"),
        "Br": HexColor("#964D3F"),
        "I": HexColor("#7350A4"),
    }
    radii = {
        "H": 0.31,
        "C": 0.76,
        "N": 0.71,
        "O": 0.66,
        "F": 0.57,
        "P": 1.07,
        "S": 1.05,
        "Cl": 1.02,
        "Br": 1.20,
        "I": 1.39,
    }
    outputs: list[tuple[Any, str]] = []
    for item in clusters:
        raw = item.get("coordinates_angstrom", [])
        elements = [str(value) for value in item.get("elements", [])]
        if not isinstance(raw, list) or not raw or len(raw) != len(elements):
            continue
        coordinates = [[float(value) for value in point] for point in raw]
        center = [sum(point[axis] for point in coordinates) / len(coordinates) for axis in range(3)]
        projected = [
            (
                (point[0] - center[0]) + 0.34 * (point[2] - center[2]),
                (point[1] - center[1]) + 0.18 * (point[2] - center[2]),
                point[2] - center[2],
            )
            for point in coordinates
        ]
        extent = max(
            1.0,
            *(abs(value) for point in projected for value in point[:2]),
        )
        scale = 150.0 / extent
        page = 360.0
        cluster = item.get("cluster", len(outputs))
        filename = f"medoid-cluster-{cluster}.pdf"
        canvas = Canvas(str(report_dir / filename), pagesize=(page, page))
        canvas.setFillColor(HexColor("#F5F7F4"))
        canvas.rect(0, 0, page, page, fill=1, stroke=0)
        bonds: list[tuple[int, int]] = []
        for left in range(len(coordinates)):
            for right in range(left + 1, len(coordinates)):
                distance = (
                    sum(
                        (coordinates[left][axis] - coordinates[right][axis]) ** 2
                        for axis in range(3)
                    )
                    ** 0.5
                )
                cutoff = 1.25 * (radii.get(elements[left], 0.78) + radii.get(elements[right], 0.78))
                if distance <= cutoff:
                    bonds.append((left, right))
        canvas.setStrokeColor(HexColor("#73808A"))
        canvas.setLineWidth(4)
        for left, right in sorted(
            bonds,
            key=lambda pair: projected[pair[0]][2] + projected[pair[1]][2],
        ):
            canvas.line(
                page / 2 + scale * projected[left][0],
                page / 2 + scale * projected[left][1],
                page / 2 + scale * projected[right][0],
                page / 2 + scale * projected[right][1],
            )
        for index in sorted(range(len(projected)), key=lambda value: projected[value][2]):
            element = elements[index]
            radius = max(5.0, min(18.0, radii.get(element, 0.75) * scale * 0.22))
            x = page / 2 + scale * projected[index][0]
            y = page / 2 + scale * projected[index][1]
            canvas.setFillColor(colors.get(element, Color(0.3, 0.55, 0.6)))
            canvas.setStrokeColor(HexColor("#24333D"))
            canvas.circle(x, y, radius, fill=1, stroke=1)
        canvas.setFillColor(HexColor("#174B67"))
        canvas.setFont("Helvetica-Bold", 11)
        canvas.drawString(14, 14, f"Cluster {cluster} medoid")
        canvas.showPage()
        canvas.save()
        outputs.append((cluster, filename))
    return outputs


def _preparation_complete(molecule: SimulationMolecule) -> bool:
    request = json.loads(Path(molecule.preparation_path).read_text(encoding="utf-8"))
    return request.get("status") == "complete" and bool(
        request.get("geometry") or request.get("optimized_geometry")
    )


def _population_fragmentation_contract(graph: Any) -> dict[str, Any]:
    natoms = len(graph.atoms)
    if natoms <= 60:
        return {
            "decision": "whole-molecule",
            "planner": "matrix_oracle.plan_overlapping_population_fragments",
            "halo_depth": 2,
            "plans": [],
        }
    core_size = 40
    cores = {
        f"core-{start // core_size + 1:03d}": tuple(range(start, min(start + core_size, natoms)))
        for start in range(0, natoms, core_size)
    }
    plans = plan_overlapping_population_fragments(
        natoms,
        ((bond.left, bond.right) for bond in graph.bonds),
        cores,
        halo_depth=2,
    )
    return {
        "decision": "required-after-oracle-topology",
        "planner": "matrix_oracle.plan_overlapping_population_fragments",
        "halo_depth": 2,
        "plans": [asdict(plan) for plan in plans],
        "assembly": (
            "assemble CM5 from owned cores and Mayer orders from the most "
            "interior valid overlap; require complete atom and bond coverage"
        ),
        "status": "planned",
    }


def _definitive_coordinates(molecule: SimulationMolecule) -> list[dict[str, Any]]:
    """Build final ORACLE/SMITH coordinate choices from prepared geometry."""

    request_path = Path(molecule.preparation_path).resolve()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if request.get("status") != "complete":
        raise ValueError("molecular preparation is not complete")
    geometry_value = request.get("optimized_geometry") or request.get("geometry")
    if not geometry_value:
        raise ValueError("completed molecular preparation lacks its final geometry")
    geometry = Path(str(geometry_value)).expanduser().resolve()
    if not geometry.is_file():
        raise FileNotFoundError(geometry)
    contract_dir = request_path.parent / "oracle-smith-coordinate-contract"
    contract_dir.mkdir(exist_ok=True)
    xyzin = contract_dir / "prepared-molecule.xyzin"
    oracle_report = contract_dir / "oracle-report.json"
    topology = contract_dir / "oracle-topology.json"
    from matrix_oracle import analyze_structure
    from matrix_smith import write_gicforge_build_sections

    analyze_structure(
        geometry,
        xyzin,
        report=oracle_report,
        topology_snapshot=topology,
    )
    sonic = write_gicforge_build_sections(xyzin)
    coordinates = []
    for primitive in sonic.primitives:
        family = str(primitive.family).upper()
        if family == "TORSION":
            kind = "torsion"
        elif family == "RING_PUCKER_COMPONENT":
            kind = "puckering"
        else:
            continue
        atoms = [int(value) for value in primitive.atoms]
        coordinates.append(
            {
                "id": f"SMITH:{primitive.identifier}",
                "kind": kind,
                "label": (
                    f"{primitive.identifier} {primitive.function}({','.join(map(str, atoms))})"
                ),
                "atoms_one_based": atoms,
                "family": family,
                "refs": [str(value) for value in primitive.refs],
                "selected": True,
                "status": "definitive ORACLE/SMITH/SONIC",
                "oracle_report": str(oracle_report),
                "sonic_contract": str(xyzin),
                "primitive_b_matrix_sha256": sonic.primitive_b_matrix_sha256,
            }
        )
    contract = {
        "schema": "matrix.keymaker.coordinate_selection.v1",
        "geometry": str(geometry),
        "oracle_report": str(oracle_report),
        "oracle_topology": str(topology),
        "sonic_contract": str(xyzin),
        "primitive_b_matrix_sha256": sonic.primitive_b_matrix_sha256,
        "coordinates": coordinates,
    }
    target = contract_dir / "coordinate-selection.json"
    atomic_json_write(target, contract)
    return coordinates


def _affirmative(value: str) -> bool:
    normalized = value.strip().casefold()
    return normalized in {"sì", "si", "yes", "ok", "va bene", "confermo", "procedi"}


def _latex(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in value)


def _write_portable_pdf(path: Path, state: SimulationSession) -> None:
    """Write the required PDF when a TeX distribution is not installed."""

    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import (
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError:
        _write_minimal_pdf(path, _plain_report_lines(state))
        return
    styles = getSampleStyleSheet()
    styles["Title"].textColor = colors.HexColor("#174B67")
    styles["Heading2"].textColor = colors.HexColor("#174B67")
    story: list[Any] = [
        Paragraph("nano-Matrix KEYMAKER Simulation Report", styles["Title"]),
        Paragraph(
            html.escape(datetime.now(timezone.utc).replace(microsecond=0).isoformat()),
            styles["BodyText"],
        ),
        Spacer(1, 14),
        Paragraph("Executive summary", styles["Heading2"]),
    ]
    summary = [
        ["Sampler", state.sampler],
        ["Search", state.search_mode],
        ["Structures / clusters", f"{state.structures_produced} / {len(state.clusters)}"],
        ["Execution host", str(state.execution_target.get("name", "KEYMAKER host"))],
        ["Execution mode", state.execution_mode],
        ["Elapsed time", _format_seconds(state.job.get("elapsed_seconds"))],
    ]
    summary_table = Table(summary, colWidths=(120, 360))
    summary_table.setStyle(
        TableStyle(
            [
                ("LINEBELOW", (0, -1), (-1, -1), 0.7, colors.HexColor("#174B67")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend((summary_table, Paragraph("Molecular system", styles["Heading2"])))
    molecule_data = [["Count", "Label", "SMILES", "q/mult.", "Source"]]
    molecule_data.extend(
        [
            str(molecule.count),
            molecule.label,
            molecule.smiles,
            f"{molecule.charge}/{molecule.multiplicity}",
            molecule.source,
        ]
        for molecule in state.molecules
    )
    molecule_table = Table(
        molecule_data,
        repeatRows=1,
        colWidths=(42, 82, 120, 52, 190),
    )
    molecule_table.setStyle(_reportlab_table_style(colors))
    story.extend(
        (
            molecule_table,
            Paragraph("Scientific protocol", styles["Heading2"]),
            Paragraph(
                html.escape(
                    f"Boundary: {_boundary_summary(state.boundary)}. "
                    f"L0: {L0_METHOD}. L1: {L1_METHOD}. "
                    f"PL1: ORACLE posterior refinement. "
                    f"Population: {POPULATION_PROFILE}, {POPULATION_METHOD} on L0 geometry."
                ),
                styles["BodyText"],
            ),
            Paragraph("Sampler parameters", styles["Heading2"]),
        )
    )
    parameter_data = [["Parameter", "Value"]]
    parameter_data.extend([str(key), str(value)] for key, value in sorted(state.parameters.items()))
    parameter_table = Table(parameter_data, repeatRows=1, colWidths=(180, 306))
    parameter_table.setStyle(_reportlab_table_style(colors))
    story.extend(
        (
            parameter_table,
            Paragraph("Execution and cost model", styles["Heading2"]),
            Paragraph(
                html.escape(
                    f"{state.execution_target.get('reason', 'local execution')}. "
                    f"Prediction: {_format_seconds(state.cost_estimate.get('predicted_seconds'))}; "
                    f"model: {state.cost_estimate.get('model', 'not recorded')}; "
                    f"adapter: {state.adapter.get('owner', 'not recorded')}."
                ),
                styles["BodyText"],
            ),
            Paragraph("CYPHER cluster medoids", styles["Heading2"]),
        )
    )
    data = [["Cluster", "Population", "Sample", "Energy"]]
    data.extend(
        [str(item.get(key, "-")) for key in ("cluster", "population", "sample_index", "energy")]
        for item in state.clusters
    )
    table = Table(data, repeatRows=1, colWidths=(80, 100, 100, 160))
    table.setStyle(_reportlab_table_style(colors))
    story.extend((table, Paragraph("Provenance and integrity", styles["Heading2"])))
    provenance = [["Role", "File", "SHA-256 prefix"]]
    provenance.extend(
        [item["role"], Path(item["path"]).name, item["sha256"][:16]]
        for item in _report_artifact_records(state)
    )
    provenance_table = Table(
        provenance,
        repeatRows=1,
        colWidths=(150, 210, 126),
    )
    provenance_table.setStyle(_reportlab_table_style(colors))
    story.extend(
        (
            provenance_table,
            Paragraph("Interpretation note", styles["Heading2"]),
            Paragraph(
                "Cluster populations depend on the sampled ensemble. "
                "KEYMAKER does not infer unverified electronic results.",
                styles["BodyText"],
            ),
        )
    )
    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        title="nano-Matrix KEYMAKER Simulation Report",
        leftMargin=50,
        rightMargin=50,
        topMargin=58,
        bottomMargin=52,
    )

    def footer(canvas: Any, _document: Any) -> None:
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#174B67"))
        canvas.line(50, 38, A4[0] - 50, 38)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#405A68"))
        canvas.drawString(50, 25, "nano-Matrix KEYMAKER")
        canvas.drawRightString(A4[0] - 50, 25, f"Page {_document.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=footer, onLaterPages=footer)


def _reportlab_table_style(colors: Any) -> Any:
    from reportlab.platypus import TableStyle

    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EEF3")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#8A9AA3")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]
    )


def _plain_report_lines(state: SimulationSession) -> list[str]:
    lines = [
        "nano-Matrix KEYMAKER Simulation Report",
        f"Sampler: {state.sampler}",
        f"Structures produced: {state.structures_produced}",
        f"Search: {state.search_mode}",
        f"L0: {L0_METHOD}",
        f"L1: {L1_METHOD}",
        "PL1: ORACLE posterior refinement",
        "Cluster  Population  Sample  Energy",
    ]
    lines.extend(
        "  ".join(
            str(item.get(key, "-")) for key in ("cluster", "population", "sample_index", "energy")
        )
        for item in state.clusters
    )
    return lines


def _write_minimal_pdf(path: Path, lines: list[str]) -> None:
    def pdf_text(value: str) -> str:
        return (
            value.encode("latin-1", errors="replace")
            .decode("latin-1")
            .replace("\\", r"\\")
            .replace("(", r"\(")
            .replace(")", r"\)")
        )

    commands = ["BT", "/F1 11 Tf", "50 790 Td"]
    for index, line in enumerate(lines[:50]):
        if index:
            commands.append("0 -14 Td")
        commands.append(f"({pdf_text(line)}) Tj")
    commands.append("ET")
    stream = "\n".join(commands).encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    payload = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, value in enumerate(objects, start=1):
        offsets.append(len(payload))
        payload.extend(f"{index} 0 obj\n".encode())
        payload.extend(value)
        payload.extend(b"\nendobj\n")
    xref = len(payload)
    payload.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    payload.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        payload.extend(f"{offset:010d} 00000 n \n".encode())
    payload.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        ).encode()
    )
    path.write_bytes(payload)


def _unused_directory(path: Path) -> Path:
    if not path.exists():
        return path
    index = 2
    while True:
        candidate = path.with_name(f"{path.name}-{index}")
        if not candidate.exists():
            return candidate
        index += 1
