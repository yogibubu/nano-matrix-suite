"""Loopback-only application server for KEYMAKER.

The service is a presentation adapter over :class:`KeymakerSession`; scientific
state, validation and authorization remain owned by the existing MATRIX
contracts.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import secrets
import subprocess
import sys
import threading
from typing import Any
from urllib.error import URLError
from urllib.parse import parse_qs, quote
from urllib.request import urlopen
import webbrowser

from matrix_core.entrypoints import matrix_command
from matrix_chem import build_topology_objects, read_geometry, read_xyz
from matrix_chem.topology.elements import atomic_number
from matrix_switch import build_cartesian_seed, parse_smiles

from .capabilities import runtime_capabilities_from_environment
from .owner_engines.exploration_view import (
    analyze_exploration_archive,
    exploration_preview,
    launch_dynamics_exploration,
)
from .keymaker_workspace import KeymakerWorkspace
from .owner_engines.keymaker_pipeline import KeymakerPipeline
from .molecule_commands import handle_molecule_command
from .owner_engines.seraph_workflow import KeymakerSeraphWorkflow
from .owner_engines.simulation_workflow import KeymakerSimulationWorkflow
from .keymaker import KeymakerSession, end_to_end_workflow_catalog, suggested_workflow_request
from .molecule_viewer import launch_avogadro
from .motion_viewer import render_sonic_style_png
from .refine_structure_workflow import run_complete_refine_structure
from .peptide_workflow import run_build_peptide
from matrix_link import query_lcb26, render_lcb26_query_png


APP_SCHEMA = "matrix.keymaker.web.v1"
DEFAULT_PORT = 3012
WEB_ROOT = Path(__file__).resolve().parent / "web"
AVATAR = Path(__file__).resolve().parent / "assets" / "keymaker.png"


class KeymakerApplicationState:
    """Thread-safe presentation state for one local Keymaker process."""

    def __init__(self, base_dir: Path | str) -> None:
        self._lock = threading.RLock()
        self.token = secrets.token_urlsafe(32)
        self.session = KeymakerSession(Path(base_dir), locale="it")
        self.workspace = KeymakerWorkspace(self.session.base_dir)
        self.pipeline = KeymakerPipeline(self.session.base_dir)
        self.seraph = KeymakerSeraphWorkflow(self.session.base_dir)
        self.simulation = KeymakerSimulationWorkflow(self.session.base_dir)
        self.lcb26_query_state: dict[str, Any] = {"rows": [], "image": ""}
        self.refine_structure_state: dict[str, Any] = {}
        self.peptide_state: dict[str, Any] = {}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            session = self.session
            assert session.environment is not None
            capabilities = runtime_capabilities_from_environment(session.environment)
            plan = session.workflow_plan
            return {
                "schema": APP_SCHEMA,
                "locale": session.locale,
                "stage": session.stage,
                "prompt": session.prompt,
                "base_dir": str(session.base_dir),
                "lcb26_query": dict(self.lcb26_query_state),
                "refine_structure": dict(self.refine_structure_state),
                "peptide": dict(self.peptide_state),
                "project_root": (
                    str(session.project_root) if session.project_root is not None else None
                ),
                "brief": asdict(session.brief),
                "transcript": list(session.transcript),
                "workflows": [
                    {"key": key, "title": title, "description": description}
                    for key, title, description in end_to_end_workflow_catalog()
                ],
                "plan": (
                    {
                        "recipe_key": plan.recipe_key,
                        "recipe_title": plan.recipe_title,
                        "steps": [
                            {
                                "step_id": step.id,
                                "title": step.title,
                                "tool": step.tool,
                                "action": step.action,
                                "status": step.status,
                            }
                            for step in plan.steps
                        ],
                    }
                    if plan is not None
                    else None
                ),
                "system": {
                    "summary": capabilities.resource_summary,
                    "resources": {
                        "processors": capabilities.environment.local_limits.processors,
                        "memory_gb": capabilities.environment.local_limits.memory_gb,
                        "gpu_count": capabilities.environment.local_limits.gpu_count,
                        "neural_engine_count": (
                            capabilities.environment.local_limits.neural_engine_count
                        ),
                        "max_concurrent_jobs": (
                            capabilities.environment.local_limits.max_concurrent_jobs
                        ),
                        "remote_count": sum(
                            1
                            for machine in capabilities.environment.remote_machines
                            if machine.enabled
                        ),
                    },
                    "backends": [
                        {
                            "key": backend.key,
                            "label": backend.label,
                            "available": backend.available,
                            "local": backend.local,
                            "remote_machines": list(backend.remote_machines),
                            "reason": backend.reason,
                        }
                        for backend in capabilities.backends
                    ],
                    "execution_targets": [
                        {"name": "local", "kind": "local", "host": ""},
                        *[
                            {
                                "name": machine.name,
                                "kind": "remote",
                                "host": machine.host,
                            }
                            for machine in capabilities.environment.remote_machines
                            if machine.enabled
                        ],
                    ],
                },
                "context": self.workspace.snapshot(session.locale),
                "pipeline": self.pipeline.snapshot(),
                "seraph": self.seraph.snapshot(),
                "simulation": self.simulation.snapshot(),
                "modules": self.workspace.tool_catalog(session.locale),
            }

    def answer(self, text: str, *, base_dir: str = "") -> dict[str, Any]:
        with self._lock:
            if base_dir and self.session.project_root is None:
                self.session.set_base_dir(base_dir)
                self.workspace.root = self.session.base_dir
            simulation_active = self.simulation.state.stage not in {
                "idle",
                "complete",
                "failed",
            }
            seraph_active = self.seraph.state.stage not in {
                "idle",
                "complete",
                "failed",
            }
            if seraph_active and not simulation_active:
                seraph_reply = self.seraph.answer(text)
                simulation_reply = None
            else:
                simulation_reply = self.simulation.answer(text)
                seraph_reply = None if simulation_reply is not None else self.seraph.answer(text)
            utility = (
                None
                if seraph_reply is not None or simulation_reply is not None
                else handle_molecule_command(
                    text,
                    workspace=self.session.base_dir,
                    locale=self.session.locale,
                )
            )
            if seraph_reply is not None:
                self.session._record("user", text)
                self.session._record("assistant", seraph_reply["text"])
                self.session._persist_transcript()
                reply_payload = seraph_reply
            elif simulation_reply is not None:
                self.session._record("user", text)
                self.session._record("assistant", simulation_reply["text"])
                self.session._persist_transcript()
                reply_payload = simulation_reply
            elif utility is None:
                reply = self.session.answer(text)
                reply_payload = {
                    "text": reply.text,
                    "stage": reply.stage,
                    "project_root": str(reply.project_root) if reply.project_root else None,
                }
            else:
                self.workspace.consume(utility)
                self.session._record("user", text)
                self.session._record("assistant", utility.text)
                self.session._persist_transcript()
                reply_payload = {
                    "text": utility.text,
                    "stage": "utility",
                    "project_root": (
                        str(self.session.project_root)
                        if self.session.project_root is not None
                        else None
                    ),
                    "kind": utility.kind,
                    "artifacts": [str(path) for path in utility.artifacts],
                    "context": utility.context,
                }
            payload = self.snapshot()
            payload["reply"] = reply_payload
            return payload

    def resume(self, project_root: str) -> dict[str, Any]:
        with self._lock:
            self.session = KeymakerSession.resume(project_root, locale=self.session.locale)
            self.workspace.root = self.session.base_dir
            self.pipeline = KeymakerPipeline(self.session.base_dir)
            self.seraph = KeymakerSeraphWorkflow(self.session.base_dir)
            self.simulation = KeymakerSimulationWorkflow(self.session.base_dir)
            return self.snapshot()

    def reset(self, base_dir: str = "") -> dict[str, Any]:
        with self._lock:
            root = Path(base_dir).expanduser() if base_dir else self.session.base_dir
            self.session = KeymakerSession(root, locale=self.session.locale)
            self.workspace.reset(root)
            self.pipeline = KeymakerPipeline(root)
            self.seraph = KeymakerSeraphWorkflow(root)
            self.simulation = KeymakerSimulationWorkflow(root)
            return self.snapshot()

    def set_locale(self, locale: str) -> dict[str, Any]:
        """Change presentation language without discarding project state."""
        with self._lock:
            previous_opening = self.session.opening_message
            self.session.locale = "it" if locale.casefold().startswith("it") else "en"
            if (
                self.session.transcript
                and self.session.transcript[0].get("role") == "assistant"
                and self.session.transcript[0].get("text") == previous_opening
            ):
                self.session.transcript[0]["text"] = self.session.opening_message
            return self.snapshot()

    def preview_exploration(self, payload: dict[str, Any]) -> dict[str, object]:
        with self._lock:
            return exploration_preview(payload)

    def analyze_exploration(self, payload: dict[str, Any]) -> dict[str, object]:
        with self._lock:
            return analyze_exploration_archive(
                str(payload.get("path", "")),
                maximum_representatives=int(payload.get("maximum_representatives", 32)),
                workers=int(payload.get("workers", 1)),
            )

    def launch_exploration(self, payload: dict[str, Any]) -> dict[str, object]:
        with self._lock:
            return launch_dynamics_exploration(payload)

    def update_simulation(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            action = str(payload.get("action", "")).strip()
            result = self.simulation.update(action, payload)
            snapshot = self.snapshot()
            snapshot["simulation"] = result
            return snapshot

    def run_lcb26_query(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            root_value = str(payload.get("root", "")).strip()
            root = (
                Path(root_value).expanduser().resolve()
                if root_value
                else Path(__file__).resolve().parents[4] / "data" / "lcb26"
            )
            if not root.is_dir():
                raise ValueError(f"LCB26 root does not exist: {root}")
            elements = [str(value) for value in payload.get("elements", []) if str(value)]
            element_counts = {
                str(key): int(value)
                for key, value in dict(payload.get("element_counts", {})).items()
            }
            rows = query_lcb26(
                root,
                name=str(payload.get("name", "")) or None,
                alias=str(payload.get("alias", "")) or None,
                smiles=str(payload.get("smiles", "")) or None,
                formula=str(payload.get("formula", "")) or None,
                elements=elements,
                element_counts=element_counts,
                dataset=str(payload.get("dataset", "")) or None,
                ring_count=payload.get("ring_count"),
                atom_count=payload.get("atom_count"),
                heavy_atom_count=payload.get("heavy_atom_count"),
                limit=payload.get("limit"),
            )
            image = self.session.base_dir / "keymaker-lcb26" / "query.png"
            render_lcb26_query_png(rows, image)
            self.lcb26_query_state = {
                "rows": list(rows),
                "image": "/api/lcb26-image" if rows else "",
                "root": str(root),
            }
            result = self.snapshot()
            result["lcb26_query"] = dict(self.lcb26_query_state)
            return result

    def run_refine_structure(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            source = str(payload.get("smiles", "")).strip() or str(payload.get("xyz", "")).strip()
            if not source:
                raise ValueError("inserire uno SMILES o un file XYZ")
            root = Path(str(payload.get("root", ""))).expanduser().resolve()
            if not root.is_dir():
                raise ValueError(f"LCB26 root does not exist: {root}")
            output = (
                Path(str(payload.get("output", ""))).expanduser()
                if payload.get("output")
                else self.session.base_dir / "keymaker-refine-structure" / "refined.xyz"
            )
            result = run_complete_refine_structure(
                source,
                output,
                lcb26_root=root,
                declared_level=str(payload.get("declared_level", "AUTO")),
                source_kind="smiles" if str(payload.get("smiles", "")).strip() else "xyz",
                strict=bool(payload.get("strict", False)),
                charge=int(payload.get("charge", 0)),
                multiplicity=int(payload.get("multiplicity", 1)),
                threads=(
                    int(payload["threads"]) if str(payload.get("threads", "")).strip() else None
                ),
                population_strategy=str(payload.get("population_strategy", "qm")),
            )
            self.refine_structure_state = result.to_dict()
            self.refine_structure_state["visualization_2d"] = "/api/refine-structure-image"
            return self.snapshot()

    def run_build_peptide(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            raw_sequence = payload.get("sequence", "")
            sequence = raw_sequence if isinstance(raw_sequence, list) else str(raw_sequence).strip()
            if not sequence:
                raise ValueError("inserire una sequenza peptidica")
            root_value = str(payload.get("root", "")).strip()
            root = (
                Path(root_value).expanduser().resolve()
                if root_value
                else Path(__file__).resolve().parents[4] / "data" / "lcb26"
            )
            if not root.is_dir():
                raise ValueError(f"LCB26 root does not exist: {root}")
            output = (
                Path(str(payload["output"])).expanduser()
                if str(payload.get("output", "")).strip()
                else self.session.base_dir / "keymaker-peptide" / "peptide.xyz"
            )
            states = {
                int(position): str(state)
                for position, state in dict(payload.get("residue_states", {})).items()
            }
            angles = {
                int(position): {
                    str(angle): float(value)
                    for angle, value in dict(values).items()
                    if str(angle) in {"phi", "psi", "omega"}
                }
                for position, values in dict(payload.get("backbone_angles", {})).items()
            }
            chi = {
                int(position): [float(item.strip()) for item in str(values["chi"]).split(",") if item.strip()]
                for position, values in dict(payload.get("backbone_angles", {})).items()
                if str(values.get("chi", "")).strip()
            }
            result = run_build_peptide(
                sequence,
                output,
                lcb26_root=root,
                n_terminus=str(payload.get("n_terminus", "amine")),
                c_terminus=str(payload.get("c_terminus", "carboxylic_acid")),
                conformation=str(payload.get("conformation", "fully_extended")),
                residue_states=states,
                backbone_angles=angles,
                sidechain_angles=chi,
                multiplicity=int(payload.get("multiplicity", 1)),
            )
            self.peptide_state = result.to_dict()
            return self.snapshot()

    def lcb26_catalog_with_previews(self, root: str | Path) -> dict[str, Any]:
        """Return the catalogue plus safe, local 2-D previews for its entries."""
        result = self.pipeline.lcb26_exploitation_catalog(str(root))
        catalog_root = Path(root).expanduser().resolve()
        amino_smiles: dict[str, str] = {}
        amino_path = catalog_root / "amino_acids.json"
        try:
            amino_payload = json.loads(amino_path.read_text(encoding="utf-8"))
            amino_rows = amino_payload.get("residues", [])
            amino_smiles = {
                str(row.get("three_letter", "")).upper(): str(row["monomer_smiles"])
                for row in amino_rows
                if row.get("three_letter") and row.get("monomer_smiles")
            }
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            amino_smiles = {}
        preview_dir = self.session.base_dir / "keymaker-lcb26" / "catalog"
        preview_dir.mkdir(parents=True, exist_ok=True)
        for family, family_data in result.get("families", {}).items():
            for choice in family_data.get("choices", []):
                for artifact in choice.get("artifacts", []):
                    # Amino-acid previews are generated from the resident
                    # SWITCH SMILES contract, not from a legacy 3-D topology
                    # snapshot.  This preserves aromaticity, implicit H
                    # counts and also gives pending-QM TYR a valid preview.
                    if family == "amino_acids":
                        smiles = amino_smiles.get(str(choice.get("three_letter", "")).upper())
                        if smiles:
                            target = preview_dir / f"{family}-{choice['three_letter']}-{artifact['conformer']}.png"
                            try:
                                graph = parse_smiles(smiles)
                                seed = build_cartesian_seed(graph, complete_hydrogens=False)
                                target.write_bytes(render_sonic_style_png(
                                    tuple(atom.symbol for atom in graph.atoms),
                                    seed.coordinates_angstrom,
                                    tuple((bond.left, bond.right) for bond in graph.bonds),
                                ))
                                artifact["preview_url"] = f"/api/lcb26-catalog-image?path={quote(str(target))}"
                                continue
                            except Exception:
                                artifact["preview_url"] = ""
                    levels = artifact.get("levels", {})
                    source = next((levels.get(level) for level in ("L1", "L2", "PL2", "PL1") if levels.get(level)), "")
                    if not source:
                        continue
                    target = preview_dir / f"{family}-{choice['three_letter']}-{artifact['conformer']}.png"
                    try:
                        geometry = read_xyz(Path(source)) if Path(source).suffix.lower() in {".xyz", ".xyzin"} else read_geometry(Path(source))
                        numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
                        _continuous, discrete, _rings, _synthons, _aromaticity = build_topology_objects(
                            geometry.coordinates_angstrom, numbers
                        )
                        bonds = tuple(tuple(int(index) for index in bond) for bond in discrete.bonds)
                        target.write_bytes(render_sonic_style_png(
                            tuple(geometry.atoms),
                            geometry.coordinates_angstrom,
                            bonds,
                        ))
                        artifact["preview_url"] = f"/api/lcb26-catalog-image?path={quote(str(target))}"
                    except Exception:
                        artifact["preview_url"] = ""
        return result

    def update_pipeline(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Update presentation-neutral five-menu routing and artifact state."""
        with self._lock:
            action = str(payload.get("action", "")).strip()
            if action == "select":
                result = self.pipeline.select_menu(str(payload.get("menu", "")))
            elif action == "input":
                result = self.pipeline.prepare_input(
                    source_type=str(payload.get("source_type", "")),
                    source=str(payload.get("source", "")),
                    program=str(payload.get("program", "")),
                    molecule_count=int(payload.get("molecule_count", 0)),
                    species=list(payload.get("species", [])),
                    geometry_level=str(payload.get("geometry_level", "unknown")),
                    geometry_quality=str(payload.get("geometry_quality", "auto")),
                    charge=(
                        None
                        if payload.get("charge") is None
                        else int(payload.get("charge", 0))
                    ),
                    multiplicity=int(payload.get("multiplicity", 1)),
                    open_in_avogadro=bool(payload.get("open_in_avogadro", True)),
                )
            elif action == "lcb26_catalog":
                root = str(payload.get("lcb26_root", "")).strip()
                if not root:
                    root = str(Path(__file__).resolve().parents[4] / "data" / "lcb26")
                result = self.lcb26_catalog_with_previews(root)
            elif action == "lcb26_exploitation":
                root = str(payload.get("lcb26_root", "")).strip()
                if not root:
                    root = str(Path(__file__).resolve().parents[4] / "data" / "lcb26")
                result = self.pipeline.prepare_lcb26_exploitation(
                    root,
                    family=str(payload.get("family", "")),
                    three_letter=str(payload.get("three_letter", "")),
                    materialize_root=(
                        str(payload.get("materialize_root", "")).strip()
                        or None
                    ),
                )
            elif action == "open_3d":
                source = Path(str(payload.get("path", "")).strip()).expanduser().resolve()
                if not source.is_file():
                    raise FileNotFoundError(f"input geometry not found: {source}")
                preview_dir = self.session.base_dir / "keymaker-input" / "avogadro"
                preview = launch_avogadro(source, preview_dir)
                result = {"avogadro_path": str(preview), "message": "Geometry opened in Avogadro."}
            elif action == "open_sonic_viewer":
                artifact_id = str(payload.get("artifact_id", "")).strip()
                perception = self.pipeline.snapshot()["menus"]["perception"]
                geometry = next(
                    (
                        item
                        for item in perception.get("outputs", [])
                        if item.get("role") == "system_geometry"
                        and item.get("artifact_id") == artifact_id
                    ),
                    None,
                )
                if geometry is None:
                    raise ValueError("verified ORACLE/SMITH geometry is not available")
                source = Path(str(geometry["path"])).expanduser().resolve()
                if not source.is_file():
                    raise FileNotFoundError(f"ORACLE/SMITH geometry not found: {source}")
                subprocess.Popen(
                    (*matrix_command(), "gicforge", "view", str(source), "--source", "sonic"),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                result = {
                    "message": "MATRIX SONIC coordinate viewer opened.",
                    "path": str(source),
                }
            elif action == "prepare":
                result = self.pipeline.prepare_menu_request(
                    str(payload.get("menu", "")),
                    options=dict(payload.get("options", {})),
                )
            elif action == "register_input":
                result = self.pipeline.register_existing_input(
                    str(payload.get("menu", "")),
                    role=str(payload.get("role", "")),
                    path=str(payload.get("path", "")),
                    metadata=dict(payload.get("metadata", {})),
                )
            elif action == "refresh":
                result = self.pipeline.refresh_menu_result(
                    str(payload.get("menu", "")),
                )
            elif action == "hessian_analysis":
                result = self.pipeline.analyze_exploitation_hessian()
            elif action == "open_normal_modes":
                viewer = Path(
                    str(self.pipeline.state.presentation.get("normal_mode_viewer_xyzin", ""))
                ).expanduser().resolve()
                if not viewer.is_file() or not viewer.is_relative_to(self.pipeline.root):
                    raise FileNotFoundError("Normal-mode viewer data are unavailable")
                subprocess.Popen(
                    (*matrix_command(), "gicforge", "view", str(viewer), "--source", "normal-cartesian"),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                result = {"message": "MATRIX normal-mode viewer opened."}
            elif action == "dry_run":
                result = self.pipeline.dry_run_menu(
                    str(payload.get("menu", "")),
                )
            elif action == "launch_background":
                result = self.pipeline.launch_menu_background(
                    str(payload.get("menu", "")),
                    command=tuple(str(value) for value in payload.get("command", [])),
                    approved_plan_sha256=str(payload.get("approved_plan_sha256", "")),
                )
            elif action == "job_control":
                priority = payload.get("priority")
                result = self.pipeline.control_menu_job(
                    str(payload.get("menu", "")),
                    action=str(payload.get("control", "")),
                    priority=None if priority is None else int(priority),
                )
            elif action == "final_manifest":
                result = self.pipeline.write_properties_manifest()
            elif action == "classify_sonic":
                result = self.pipeline.classify_sonic_coordinates(
                    list(payload.get("assignments", [])),
                )
            elif action == "configure_exploration":
                result = self.pipeline.configure_exploration(
                    soft_coordinates=list(payload.get("soft_coordinates", [])),
                    hard_coordinates=list(payload.get("hard_coordinates", [])),
                    ga_options=dict(payload.get("ga_options", {})),
                )
            elif action == "session_report":
                result = self.pipeline.write_session_results_report()
            elif action == "compare_session":
                result = self.pipeline.compare_with_session(
                    str(payload.get("other_root", "")),
                )
            elif action == "export_session":
                result = self.pipeline.export_session(
                    str(payload.get("target", "")),
                )
            elif action == "import_session":
                result = self.pipeline.import_session(
                    str(payload.get("archive_path", "")),
                    str(payload.get("destination", "")),
                )
            elif action == "morpheus_wmsrot_handoff":
                result = self.pipeline.promote_morpheus_to_wmsrot(
                    str(payload.get("artifact_id", ""))
                )
            elif action == "cache_impact":
                result = self.pipeline.inspect_cache_impact(
                    changed_artifact_ids=list(payload.get("changed_artifact_ids", [])),
                    changed_option_keys=list(payload.get("changed_option_keys", [])),
                    apply=bool(payload.get("apply", False)),
                )
            elif action == "properties_batch":
                result = self.pipeline.prepare_properties_batch(
                    list(payload.get("branches", [])),
                    shared_options=dict(payload.get("shared_options", {})),
                )
            elif action == "launch_properties_batch":
                result = self.pipeline.launch_properties_batch(
                    str(payload.get("batch_id", "")),
                    commands={
                        str(key): tuple(str(value) for value in command)
                        for key, command in dict(payload.get("commands", {})).items()
                    },
                    max_parallel=int(payload.get("max_parallel", 2)),
                )
            elif action == "control_properties_batch":
                result = self.pipeline.control_properties_batch_child(
                    str(payload.get("batch_id", "")),
                    str(payload.get("branch", "")),
                    str(payload.get("control", "")),
                )
            elif action == "fork_session":
                result = self.pipeline.fork_session(
                    str(payload.get("destination", "")),
                    checkpoint_id=str(payload.get("checkpoint_id", "")),
                    label=str(payload.get("label", "")),
                )
            elif action == "undo_decision":
                result = self.pipeline.undo_decision(str(payload.get("decision_id", "")))
            elif action == "redo_decision":
                result = self.pipeline.redo_decision()
            elif action == "migrate_session":
                result = self.pipeline.migrate_session_state()
            elif action == "inspect_storage":
                result = self.pipeline.inspect_storage(float(payload.get("quota_gb", 20.0)))
            elif action == "cleanup_storage":
                result = self.pipeline.cleanup_storage(
                    str(payload.get("confirmation_token", "")),
                    float(payload.get("quota_gb", 20.0)),
                )
            elif action == "refresh_remote_nodes":
                result = self.pipeline.refresh_remote_nodes()
            elif action == "sign_artifact":
                result = self.pipeline.sign_session_artifact(str(payload.get("path", "")))
            elif action == "verify_signature":
                result = self.pipeline.verify_session_signature(
                    str(payload.get("path", "")),
                    str(payload.get("signature_path", "")),
                )
            elif action == "archive_add":
                result = self.pipeline.add_session_to_archive(
                    str(payload.get("session_root", "")),
                    label=str(payload.get("label", "")),
                    metadata=dict(payload.get("metadata", {})),
                )
            elif action == "archive_search":
                result = self.pipeline.search_session_archive(str(payload.get("query", "")))
            elif action == "global_preflight":
                result = self.pipeline.run_global_preflight(float(payload.get("quota_gb", 20.0)))
            elif action == "automatic_recovery":
                result = self.pipeline.audit_automatic_recovery(
                    reconcile=bool(payload.get("reconcile", True))
                )
            elif action == "recovery_action":
                result = self.pipeline.apply_recovery_action(
                    str(payload.get("menu", "")),
                    str(payload.get("recovery_action", "")),
                )
            elif action == "adaptive_runtime":
                result = self.pipeline.estimate_adaptive_runtime(
                    action=str(payload.get("tool_action", "")),
                    target=str(payload.get("target", "local")),
                    system_size=int(payload.get("system_size", 1)),
                    fallback_seconds=float(payload.get("fallback_seconds", 60.0)),
                )
            elif action == "compare_variants":
                result = self.pipeline.compare_session_variants(str(payload.get("other_root", "")))
            elif action == "validate_units":
                result = self.pipeline.validate_session_units(
                    dict(payload.get("expected_dimensions", {})),
                    dict(payload.get("expected_conventions", {})),
                )
            elif action == "inspect_credentials":
                result = self.pipeline.inspect_credentials()
            elif action == "configure_notifications":
                result = self.pipeline.configure_notifications(
                    enabled=(bool(payload["enabled"]) if "enabled" in payload else None),
                    minimum_severity=(
                        str(payload["minimum_severity"]) if "minimum_severity" in payload else None
                    ),
                    kinds=dict(payload.get("kinds", {})),
                )
            elif action == "reproducibility_package":
                result = self.pipeline.build_reproducibility_package(str(payload.get("target", "")))
            elif action == "differential_validation":
                result = self.pipeline.validate_differential_results(
                    str(payload.get("baseline", "")),
                    str(payload.get("candidate", "")),
                    absolute_tolerance=float(payload.get("absolute_tolerance", 1.0e-8)),
                    relative_tolerance=float(payload.get("relative_tolerance", 1.0e-6)),
                )
            elif action == "experience_mode":
                result = self.pipeline.set_experience_mode(str(payload.get("mode", "operator")))
            elif action == "remote_transfer":
                result = self.pipeline.launch_remote_transfer(
                    host=str(payload.get("host", "")),
                    remote_path=str(payload.get("remote_path", "")),
                    destination=str(payload.get("destination", "")),
                    expected_sha256=str(payload.get("expected_sha256", "")),
                )
            elif action == "resume_remote_transfer":
                result = self.pipeline.resume_remote_transfer(str(payload.get("transfer_id", "")))
            elif action == "save_preset":
                result = self.pipeline.save_operational_preset(
                    str(payload.get("name", "")),
                    branch=str(payload.get("branch", "")),
                    options=dict(payload.get("options", {})),
                )
            elif action == "delete_preset":
                result = self.pipeline.delete_operational_preset(str(payload.get("name", "")))
            elif action == "visual_quality":
                result = self.pipeline.run_visual_quality()
            elif action == "request_view":
                result = self.pipeline.request_presentation_detail(
                    str(payload.get("menu", "")),
                    str(payload.get("detail", "")),
                )
            elif action == "presentation_mode":
                result = self.pipeline.set_presentation_mode(
                    bool(payload.get("enabled", False)),
                )
            elif action == "create_checkpoint":
                result = self.pipeline.create_decision_checkpoint(
                    checkpoint_type=str(payload.get("checkpoint_type", "")),
                    menu=str(payload.get("menu", "")),
                    prompt=str(payload.get("prompt", "")),
                    choices=list(payload.get("choices", [])),
                    blocks=list(payload.get("blocks", [])),
                    context=dict(payload.get("context", {})),
                )
            elif action == "resolve_checkpoint":
                result = self.pipeline.resolve_decision_checkpoint(
                    str(payload.get("checkpoint_id", "")),
                    selection=payload.get("selection"),
                    rationale=str(payload.get("rationale", "")),
                    actor=str(payload.get("actor", "user")),
                )
            elif action == "ack_notification":
                result = self.pipeline.acknowledge_notification(
                    str(payload.get("notification_id", "")),
                )
            elif action == "configure_funnel":
                result = self.pipeline.configure_seed_funnel(
                    list(payload.get("seeds", [])),
                    energy_window_kcal_mol=float(payload.get("energy_window_kcal_mol", 5.0)),
                    equivalence_rmsd_angstrom=float(payload.get("equivalence_rmsd_angstrom", 0.10)),
                    imaginary_frequency_cutoff_cm1=float(
                        payload.get("imaginary_frequency_cutoff_cm1", -10.0)
                    ),
                )
            elif action == "update_funnel":
                result = self.pipeline.update_seed_funnel(
                    str(payload.get("stage", "")),
                    list(payload.get("decisions", [])),
                )
            elif action == "record":
                result = self.pipeline.record_artifacts(
                    str(payload.get("menu", "")),
                    inputs=list(payload.get("inputs", [])),
                    outputs=list(payload.get("outputs", [])),
                    status=str(payload.get("status", "ready")),
                    message=str(payload.get("message", "")),
                )
            else:
                raise ValueError(f"unknown KEYMAKER pipeline action: {action}")
            snapshot = self.snapshot()
            snapshot["pipeline"] = result
            return snapshot

    def update_seraph(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            action = str(payload.get("action", "")).strip()
            result = self.seraph.update(action, payload)
            snapshot = self.snapshot()
            snapshot["seraph"] = result
            return snapshot

    def perform_context_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute one whitelisted contextual or tool-routing action."""
        with self._lock:
            action = str(payload.get("action", "")).strip()
            if not action:
                raise ValueError("context action is required")
            context = self.workspace.perform(action, locale=self.session.locale)
            result = self.snapshot()
            result["action_result"] = context
            return result


def _handler_for(state: KeymakerApplicationState):
    class KeymakerRequestHandler(BaseHTTPRequestHandler):
        server_version = "MATRIX-Keymaker/1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            route, _, query = self.path.partition("?")
            if route == "/api/health":
                self._json({"schema": APP_SCHEMA, "status": "ok"})
                return
            if route == "/api/bootstrap":
                payload = state.snapshot()
                payload["session_token"] = state.token
                self._json(payload)
                return
            if route == "/inspect-artifact":
                artifact_id = parse_qs(query).get("artifact_id", [""])[0]
                artifact = next(
                    (
                        item
                        for item in state.pipeline.registry.snapshot()["artifacts"]
                        if item.get("artifact_id") == artifact_id
                    ),
                    None,
                )
                if artifact is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                artifact_path = Path(str(artifact["path"]))
                if not artifact_path.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                content = artifact_path.read_text(encoding="utf-8", errors="replace")
                visible_content = content if content else "[The file is empty]"
                raw_url = f"/api/artifact?artifact_id={artifact_id}"
                self._html(
                    "<!doctype html><html><head><meta charset='utf-8'>"
                    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                    f"<title>{escape(artifact_path.name)}</title>"
                    "<style>"
                    "html{color-scheme:light;background:#f4f1e9}"
                    "body{margin:0;color:#17212b;background:#f4f1e9;font:15px/1.55 "
                    "ui-monospace,SFMono-Regular,Menlo,monospace}"
                    "header{position:sticky;top:0;display:flex;align-items:center;"
                    "justify-content:space-between;gap:18px;padding:16px 22px;"
                    "border-bottom:1px solid #cbd2d5;background:#fff}"
                    "h1{min-width:0;margin:0;font:700 17px/1.3 system-ui;overflow-wrap:anywhere}"
                    "nav{display:flex;gap:10px}a,button{padding:8px 12px;border:1px solid #83939b;"
                    "border-radius:8px;color:#12394a;background:#fff;text-decoration:none;cursor:pointer}"
                    "pre{margin:0;padding:24px;white-space:pre-wrap;overflow-wrap:anywhere;tab-size:4}"
                    "</style></head><body><header>"
                    f"<h1>{escape(artifact_path.name)}</h1><nav>"
                    f"<a href='{escape(raw_url)}' download>Download</a>"
                    "<button type='button' onclick='window.close()'>Close</button>"
                    "</nav></header>"
                    f"<pre>{escape(visible_content)}</pre></body></html>"
                )
                return
            if route == "/api/artifact":
                artifact_id = parse_qs(query).get("artifact_id", [""])[0]
                artifact = next(
                    (
                        item
                        for item in state.pipeline.registry.snapshot()["artifacts"]
                        if item.get("artifact_id") == artifact_id
                    ),
                    None,
                )
                if artifact is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._file(Path(str(artifact["path"])))
                return
            if route == "/api/lcb26-image":
                image = state.session.base_dir / "keymaker-lcb26" / "query.png"
                if image.is_file():
                    self._file(image)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                return
            if route == "/api/lcb26-catalog-image":
                candidate = Path(parse_qs(query).get("path", [""])[0]).expanduser().resolve()
                catalog_root = (state.session.base_dir / "keymaker-lcb26" / "catalog").resolve()
                try:
                    candidate.relative_to(catalog_root)
                except ValueError:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                if candidate.is_file():
                    self._file(candidate)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                return
            if route == "/api/refine-structure-image":
                image = Path(str(state.refine_structure_state.get("visualization_2d", "")))
                if image.is_file():
                    self._file(image)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                return
            if route == "/assets/keymaker.png":
                self._file(AVATAR)
                return
            target = WEB_ROOT / ("index.html" if route in {"", "/"} else route.lstrip("/"))
            try:
                resolved = target.resolve()
                resolved.relative_to(WEB_ROOT.resolve())
            except (OSError, ValueError):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self._file(resolved)

        def do_POST(self) -> None:  # noqa: N802
            if self.headers.get("X-Matrix-Session", "") != state.token:
                self._json({"error": "invalid local application token"}, HTTPStatus.FORBIDDEN)
                return
            try:
                payload = self._request_json()
                if self.path == "/api/message":
                    text = str(payload.get("text", "")).strip()
                    if not text:
                        raise ValueError("message text is required")
                    result = state.answer(text, base_dir=str(payload.get("base_dir", "")))
                elif self.path == "/api/resume":
                    project_root = str(payload.get("project_root", "")).strip()
                    if not project_root:
                        raise ValueError("project_root is required")
                    result = state.resume(project_root)
                elif self.path == "/api/new":
                    result = state.reset(str(payload.get("base_dir", "")))
                elif self.path == "/api/suggest":
                    result = {
                        "request": suggested_workflow_request(
                            str(payload.get("recipe_key", "")),
                            locale=state.session.locale,
                        )
                    }
                elif self.path == "/api/locale":
                    result = state.set_locale(str(payload.get("locale", "")))
                elif self.path == "/api/exploration/preview":
                    result = state.preview_exploration(payload)
                elif self.path == "/api/exploration/analyze":
                    result = state.analyze_exploration(payload)
                elif self.path == "/api/exploration/run":
                    result = state.launch_exploration(payload)
                elif self.path == "/api/simulation":
                    result = state.update_simulation(payload)
                elif self.path == "/api/lcb26-query":
                    result = state.run_lcb26_query(payload)
                elif self.path == "/api/refine-structure":
                    result = state.run_refine_structure(payload)
                elif self.path == "/api/build-peptide":
                    result = state.run_build_peptide(payload)
                elif self.path == "/api/esalc-input":
                    from .esalc_editor import prepare_esalc_input

                    result = prepare_esalc_input(payload)
                elif self.path == "/api/pipeline":
                    result = state.update_pipeline(payload)
                elif self.path == "/api/seraph":
                    result = state.update_seraph(payload)
                elif self.path == "/api/context/action":
                    result = state.perform_context_action(payload)
                else:
                    self._json({"error": "unknown endpoint"}, HTTPStatus.NOT_FOUND)
                    return
            except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            self._json(result)

        def _request_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 1_000_000:
                raise ValueError("request body is too large")
            raw = self.rfile.read(length)
            value = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(value, dict):
                raise ValueError("JSON object required")
            return value

        def _json(
            self,
            payload: dict[str, Any],
            status: HTTPStatus = HTTPStatus.OK,
        ) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _html(self, markup: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = markup.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path: Path) -> None:
            if not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            body = path.read_bytes()
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return KeymakerRequestHandler


def create_server(
    base_dir: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    state = KeymakerApplicationState(base_dir)
    server = ThreadingHTTPServer((host, port), _handler_for(state))
    server.daemon_threads = True
    return server


def _already_running(url: str) -> bool:
    try:
        with urlopen(f"{url}/api/health", timeout=0.35) as response:
            payload = json.load(response)
        return payload.get("schema") == APP_SCHEMA and payload.get("status") == "ok"
    except (OSError, URLError, ValueError, json.JSONDecodeError):
        return False


def _open_application_url(url: str) -> bool:
    """Ask the desktop to show KEYMAKER, with a browser fallback.

    ``webbrowser`` uses an AppleScript adapter on macOS.  When KEYMAKER's
    loopback server survives a closed browser tab, that adapter can return
    successfully without visibly reactivating the default browser.  Calling
    LaunchServices through ``open`` is the native and more reliable contract.
    """

    if sys.platform == "darwin":
        try:
            completed = subprocess.run(
                ("/usr/bin/open", url),
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass
        else:
            if completed.returncode == 0:
                return True
    return bool(webbrowser.open(url, new=1))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the local nano-Matrix KEYMAKER application"
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Create and close the loopback server without opening a browser",
    )
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    url = f"http://127.0.0.1:{args.port}"
    if _already_running(url):
        if not args.no_open and not args.smoke_test:
            _open_application_url(url)
        print(f"KEYMAKER is already running at {url}")
        return 0
    try:
        server = create_server(args.base_dir, port=args.port)
    except OSError as exc:
        raise SystemExit(f"KEYMAKER could not bind {url}: {exc}") from exc
    if args.smoke_test:
        server.server_close()
        return 0
    if not args.no_open:
        threading.Timer(0.15, lambda: _open_application_url(url)).start()
    print(f"KEYMAKER local application: {url}")
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
