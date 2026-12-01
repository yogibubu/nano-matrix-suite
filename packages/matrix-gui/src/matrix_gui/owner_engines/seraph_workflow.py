"""KEYMAKER surface UI and routing messages for SERAPH-coordinated workflows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np

from matrix_chem import read_xyz_atoms_coords
from matrix_seraph import (
    AdsorbateTemplate,
    SeraphSurfaceBuilder,
    SeraphSurfaceStudyRequest,
    SurfaceCutRequest,
    SurfaceDiffusionRequest,
    automatic_surface_sites,
    cut_solid_surface,
    resolve_link_backend_selection,
    write_seraph_surface_study,
)

from ..environment_routing import environment_route
from .simulation_workflow import KeymakerSimulationWorkflow, _preparation_complete
from ..atomic_io import atomic_json_write


SERAPH_SESSION_SCHEMA = "matrix.keymaker.seraph_session.v1"


def seraph_intent(text: str) -> bool:
    """Recognize an explicit request for the SERAPH coordinator."""

    normalized = " ".join(str(text).casefold().replace("-", " ").split())
    return bool(
        re.search(r"\bseraph\b", normalized)
        or re.search(
            r"\b(adsorbi|adsorbato|adsorbimento|"
            r"diffusione superficiale|superficie solida|interfaccia solido)\b",
            normalized,
        )
    )


def seraph_surface_intent(text: str) -> bool:
    normalized = " ".join(str(text).casefold().replace("-", " ").split())
    return bool(
        re.search(
            r"\b(superficie|interfaccia|adsorbi|adsorbato|adsorbimento|"
            r"diffusione superficiale|slab)\b",
            normalized,
        )
    )


@dataclass
class SeraphSession:
    schema: str = SERAPH_SESSION_SCHEMA
    stage: str = "idle"
    workflow_kind: str = "surface"
    solute: dict[str, Any] = field(default_factory=dict)
    solvent: dict[str, Any] = field(default_factory=dict)
    solid: dict[str, Any] = field(default_factory=dict)
    adsorbate: dict[str, Any] = field(default_factory=dict)
    components: list[dict[str, Any]] = field(default_factory=list)
    target_count: int | None = None
    target_radius_angstrom: float | None = None
    construction: str = ""
    bulk_solvent_path: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    backend_selection: dict[str, Any] = field(default_factory=dict)
    request_path: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    message: str = ""


class KeymakerSeraphWorkflow:
    """Persistent interview for SERAPH surface/interface preparation."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.session_dir = self.root / "keymaker-seraph"
        self.state_path = self.session_dir / "current-session.json"
        self.state = self._read() if self.state_path.is_file() else SeraphSession()
        if self.state.workflow_kind != "surface":
            self.state = SeraphSession(
                message=(
                    "Il precedente flusso solvente SERAPH è stato ricondotto al "
                    "workflow GA/MC/MD; SERAPH resta disponibile per superfici e "
                    "interfacce."
                )
            )
            self._write()

    def reset(self, *, surface: bool = True) -> SeraphSession:
        del surface
        self.state = SeraphSession(
            stage="surface_solid",
            workflow_kind="surface",
            message=(
                "SERAPH preparerà uno studio di superficie NPBC. Indica il "
                "percorso XYZ del solido e la normale uscente, se già nota."
            ),
        )
        self._write()
        return self.state

    def snapshot(self) -> dict[str, Any]:
        if self.state.stage == "running" and self.state_path.is_file():
            persisted = self._read()
            if persisted.stage != "running" or persisted.result != self.state.result:
                self.state = persisted
            if self.state.stage == "running":
                status_path = Path(
                    str(self.state.result.get("status_path", ""))
                )
                if status_path.is_file():
                    try:
                        self.state.result["job"] = json.loads(
                            status_path.read_text(encoding="utf-8")
                        )
                    except (OSError, json.JSONDecodeError):
                        pass
        self._refresh_preparations()
        return asdict(self.state)

    def answer(self, text: str) -> dict[str, Any] | None:
        if seraph_intent(text) and self.state.stage in {"idle", "complete", "failed"}:
            state = self.reset()
            return {"kind": "seraph", "text": state.message, "seraph": self.snapshot()}
        if self.state.stage == "idle":
            return None
        value = " ".join(str(text).strip().split())
        if not value:
            raise ValueError("la risposta SERAPH non può essere vuota")
        handler = getattr(self, f"_answer_{self.state.stage}", None)
        if handler is None:
            return None
        handler(value)
        self._write()
        return {"kind": "seraph", "text": self.state.message, "seraph": self.snapshot()}

    def update(self, action: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if action == "start":
            self.reset(surface=True)
        elif action == "start_surface":
            self.reset(surface=True)
        elif action in {"solute", "solvent", "components", "target", "construction"}:
            construction = str(payload.get("construction", "")).casefold()
            goal = (
                "microsolvation"
                if action in {"solute", "solvent", "components"}
                or "bottom" in construction
                else "solvent-cavity"
            )
            route = environment_route(goal)
            raise ValueError(
                "il profilo SERAPH coordina questa costruzione tramite "
                + " → ".join(route.owners)
            )
        elif action == "surface_solid":
            self._set_surface_solid(payload)
        elif action == "adsorbate":
            self._set_adsorbate(payload)
        elif action == "surface_options":
            self._set_surface_options(payload)
        elif action == "options":
            raise ValueError("le opzioni solvente appartengono al workflow GA/MC/MD")
        elif action == "backend":
            self._resolve_backend(payload)
        elif action == "execute":
            self._execute()
        elif action == "reset":
            self.state = SeraphSession()
        else:
            raise ValueError(f"azione SERAPH sconosciuta: {action}")
        self._write()
        return self.snapshot()

    def _answer_surface_solid(self, value: str) -> None:
        self._set_surface_solid({"xyz_path": value})

    def _answer_adsorbate(self, value: str) -> None:
        self._set_adsorbate({"label": value})

    def _answer_surface_options(self, value: str) -> None:
        if value.casefold() not in {"sì", "si", "yes", "ok", "default", "va bene"}:
            raise ValueError(
                "modifica normale, profondità e dielettrico nel pannello e conferma"
            )
        self._set_surface_options({})

    def _answer_ready(self, value: str) -> None:
        if value.casefold() not in {"sì", "si", "yes", "ok", "procedi", "avvia"}:
            self.state.message = "SERAPH resta pronto e non ha ancora modificato strutture."
            return
        self._execute()

    def _set_surface_solid(self, payload: Mapping[str, Any]) -> None:
        xyz_path = str(payload.get("xyz_path", "")).strip()
        if not xyz_path:
            raise ValueError("per il solido serve una struttura XYZ esplicita")
        xyz = Path(xyz_path).expanduser().resolve()
        if not xyz.is_file():
            raise ValueError(f"la struttura del solido non esiste: {xyz}")
        self.state.solid = {
            "label": str(payload.get("label", xyz.stem)).strip() or xyz.stem,
            "xyz_path": str(xyz),
            "observables_path": str(payload.get("observables_path", "")).strip(),
            "preparation": "user solid XYZ",
        }
        self.state.stage = "adsorbate"
        self.state.message = (
            "Quale adsorbato vuoi studiare? Indica nome, SMILES o percorso XYZ."
        )

    def _set_adsorbate(self, payload: Mapping[str, Any]) -> None:
        label = str(payload.get("label", "")).strip()
        xyz_path = str(payload.get("xyz_path", "")).strip()
        observables_path = str(payload.get("observables_path", "")).strip()
        if xyz_path:
            xyz = Path(xyz_path).expanduser().resolve()
            if not xyz.is_file():
                raise ValueError(f"la struttura dell'adsorbato non esiste: {xyz}")
            self.state.adsorbate = {
                "label": label or xyz.stem,
                "xyz_path": str(xyz),
                "observables_path": observables_path,
                "preparation": "user XYZ",
            }
        else:
            if not label:
                raise ValueError("indica l'adsorbato")
            helper = KeymakerSimulationWorkflow(self.root)
            molecule = helper._prepare_molecule({"label": label, "count": 1})
            self.state.adsorbate = asdict(molecule)
        self.state.stage = "surface_options"
        self.state.message = (
            "SERAPH userà NPBC, manterrà espliciti gli strati superficiali e "
            "rappresenterà il bulk rimosso solo sul lato interno con "
            "CPCM/interfaccia. Vanno bene normale (0,0,1), profondità 6 Å, "
            "altezza adsorbato 2 Å e scansione atop/bridge con diffusione?"
        )

    def _set_surface_options(self, payload: Mapping[str, Any]) -> None:
        normal_raw = payload.get("normal", (0.0, 0.0, 1.0))
        if isinstance(normal_raw, str):
            normal_raw = tuple(
                float(value.strip()) for value in normal_raw.split(",")
            )
        normal = np.asarray(normal_raw, dtype=float)
        if normal.shape != (3,) or np.any(~np.isfinite(normal)):
            raise ValueError("la normale deve contenere tre componenti finite")
        self.state.options = {
            "normal": normal.tolist(),
            "explicit_depth_angstrom": float(
                payload.get("explicit_depth_angstrom", 6.0)
            ),
            "substrate_dielectric": float(
                payload.get("substrate_dielectric", 11.7)
            ),
            "exclusion_gap_angstrom": float(
                payload.get("exclusion_gap_angstrom", 0.05)
            ),
            "surface_layer_tolerance_angstrom": float(
                payload.get("surface_layer_tolerance_angstrom", 0.35)
            ),
            "adsorption_height_angstrom": float(
                payload.get("adsorption_height_angstrom", 2.0)
            ),
            "include_atop_sites": bool(payload.get("include_atop_sites", True)),
            "include_bridge_sites": bool(payload.get("include_bridge_sites", True)),
            "maximum_sites": int(payload.get("maximum_sites", 64)),
            "diffusion": bool(payload.get("diffusion", True)),
            "diffusion_images": int(payload.get("diffusion_images", 11)),
            "freeze_explicit_solid": bool(
                payload.get("freeze_explicit_solid", True)
            ),
        }
        self.state.construction = "surface-interface"
        self.state.stage = "ready"
        self.state.message = (
            "SERAPH è pronto a tagliare la superficie, generare le geometrie "
            "di adsorbimento e preparare i percorsi di diffusione C2. Procedo?"
        )

    def _resolve_backend(self, payload: Mapping[str, Any]) -> None:
        from .capabilities import load_runtime_capabilities

        level = str(payload.get("level", "L0"))
        requested = str(payload.get("backend", "auto"))
        environment = load_runtime_capabilities(self.root).environment
        selection = resolve_link_backend_selection(
            environment,
            level=level,
            requested_backend=requested,
        )
        self.state.backend_selection = selection
        if selection["requires_confirmation"]:
            self.state.message = str(selection["reason"])
        else:
            self.state.options["electronic_backend"] = selection["backend"]
            self.state.message = (
                f"Backend {selection['backend']} verificato per "
                f"{selection['level']} tramite il registro comune e LINK."
            )

    def _execute(self) -> None:
        self._execute_foreground()

    def _execute_foreground(self) -> None:
        self._refresh_preparations()
        if self.state.workflow_kind != "surface":
            raise ValueError(
                "questa vista SERAPH prepara superfici; il profilo solvente coordina "
                "ARCHITECT → SENTINEL/MIFUNE → ZAFF → CYPHER"
            )
        self._execute_surface()

    def _execute_surface(self) -> None:
        if not self._species_ready(self.state.solid):
            raise ValueError("SERAPH non trova la struttura XYZ del solido")
        if not self._species_ready(self.state.adsorbate):
            raise ValueError("SERAPH attende la preparazione L0 dell'adsorbato")
        solid_elements, solid_xyz, _comment = read_xyz_atoms_coords(
            self.state.solid["xyz_path"]
        )
        adsorbate_elements, adsorbate_xyz, _comment = read_xyz_atoms_coords(
            self.state.adsorbate["xyz_path"]
        )
        solid_charges = self._charges(self.state.solid, len(solid_elements))
        adsorbate_charges = self._charges(
            self.state.adsorbate, len(adsorbate_elements)
        )
        options = dict(self.state.options)
        cut = cut_solid_surface(
            SurfaceCutRequest(
                solid_elements=tuple(solid_elements),
                solid_coordinates_angstrom=solid_xyz,
                solid_charges_e=solid_charges,
                normal=np.asarray(options["normal"], dtype=float),
                explicit_depth_angstrom=float(
                    options["explicit_depth_angstrom"]
                ),
                substrate_dielectric=float(options["substrate_dielectric"]),
                exclusion_gap_angstrom=float(options["exclusion_gap_angstrom"]),
                surface_layer_tolerance_angstrom=float(
                    options["surface_layer_tolerance_angstrom"]
                ),
            )
        )
        sites = automatic_surface_sites(
            cut,
            include_atop=bool(options["include_atop_sites"]),
            include_bridge=bool(options["include_bridge_sites"]),
            maximum_sites=int(options["maximum_sites"]),
        )
        diffusion_paths = (
            (
                SurfaceDiffusionRequest(
                    sites[0],
                    sites[1],
                    images=int(options["diffusion_images"]),
                ),
            )
            if bool(options["diffusion"]) and len(sites) >= 2
            else ()
        )
        study = SeraphSurfaceBuilder(
            SeraphSurfaceStudyRequest(
                cut=cut,
                adsorbate=AdsorbateTemplate(
                    name=str(self.state.adsorbate.get("label", "adsorbate")),
                    elements=tuple(adsorbate_elements),
                    coordinates_angstrom=adsorbate_xyz,
                    charges_e=adsorbate_charges,
                ),
                adsorption_height_angstrom=float(
                    options["adsorption_height_angstrom"]
                ),
                sites=sites,
                diffusion_paths=diffusion_paths,
                freeze_explicit_solid=bool(options["freeze_explicit_solid"]),
            )
        ).build()
        run_dir = (
            self.session_dir
            / f"run-{len(list(self.session_dir.glob('run-*'))) + 1:04d}"
        )
        paths = write_seraph_surface_study(study, run_dir)
        self.state.request_path = paths["manifest"]
        self.state.result = {
            **paths,
            "configuration_count": len(study.configurations),
            "diffusion_path_count": len(study.diffusion_paths),
            "molecule_count": 1,
            "termination": "surface-study-prepared",
            "handoff": {
                **dict(study.handoff),
                "link_backend_selection": dict(self.state.backend_selection),
                "environment_route": environment_route("surface").to_dict(),
            },
        }
        self.state.stage = "complete"
        self.state.message = (
            f"SERAPH ha preparato {len(study.configurations)} geometrie di "
            f"adsorbimento e {len(study.diffusion_paths)} percorso/i di diffusione "
            "su superficie NPBC. Il bulk monolaterale implicito e l'handoff "
            "ZAFF/LINK sono pronti."
        )

    def _refresh_preparations(self) -> None:
        helper = KeymakerSimulationWorkflow(self.root)
        for role in ("adsorbate",):
            record = getattr(self.state, role)
            if not record or not record.get("preparation_path"):
                continue
            molecule = helper._prepare_molecule(
                {
                    "label": record.get("label", ""),
                    "count": 1,
                    "smiles": record.get("smiles", ""),
                }
            )
            setattr(self.state, role, asdict(molecule))

    @staticmethod
    def _species_ready(record: Mapping[str, Any]) -> bool:
        if not record.get("xyz_path") or not Path(str(record["xyz_path"])).is_file():
            return False
        if record.get("preparation_path"):
            from .simulation_workflow import SimulationMolecule

            return _preparation_complete(SimulationMolecule(**record))
        return True

    @staticmethod
    def _charges(record: Mapping[str, Any], count: int) -> np.ndarray:
        path = Path(str(record.get("observables_path", "")))
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            values = np.asarray(raw.get("cm5_charges_e", []), dtype=float)
            if values.shape == (count,):
                return values
        return np.zeros(count)

    def _read(self) -> SeraphSession:
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        if raw.get("schema") != SERAPH_SESSION_SCHEMA:
            raise ValueError("sessione SERAPH incompatibile")
        return SeraphSession(**raw)

    def _write(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        atomic_json_write(self.state_path, asdict(self.state))
