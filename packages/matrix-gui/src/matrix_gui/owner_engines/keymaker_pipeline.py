"""Five-menu scientific contract for KEYMAKER.

The pipeline is deliberately presentation-neutral.  Each menu can be entered
with resident artifacts or can consume the verified output of the previous
menu.  Scientific modules remain responsible for calculations; KEYMAKER owns
only routing, prerequisites, provenance and explicit user choices.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import product
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence

from matrix_chem import (
    build_topology_objects,
    read_geometry,
    read_geometry_with_kind,
    read_xyz,
    write_xyz,
)
from matrix_chem.topology.elements import atomic_number
from matrix_oracle import LCB26ExploitationCatalog
from matrix_sentinel import GeneticCoordinateSpec, recommend_genetic_search
from matrix_core import (
    CalculationResources,
    PACKAGE_CAPABILITIES,
    ProvenanceLedger,
    authorize_calculation_launch,
    build_five_tool_keymaker_plan,
    build_toolchain_plan,
    calculation_launch_plan_lines,
    commit_validated_handoff,
    FROZEN_KEYMAKER_STAGES,
    build_reproducibility_manifest,
    build_molecule_scientific_report,
    frozen_keymaker_stage_labels,
    dry_run_five_tool_keymaker_plan,
    immutable_five_tool_artifact,
    record_toolchain_stage,
    read_five_tool_keymaker_plan,
    toolchain_artifact,
    toolchain_readiness,
    validate_toolchain_plan,
    sha256_file,
    validate_frozen_keymaker_stage_sequence,
    write_reproducibility_manifest,
    write_molecule_scientific_report,
    validate_tool_compatibility,
    validate_unit_handoff,
    write_five_tool_keymaker_plan,
    read_remote_job_state,
)

from ..molecule_commands import build_smiles_artifacts
from ..atomic_io import atomic_json_write
from ..molecule_viewer import avogadro_command
from ..calculation_gateway import (
    authorize_gateway_environment,
    prepare_gateway_command,
)
from ..keymaker_operations import (
    ArtifactRegistry,
    aggregate_keymaker_scientific_validation,
    build_qm_status_snapshot,
    GRAPHIC_ROLES,
    configured_background_command,
    compare_keymaker_sessions,
    control_background_job,
    dry_run_request,
    execution_dag,
    export_session_archive,
    graphic_artifact_contract_schema,
    import_session_archive,
    launch_background_job,
    menu_contract_schema,
    read_background_job,
    read_job_log_tail,
    read_qm_telemetry_tail,
    request_fingerprint,
    semantic_validate_artifacts,
    step_presentation_policy,
    validate_graphic_artifact_contract,
    visual_quality_report,
    write_final_manifest,
    write_session_report,
)
from ..keymaker_governance import (
    DecisionCheckpointManager,
    DecisionLedger,
    NotificationCenter,
    ResourceScheduler,
)
from ..keymaker_remote_execution import remote_keymaker_monitor_command
from ..keymaker_operational_workspace import (
    OperationalPresetStore,
    PROPERTY_BRANCH_FORMS,
    accessible_graphic_defaults,
    cache_impact,
    diagnose_job,
    estimate_resources,
    provenance_graph,
    session_storyboard,
    validate_property_branch,
)
from ..keymaker_session_control import (
    DecisionUndoManager,
    ManifestSigner,
    PropertiesBatchExecutor,
    RemoteNodeMonitor,
    SessionArchiveIndex,
    SessionForkManager,
    SessionMigrator,
    StorageManager,
    unified_viewer_manifest,
)
from ..keymaker_production_control import (
    AdaptiveRuntimeEstimator,
    AutomaticRecovery,
    CredentialDiagnostics,
    DifferentialValidator,
    GlobalPreflight,
    ReproducibilityPackager,
    RemoteTransferManager,
    VisualVariantComparator,
)
from ..keymaker_onic import (
    inspect_keymaker_onic_handoff,
    keymaker_onic_route,
    keymaker_scientific_path_route,
    normalize_keymaker_stationary_point,
)
from ..keymaker_check import write_standard_symmetry_check_request


def _switch_gaff_contract(graph, switch_xyz: Path) -> dict[str, object]:
    """Ask ORACLE to freeze a force-field topology that agrees with SWITCH."""

    from matrix_oracle import build_preoptimization_topology_contract
    from matrix_switch import build_cartesian_seed, complete_graph_hydrogens

    explicit = build_cartesian_seed(graph, complete_hydrogens=False)
    completion = complete_graph_hydrogens(graph, explicit)
    realized = read_xyz(switch_xyz)
    if tuple(realized.atoms) != tuple(completion.geometry.atoms):
        raise ValueError("SWITCH atom order changed before GAFF assignment")
    atom_charges = tuple(float(atom.formal_charge) for atom in graph.atoms) + (0.0,) * (
        len(realized.atoms) - len(graph.atoms)
    )
    contract = build_preoptimization_topology_contract(
        realized,
        expected_bonds=completion.bonds,
        atom_charges=atom_charges,
    )
    return {
        "bonds": contract.bonds,
        "atom_types": contract.gaff_atom_types,
        "atom_charges": contract.atom_charges,
        "topology_fixed": contract.topology_fixed,
        "gaff_eligible": contract.gaff_eligible,
        "topology_hash": contract.topology_hash,
        "reason": contract.reason,
        "contract": contract.to_dict(),
    }


PIPELINE_SCHEMA = "matrix.keymaker.five_menu_pipeline.v1"
FROZEN_FRAGMENT_PROTOCOL_SCHEMA = "matrix.keymaker.exploration_exploitation_protocol.v1"
FINAL_MENU = "prediction_assignment"
LEGACY_FINAL_MENU = "properties"
MENU_ORDER = ("input", "perception", "exploration", "exploitation", FINAL_MENU)


def frozen_fragment_protocol() -> dict[str, Any]:
    """Return the frozen GA-to-Hessian contract used by fragment workflows."""

    validate_frozen_keymaker_stage_sequence(FROZEN_KEYMAKER_STAGES, allow_prefix=False)
    owners = {
        "SENTINEL-basin-definition": "SENTINEL",
        "ZAFF-fast-GA": "ZAFF-fast",
        "CYPHER-reduction-and-medoid-selection": "CYPHER",
        "exact-equivalent-geometry-deduplication": "CYPHER",
        "xTB-medoid-optimization": "xTB",
        "ORACLE-GDV32-L0-single-point": "ORACLE/GDV32",
        "ORACLE-GDV32-L0-optimization-and-Hessian": "ORACLE/GDV32",
    }
    return {
        "schema": FROZEN_FRAGMENT_PROTOCOL_SCHEMA,
        "status": "frozen",
        "stages": list(FROZEN_KEYMAKER_STAGES),
        "stage_graph": [
            {
                "id": stage,
                "owner": owners[stage],
                "status": "required",
                "labels": frozen_keymaker_stage_labels()[stage],
            }
            for stage in FROZEN_KEYMAKER_STAGES
        ],
        "exploration": {
            "controller": "SENTINEL",
            "engine": "ZAFF-fast",
            "role": "multiobjective-genetic-exploration",
        },
        "ga": {
            "owner": "ZAFF-fast",
            "repetitions_per_basin": 3,
            "population_size": 24,
            "offspring_size": 18,
            "generations": 30,
            "islands": 2,
            "migration_interval": 10,
            "objectives": [
                "physical-energy:minimize",
                "continuous-hydrogen-bond-coordination:maximize",
            ],
        },
        "cypher": {
            "owner": "CYPHER",
            "preclustering_rmsd_angstrom": 0.75,
            "final_exploration_rmsd_angstrom": 0.25,
        },
        "deduplication": {
            "rule": "exact-equivalent-geometry-only",
            "distance_matrix_tolerance_angstrom": 0.005,
            "coordinate_tolerance_angstrom": 0.005,
            "energy_only_merging": False,
            "equivalent_atoms": "chemically declared atom permutations",
        },
        "xtb": {"method": "GFN2-xTB", "optimization": "tight"},
        "l0_single_point": {
            "owner": "ORACLE/GDV32",
            "geometry_policy": "fixed-XTB-geometry",
            "route": "B3LYP/6-31+G* EmpiricalDispersion=GD3BJ SP",
        },
        "l0_opt_freq": {
            "owner": "ORACLE/GDV32",
            "route": "B3LYP/6-31+G* EmpiricalDispersion=GD3BJ Opt Freq",
            "imaginary_frequency_cutoff_cm1": -10.0,
            "imaginary_mode_rescue": "both-sign-displacement-and-reoptimization",
        },
    }


def keymaker_five_menu_protocol() -> dict[str, Any]:
    """Return the complete scientific contract shown by the five menus."""

    return {
        "schema": PIPELINE_SCHEMA,
        "frozen_fragment_protocol": frozen_fragment_protocol(),
        "menu_order": list(MENU_ORDER),
        "independent_entry": True,
        "sequential_handoff": True,
        "standard_symmetry_stability_check": {
            "protocol": "matrix.link.symmetry_stability.standard.v1",
            "placement": "before symmetry-constrained exploitation",
            "selection": "all non-totally-symmetric SONIC blocks unless explicitly selected",
            "gradient_grid": (
                "center once plus one positive displacement per selected coordinate; "
                "negative displacements generated by symmetry"
            ),
            "analysis": "Wilson GF",
            "stable": "continue with the frozen parent-symmetry contract",
            "unstable": (
                "displace along the most negative mode and repeat ORACLE and SMITH"
            ),
        },
        "menus": {
            "input": {
                "accepts": ["XYZ", "QM_OUTPUT", "FCHK", "SMILES"],
                "required": ["molecule_count"],
                "operations": [
                    "resolve or extract Cartesian structure",
                    "use a supplied GOOD geometry without LCB26 or MATRIX-GFN2",
                    "otherwise select LCB26 or resident Cartesian MATRIX-GFN2 automatically",
                    "record source program and claimed geometry level",
                    "display the complete system in Avogadro",
                    "ask which menu should consume the structure",
                ],
                "produces": ["system_geometry", "molecular_partition", "provenance"],
                "lcb26_fragment_selection": {
                    "question": "amino acid or amino-acidic residue",
                    "families": ["amino_acids", "aminoacidic_residues"],
                    "availability_flag": "exploitation_already_done",
                },
            },
            "perception": {
                "owner": "ORACLE",
                "operations": [
                    "symmetry and pseudosymmetry",
                    "topology, rings, synthons and chemically active sites",
                    "CM5 charges and Mayer bond orders",
                    "coordinate and electronic descriptors required downstream",
                    "L1-to-PL1 posterior geometry refinement when input is L1",
                    "geometry realization from LCB26 or another fragment source",
                ],
                "fragment_policy": (
                    "non-bonded molecular fragments are perceived independently "
                    "and retain their molecular identities"
                ),
                "produces": [
                    "perceived_system",
                    "independent_fragment_records",
                    "population_observables",
                    "definitive_geometry",
                ],
            },
            "exploration": {
                "samplers": {
                    "GENETIC_ALGORITHM": "SENTINEL",
                    "MONTE_CARLO": "SENTINEL",
                    "MOLECULAR_DYNAMICS": "MIFUNE",
                },
                "search_domains": ["INTRAMOLECULAR", "INTERMOLECULAR", "COMBINED"],
                "structural_reduction": "CYPHER clustering and verified medoids",
                "produces": ["ensemble", "cluster_assignments", "medoid_seeds"],
            },
            "exploitation": {
                "accepts": ["input geometry", "exploration seeds", "resident seeds"],
                "scope": "rigid-rotor harmonic-oscillator (RRHO)",
                "sequence": [
                    "check non-totally-symmetric curvature when parent symmetry is retained",
                    "lower symmetry and rebuild ORACLE/SONIC contracts when required",
                    "geometry optimization at the selected QM level",
                    "optional final Cartesian Hessian",
                    "Cartesian-to-SONIC Hessian transformation",
                    "harmonic frequencies, normal modes and PED",
                    "reject structures with imaginary frequencies",
                    "RRHO thermochemical quantities",
                ],
                "produces": [
                    "optimized_geometry",
                    "final_hessian",
                    "harmonic_analysis",
                    "RRHO_results",
                ],
            },
            "prediction_assignment": {
                "scope": "predictions and assignments beyond RRHO",
                "starts_from": ["exploitation RRHO artifacts", "resident verified artifacts"],
                "menu": ["anharmonic contributions"],
                "branches": {
                    "rotational": {
                        "owner": "MATRIX ROVIB",
                        "equilibrium_geometry": "PL1",
                        "vibrational_corrections": "L0 anharmonic",
                        "products": ["ground-state rotational constants"],
                    },
                    "wms_rot": {
                        "owner": "MATRIX ROVIB · WMS-Rot",
                        "requires": [
                            "equilibrium or ground-state rotational constants",
                            "declared isotopic composition",
                            "explicit Hamiltonian, reduction and frequency window",
                        ],
                        "operations": [
                            "generate the auditable WMS-Rot input",
                            "simulate the rotational stick spectrum and line list",
                            "render the spectrum with quantum-number assignments",
                        ],
                        "products": [
                            "WMS-Rot input",
                            "assigned rotational line list",
                            "rotational stick spectrum",
                            "publication table",
                        ],
                        "guard": (
                            "WMS-Rot owns the rotational Hamiltonian calculation; "
                            "KEYMAKER only routes inputs, background execution and artifacts"
                        ),
                    },
                    "morpheus": {
                        "owner": "MORPHEUS",
                        "requires": [
                            "parent geometry",
                            "isotopologue moments of inertia or rotational constants",
                            "L0 vibration-rotation corrections, cached or delegated to TRINITY",
                            "explicit constraints, priors and excluded observations",
                        ],
                        "operations": [
                            "fit the semiexperimental equilibrium structure",
                            "inspect rank, conditioning, influence and coordinate stability",
                            "run multistart and leave-one-out final validation",
                        ],
                        "products": [
                            "semiexperimental equilibrium geometry",
                            "calculated-versus-observed rotational constants",
                            "uncertainty and correlation diagnostics",
                            "validated MORPHEUS report",
                        ],
                        "handoff": (
                            "the validated semiexperimental geometry may replace PL1 as "
                            "the best structural input to WMS-Rot and downstream properties"
                        ),
                        "guard": (
                            "MORPHEUS owns structural fitting; TRINITY owns missing "
                            "vibration-rotation corrections and LINK owns finite realization"
                        ),
                    },
                    "vibrational": {
                        "owner": "MATRIX ROVIB",
                        "optional_L1_harmonic": True,
                        "frequencies": ("L1 harmonic values plus matched anharmonic corrections"),
                        "intensities": {
                            "IR": "L1 harmonic when available",
                            "Raman": "L0 when L1 Raman intensities are unavailable",
                        },
                        "mode_assignment": "delegated to MATRIX ROVIB",
                        "products": ["IR spectrum", "Raman spectrum"],
                    },
                    "thermodynamics": {
                        "owner": "MATRIX THERMO",
                        "requires": [
                            "validated minimum",
                            "electronic energy",
                            "rotational constants",
                            "vibrational levels or frequencies",
                        ],
                        "conditions": ["temperature grid", "pressure or standard state"],
                        "products": [
                            "partition functions",
                            "zero-point energy",
                            "enthalpy",
                            "entropy",
                            "Gibbs energy",
                            "heat capacities",
                            "equilibrium constants when a reaction is defined",
                        ],
                    },
                    "kinetics": {
                        "owners": {
                            "transition_state_search_and_irc": "LINK",
                            "rate_theory_and_network": "MATRIX KINETICS",
                        },
                        "requires": [
                            "explicit reaction definition",
                            "validated reactant and product minima",
                            "validated transition state with exactly one imaginary mode",
                            "reaction-path connectivity",
                        ],
                        "handoff": "validated, versioned LINK transition-state artifact",
                        "methods": ["TST", "tunnelling correction", "RRKM/master equation"],
                        "products": ["temperature-dependent rate constants"],
                        "guard": (
                            "reaction paths and transition states are never inferred "
                            "from a collection of minima"
                        ),
                    },
                    "electronic_uv_vis": {
                        "owner": "MATRIX ET/electronic spectroscopy tool",
                        "requires": [
                            "selected ground-state geometry",
                            "explicit excited-state method and state manifold",
                        ],
                        "operation": "delegate excited states, state tracking and spectrum",
                        "products": [
                            "excited-state table",
                            "state assignments",
                            "stick spectrum",
                            "broadened UV-Vis spectrum",
                        ],
                    },
                    "zaff_force_field": {
                        "owner": "ARCHITECT",
                        "requires": [
                            "perceived molecular topology and definitive geometry",
                            "explicit electronic reference data",
                            "declared training and validation partitions",
                        ],
                        "reference_data": [
                            "energies",
                            "gradients",
                            "Hessians",
                            "charges, multipoles and other requested observables",
                        ],
                        "operations": [
                            "select the ZAFF functional form and parameter blocks",
                            "fit parameters to weighted electronic reference data",
                            "validate outside the training partition",
                            "publish residuals, uncertainty and transferability diagnostics",
                        ],
                        "products": [
                            "versioned ZAFF force field",
                            "training diagnostics",
                            "independent validation report",
                        ],
                        "guard": (
                            "ARCHITECT never reports a fitted ZAFF field without "
                            "reference-data provenance and validation diagnostics"
                        ),
                    },
                },
            },
        },
    }


@dataclass
class MenuState:
    status: str = "not_started"
    inputs: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    message: str = ""
    readiness: dict[str, Any] = field(default_factory=dict)
    request_path: str = ""
    result_path: str = ""
    attempts: int = 0


@dataclass
class KeymakerPipelineState:
    schema: str = PIPELINE_SCHEMA
    active_menu: str = "input"
    menus: dict[str, MenuState] = field(
        default_factory=lambda: {name: MenuState() for name in MENU_ORDER}
    )
    species: list[dict[str, Any]] = field(default_factory=list)
    seed_funnel: dict[str, Any] = field(default_factory=dict)
    presentation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "active_menu": self.active_menu,
            "menus": {name: asdict(value) for name, value in self.menus.items()},
            "species": [dict(value) for value in self.species],
            "seed_funnel": dict(self.seed_funnel),
            "presentation": dict(self.presentation),
            "protocol": keymaker_five_menu_protocol(),
        }


class KeymakerPipeline:
    """Persist menu routing and artifact provenance without running science."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.state_path = self.root / "state" / "keymaker-five-menu.json"
        self.migrator = SessionMigrator(self.root)
        if self.migrator.inspect().get("required"):
            self.migrator.migrate()
        self.registry = ArtifactRegistry(self.root)
        self.decision_ledger = DecisionLedger(self.root)
        self.checkpoints = DecisionCheckpointManager(self.root, ledger=self.decision_ledger)
        self.scheduler = ResourceScheduler(self.root)
        self.notifications = NotificationCenter(self.root)
        self.presets = OperationalPresetStore(self.root)
        self.batch_executor = PropertiesBatchExecutor(self.root)
        self.forks = SessionForkManager(self.root)
        self.undo_manager = DecisionUndoManager(self.root, self.decision_ledger)
        self.storage = StorageManager(self.root)
        self.remote_nodes = RemoteNodeMonitor(self.root, profile=self.scheduler.profile)
        self.signer = ManifestSigner(self.root)
        self.archive_index = SessionArchiveIndex(self.root)
        self.global_preflight = GlobalPreflight(self.root)
        self.recovery = AutomaticRecovery(self.root)
        self.runtime_estimator = AdaptiveRuntimeEstimator(self.root)
        self.variant_comparator = VisualVariantComparator()
        self.credential_diagnostics = CredentialDiagnostics(self.root)
        self.reproducibility = ReproducibilityPackager(self.root)
        self.differential_validator = DifferentialValidator()
        self.remote_transfers = RemoteTransferManager(self.root)
        self.cache_path = self.root / "state" / "keymaker-cache.json"
        self._cache_payload: dict[str, Any] | None = None
        self._cache_mtime_ns: int | None = None
        self.state = self._read() if self.state_path.is_file() else KeymakerPipelineState()
        self.recovery.audit()
        if not self.archive_index.snapshot()["sessions"]:
            self.archive_index.add(
                self.root,
                label=self.root.name,
                metadata={"status": "active"},
            )

    def snapshot(self) -> dict[str, Any]:
        for menu in MENU_ORDER:
            self.state.menus[menu].readiness = self._readiness(menu)
        payload = self.state.to_dict()
        payload["operations"] = self._operations_snapshot()
        return payload

    def select_menu(self, menu: str) -> dict[str, Any]:
        normalized = str(menu).strip().casefold()
        if normalized not in MENU_ORDER:
            raise ValueError(f"unknown KEYMAKER menu: {menu}")
        self.state.active_menu = normalized
        self._write()
        return self.snapshot()

    def record_artifacts(
        self,
        menu: str,
        *,
        inputs: list[Mapping[str, Any]] | None = None,
        outputs: list[Mapping[str, Any]] | None = None,
        status: str = "ready",
        message: str = "",
    ) -> dict[str, Any]:
        normalized = str(menu).strip().casefold()
        if normalized not in MENU_ORDER:
            raise ValueError(f"unknown KEYMAKER menu: {menu}")
        if status not in {"not_started", "ready", "running", "complete", "blocked", "failed"}:
            raise ValueError(f"invalid KEYMAKER menu status: {status}")
        entry = self.state.menus[normalized]
        if inputs is not None:
            entry.inputs = self._register_existing_records(
                [dict(value) for value in inputs],
                producer=f"KEYMAKER {normalized} input",
            )
        if outputs is not None:
            entry.outputs = self._register_existing_records(
                [dict(value) for value in outputs],
                producer=self._owner(normalized, {}),
            )
        entry.status = status
        entry.message = str(message)
        self._write()
        return self.snapshot()

    def prepare_input(
        self,
        *,
        source_type: str,
        source: str,
        program: str = "",
        molecule_count: int,
        species: list[Mapping[str, Any]] | None = None,
        geometry_level: str = "unknown",
        geometry_quality: str = "auto",
        charge: int | None = None,
        multiplicity: int = 1,
        gfnff_force_field: str | Path | None = None,
        open_in_avogadro: bool = True,
    ) -> dict[str, Any]:
        """Resolve one supported input to XYZ and optionally display it."""

        kind = str(source_type).strip().upper()
        if kind not in {"XYZ", "QM_OUTPUT", "FCHK", "SMILES"}:
            raise ValueError("input source_type must be XYZ, QM_OUTPUT, FCHK or SMILES")
        count = int(molecule_count)
        if count < 1:
            raise ValueError("molecule_count must be positive")
        if int(multiplicity) < 1:
            raise ValueError("multiplicity must be positive")
        normalized_species = self._validate_species(species or [], count)
        quality = str(geometry_quality).strip().casefold().replace("-", "_")
        if quality not in {
            "auto",
            "good",
            "good_unchanged",
            "requires_preoptimization",
        }:
            raise ValueError("geometry_quality must be auto, GOOD, or requires_preoptimization")
        text = str(source).strip()
        if not text:
            raise ValueError("input source is required")
        resolved_charge = 0 if charge is None else int(charge)

        input_dir = self.root / "keymaker-input"
        input_dir.mkdir(parents=True, exist_ok=True)
        if kind == "SMILES":
            smi_path, xyz_path, svg_path = build_smiles_artifacts(
                text,
                workspace=input_dir,
                title="keymaker-input",
            )
            source_artifact = smi_path
            initialization = self._prepare_smiles_geometry(
                text,
                switch_xyz=xyz_path,
                output_xyz=input_dir / "system.xyz",
                multiplicity=int(multiplicity),
                gfnff_force_field=gfnff_force_field,
            )
            resolved_charge = int(initialization["charge"])
            xyz_path = Path(str(initialization["geometry_path"]))
            extra_outputs = [
                {"role": "depiction", "path": str(svg_path)},
                {
                    "role": "initialization_provenance",
                    "path": str(initialization["manifest_path"]),
                    "route": str(initialization["route"]),
                },
            ]
            if initialization.get("topology_path"):
                extra_outputs.append(
                    {
                        "role": "initial_oracle_topology",
                        "path": str(initialization["topology_path"]),
                        "topology_fixed": bool(initialization["topology_fixed"]),
                    }
                )
        else:
            source_artifact = Path(text).expanduser().resolve()
            if not source_artifact.is_file():
                raise FileNotFoundError(f"input source not found: {source_artifact}")
            if kind == "QM_OUTPUT":
                parser_by_program = {
                    "gaussian": "gaussian",
                    "molpro": "molpro",
                    "mrcc": "mrcc",
                    "orca": "orca",
                    "pyscf": "pyscf",
                    "xtb": "xtb",
                    "et": "et",
                }
                selected_program = str(program).strip().casefold()
                if selected_program not in parser_by_program:
                    raise ValueError(
                        "QM output program must be Gaussian, Molpro, MRCC, ORCA, PySCF, XTB or eT"
                    )
                geometry = read_geometry_with_kind(
                    source_artifact, parser_by_program[selected_program]
                )
            elif kind == "FCHK":
                geometry = read_geometry_with_kind(source_artifact, "fchk")
            else:
                geometry = (
                    read_xyz(source_artifact)
                    if source_artifact.suffix.casefold() in {".xyz", ".xyzin"}
                    else read_geometry(source_artifact)
                )
            xyz_path = input_dir / "system.xyz"
            write_xyz(
                xyz_path,
                geometry.atoms,
                geometry.coordinates_angstrom,
                comment=(
                    f"KEYMAKER input extracted from {source_artifact}; "
                    f"source_format={geometry.source_format}"
                ),
            )
            resolved_charge = int(geometry.charge or 0) if charge is None else int(charge)
            optimizer_summary = ""
            preoptimization_attempts: list[dict[str, str]] = []
            oracle_topology_path = ""
            sonic_topology_reusable = False
            if quality == "requires_preoptimization":
                preoptimization_arguments: dict[str, object] = {
                    "output_xyz": xyz_path,
                    "charge": resolved_charge,
                    "multiplicity": int(multiplicity),
                }
                # Keep the historical call boundary intact when no explicit
                # resident GFN-FF parameter source was requested.  Besides
                # preserving third-party owner-engine adapters, this makes the
                # optional extension genuinely optional.
                if gfnff_force_field is not None:
                    preoptimization_arguments["gfnff_force_field"] = gfnff_force_field
                preoptimization = self._preoptimize_cartesian_geometry(
                    xyz_path,
                    **preoptimization_arguments,
                )
                optimizer_summary = str(preoptimization["summary_path"])
                preoptimization_attempts = list(preoptimization["attempts"])
                geometry = read_xyz(xyz_path)
                from matrix_oracle import build_preoptimization_topology_contract

                final_topology = build_preoptimization_topology_contract(geometry)
                oracle_topology_path = str(xyz_path.with_suffix(".oracle-topology.json"))
                atomic_json_write(Path(oracle_topology_path), final_topology.to_dict())
                sonic_topology_reusable = final_topology.topology_fixed
            depiction_path = input_dir / "system-2d.png"
            try:
                from ..motion_viewer import render_sonic_style_png

                numbers = tuple(int(atomic_number(atom) or 0) for atom in geometry.atoms)
                _continuous, discrete, _rings, synthons, aromaticity = build_topology_objects(
                    geometry.coordinates_angstrom,
                    numbers,
                )
                bonds = tuple(tuple(int(index) for index in bond) for bond in discrete.bonds)
            except Exception:
                bonds = ()
            depiction_path.write_bytes(
                render_sonic_style_png(
                    tuple(geometry.atoms),
                    geometry.coordinates_angstrom,
                    bonds,
                )
            )
            extra_outputs = [{"role": "depiction", "path": str(depiction_path)}]
            initialization_path = input_dir / "system.initialization.json"
            direct_route = (
                str(preoptimization["route"])
                if quality == "requires_preoptimization"
                else "provided_good"
                if quality in {"good", "good_unchanged"}
                else "provided_geometry"
            )
            atomic_json_write(
                initialization_path,
                {
                    "schema": "matrix.keymaker.geometry_initialization.v1",
                    "route": direct_route,
                    "geometry_quality": quality,
                    "geometry_path": str(xyz_path),
                    "lcb25_skipped": True,
                    "lcb26_skipped": True,
                    "matrix_gfn2_skipped": "matrix_gfn2_cartesian" not in direct_route,
                    "optimizer_summary": optimizer_summary,
                    "preoptimization_attempts": preoptimization_attempts,
                    "topology_policy": (
                        "topology_flexible"
                        if quality == "requires_preoptimization"
                        else "not_applicable"
                    ),
                    "sonic_oracle_topology": oracle_topology_path,
                    "oracle_deferred": quality != "requires_preoptimization",
                    "sonic_deferred": True,
                    "sonic_topology_reusable": sonic_topology_reusable,
                },
            )
            extra_outputs.append(
                {
                    "role": "initialization_provenance",
                    "path": str(initialization_path),
                    "route": direct_route,
                }
            )
            if oracle_topology_path:
                extra_outputs.append(
                    {
                        "role": "sonic_oracle_topology",
                        "path": oracle_topology_path,
                        "topology_fixed": True,
                    }
                )

        if open_in_avogadro:
            subprocess.Popen(avogadro_command(xyz_path))

        self.state.active_menu = "input"
        entry = self.state.menus["input"]
        entry.inputs = [
            {
                "role": "source",
                "source_type": kind,
                "program": str(program).strip(),
                "path": str(source_artifact) if kind != "SMILES" else str(source_artifact),
                "molecule_count": count,
                "geometry_level": str(geometry_level).strip() or "unknown",
                "geometry_quality": quality,
                "charge": resolved_charge,
                "multiplicity": int(multiplicity),
            }
        ]
        entry.outputs = [
            {
                "role": "system_geometry",
                "path": str(xyz_path),
                "molecule_count": count,
                "geometry_level": str(geometry_level).strip() or "unknown",
                "geometry_quality": quality,
                "charge": resolved_charge,
                "multiplicity": int(multiplicity),
                "partition_status": "declared_pending_oracle_validation",
                "source_type": kind,
                "source_path": str(source_artifact),
                "constitutional_source": (text if kind == "SMILES" else None),
            },
            *extra_outputs,
        ]
        entry.outputs = self._register_existing_records(entry.outputs, producer="KEYMAKER input")
        self.state.species = normalized_species
        for name in MENU_ORDER[1:]:
            downstream = self.state.menus[name]
            downstream.status = "not_started"
            downstream.inputs = []
            downstream.outputs = []
            downstream.message = ""
            downstream.request_path = ""
            downstream.result_path = ""
        self.state.presentation.pop("sonic_classification", None)
        entry.status = "complete"
        entry.message = (
            "Sistema acquisito e mostrato in Avogadro. Scegliere Perception, "
            "Exploration, Exploitation o Prediction/Assignment."
        )
        self._write()
        return self.snapshot()

    def _prepare_smiles_geometry(
        self,
        smiles: str,
        *,
        switch_xyz: Path,
        output_xyz: Path,
        multiplicity: int,
        gfnff_force_field: str | Path | None = None,
    ) -> dict[str, object]:
        """Choose LCB26 or a resident Cartesian basin-finding route."""

        from matrix_oracle import query_lcb26
        from matrix_switch import parse_smiles

        lcb26_root = Path(__file__).resolve().parents[5] / "data" / "lcb26"
        matches = (
            query_lcb26(lcb26_root, smiles=smiles, limit=1)
            if (lcb26_root / "enriched" / "index.json").is_file()
            else ()
        )
        route = "lcb26"
        source = None
        optimizer_summary = ""
        initial_oracle_topology_path = ""
        sonic_oracle_topology_path = ""
        topology_fixed = False
        topology_reason = "ORACLE_TOPOLOGY_NOT_YET_REQUIRED"
        resolved_charge = 0
        if matches:
            relative = str(matches[0].get("geometry_path", "")).strip()
            candidate = (lcb26_root / "l1_geometries" / relative).resolve()
            if relative and lcb26_root in candidate.parents and candidate.is_file():
                source = candidate
        if source is not None:
            geometry = read_xyz(source)
            resolved_charge = int(geometry.charge or 0)
        else:
            route = "switch_preoptimization"
            graph = parse_smiles(smiles)
            resolved_charge = int(graph.total_formal_charge)
            gaff_contract = _switch_gaff_contract(graph, switch_xyz)
            initial_oracle_topology_path = str(
                output_xyz.with_suffix(".initial-oracle-topology.json")
            )
            initial_topology_contract = dict(gaff_contract["contract"])
            atomic_json_write(Path(initial_oracle_topology_path), initial_topology_contract)
            preoptimization = self._preoptimize_cartesian_geometry(
                switch_xyz,
                output_xyz=output_xyz,
                charge=resolved_charge,
                multiplicity=multiplicity,
                topology_bonds=gaff_contract["bonds"],
                topology_fixed=bool(gaff_contract["gaff_eligible"]),
                gfnff_force_field=gfnff_force_field,
            )
            route = "switch_" + str(preoptimization["route"])
            optimizer_summary = str(preoptimization["summary_path"])
            geometry = read_xyz(output_xyz)
            if preoptimization["topology_policy"] == "fixed":
                topology_fixed = bool(gaff_contract["topology_fixed"])
                topology_reason = str(gaff_contract["reason"])
                sonic_oracle_topology_path = initial_oracle_topology_path
            else:
                from matrix_oracle import build_preoptimization_topology_contract

                final_contract = build_preoptimization_topology_contract(geometry)
                sonic_oracle_topology_path = str(
                    output_xyz.with_suffix(".sonic-oracle-topology.json")
                )
                atomic_json_write(Path(sonic_oracle_topology_path), final_contract.to_dict())
                topology_fixed = final_contract.topology_fixed
                topology_reason = final_contract.reason
        if source is not None:
            write_xyz(
                output_xyz,
                geometry.atoms,
                geometry.coordinates_angstrom,
                comment=f"KEYMAKER initialization route={route}",
            )
        manifest_path = output_xyz.with_suffix(".initialization.json")
        atomic_json_write(
            manifest_path,
            {
                "schema": "matrix.keymaker.geometry_initialization.v1",
                "route": route,
                "smiles": smiles,
                "geometry_path": str(output_xyz),
                "charge": resolved_charge,
                "multiplicity": int(multiplicity),
                "lcb26_source": "" if source is None else str(source),
                "optimizer_summary": optimizer_summary,
                "preoptimization_attempts": (
                    [] if source is not None else preoptimization["attempts"]
                ),
                "topology_policy": (
                    "not_applicable"
                    if source is not None
                    else str(preoptimization["topology_policy"])
                ),
                "topology_fixed": topology_fixed,
                "topology_reason": topology_reason,
                "initial_oracle_topology": initial_oracle_topology_path,
                "sonic_oracle_topology": sonic_oracle_topology_path,
                "oracle_deferred": source is not None,
                "sonic_deferred": True,
                "sonic_topology_reusable": topology_fixed,
            },
        )
        return {
            "route": route,
            "geometry_path": str(output_xyz),
            "manifest_path": str(manifest_path),
            "charge": resolved_charge,
            "topology_path": sonic_oracle_topology_path,
            "topology_fixed": topology_fixed,
        }

    @staticmethod
    def _preoptimize_cartesian_geometry(
        source_xyz: Path,
        *,
        output_xyz: Path,
        charge: int,
        multiplicity: int,
        topology_bonds: Sequence[tuple[int, int]] = (),
        topology_fixed: bool = False,
        gfnff_force_field: str | Path | None = None,
    ) -> dict[str, object]:
        """Find a basin with native GFN-FF or topology-flexible MATRIX-GFN2."""

        from matrix_link import (
            OptimizerSettings,
            QMScanBackend,
            coordinate_model_from_xyzin,
            optimize_geometry,
        )
        from matrix_gfn2 import qualification_status

        seed_xyzin = output_xyz.with_name(f"{output_xyz.stem}.preoptimization-input.xyzin")
        shutil.copy2(source_xyz, seed_xyzin)
        model = coordinate_model_from_xyzin(
            seed_xyzin,
            kind="cartesian",
            coordinates=(),
        )
        candidates = []
        attempts = []
        if topology_fixed and gfnff_force_field is not None:
            from matrix_architect import load_complete_gfnff_model

            force_field = Path(gfnff_force_field).expanduser().resolve()
            load_complete_gfnff_model(force_field)
            candidates.append(
                (
                    "gfnff_cartesian",
                    QMScanBackend(
                        name="gfnff",
                        method="GFN-FF",
                        charge=int(charge),
                        multiplicity=int(multiplicity),
                        topology_bonds=tuple(topology_bonds),
                        force_field=force_field,
                    ),
                )
            )
        if qualification_status().production_ready:
            candidates.append(
                (
                    "matrix_gfn2_cartesian",
                    QMScanBackend(
                        name="matrix_gfn2",
                        method="MATRIX-GFN2",
                        charge=int(charge),
                        multiplicity=int(multiplicity),
                        gradient_mode="analytic",
                    ),
                )
            )
        if not candidates:
            raise RuntimeError(
                "Cartesian preoptimization requires an ARCHITECT GFN-FF model for a "
                "frozen ORACLE topology or MATRIX-GFN2 for basin finding"
            )
        result = None
        selected_route = ""
        for route, backend in candidates:
            try:
                candidate = optimize_geometry(
                    seed_xyzin,
                    run_dir=output_xyz.parent / f"{route}-preoptimization",
                    coordinate_model=model,
                    allow_non_sonic_coordinates=True,
                    backend=backend,
                    settings=OptimizerSettings(
                        max_steps=50,
                        convergence_profile="geometry_seed",
                        compute_final_hessian=False,
                        require_exact_final_hessian=False,
                    ),
                )
            except Exception as exc:
                attempts.append({"route": route, "status": "failed", "message": str(exc)})
                continue
            if not candidate.converged:
                attempts.append({"route": route, "status": "not_converged", "message": ""})
                continue
            result = candidate
            selected_route = route
            attempts.append({"route": route, "status": "completed", "message": ""})
            break
        if result is None:
            raise RuntimeError("all resident Cartesian preoptimization routes failed")
        write_xyz(
            output_xyz,
            result.atoms,
            result.final_coordinates_angstrom,
            comment=f"KEYMAKER resident {selected_route} preoptimization",
        )
        return {
            "route": selected_route,
            "summary_path": str(result.summary_path),
            "attempts": attempts,
            "topology_policy": (
                "fixed"
                if bool(topology_fixed)
                else "topology_flexible"
            ),
        }

    def lcb26_exploitation_catalog(self, lcb26_root: str | Path) -> dict[str, Any]:
        """Return the twenty-residue selection menu for KEYMAKER input."""

        catalog = LCB26ExploitationCatalog(lcb26_root)
        result = catalog.menu()
        self.state.presentation["lcb26_exploitation_catalog"] = result
        self._write()
        return result

    def prepare_lcb26_exploitation(
        self,
        lcb26_root: str | Path,
        *,
        family: str,
        three_letter: str,
        materialize_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Resolve resident exploitation or create the Ala-seed fallback plan."""

        catalog = LCB26ExploitationCatalog(lcb26_root)
        result = (
            catalog.materialize_fallback(family, three_letter, materialize_root)
            if materialize_root is not None and str(materialize_root).strip()
            else catalog.request(family, three_letter)
        )
        result["lcb26_root"] = str(Path(lcb26_root).expanduser().resolve())
        result["keymaker_action"] = (
            "use_resident_exploitation"
            if result["exploitation_already_done"]
            else "build_ala_seed_and_optimize"
        )
        self.state.presentation["lcb26_exploitation_request"] = result
        self._write()
        return result

    def prepare_symmetry_stability_check(
        self,
        *,
        options: Mapping[str, Any],
        source: Path | str | None = None,
        center_point_result: Path | str | None = None,
    ) -> dict[str, Any]:
        """Prepare Keymaker's canonical pre-exploitation symmetry gate."""

        geometry = None if source is None else Path(source).expanduser().resolve()
        if geometry is None:
            for menu in reversed(MENU_ORDER):
                for artifact in reversed(self.state.menus[menu].outputs):
                    if str(artifact.get("role", "")) not in {
                        "definitive_geometry",
                        "system_geometry",
                        "optimized_geometry",
                    }:
                        continue
                    candidate = Path(str(artifact.get("path", ""))).expanduser().resolve()
                    if candidate.is_file():
                        geometry = candidate
                        break
                if geometry is not None:
                    break
        if geometry is None or not geometry.is_file():
            raise FileNotFoundError(
                "Keymaker symmetry check requires a verified SONIC geometry"
            )
        check_root = self.root / "keymaker-pipeline" / "check"
        previous = dict(self.state.presentation.get("symmetry_stability_check", {}))
        attempt = int(previous.get("attempt", 0)) + 1
        run_dir = check_root / f"attempt-{attempt:04d}"
        request_path = write_standard_symmetry_check_request(
            geometry,
            request_path=run_dir / "keymaker-request.json",
            options=options,
            center_point_result=center_point_result,
        )
        payload = {
            "protocol": "matrix.link.symmetry_stability.standard.v1",
            "attempt": attempt,
            "request_path": str(request_path),
            "result_path": str(request_path.with_name("keymaker-result.json")),
            "source": str(geometry),
            "status": "ready",
        }
        self.state.presentation["symmetry_stability_check"] = payload
        self._write()
        return payload

    def prepare_menu_request(
        self,
        menu: str,
        *,
        options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write a versioned request that the owning scientific module can run."""

        normalized = self._menu(menu)
        if normalized == "input":
            raise ValueError("Input is acquired directly and has no execution request")
        gate = self._readiness(normalized)
        if (
            normalized == "perception"
            and str((options or {}).get("phase", "oracle")).strip().casefold() == "smith"
        ):
            symmetry_missing = self._cartesian_symmetry_decision_missing(gate["available"])
            if symmetry_missing:
                gate = {
                    **gate,
                    "ready": False,
                    "missing": [*gate["missing"], symmetry_missing],
                }
        if normalized == FINAL_MENU:
            branch_missing = self._properties_branch_missing(
                str((options or {}).get("branch", "")),
                gate["available"],
            )
            if branch_missing:
                gate = {
                    **gate,
                    "ready": False,
                    "missing": [*gate["missing"], *branch_missing],
                }
        if not gate["ready"]:
            raise ValueError(f"{normalized} is not ready: {', '.join(gate['missing'])}")
        request_options = dict(options or {})
        scientific_path = ""
        if normalized == "exploitation":
            scientific_path = normalize_keymaker_stationary_point(
                request_options.get("stationary_point", "minimum")
            )
            request_options["stationary_point"] = scientific_path
            from ..composite_menu import resolve_keymaker_composite_selection

            composite_method = str(request_options.get("composite_method", ""))
            composite_implementation = str(
                request_options.get("composite_implementation", "")
            )
            if composite_method.strip().casefold() not in {
                "l2-mp2",
                "l2-f12",
                "pl2-f12",
                "ppcs2",
            } and (
                composite_implementation.strip().casefold()
                in {"dlpno-orca", "pno-molpro"}
            ):
                composite_implementation = ""
            composite = resolve_keymaker_composite_selection(
                composite_method,
                composite_implementation,
            )
            if composite is not None:
                from matrix_link import (
                    composite_protocol_gradient_contract,
                    load_composite_protocol,
                )

                frozen_protocol = load_composite_protocol(composite.selector)
                gradient_contract = composite_protocol_gradient_contract(frozen_protocol)
                initialization = frozen_protocol.payload["initialization"]
                request_options.update(
                    {
                        "composite_method": composite.method_key,
                        "composite_implementation": composite.implementation_key,
                        "composite_protocol_selector": composite.selector,
                        "composite_protocol_id": composite.protocol_id,
                        "composite_protocol_sha256": composite.protocol_sha256,
                        "program": composite.program,
                        "qm_program": composite.program,
                        "method": composite.model,
                        "basis": composite.basis,
                        "optimizer": "link",
                        "coordinate_system": "SONIC",
                        "coordinate_scope": "full",
                        "gradient_mode": gradient_contract.mode,
                        "numerical_gradient_step_bohr": gradient_contract.numerical_step_bohr,
                        "numerical_gradient_stencil": gradient_contract.numerical_stencil,
                        "freeze_core": False,
                        "core_valence_exponential": composite.core_valence_exponential,
                        "route": "",
                        "initial_hessian_mode": "seed",
                        "initial_hessian_backend": str(initialization["backend"]),
                        "initial_hessian_route": str(initialization["route"]),
                    }
                )
            program = (
                str(request_options.get("qm_program", request_options.get("program", "")))
                .strip()
                .casefold()
            )
            if program:
                from ..capabilities import load_runtime_capabilities

                capabilities = load_runtime_capabilities(self.root)
                candidates = capabilities.availability.combinations_for(program)
                # A user-supplied executable is an explicit local capability
                # declaration.  This is useful for optional QM programs such
                # as NWChem, which may be intentionally absent from the host
                # profile while still being available in a project/session.
                if not candidates and program in {"nwchem", "turbomole"}:
                    import os
                    from matrix_core.availability import ExecutionCombination

                    declared = (
                        os.environ.get("MATRIX_NWCHEM_EXE", "").strip()
                        if program == "nwchem"
                        else os.environ.get("TURBODIR", "").strip()
                    )
                    if program == "turbomole" and declared:
                        declared = str(Path(declared).expanduser() / "bin" / "x86_64-unknown-linux-gnu" / "ridft")
                    if declared and Path(declared).expanduser().is_file():
                        candidates = (
                            ExecutionCombination(
                                backend=program,
                                provider=program,
                                machine="local",
                                kind="local",
                                limits=capabilities.environment.local_limits,
                                executable=str(Path(declared).expanduser().resolve()),
                            ),
                        )
                if not candidates:
                    raise ValueError(
                        f"KEYMAKER cannot offer {program}: it is not available in the "
                        "matrix-build capability profile"
                    )
                requested_target = request_options.get(
                    "execution_target", request_options.get("launch_machine", "auto")
                )
                if isinstance(requested_target, Mapping):
                    requested_target = requested_target.get(
                        "name", requested_target.get("kind", "auto")
                    )
                target = str(requested_target).strip()
                if program == "turbomole" and target.casefold() in {"", "auto"}:
                    remote_candidates = tuple(
                        item for item in candidates if item.kind == "remote"
                    )
                    if len(remote_candidates) > 1:
                        names = ", ".join(item.machine for item in remote_candidates)
                        raise ValueError(
                            "KEYMAKER TURBOMOLE requires an explicit launch host; "
                            f"choose one of: {names}"
                        )
                if target.casefold() in {"", "auto"}:
                    selected = next(
                        (item for item in candidates if item.kind in {"local", "resident"}),
                        candidates[0],
                    )
                elif target.casefold() == "local":
                    selected = next(
                        (item for item in candidates if item.kind in {"local", "resident"}),
                        None,
                    )
                else:
                    selected = next(
                        (item for item in candidates if item.machine == target),
                        None,
                    )
                if selected is None:
                    raise ValueError(
                        f"KEYMAKER cannot run {program} on the selected target {target!r}"
                    )
                request_options["backend_configuration"] = selected.to_dict()
                request_options["executable"] = selected.executable
            optimizer = str(request_options.get("optimizer", "link")).strip().casefold()
            hessian_mode = str(request_options.get("initial_hessian_mode", "")).strip()
            if optimizer == "link" and not hessian_mode:
                hessian_mode = (
                    "protocol_default"
                    if bool(request_options.get("use_default_initial_hessian", True))
                    else "optimizer_default"
                )
                request_options["initial_hessian_mode"] = hessian_mode
            elif optimizer == "native" and not hessian_mode:
                hessian_mode = "program_default"
                request_options["initial_hessian_mode"] = hessian_mode
            if optimizer == "link" and hessian_mode == "protocol_default":
                request_options.setdefault(
                    "initial_hessian_guess",
                    {
                        "provider": "matrix_gfn2",
                        "method": "MATRIX-GFN2",
                        "calculator": "resident_python",
                        "geometry_policy": (
                            "unchanged_geometry_after_optional_cartesian_preoptimization"
                        ),
                    },
                )
        entry = self.state.menus[normalized]
        attempt = entry.attempts + 1
        run_dir = self.root / "keymaker-pipeline" / normalized / f"attempt-{attempt:04d}"
        run_dir.mkdir(parents=True, exist_ok=False)
        available = list(gate["available"])
        onic_route = (
            keymaker_onic_route(normalized)
            if normalized in {"exploration", "exploitation"}
            else None
        )
        if onic_route is not None:
            supplied = (
                str((options or {}).get("onic_orientation", onic_route.orientation)).strip().upper()
            )
            if supplied != onic_route.orientation:
                raise ValueError(
                    f"KEYMAKER {normalized} requires the frozen "
                    f"{onic_route.orientation} orientation"
                )
        request_path = run_dir / "request.json"
        result_path = run_dir / "result.json"
        if onic_route is not None:
            onic_purpose = onic_route.purpose
            if normalized == "exploitation":
                onic_purpose = keymaker_scientific_path_route(scientific_path).purpose
            request_options.update(
                {
                    "onic_core": onic_route.core,
                    "onic_orientation": onic_route.orientation,
                    "onic_purpose": onic_purpose,
                }
            )
        payload = {
            "schema": "matrix.keymaker.menu_request.v1",
            "contract_schema": "matrix.keymaker.menu_contract.v1",
            "pipeline_schema": PIPELINE_SCHEMA,
            "menu": normalized,
            "owner": self._owner(normalized, options or {}),
            "action": self._workflow_action(normalized, options or {}),
            "attempt": attempt,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": available,
            "species": [dict(value) for value in self.state.species],
            "options": request_options,
            "protocol_stages": list((options or {}).get("protocol_stages", [])),
            "tool_versions": dict((options or {}).get("tool_versions", {})),
            "expected_result": str(result_path),
            "restart_of": entry.request_path or None,
        }
        if scientific_path:
            payload["scientific_path"] = scientific_path
        self._attach_menu_compatibility(payload)
        self._attach_menu_execution_contract(payload)
        reproducibility_path = run_dir / "reproducibility-manifest.json"
        input_paths = [
            item["path"]
            for item in payload["inputs"]
            if item.get("path") and Path(str(item["path"])).expanduser().is_file()
        ]
        payload["reproducibility_manifest"] = str(reproducibility_path)
        contract_path = self.root / "state" / "keymaker-menu-contract.schema.json"
        if not contract_path.is_file():
            contract_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json_write(contract_path, menu_contract_schema())
        graphic_contract_path = self.root / "state" / "keymaker-graphic-artifact.schema.json"
        if not graphic_contract_path.is_file():
            atomic_json_write(graphic_contract_path, graphic_artifact_contract_schema())
        atomic_json_write(request_path, payload, ensure_ascii=False)
        reproducibility = build_reproducibility_manifest(
            run_id=f"{normalized}-{attempt:04d}",
            seed=int(payload["options"].get("seed", 0)),
            input_paths=input_paths,
            output_paths=[request_path],
            checkpoints=[],
            tool_versions=payload["tool_versions"],
            completed_stages=payload["protocol_stages"] or [FROZEN_KEYMAKER_STAGES[0]],
        )
        write_reproducibility_manifest(reproducibility_path, reproducibility)
        entry.request_path = str(request_path)
        entry.result_path = str(result_path)
        entry.attempts = attempt
        entry.status = "ready"
        entry.message = (
            f"Richiesta {normalized} #{attempt} pronta per {payload['owner']}"
            + (
                "; gli step lunghi saranno eseguiti in background"
                if payload["execution_policy"]["background_required"]
                else ""
            )
            + f": {request_path}"
        )
        explicit_program = str(
            payload["options"].get("qm_program", payload["options"].get("program", ""))
        ).strip()
        if normalized == "exploitation" and explicit_program:
            from ..keymaker_exploitation import prepare_exploitation_input

            qm_input = prepare_exploitation_input(request_path)
            launch_spec = qm_input.parent / "launch-spec.json"
            entry.outputs = self._register_existing_records(
                [
                    {"role": "qm_input", "path": str(qm_input)},
                    {"role": "qm_launch_spec", "path": str(launch_spec)},
                ],
                producer="MATRIX QM input writer",
            )
            entry.message = f"Input QM pronto: {qm_input}"
        elif normalized == "exploitation":
            entry.message = (
                "Richiesta exploitation pronta; scegliere esplicitamente backend e "
                "risorse prima di preparare un input QM"
            )
        if payload["cache"].get("hit"):
            cached = payload["cache"]
            entry.outputs = [dict(value) for value in cached.get("outputs", [])]
            entry.status = "complete"
            entry.message = f"Risultato riutilizzato dalla cache: {cached['result_path']}"
        self._write()
        return self.snapshot()

    @staticmethod
    def _attach_menu_compatibility(payload: dict[str, Any]) -> None:
        options = dict(payload["options"])
        handoff_schema = str(options.get("handoff_schema", "matrix.keymaker.artifact.v1"))
        required = list(options.get("required_capabilities", []))
        producer = dict(
            options.get(
                "producer_contract",
                {
                    "tool": "KEYMAKER verified inputs",
                    "version": str(payload["tool_versions"].get("producer", "")),
                    "output_schemas": [handoff_schema],
                    "capabilities": required,
                },
            )
        )
        consumer = dict(
            options.get(
                "consumer_contract",
                {
                    "tool": payload["owner"],
                    "version": str(payload["tool_versions"].get("consumer", "")),
                    "input_schemas": [handoff_schema],
                    "capabilities": required,
                },
            )
        )
        payload["compatibility_handshake"] = validate_tool_compatibility(
            producer,
            consumer,
            handoff_schema=handoff_schema,
            required_capabilities=required,
        )
        payload["semantic_validation"] = semantic_validate_artifacts(
            payload["inputs"], species=payload["species"]
        )

    def _attach_menu_execution_contract(self, payload: dict[str, Any]) -> None:
        menu = str(payload["menu"])
        payload["dag"] = execution_dag(
            menu,
            str(payload["action"]),
            options=payload["options"],
        )
        payload["resource_estimate"] = estimate_resources(
            str(payload["action"]),
            input_count=len(payload["inputs"]),
            options=payload["options"],
        )
        if menu == FINAL_MENU:
            payload["branch_validation"] = validate_property_branch(
                str(payload["options"].get("branch", "")),
                artifacts=payload["inputs"],
                options=payload["options"],
            )
        presentation = dict(step_presentation_policy()["menus"][menu])
        presentation["graphic_contract_schema"] = "matrix.keymaker.graphic_artifact.v1"
        presentation["accessibility"] = accessible_graphic_defaults()
        payload["presentation_requirements"] = presentation
        payload["execution_policy"] = {
            "long_steps_in_background": True,
            "background_required": any(node["long_running"] for node in payload["dag"]["nodes"]),
        }
        payload["execution_requirements"] = self._execution_requirements(payload)
        payload["fingerprint"] = request_fingerprint(payload)
        payload["cache"] = self._cache_lookup(payload["fingerprint"])
        payload["dry_run"] = dry_run_request(payload)

    def _materialize_onic_chart(
        self,
        menu: str,
        artifacts: Sequence[Mapping[str, Any]],
        run_dir: Path,
        *,
        symmetry_group: str | None = None,
    ) -> dict[str, Any]:
        """Ask SMITH to realize the branch chart from one immutable ORACLE contract."""

        route = keymaker_onic_route(menu)
        orientation = route.orientation

        role_order = (
            "definitive_geometry",
            "seed_geometry",
            "system_geometry",
            "oracle_geometry",
        )
        source = None
        source_record: Mapping[str, Any] | None = None
        for role in role_order:
            for item in reversed(tuple(artifacts)):
                candidate = Path(str(item.get("path", ""))).expanduser().resolve()
                if str(item.get("role", "")) == role and candidate.is_file():
                    source = candidate
                    source_record = item
                    break
            if source is not None:
                break
        if source is None:
            raise FileNotFoundError(
                f"KEYMAKER {menu} has no ORACLE geometry from which SMITH can build {orientation}"
            )

        target = run_dir / f"{orientation.casefold()}-coordinates.xyzin"
        shutil.copy2(source, target)
        from ..actions import smith_build_action
        from ..jobs import JobStatus, MatrixJobRunner
        from ..project import open_matrix_project

        project = open_matrix_project(target, workdir=run_dir / "onic-project")
        action = smith_build_action(
            project,
            symmetrize=orientation == "SONIC",
            sycart=True,
            onic_orientation=orientation,
            oracle_contract=True,
            diagnostics=False,
            symmetry_group=symmetry_group,
        )
        runner = MatrixJobRunner(max_workers=1)
        try:
            record = runner.wait(runner.submit(action.request).job_id, timeout=3600.0)
        finally:
            runner.shutdown()
        if record.status != JobStatus.COMPLETE:
            detail = record.log_path.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(
                detail or record.message or f"SMITH could not materialize {orientation}"
            )
        handoff = inspect_keymaker_onic_handoff(target, menu=menu)
        registered = self._register_existing_records(
            [
                {
                    "role": route.artifact_role,
                    "path": str(target),
                    "schema": handoff["contract_schema"],
                    "onic_orientation": orientation,
                    "onic_contract_schema": handoff["contract_schema"],
                    "onic_contract_identity_sha256": handoff["contract_identity_sha256"],
                    "dependencies": [str((source_record or {}).get("artifact_id", ""))],
                }
            ],
            producer=f"SMITH {orientation}",
        )
        return registered[0]

    def dry_run_menu(self, menu: str) -> dict[str, Any]:
        normalized = self._menu(menu)
        entry = self.state.menus[normalized]
        if not entry.request_path:
            raise ValueError(f"{normalized} has no prepared request")
        request = json.loads(Path(entry.request_path).read_text(encoding="utf-8"))
        self._require_compatible_menu_request(normalized, request)
        request = self._ensure_menu_onic_chart(normalized, entry, request)
        report = dry_run_request(request)
        target = Path(entry.request_path).with_name("dry-run.json")
        atomic_json_write(target, report, ensure_ascii=False)
        return self.snapshot()

    @property
    def five_tool_plan_path(self) -> Path:
        return self.root / "state" / "keymaker-five-tool-plan.json"

    def prepare_five_tool_workflow(
        self,
        workflow: str,
        *,
        source_path: Path | str,
        manifest_sha256: Mapping[str, str],
    ) -> dict[str, Any]:
        """Freeze the exclusive SWITCH/ORACLE/SMITH/LINK/APOC route."""

        source = immutable_five_tool_artifact(
            source_path,
            schema="matrix.keymaker.source.v1",
            owner="KEYMAKER",
        )
        plan = build_five_tool_keymaker_plan(
            workflow,
            source_artifacts=(source,),
            manifest_sha256=manifest_sha256,
        )
        write_five_tool_keymaker_plan(self.five_tool_plan_path, plan)
        self._five_tool_provenance().append(
            "workflow.planned",
            actor="keymaker",
            subject_id=plan["plan_sha256"],
            payload={
                "workflow": plan["workflow"],
                "plan_path": str(self.five_tool_plan_path),
                "plan_sha256": plan["plan_sha256"],
            },
        )
        return plan

    def dry_run_five_tool_workflow(self) -> dict[str, Any]:
        return dry_run_five_tool_keymaker_plan(
            read_five_tool_keymaker_plan(self.five_tool_plan_path)
        )

    def launch_five_tool_workflow(self) -> dict[str, Any]:
        """Authorize a launch without importing any scientific implementation."""

        report = self.dry_run_five_tool_workflow()
        if not report["ready"]:
            raise RuntimeError("five-tool workflow is not ready: " + "; ".join(report["issues"]))
        plan = read_five_tool_keymaker_plan(self.five_tool_plan_path)
        event = self._five_tool_provenance().append(
            "job.queued",
            actor="keymaker",
            subject_id=plan["plan_sha256"],
            payload={"workflow": plan["workflow"], "route": plan["route"]},
        )
        return {"status": "queued", "plan_sha256": plan["plan_sha256"], "event": event.to_dict()}

    def fail_five_tool_workflow(self, tool: str, message: str) -> dict[str, Any]:
        normalized = str(tool).strip().upper()
        if normalized not in {"SWITCH", "ORACLE", "SMITH", "LINK", "APOC"}:
            raise ValueError(f"unknown five-tool owner: {tool!r}")
        plan = read_five_tool_keymaker_plan(self.five_tool_plan_path)
        event = self._five_tool_provenance().append(
            "job.failed",
            actor="keymaker",
            subject_id=plan["plan_sha256"],
            payload={"tool": normalized, "message": str(message)},
        )
        return event.to_dict()

    def resume_five_tool_workflow(self, tool: str) -> dict[str, Any]:
        normalized = str(tool).strip().upper()
        ledger = self._five_tool_provenance()
        failures = [
            event
            for event in ledger.events()
            if event.event_type == "job.failed" and event.payload.get("tool") == normalized
        ]
        if not failures:
            raise ValueError(f"no failed {normalized} stage is available to resume")
        plan = read_five_tool_keymaker_plan(self.five_tool_plan_path)
        event = ledger.append(
            "job.restarted",
            actor="keymaker",
            subject_id=plan["plan_sha256"],
            payload={"tool": normalized, "failed_event": failures[-1].event_id},
        )
        return event.to_dict()

    def audit_five_tool_workflow(self) -> dict[str, Any]:
        """Replay the immutable plan and tamper-evident KEYMAKER provenance."""

        plan = read_five_tool_keymaker_plan(self.five_tool_plan_path)
        dry_run = dry_run_five_tool_keymaker_plan(plan)
        verification = self._five_tool_provenance().verify()
        return {
            "schema": "matrix.keymaker.five-tool-audit.v1",
            "valid": bool(dry_run["ready"] and verification.valid),
            "plan_sha256": plan["plan_sha256"],
            "workflow": plan["workflow"],
            "dry_run": dry_run,
            "provenance": asdict(verification),
        }

    def _five_tool_provenance(self) -> ProvenanceLedger:
        return ProvenanceLedger(self.root, project_id=f"keymaker-{self.root.name}")

    @property
    def canonical_toolchain_path(self) -> Path:
        return self.root / "state" / "keymaker-canonical-toolchain.json"

    def prepare_canonical_toolchain(
        self,
        *,
        molecular_source: Path | str,
        external_artifacts: Sequence[Mapping[str, str]] = (),
        include_architect: bool | str = False,
        cached_msr: bool = False,
    ) -> dict[str, Any]:
        """Freeze the installed protocols and source bytes through MORPHEUS."""

        sources = [toolchain_artifact(
            molecular_source, schema="matrix.keymaker.source.v1", owner="KEYMAKER"
        )]
        sources.extend(dict(item) for item in external_artifacts)
        plan = build_toolchain_plan(
            sources, include_architect=include_architect, cached_msr=cached_msr
        )
        if self.canonical_toolchain_path.is_file():
            current = validate_toolchain_plan(
                json.loads(self.canonical_toolchain_path.read_text())
            )
            if current["plan_sha256"] != plan["plan_sha256"]:
                raise ValueError("canonical toolchain plan is already frozen for another source or protocol")
            return current
        atomic_json_write(self.canonical_toolchain_path, plan)
        return plan

    def canonical_toolchain_status(self) -> dict[str, Any]:
        plan = validate_toolchain_plan(json.loads(self.canonical_toolchain_path.read_text()))
        return toolchain_readiness(plan)

    def run_canonical_foundation(self) -> dict[str, Any]:
        """Execute the installed SWITCH/ORACLE/SMITH owner actions in order."""

        from matrix_chem import read_oracle_coordinate_atlas_contract, read_oracle_sonic_contract
        from matrix_oracle.keymaker_handoff import analyze_and_freeze
        from matrix_smith import read_gic_definition_from_xyzin
        from matrix_smith.definition import write_gicforge_build_sections
        from matrix_switch.keymaker_handoff import normalize_source

        plan = validate_toolchain_plan(json.loads(self.canonical_toolchain_path.read_text()))
        if len(plan["records"]) >= 3:
            return toolchain_readiness(plan)
        run_dir = self.root / "keymaker-pipeline" / "canonical-foundation" / plan["plan_sha256"][:16]
        run_dir.mkdir(parents=True, exist_ok=True)
        if len(plan["records"]) == 0:
            source = next(
                item["path"] for item in plan["source_artifacts"]
                if item["schema"] == "matrix.keymaker.source.v1"
            )
            seed = normalize_source(source, run_dir / "switch-seed.xyz")
            plan = record_toolchain_stage(plan, [
                toolchain_artifact(seed, schema="matrix.geometry.seed.v1", owner="SWITCH")
            ])
            atomic_json_write(self.canonical_toolchain_path, plan)
        if len(plan["records"]) == 1:
            seed = Path(plan["records"][0]["outputs"][0]["path"])
            oracle = analyze_and_freeze(seed, run_dir / "oracle.xyzin")
            read_oracle_sonic_contract(oracle)
            read_oracle_coordinate_atlas_contract(oracle)
            plan = record_toolchain_stage(plan, [
                toolchain_artifact(oracle, schema="matrix.oracle.contract.v1", owner="ORACLE"),
                toolchain_artifact(oracle, schema="matrix.oracle.enriched_xyzin.v1", owner="ORACLE"),
                toolchain_artifact(oracle, schema="oracle.sonic.contract.v2", owner="ORACLE"),
            ])
            atomic_json_write(self.canonical_toolchain_path, plan)
        if len(plan["records"]) == 2:
            oracle = Path(plan["records"][1]["outputs"][0]["path"])
            smith = run_dir / "smith.xyzin"
            shutil.copy2(oracle, smith)
            write_gicforge_build_sections(smith, symmetrize=True)
            read_gic_definition_from_xyzin(smith)
            plan = record_toolchain_stage(plan, [
                toolchain_artifact(smith, schema="matrix.smith.definition.v1", owner="SMITH")
            ])
            atomic_json_write(self.canonical_toolchain_path, plan)
        return toolchain_readiness(plan)

    def run_canonical_link_minimum(
        self, *, charge: int = 0, multiplicity: int = 1, max_steps: int = 50
    ) -> dict[str, Any]:
        """Run the frozen SMITH chart through LINK with resident MATRIX-GFN2."""

        from matrix_chem import read_oracle_coordinate_atlas_contract, read_oracle_sonic_contract
        from matrix_gfn2.keymaker_handoff import evaluate_fast_xtb
        from matrix_link import (
            OptimizerSettings,
            coordinate_model_from_xyzin,
            optimize_geometry,
            optimizer_result_to_json,
        )
        from matrix_link.scan import QMScanBackend
        from matrix_oracle.keymaker_handoff import analyze_and_freeze

        plan = validate_toolchain_plan(json.loads(self.canonical_toolchain_path.read_text()))
        if len(plan["records"]) != 3 or plan["stages"][3]["protocol_id"] != "link-minimum-optimization.v1":
            raise ValueError("canonical LINK minimum requires a completed SWITCH/ORACLE/SMITH foundation")
        smith = Path(plan["records"][2]["outputs"][0]["path"])
        run_dir = self.root / "keymaker-pipeline" / "canonical-link" / plan["plan_sha256"][:16]
        coordinate_model = coordinate_model_from_xyzin(smith, kind="sonic")
        result = optimize_geometry(
            smith,
            run_dir=run_dir / "optimizer",
            coordinate_model=coordinate_model,
            backend=QMScanBackend(
                name="matrix_gfn2", method="MATRIX-GFN2",
                charge=int(charge), multiplicity=int(multiplicity),
                properties=("energy", "gradient"),
            ),
            settings=OptimizerSettings(max_steps=int(max_steps), stationary_point="minimum"),
        )
        if not result.converged:
            raise RuntimeError(f"LINK minimum did not converge: {result.status}")
        geometry = write_xyz(
            run_dir / "link-optimized.xyz", result.atoms,
            result.final_coordinates_angstrom, comment="LINK/MATRIX-GFN2 minimum",
            precision=15,
        )
        oracle = analyze_and_freeze(geometry, run_dir / "final-oracle.xyzin")
        read_oracle_sonic_contract(oracle)
        read_oracle_coordinate_atlas_contract(oracle)
        native = evaluate_fast_xtb(
            result.atoms, result.final_coordinates_angstrom,
            charge=int(charge), multiplicity=int(multiplicity),
        )
        if abs(float(native["energy_hartree"]) - result.final_energy_hartree) > 1.0e-6:
            raise RuntimeError("resident GFN2 final energy differs from the LINK result")
        qm_result = run_dir / "link-qm-result.json"
        atomic_json_write(qm_result, {
            "schema": "matrix.qm.result.v1",
            "backend": "matrix_gfn2.GFN2Calculator",
            "charge": int(charge),
            "multiplicity": int(multiplicity),
            "optimizer": optimizer_result_to_json(result),
            "native_observables": native,
            "final_oracle_reanalysis": {
                "path": str(oracle), "sha256": sha256_file(oracle),
            },
            "smith_input_sha256": sha256_file(smith),
        })
        plan = record_toolchain_stage(plan, [
            toolchain_artifact(
                geometry, schema="matrix.link.optimized_geometry.v1", owner="LINK"
            ),
            toolchain_artifact(qm_result, schema="matrix.qm.result.v1", owner="LINK"),
        ])
        atomic_json_write(self.canonical_toolchain_path, plan)
        return toolchain_readiness(plan)

    def run_canonical_apoc(self) -> dict[str, Any]:
        """Analyze a separately frozen QM source without replacing GFN2 observables."""

        import numpy as np

        from matrix_apoc.service import analyze_source, load_apoc_analysis, save_apoc_analysis

        plan = validate_toolchain_plan(json.loads(self.canonical_toolchain_path.read_text()))
        if len(plan["records"]) != 4 or plan["stages"][4]["protocol_id"] != "apoc-electronic-analysis.v1":
            raise ValueError("canonical APOC analysis requires a completed LINK minimum")
        sources = [
            item for item in plan["source_artifacts"]
            if item["schema"] == "matrix.qm.apoc_source.v1"
        ]
        if len(sources) != 1:
            raise ValueError("canonical APOC analysis requires exactly one frozen compatible QM source")
        source = Path(sources[0]["path"])
        analysis = analyze_source(source)
        linked = read_xyz(Path(plan["records"][3]["outputs"][0]["path"]))
        if tuple(analysis.geometry.atoms) != tuple(linked.atoms):
            raise ValueError("APOC QM source atom order differs from the LINK minimum")
        qm_result = json.loads(Path(plan["records"][3]["outputs"][1]["path"]).read_text())
        if abs(float(analysis.observables.charge) - float(qm_result["charge"])) > 1.0e-6:
            raise ValueError("APOC QM source charge differs from the LINK minimum")
        qm_coordinates = np.asarray(analysis.geometry.coordinates_angstrom, dtype=float)
        link_coordinates = np.asarray(linked.coordinates_angstrom, dtype=float)
        qm_distances = np.linalg.norm(qm_coordinates[:, None] - qm_coordinates[None, :], axis=2)
        link_distances = np.linalg.norm(
            link_coordinates[:, None] - link_coordinates[None, :], axis=2
        )
        if np.max(np.abs(qm_distances - link_distances)) > 0.25:
            raise ValueError("APOC QM source geometry differs from the LINK molecular state")
        run_dir = self.root / "keymaker-pipeline" / "canonical-apoc" / plan["plan_sha256"][:16]
        output = save_apoc_analysis(run_dir / "apoc-analysis.json", analysis)
        load_apoc_analysis(output)
        plan = record_toolchain_stage(plan, [
            toolchain_artifact(output, schema="matrix.apoc.analysis.v1", owner="APOC")
        ])
        atomic_json_write(self.canonical_toolchain_path, plan)
        return toolchain_readiness(plan)

    def run_canonical_architect(self) -> dict[str, Any]:
        """Admit a fitted ARCHITECT field only after its all-mode gates pass."""

        import numpy as np

        from matrix_architect import (
            GeminalCoupledHarmonicFitRequest, fit_geminal_coupled_harmonic_zaff,
            StretchCoupledHarmonicFitRequest, fit_stretch_coupled_harmonic_zaff,
        )
        from matrix_chem import BOHR_TO_ANGSTROM, read_xyzin_geometry
        from matrix_chem.topology.elements import atomic_symbol
        from matrix_core import GFN2_ZAFF_FIT_PROTOCOL_IDS, load_keymaker_protocol_library
        from matrix_qm import hessian_input_from_engine
        from matrix_smith import build_primitive_b_matrix, read_gic_definition_from_xyzin

        plan = validate_toolchain_plan(json.loads(self.canonical_toolchain_path.read_text()))
        if len(plan["records"]) == 4 and plan["stages"][4]["protocol_id"] in GFN2_ZAFF_FIT_PROTOCOL_IDS:
            from matrix_architect.gfn2_residual import (
                Gfn2ResidualFitRequest, fit_gfn2_residual_zaff,
            )

            sources = [
                item for item in plan["source_artifacts"]
                if item["schema"] == "matrix.qm.hessian.v1"
            ]
            if len(sources) != 1:
                raise ValueError("canonical GFN2 residual fit requires one frozen QM Hessian")
            hessian = Path(sources[0]["path"])
            smith_path = Path(plan["records"][2]["outputs"][0]["path"])
            link_result = json.loads(Path(plan["records"][3]["outputs"][1]["path"]).read_text())
            protocol = load_keymaker_protocol_library().resolve(plan["stages"][4]["protocol_id"])
            run_dir = self.root / "keymaker-pipeline" / "canonical-architect" / plan["plan_sha256"][:16]
            fit_path = run_dir / "gfn2-residual-fit.json"
            fit = fit_gfn2_residual_zaff(Gfn2ResidualFitRequest(
                geometry_path=smith_path,
                qm_hessian_path=hessian,
                output_path=fit_path,
                protocol_manifest=protocol.to_dict(),
                protocol_sha256=protocol.sha256,
                qm_engine="gaussian" if hessian.suffix.lower() in {".fchk", ".fch"} else "xyzin",
                charge=int(link_result["charge"]),
                multiplicity=int(link_result["multiplicity"]),
            ))
            if not fit["accepted"]:
                raise ValueError("GFN2 residual ARCHITECT fit did not pass reconstruction gates")
            plan = record_toolchain_stage(plan, [
                toolchain_artifact(
                    Path(fit["gfn2_baseline"]),
                    schema="matrix.gfn2.residual_baseline.v1", owner="ARCHITECT",
                ),
                toolchain_artifact(
                    fit_path, schema="matrix.architect.zaff_gfn2_residual_fit.v1",
                    owner="ARCHITECT",
                ),
                toolchain_artifact(
                    Path(fit["fitted_field"]), schema="matrix.zaff.force_field.v1",
                    owner="ARCHITECT",
                ),
            ])
            atomic_json_write(self.canonical_toolchain_path, plan)
            return toolchain_readiness(plan)
        if len(plan["records"]) != 5 or plan["stages"][5]["protocol_id"] not in {
            "zaff-geminal-coupled-harmonic-fit.v1",
            "zaff-stretch-coupled-harmonic-fit.v1",
        }:
            raise ValueError("canonical coupled ARCHITECT fit requires completed SWITCH through APOC stages")
        geminal = plan["stages"][5]["protocol_id"] == "zaff-geminal-coupled-harmonic-fit.v1"
        hessian_sources = [
            item for item in plan["source_artifacts"] if item["schema"] == "matrix.qm.hessian.v1"
        ]
        seed_sources = [
            item for item in plan["source_artifacts"] if item["schema"] == "matrix.zaff.field.v1"
        ]
        if len(hessian_sources) != 1 or len(seed_sources) != 1:
            raise ValueError("canonical coupled ARCHITECT fit requires one frozen Hessian and ZAFF seed")
        hessian_path = Path(hessian_sources[0]["path"])
        engine = "gaussian" if hessian_path.suffix.lower() in {".fchk", ".fch"} else "xyzin"
        reference = hessian_input_from_engine(engine, hessian_path)
        smith_path = Path(plan["records"][2]["outputs"][0]["path"])
        smith = read_gic_definition_from_xyzin(smith_path)
        geometry = read_xyzin_geometry(smith_path)
        if tuple(geometry.atoms) != tuple(atomic_symbol(int(v)) for v in reference.atomic_numbers):
            raise ValueError("reference Hessian atom order differs from the frozen SMITH source")
        smith_xyz = np.asarray(geometry.coordinates_angstrom, dtype=float)
        reference_xyz = np.asarray(reference.cartesian_coordinates_bohr, dtype=float) * BOHR_TO_ANGSTROM
        smith_distances = np.linalg.norm(smith_xyz[:, None] - smith_xyz[None, :], axis=2)
        reference_distances = np.linalg.norm(reference_xyz[:, None] - reference_xyz[None, :], axis=2)
        if np.max(np.abs(smith_distances - reference_distances)) > 0.25:
            raise ValueError("reference Hessian geometry differs from the frozen molecular source")
        if any(item.function not in {"R", "A", "SOOP", "D"} for item in smith.primitives):
            raise ValueError("canonical ARCHITECT requires R/A/SOOP/D SMITH primitives")
        if not geminal and any(item.function in {"SOOP", "D"} for item in smith.primitives):
            raise ValueError("archived triatomic ARCHITECT fit requires only R/A primitives")
        ordered = tuple(
            item for function in ("R", "A", "SOOP", "D")
            for item in smith.primitives if item.function == function
        )
        manifest = {"coordinates": {
            "R": [list(item.atoms) for item in ordered if item.function == "R"],
            "A": [list(item.atoms) for item in ordered if item.function == "A"],
            "SOOP": [
                {"unique_key": item.identifier}
                for item in ordered if item.function == "SOOP"
            ],
            "D": [list(item.atoms) for item in ordered if item.function == "D"],
        }}
        primitive_b = build_primitive_b_matrix(
            smith, coordinates_angstrom=reference_xyz
        )
        rows_by_id = {
            label: np.asarray(row, dtype=float)
            for label, row in zip(
                primitive_b.coordinate_labels, primitive_b.rows, strict=True
            )
        }
        frozen_rows = np.asarray(
            [rows_by_id[item.identifier] for item in ordered], dtype=float
        ) * BOHR_TO_ANGSTROM
        frozen_labels = tuple(item.identifier for item in ordered)
        apoc = json.loads(Path(plan["records"][4]["outputs"][0]["path"]).read_text())
        if tuple(apoc["atoms"]) != tuple(geometry.atoms):
            raise ValueError("APOC atom order differs from the frozen SMITH source")
        run_dir = self.root / "keymaker-pipeline" / "canonical-architect" / plan["plan_sha256"][:16]
        run_dir.mkdir(parents=True, exist_ok=True)
        primitive_path = run_dir / "smith-primitives.json"
        charges_path = run_dir / "apoc-cm5.json"
        fit_path = run_dir / ("geminal-coupled-fit.json" if geminal else "stretch-coupled-fit.json")
        atomic_json_write(primitive_path, manifest)
        atomic_json_write(charges_path, {"raw_cm5_charges_e": apoc["cm5_charges"]})
        protocol = load_keymaker_protocol_library().resolve(plan["stages"][5]["protocol_id"])
        arguments = dict(
            hessian_path=hessian_path, primitive_manifest_path=primitive_path,
            cm5_path=charges_path, zaff_seed_path=Path(seed_sources[0]["path"]),
            output_path=fit_path, protocol_manifest=protocol.to_dict(),
            protocol_sha256=protocol.sha256, engine=engine,
        )
        fit = (
            fit_geminal_coupled_harmonic_zaff(GeminalCoupledHarmonicFitRequest(
                **arguments,
                frozen_primitive_b_matrix=frozen_rows,
                frozen_primitive_labels=frozen_labels,
            ))
            if geminal else
            fit_stretch_coupled_harmonic_zaff(StretchCoupledHarmonicFitRequest(**arguments))
        )
        if not fit["accepted"]:
            raise ValueError("coupled ARCHITECT fit did not pass its all-mode gates")
        outputs = [toolchain_artifact(
            fit_path, schema=(
                "matrix.architect.zaff_geminal_coupled_harmonic_fit.v1"
                if geminal else "matrix.architect.zaff_stretch_coupled_harmonic_fit.v1"
            ), owner="ARCHITECT",
        )]
        if geminal:
            outputs.append(toolchain_artifact(
                Path(fit["fitted_field"]), schema="matrix.zaff.force_field.v1",
                owner="ARCHITECT",
            ))
        plan = record_toolchain_stage(plan, outputs)
        atomic_json_write(self.canonical_toolchain_path, plan)
        return toolchain_readiness(plan)

    def run_canonical_trinity_harmonic(self) -> dict[str, Any]:
        """Transform the pinned Hessian through TRINITY on the frozen SMITH pool."""

        import numpy as np

        from matrix_chem import BOHR_TO_ANGSTROM, read_xyzin_geometry
        from matrix_chem.topology.elements import atomic_symbol
        from matrix_qm import hessian_input_from_engine
        from matrix_smith import build_gic_b_matrix, read_gic_definition_from_xyzin
        from matrix_trinity import transform_cartesian_hessian

        plan = validate_toolchain_plan(json.loads(self.canonical_toolchain_path.read_text()))
        readiness = toolchain_readiness(plan)
        if readiness["next_protocol"] != "trinity-harmonic-field.v1":
            raise ValueError("canonical TRINITY harmonic transform is not the next stage")
        sources = [
            item for item in plan["source_artifacts"]
            if item["schema"] == "matrix.qm.hessian.v1"
        ]
        if len(sources) != 1:
            raise ValueError("canonical TRINITY requires exactly one frozen Hessian source")
        hessian_path = Path(sources[0]["path"])
        engine = "gaussian" if hessian_path.suffix.lower() in {".fchk", ".fch"} else "xyzin"
        reference = hessian_input_from_engine(engine, hessian_path)
        smith_artifact = next(
            item for record in plan["records"] for item in record["outputs"]
            if item["schema"] == "matrix.smith.definition.v1"
        )
        smith_path = Path(smith_artifact["path"])
        smith = read_gic_definition_from_xyzin(smith_path)
        geometry = read_xyzin_geometry(smith_path)
        if tuple(geometry.atoms) != tuple(
            atomic_symbol(int(number)) for number in reference.atomic_numbers
        ):
            raise ValueError("TRINITY Hessian atom order differs from frozen SMITH")
        smith_xyz = np.asarray(geometry.coordinates_angstrom, dtype=float)
        reference_xyz = np.asarray(reference.cartesian_coordinates_bohr, dtype=float) * BOHR_TO_ANGSTROM
        if np.max(np.abs(
            np.linalg.norm(smith_xyz[:, None] - smith_xyz[None, :], axis=2)
            - np.linalg.norm(reference_xyz[:, None] - reference_xyz[None, :], axis=2)
        )) > 0.25:
            raise ValueError("TRINITY Hessian geometry differs from frozen SMITH state")
        smith_b = build_gic_b_matrix(
            smith, coordinates_angstrom=reference_xyz
        )
        field = transform_cartesian_hessian(
            reference.cartesian_hessian,
            reference.cartesian_coordinates_bohr,
            reference.masses_amu,
            frozen_b_matrix=np.asarray(smith_b.rows, dtype=float) * BOHR_TO_ANGSTROM,
            frozen_labels=tuple(smith_b.coordinate_labels),
        )
        redundant = field.redundant_hessian
        inverse_sqrt_mass = np.repeat(1.0 / np.sqrt(reference.masses_amu), 3)
        internal_cartesian = inverse_sqrt_mass[:, None] * redundant.vibrational_basis
        internal_hessian = internal_cartesian.T @ reference.cartesian_hessian @ internal_cartesian
        roundtrip = redundant.primitive_jacobian.T @ redundant.force_constants @ redundant.primitive_jacobian
        residual = float(np.max(np.abs(internal_hessian - roundtrip)))
        if not np.isfinite(residual) or residual > 1.0e-6:
            raise ValueError(f"TRINITY harmonic representation round trip failed: {residual:g}")
        run_dir = self.root / "keymaker-pipeline" / "canonical-trinity" / plan["plan_sha256"][:16]
        output = run_dir / "harmonic-field.json"
        protocol = plan["stages"][len(plan["records"])]
        atomic_json_write(output, {
            "schema": "matrix.trinity.harmonic_field.v1",
            "protocol_sha256": protocol["sha256"],
            "hessian_sha256": sources[0]["sha256"],
            "smith_sha256": smith_artifact["sha256"],
            "representation": "frozen-smith-sonic",
            "primitive_labels": list(field.primitive_labels),
            "primitive_rank": redundant.primitive_rank,
            "vibrational_rank": int(redundant.vibrational_basis.shape[1]),
            "force_constants_hartree_per_internal_unit_squared": redundant.force_constants.tolist(),
            "roundtrip_max_abs_hartree_per_bohr2": residual,
        })
        plan = record_toolchain_stage(plan, [toolchain_artifact(
            output, schema="matrix.trinity.harmonic_field.v1", owner="TRINITY"
        )])
        atomic_json_write(self.canonical_toolchain_path, plan)
        return toolchain_readiness(plan)

    def run_canonical_trinity_selective(self) -> dict[str, Any]:
        """Calculate every isotope correction from one frozen same-method SONIC F2/F3."""

        import numpy as np

        from matrix_chem import BOHR_TO_ANGSTROM
        from matrix_chem.topology.elements import atomic_symbol
        from matrix_morpheus import read_msr_input
        from matrix_qm import cartesian_normal_modes_from_hessian, hessian_input_from_engine
        from matrix_smith import build_gic_b_matrix, read_gic_definition_from_xyzin
        from matrix_trinity.computed_cubic_job import read_computed_cubic_job
        from matrix_trinity.curvilinear_rovib import (
            CurvilinearIsotopologueDefinition,
            curvilinear_deltabvib_to_dict,
        )

        plan = validate_toolchain_plan(json.loads(self.canonical_toolchain_path.read_text()))
        if toolchain_readiness(plan)["next_protocol"] != "trinity-selective-anharmonic-field.v1":
            raise ValueError("canonical computed TRINITY F2/F3 is not the next stage")
        sources = {item["schema"]: item for item in plan["source_artifacts"]}
        for schema in (
            "matrix.trinity.computed_cubic_job.v1",
            "matrix.qm.hessian.v1",
            "matrix.morpheus.microwave_observations.v1",
            "matrix.morpheus.structural_reference.v1",
        ):
            if schema not in sources:
                raise ValueError(f"canonical computed TRINITY requires frozen {schema}")
        job, acquisition = read_computed_cubic_job(
            sources["matrix.trinity.computed_cubic_job.v1"]["path"]
        )
        hessian_source = sources["matrix.qm.hessian.v1"]
        if acquisition["hessian_sha256"] != hessian_source["sha256"]:
            raise ValueError("computed F2/F3 Hessian differs from the frozen QM source")
        method_sha = acquisition["method_artifact_sha256"]
        all_artifacts = [
            *plan["source_artifacts"],
            *(output for record in plan["records"] for output in record["outputs"]),
        ]
        method_artifacts = [
            item for item in all_artifacts
            if item["schema"] in {"matrix.qm.hessian.v1", "matrix.zaff.force_field.v1"}
        ]
        if method_sha not in {item["sha256"] for item in method_artifacts}:
            raise ValueError("computed F2/F3 method is not bound to a frozen QM Hessian or ZAFF field")
        hessian_path = Path(hessian_source["path"])
        engine = "gaussian" if hessian_path.suffix.lower() in {".fchk", ".fch"} else "xyzin"
        reference = hessian_input_from_engine(engine, hessian_path)
        ref_xyz = np.asarray(reference.cartesian_coordinates_bohr) * BOHR_TO_ANGSTROM
        if tuple(job.symbols) != tuple(atomic_symbol(int(number)) for number in reference.atomic_numbers) or not np.allclose(
            job.coordinates_angstrom, ref_xyz, atol=1e-5
        ):
            raise ValueError("computed F2/F3 geometry differs from its frozen Hessian")
        smith_artifact = next(
            item for record in plan["records"] for item in record["outputs"]
            if item["schema"] == "matrix.smith.definition.v1"
        )
        smith = read_gic_definition_from_xyzin(Path(smith_artifact["path"]))
        smith_rows = np.asarray(build_gic_b_matrix(
            smith, coordinates_angstrom=job.coordinates_angstrom
        ).rows, dtype=float) * BOHR_TO_ANGSTROM
        used_rows: set[int] = set()
        for row in job.b_matrix:
            differences = np.linalg.norm(smith_rows - row[None, :], axis=1)
            index = int(np.argmin(differences))
            if (
                index in used_rows
                or differences[index] > 1e-5 * max(1.0, float(np.linalg.norm(row)))
            ):
                raise ValueError("computed F2/F3 B rows differ from frozen SMITH GICs")
            used_rows.add(index)
        reconstructed = job.b_matrix.T @ job.field.harmonic_internal @ job.b_matrix
        hessian = np.asarray(reference.cartesian_hessian, dtype=float)
        modes = cartesian_normal_modes_from_hessian(
            hessian, np.asarray(reference.masses_amu, dtype=float),
            np.asarray(reference.cartesian_coordinates_bohr, dtype=float),
        )
        cartesian_per_q = modes.mass_weighted_modes.reshape((len(modes.frequencies_cm), -1)).T
        cartesian_per_q /= np.sqrt(np.repeat(reference.masses_amu, 3))[:, None]
        projected_reference = cartesian_per_q.T @ hessian @ cartesian_per_q
        projected_computed = cartesian_per_q.T @ reconstructed @ cartesian_per_q
        relative = float(
            np.linalg.norm(projected_computed - projected_reference)
            / max(np.linalg.norm(projected_reference), 1e-15)
        )
        if not np.isfinite(relative) or relative > 1e-3:
            raise ValueError(f"computed F2/F3 harmonic field differs from same-method Hessian: {relative:g}")
        parsed = read_msr_input(Path(sources["matrix.morpheus.microwave_observations.v1"]["path"]))
        if tuple(parsed.geometry.atoms) != job.symbols:
            raise ValueError("MSR isotope observations differ from the TRINITY atom order")
        msr_xyz = np.asarray(parsed.geometry.coordinates_angstrom, dtype=float)
        if np.max(np.abs(
            np.linalg.norm(msr_xyz[:, None] - msr_xyz[None, :], axis=2)
            - np.linalg.norm(job.coordinates_angstrom[:, None] - job.coordinates_angstrom[None, :], axis=2)
        )) > 0.01:
            raise ValueError("MSR structure and computed TRINITY field are not co-located")
        definitions = tuple(
            CurvilinearIsotopologueDefinition(row.label, row.substitutions)
            for row in parsed.observations
        )
        rows = job.calculate(definitions, purpose="semiexperimental-structure")
        if len(rows) != len(definitions):
            raise ValueError("TRINITY did not calculate every requested isotopologue")
        harmonic_artifact = next(
            item for record in plan["records"] for item in record["outputs"]
            if item["schema"] == "matrix.trinity.harmonic_field.v1"
        )
        run_dir = self.root / "keymaker-pipeline" / "canonical-trinity-computed" / plan["plan_sha256"][:16]
        run_dir.mkdir(parents=True, exist_ok=True)
        output = run_dir / "isotope-f2-f3.json"
        protocol = plan["stages"][len(plan["records"])]
        atomic_json_write(output, {
            "schema": "matrix.trinity.selective_anharmonic_field.v1",
            "protocol_sha256": protocol["sha256"],
            "computed_job_path": sources["matrix.trinity.computed_cubic_job.v1"]["path"],
            "computed_job_sha256": sources["matrix.trinity.computed_cubic_job.v1"]["sha256"],
            "hessian_sha256": hessian_source["sha256"],
            "harmonic_sha256": harmonic_artifact["sha256"],
            "method": acquisition["method"],
            "method_artifact_sha256": method_sha,
            "harmonic_relative_error": relative,
            "coordinate_count": job.field.coordinate_count,
            "isotopologue_corrections": [curvilinear_deltabvib_to_dict(row) for row in rows],
        })
        plan = record_toolchain_stage(plan, [toolchain_artifact(
            output, schema="matrix.trinity.selective_anharmonic_field.v1", owner="TRINITY"
        )])
        atomic_json_write(self.canonical_toolchain_path, plan)
        return toolchain_readiness(plan)

    def run_canonical_morpheus_msr_cached(self) -> dict[str, Any]:
        """Fit frozen MSR observations while retaining their declared corrections."""

        import numpy as np

        from matrix_chem import BOHR_TO_ANGSTROM
        from matrix_core.entrypoints import matrix_command
        from matrix_morpheus import read_msr_input
        from matrix_morpheus.msr_import import msr_geometry_policy
        from matrix_qm import hessian_input_from_engine

        plan = validate_toolchain_plan(json.loads(self.canonical_toolchain_path.read_text()))
        if toolchain_readiness(plan)["next_protocol"] != "morpheus-msr-cached-refinement.v1":
            raise ValueError("canonical cached MSR refinement is not the next stage")
        sources = [
            item for item in plan["source_artifacts"]
            if item["schema"] == "matrix.morpheus.msr_input.v1"
        ]
        if len(sources) != 1:
            raise ValueError("canonical MORPHEUS requires exactly one frozen MSR input")
        msr = Path(sources[0]["path"])
        parsed = read_msr_input(msr)
        if not parsed.observations or not parsed.explicit_vibrational_corrections:
            raise ValueError("cached MORPHEUS route requires explicit corrections for every isotope")
        molecular_source = next(
            item for item in plan["source_artifacts"]
            if item["schema"] == "matrix.keymaker.source.v1"
        )
        seed = read_xyz(Path(molecular_source["path"]))
        if tuple(seed.atoms) != tuple(parsed.geometry.atoms):
            raise ValueError("MSR atom order differs from frozen KEYMAKER source")
        msr_xyz = np.asarray(parsed.geometry.coordinates_angstrom, dtype=float)
        seed_xyz = np.asarray(seed.coordinates_angstrom, dtype=float)
        if np.max(np.abs(
            np.linalg.norm(seed_xyz[:, None] - seed_xyz[None, :], axis=2)
            - np.linalg.norm(msr_xyz[:, None] - msr_xyz[None, :], axis=2)
        )) > 1.0e-5:
            raise ValueError("MSR geometry differs from frozen KEYMAKER source")
        hessian_source = next(
            item for item in plan["source_artifacts"]
            if item["schema"] == "matrix.qm.hessian.v1"
        )
        hessian_path = Path(hessian_source["path"])
        engine = "gaussian" if hessian_path.suffix.lower() in {".fchk", ".fch"} else "xyzin"
        reference = hessian_input_from_engine(engine, hessian_path)
        hessian_xyz = np.asarray(reference.cartesian_coordinates_bohr) * BOHR_TO_ANGSTROM
        if np.max(np.abs(
            np.linalg.norm(hessian_xyz[:, None] - hessian_xyz[None, :], axis=2)
            - np.linalg.norm(msr_xyz[:, None] - msr_xyz[None, :], axis=2)
        )) > 0.01:
            raise ValueError("MSR structure and frozen Hessian are not co-located")
        harmonic = next(
            item for record in plan["records"] for item in record["outputs"]
            if item["schema"] == "matrix.trinity.harmonic_field.v1"
        )
        run_dir = self.root / "keymaker-pipeline" / "canonical-morpheus" / plan["plan_sha256"][:16]
        run_dir.mkdir(parents=True, exist_ok=True)
        output_dir = run_dir / "fit"
        command = [
            *matrix_command(), "semiexp", "--job", str(msr),
            "--xyzin", str(run_dir / "working.xyzin"),
            "--outdir", str(output_dir), "--backend", "python",
            "--compare-free-fit", "--max-iter", "100", "--no-write-section",
        ]
        if parsed.geometry.fixed_parameters:
            command.append("--preserve-explicit-model")
        policy = msr_geometry_policy(parsed.source_method)
        if policy == "aligned_atom_0.003_A":
            command.extend(("--max-atom-displacement", "0.003"))
        else:
            command.append("--geometry-review-required")
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                "MORPHEUS cached MSR fit failed: "
                + (completed.stderr.strip() or completed.stdout.strip())[-1200:]
            )
        geometry = output_dir / "semiexp_geometry.xyz"
        safety_path = output_dir / "semiexp_geometry_safety.json"
        comparison_path = output_dir / "semiexp_fit_comparison.json"
        manifest_path = output_dir / "semiexp_manifest.json"
        safety = json.loads(safety_path.read_text(encoding="utf-8"))
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        fit = comparison["constrained_fit"]
        if fit["rank"] != fit["n_optimized_parameters"] or fit["stationary_point"] != "minimum":
            raise ValueError("MORPHEUS cached MSR fit is not a full-rank minimum")
        protocol = plan["stages"][len(plan["records"])]
        reliability = run_dir / "morpheus-reliability.json"
        atomic_json_write(reliability, {
            "schema": "matrix.morpheus.reliability.v1",
            "protocol_sha256": protocol["sha256"],
            "status": "CERTIFIED" if safety["reliable"] else "REVIEW_REQUIRED",
            "msr_sha256": sources[0]["sha256"],
            "hessian_sha256": hessian_source["sha256"],
            "harmonic_sha256": harmonic["sha256"],
            "geometry_sha256": sha256_file(geometry),
            "fit_comparison": {"path": str(comparison_path), "sha256": sha256_file(comparison_path)},
            "fit_manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "rotational_rms_MHz": fit["rotational_rms_MHz"],
            "rank": fit["rank"],
            "n_optimized_parameters": fit["n_optimized_parameters"],
            "safety": safety,
        })
        plan = record_toolchain_stage(plan, [
            toolchain_artifact(geometry, schema="matrix.morpheus.refined_structure.v1", owner="MORPHEUS"),
            toolchain_artifact(reliability, schema="matrix.morpheus.reliability.v1", owner="MORPHEUS"),
        ])
        atomic_json_write(self.canonical_toolchain_path, plan)
        return toolchain_readiness(plan)

    def run_canonical_morpheus_computed(self) -> dict[str, Any]:
        """Fit MSR data using the frozen TRINITY isotope corrections, never MSR dbvib."""

        from matrix_core.entrypoints import matrix_command
        from matrix_morpheus import read_msr_input
        from matrix_morpheus.dual_deltavib import combine_isotopic_deltabvib_channels
        from matrix_morpheus.msr_import import msr_geometry_policy
        from matrix_trinity.curvilinear_rovib import curvilinear_deltabvib_from_dict

        plan = validate_toolchain_plan(json.loads(self.canonical_toolchain_path.read_text()))
        if toolchain_readiness(plan)["next_protocol"] != "morpheus-semiexperimental-refinement.v1":
            raise ValueError("canonical computed MORPHEUS refinement is not the next stage")
        sources = {item["schema"]: item for item in plan["source_artifacts"]}
        msr_source = sources.get("matrix.morpheus.microwave_observations.v1")
        if msr_source is None:
            raise ValueError("computed MORPHEUS route requires frozen microwave observations")
        field_artifact = next(
            item for record in plan["records"] for item in record["outputs"]
            if item["schema"] == "matrix.trinity.selective_anharmonic_field.v1"
        )
        field = json.loads(Path(field_artifact["path"]).read_text(encoding="utf-8"))
        rows = tuple(
            curvilinear_deltabvib_from_dict(row)
            for row in field["isotopologue_corrections"]
        )
        msr = Path(msr_source["path"])
        parsed = read_msr_input(msr)
        run_dir = self.root / "keymaker-pipeline" / "canonical-morpheus-computed" / plan["plan_sha256"][:16]
        run_dir.mkdir(parents=True, exist_ok=True)
        corrected_csv = run_dir / "trinity-computed-observations.csv"
        correction_report = run_dir / "trinity-isotope-corrections.json"
        combined = combine_isotopic_deltabvib_channels(
            parsed.observations, rows,
            output_csv=corrected_csv,
            report_json=correction_report,
        )
        if len(combined.observations) != len(parsed.observations):
            raise ValueError("computed MORPHEUS isotope corrections are incomplete")
        output_dir = run_dir / "fit"
        command = [
            *matrix_command(), "semiexp", "--job", str(msr),
            "--observations", str(corrected_csv),
            "--xyzin", str(run_dir / "working.xyzin"),
            "--outdir", str(output_dir), "--backend", "python",
            "--compare-free-fit", "--max-iter", "100", "--no-write-section",
        ]
        if parsed.geometry.fixed_parameters:
            command.append("--preserve-explicit-model")
        policy = msr_geometry_policy(parsed.source_method)
        if policy == "aligned_atom_0.003_A":
            command.extend(("--max-atom-displacement", "0.003"))
        else:
            command.append("--geometry-review-required")
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                "MORPHEUS computed TRINITY fit failed: "
                + (completed.stderr.strip() or completed.stdout.strip())[-1200:]
            )
        geometry = output_dir / "semiexp_geometry.xyz"
        safety_path = output_dir / "semiexp_geometry_safety.json"
        comparison_path = output_dir / "semiexp_fit_comparison.json"
        manifest_path = output_dir / "semiexp_manifest.json"
        safety = json.loads(safety_path.read_text(encoding="utf-8"))
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        fit = comparison["constrained_fit"]
        if fit["rank"] != fit["n_optimized_parameters"] or fit["stationary_point"] != "minimum":
            raise ValueError("MORPHEUS computed TRINITY fit is not a full-rank minimum")
        protocol = plan["stages"][len(plan["records"])]
        reliability = run_dir / "morpheus-reliability.json"
        atomic_json_write(reliability, {
            "schema": "matrix.morpheus.reliability.v1",
            "protocol_sha256": protocol["sha256"],
            "status": "CERTIFIED" if safety["reliable"] else "REVIEW_REQUIRED",
            "msr_sha256": msr_source["sha256"],
            "hessian_sha256": sources["matrix.qm.hessian.v1"]["sha256"],
            "computed_field_sha256": field_artifact["sha256"],
            "corrected_observations": {"path": str(corrected_csv), "sha256": sha256_file(corrected_csv)},
            "correction_report": {"path": str(correction_report), "sha256": sha256_file(correction_report)},
            "geometry_sha256": sha256_file(geometry),
            "fit_comparison": {"path": str(comparison_path), "sha256": sha256_file(comparison_path)},
            "fit_manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "rotational_rms_MHz": fit["rotational_rms_MHz"],
            "rank": fit["rank"],
            "n_optimized_parameters": fit["n_optimized_parameters"],
            "safety": safety,
        })
        plan = record_toolchain_stage(plan, [
            toolchain_artifact(geometry, schema="matrix.morpheus.refined_structure.v1", owner="MORPHEUS"),
            toolchain_artifact(reliability, schema="matrix.morpheus.reliability.v1", owner="MORPHEUS"),
        ])
        atomic_json_write(self.canonical_toolchain_path, plan)
        return toolchain_readiness(plan)

    def record_canonical_toolchain_stage(
        self, outputs: Sequence[Mapping[str, str]]
    ) -> dict[str, Any]:
        """Accept only complete, owner-matched, byte-verified stage outputs."""

        plan = validate_toolchain_plan(json.loads(self.canonical_toolchain_path.read_text()))
        updated = record_toolchain_stage(plan, outputs)
        atomic_json_write(self.canonical_toolchain_path, updated)
        return toolchain_readiness(updated)

    @staticmethod
    def _require_compatible_menu_request(
        menu: str,
        request: Mapping[str, Any],
    ) -> None:
        """Reject an incompatible owner handoff before materializing ONIC data."""

        handshake = dict(request.get("compatibility_handshake", {}))
        if handshake and not handshake.get("compatible", False):
            raise ValueError(
                f"{menu} tool compatibility check failed: " + "; ".join(handshake.get("issues", []))
            )

    @staticmethod
    def _record_onic_handoff(
        *,
        menu: str,
        entry: MenuState,
        request: dict[str, Any],
        inputs: Sequence[Mapping[str, Any]],
        handoff: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist only routing metadata; coordinate content remains opaque."""

        route = keymaker_onic_route(menu)
        request["inputs"] = [dict(item) for item in inputs]
        request["onic_handoff"] = dict(handoff)
        request["options"] = {
            **dict(request.get("options", {})),
            "onic_core": route.core,
            "onic_orientation": route.orientation,
            "onic_purpose": (
                keymaker_scientific_path_route(
                    normalize_keymaker_stationary_point(
                        dict(request.get("options", {})).get("stationary_point", "minimum")
                    )
                ).purpose
                if menu == "exploitation"
                else route.purpose
            ),
        }
        request["fingerprint"] = request_fingerprint(request)
        request["dry_run"] = dry_run_request(request)
        atomic_json_write(Path(entry.request_path), request, ensure_ascii=False)
        if menu == "exploitation":
            launch_spec_path = Path(entry.request_path).parent / "qm-input" / "launch-spec.json"
            if launch_spec_path.is_file():
                launch_spec = json.loads(launch_spec_path.read_text(encoding="utf-8"))
                launch_spec["onic_handoff"] = dict(handoff)
                launch_spec["chart_lifecycle"] = handoff.get("contract_kind") == "FROZEN_GIC_CHART"
                atomic_json_write(launch_spec_path, launch_spec, ensure_ascii=False)
        return request

    def launch_menu_background(
        self,
        menu: str,
        *,
        command: Sequence[str],
        approved_plan_sha256: str = "",
    ) -> dict[str, Any]:
        """Launch an owning tool persistently; long operations never block KEYMAKER."""

        normalized = self._menu(menu)
        entry = self.state.menus[normalized]
        if not entry.request_path:
            raise ValueError(f"{normalized} has no prepared request")
        request = json.loads(Path(entry.request_path).read_text(encoding="utf-8"))
        self._require_compatible_menu_request(normalized, request)
        request = self._ensure_menu_onic_chart(normalized, entry, request)
        report = dry_run_request(request)
        if not report["ready"]:
            raise ValueError(f"{normalized} dry-run validation failed")
        if command:
            resolved = tuple(command)
        elif normalized in {"perception", "exploitation"}:
            resolved = (sys.executable, "-m", "matrix_gui.keymaker_tool_runner")
        else:
            resolved = configured_background_command(normalized, str(request["action"]))
        options = dict(request.get("options", {}))
        requirements = dict(request.get("execution_requirements", {}))
        requested_target = options.get(
            "execution_target", options.get("launch_machine", "auto")
        )
        if isinstance(requested_target, Mapping):
            requested_target = requested_target.get(
                "name", requested_target.get("kind", "auto")
            )
        requested_target = str(requested_target).strip()
        execution_preference = str(options.get("execution", "auto")).strip().casefold()
        preferred_targets = list(options.get("preferred_targets", ()))
        required_target = ""
        if requested_target.casefold() == "local":
            execution_preference = "local"
            required_target = "local"
        elif requested_target.casefold() not in {"", "auto"}:
            execution_preference = "remote"
            required_target = requested_target
            if requested_target not in preferred_targets:
                preferred_targets.insert(0, requested_target)
        scheduled = self.scheduler.submit(
            menu=normalized,
            request_path=entry.request_path,
            command=resolved,
            cpu_cores=int(options.get("cpu_cores", 1)),
            memory_gb=float(options.get("memory_gb", 8.0)),
            gpu_count=int(options.get("gpu_count", 0)),
            neural_engine_count=int(options.get("neural_engine_count", 0)),
            priority=int(options.get("priority", 0)),
            required_packages=requirements.get("packages", ()),
            required_capabilities=requirements.get("capabilities", ()),
            required_programs=requirements.get("programs", ()),
            required_native_backends=requirements.get("native_backends", ()),
            required_systems=requirements.get("systems", ()),
            required_architectures=requirements.get("architectures", ()),
            execution_preference=execution_preference,
            preferred_targets=preferred_targets,
            required_target=required_target,
            workload_class=str(options.get("workload_class", "auto")),
            execution_mode=str(options.get("execution_mode", "background")),
            estimated_walltime_seconds=float(options.get("estimated_walltime_seconds", 0.0)),
        )
        if scheduled["status"] == "queued":
            entry.status = "queued"
            entry.message = "Job in coda: attesa delle risorse globali"
            self._write()
            return self.snapshot()
        job = self._authorize_or_stage_scheduled(
            scheduled,
            approved_plan_sha256=approved_plan_sha256,
        )
        if job is None:
            entry.status = "awaiting_authorization"
            entry.message = "Piano esatto pronto: autorizzazione specifica richiesta"
            self._write()
            return self.snapshot()
        entry.status = "running"
        entry.message = (
            f"Job {job['job_id']} avviato in background; "
            "KEYMAKER continuerà a mostrarne avanzamento e heartbeat"
        )
        self._write()
        return self.snapshot()

    def _ensure_menu_onic_chart(
        self,
        menu: str,
        entry: MenuState,
        request: dict[str, Any],
    ) -> dict[str, Any]:
        if menu not in {"exploration", "exploitation"}:
            return request
        route = keymaker_onic_route(menu)
        inputs = [dict(item) for item in request.get("inputs", [])]
        existing = next(
            (
                item
                for item in reversed(inputs)
                if str(item.get("role", "")) == route.artifact_role
                and str(item.get("onic_orientation", "")).strip().upper() == route.orientation
                and Path(str(item.get("path", ""))).expanduser().is_file()
            ),
            None,
        )
        if existing is not None:
            handoff = inspect_keymaker_onic_handoff(existing["path"], menu=menu)
            existing.update(
                {
                    "schema": handoff["contract_schema"],
                    "onic_contract_schema": handoff["contract_schema"],
                    "onic_contract_identity_sha256": handoff["contract_identity_sha256"],
                }
            )
            return self._record_onic_handoff(
                menu=menu,
                entry=entry,
                request=request,
                inputs=inputs,
                handoff=handoff,
            )
        branch_geometry = self._materialize_onic_chart(
            menu,
            inputs,
            Path(entry.request_path).parent,
            symmetry_group=(
                str(request.get("options", {}).get("symmetry_group", "")).strip() or None
            ),
        )
        branch_inputs = [
            *[
                item
                for item in inputs
                if not (
                    str(item.get("role", "")) == route.artifact_role
                    and str(item.get("onic_orientation", "")).strip().upper() == route.orientation
                )
            ],
            branch_geometry,
        ]
        handoff = inspect_keymaker_onic_handoff(branch_geometry["path"], menu=menu)
        return self._record_onic_handoff(
            menu=menu,
            entry=entry,
            request=request,
            inputs=branch_inputs,
            handoff=handoff,
        )

    def _scheduled_command_and_target(
        self,
        scheduled: Mapping[str, Any],
    ) -> tuple[tuple[str, ...], Mapping[str, Any]]:
        request_path = Path(str(scheduled["request_path"]))
        payload = json.loads(request_path.read_text(encoding="utf-8"))
        frozen_target = payload.get("execution_target", {})
        if isinstance(frozen_target, Mapping) and frozen_target.get("name") == scheduled["target"]:
            target = dict(frozen_target)
        else:
            scheduler = self.scheduler.snapshot()
            target = next(
                item for item in scheduler["targets"] if item["name"] == scheduled["target"]
            )
        command = tuple(str(value) for value in scheduled["command"])
        if target.get("kind") == "remote":
            command = remote_keymaker_monitor_command(
                request_path,
                command,
                target=target,
            )
        return command, target

    def _authorize_or_stage_scheduled(
        self,
        scheduled: Mapping[str, Any],
        *,
        approved_plan_sha256: str,
    ) -> dict[str, Any] | None:
        request_path = Path(str(scheduled["request_path"]))
        payload = json.loads(request_path.read_text(encoding="utf-8"))
        command, target = self._scheduled_command_and_target(scheduled)
        payload["execution_target"] = dict(target)
        atomic_json_write(request_path, payload, ensure_ascii=False)
        protocol_id = str(dict(payload.get("dag", {})).get("calculation_protocol", "")).strip()
        if not protocol_id:
            return self._launch_scheduled(scheduled)

        prepared = prepare_gateway_command(
            protocol=protocol_id,
            command=command,
            backend=str(payload.get("owner", "owner")),
            input_path=request_path,
            resources=CalculationResources(
                process_count=1,
                threads_per_process=int(scheduled["cpu_cores"]),
                memory_per_job_gb=float(scheduled["memory_gb"]),
            ),
            host=str(target.get("host") or target["name"]),
            workdir=request_path.parent,
        )
        plan_path = request_path.with_name("calculation-launch-plan.json")
        atomic_json_write(plan_path, prepared.launch_plan.to_dict())
        pending = self.state.presentation.setdefault("pending_calculation_launches", {})
        pending[str(scheduled["menu"])] = {
            "protocol_id": prepared.protocol_id,
            "protocol_atlas_sha256": prepared.protocol_atlas_sha256,
            "plan_sha256": prepared.launch_plan.sha256,
            "summary": list(calculation_launch_plan_lines(prepared.launch_plan)),
            "plan_path": str(plan_path),
        }
        digest = str(approved_plan_sha256).strip().lower()
        if not digest:
            return None
        authorization = authorize_calculation_launch(
            prepared.launch_plan,
            approved_plan_sha256=digest,
            authorized_by="keymaker-user",
        )
        authorization_environment = authorize_gateway_environment(
            prepared,
            authorization,
            bundle_path=request_path.with_name("calculation-authorization-bundle.json"),
        )
        job = self._launch_scheduled(
            scheduled,
            authorization=authorization_environment,
        )
        pending.pop(str(scheduled["menu"]), None)
        return job

    def _launch_scheduled(
        self,
        scheduled: Mapping[str, Any],
        *,
        authorization: object | None = None,
    ) -> dict[str, Any]:
        request_path = Path(str(scheduled["request_path"]))
        command, target = self._scheduled_command_and_target(scheduled)
        payload = json.loads(request_path.read_text(encoding="utf-8"))
        payload["execution_target"] = dict(target)
        atomic_json_write(request_path, payload, ensure_ascii=False)
        job = launch_background_job(request_path, command, authorization=authorization)
        self.scheduler.mark_running(str(scheduled["schedule_id"]), str(job["job_id"]))
        return job

    def control_menu_job(
        self,
        menu: str,
        *,
        action: str,
        priority: int | None = None,
    ) -> dict[str, Any]:
        normalized = self._menu(menu)
        entry = self.state.menus[normalized]
        if not entry.request_path:
            raise ValueError(f"{normalized} has no prepared request")
        job_path = Path(entry.request_path).with_name("background-job.json")
        if not job_path.is_file():
            raise ValueError(f"{normalized} has no background job")
        job = control_background_job(job_path, action, priority=priority)
        self.decision_ledger.append(
            decision_type="job_control",
            selection={"menu": normalized, "action": action, "priority": priority},
            rationale="controllo operativo richiesto dall'utente",
            context={"job_id": job.get("job_id", "")},
        )
        entry.status = str(job["status"])
        entry.message = str(job.get("progress_detail", ""))
        self._write()
        return self.snapshot()

    def classify_sonic_coordinates(
        self,
        assignments: list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        if not assignments:
            raise ValueError("at least one SONIC coordinate must be classified")
        records = []
        labels: set[str] = set()
        for raw in assignments:
            label = str(raw.get("label", "")).strip()
            classification = str(raw.get("classification", "")).strip().casefold()
            if classification == "stiff":
                classification = "hard"
            if not label or classification not in {"soft", "hard"}:
                raise ValueError("each SONIC coordinate requires label and soft/hard class")
            if label in labels:
                raise ValueError(f"duplicate SONIC coordinate: {label}")
            labels.add(label)
            records.append(
                {
                    "label": label,
                    "classification": classification,
                    "recommended": str(raw.get("recommended", "")).strip().casefold(),
                    "rationale": str(raw.get("rationale", "")).strip(),
                }
            )
        self.state.presentation["sonic_classification"] = {
            "schema": "matrix.keymaker.sonic_classification.v1",
            "status": "confirmed",
            "coordinates": records,
            "confirmed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        checkpoint = self.checkpoints.ensure(
            checkpoint_type="sonic_soft_hard",
            menu="exploration",
            prompt="Confermare la classificazione SONIC soft/hard",
            blocks=("exploration",),
        )
        if checkpoint["status"] == "pending":
            self.checkpoints.resolve(
                checkpoint["checkpoint_id"],
                selection=records,
                rationale="classificazione SONIC confermata nella scelta guidata",
            )
        self.state.menus["exploration"].message = (
            f"Classificazione SONIC confermata: "
            f"{sum(item['classification'] == 'soft' for item in records)} soft, "
            f"{sum(item['classification'] == 'hard' for item in records)} hard"
        )
        self._write()
        return self.snapshot()

    def configure_exploration(
        self,
        *,
        soft_coordinates: Sequence[Mapping[str, Any]],
        hard_coordinates: Sequence[Mapping[str, Any]],
        ga_options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Let KEYMAKER freeze soft variables and independent hard basins."""
        classification = self.state.presentation.get("sonic_classification", {})
        known = {
            str(item["label"]): str(item["classification"])
            for item in classification.get("coordinates", [])
        }
        if classification.get("status") != "confirmed" or not known:
            raise ValueError("KEYMAKER needs a confirmed soft/hard SONIC classification")

        def normalize(items: Sequence[Mapping[str, Any]], expected: str) -> list[dict[str, Any]]:
            result = []
            seen: set[str] = set()
            for raw in items:
                label = str(raw.get("label", "")).strip()
                if not label or label in seen:
                    raise ValueError("exploration coordinate labels must be unique and non-empty")
                if known.get(label) != expected:
                    raise ValueError(f"{label} is not classified as {expected}")
                seen.add(label)
                if expected == "hard":
                    try:
                        supplied = raw.get("values", raw.get("basin_values", None))
                        # A hard torsion separates basins even when the caller
                        # does not provide molecule-specific values.  The
                        # generic, auditable default is the two trans/cis
                        # representatives 0 and 180 degrees.
                        if supplied is None:
                            supplied = (0.0, 180.0)
                        values = tuple(float(value) for value in supplied)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"hard coordinate {label} has invalid basin values"
                        ) from exc
                    if not values:
                        raise ValueError(f"hard coordinate {label} needs at least one basin value")
                    result.append(
                        {"label": label, "basin_values_degrees": list(dict.fromkeys(values))}
                    )
                else:
                    result.append({"label": label})
            return result

        soft = normalize(soft_coordinates, "soft")
        hard = normalize(hard_coordinates, "hard")
        if {item["label"] for item in soft} != {
            label for label, value in known.items() if value == "soft"
        }:
            raise ValueError("every soft coordinate must be assigned to the exploration plan")
        if {item["label"] for item in hard} != {
            label for label, value in known.items() if value == "hard"
        }:
            raise ValueError("every hard coordinate must be assigned to the exploration plan")

        basin_axes = [item["basin_values_degrees"] for item in hard]
        basin_values = list(product(*basin_axes)) if basin_axes else [()]
        specs = tuple(
            GeneticCoordinateSpec(item["label"], family="torsion", periodic=True, period=360.0)
            for item in soft
        )
        preset = recommend_genetic_search(specs, objective_count=2)
        options = dict(ga_options or {})
        repetitions = int(options.get("repetitions", options.get("repeats", 3)))
        if repetitions < 1:
            raise ValueError("GA repetitions must be positive")
        parameters = {
            "population_size": int(options.get("population_size", preset.population_size)),
            "offspring_size": int(options.get("offspring_size", preset.offspring_size)),
            "generations": int(options.get("generations", preset.generations)),
            "islands": int(options.get("islands", preset.islands)),
            "migration_interval": int(options.get("migration_interval", preset.migration_interval)),
            "migration_size": int(options.get("migration_size", preset.migration_size)),
        }
        if any(value < 1 for value in parameters.values()):
            raise ValueError("GA parameters must be positive")
        runs = []
        for basin_index, values in enumerate(basin_values, start=1):
            fixed = {item["label"]: value for item, value in zip(hard, values, strict=True)}
            for repetition in range(1, repetitions + 1):
                runs.append(
                    {
                        "run_id": f"basin-{basin_index:03d}-rep-{repetition:02d}",
                        "basin_id": f"basin-{basin_index:03d}",
                        "repetition": repetition,
                        "repetitions_per_basin": repetitions,
                        "seed": 61453 + (basin_index - 1) * repetitions + repetition - 1,
                        "fixed_hard_dihedrals": fixed,
                        "active_soft_dihedrals": [item["label"] for item in soft],
                        "sampler": "GENETIC_ALGORITHM",
                        "owner": "SENTINEL",
                    }
                )
        plan = {
            "schema": "matrix.keymaker.exploration_plan.v1",
            "owner": "KEYMAKER",
            "classification": "soft/hard dihedral contract",
            "soft_dihedrals": soft,
            "hard_dihedrals": hard,
            "basin_count": len(basin_values),
            "repetitions_per_basin": repetitions,
            "run_count": len(runs),
            "basin_policy": "one independent GA run per hard-dihedral value combination",
            "default_hard_basin_values_degrees": [0.0, 180.0],
            "ga": {"preset": asdict(preset), "parameters": parameters},
            "evaluation": {
                "owner": "ZAFF",
                "level": "ZAFF-fast",
                "geometry_policy": "fixed_intramolecular_bonded_geometry_with_active_torsions",
            },
            "analysis": {
                "owner": "SERAPH",
                "hbond_scope": "all_pairs",
                "descriptor": "continuous-hydrogen-bond-coordination",
                "structural_reduction": {
                    "stage": "preclustering-structural-reduction",
                    "rmsd_threshold_angstrom": 0.75,
                    "preserve_feature_networks": True,
                    "equivalence_source": "CYPHER molecular fragment contract",
                },
            },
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
                    "activation": "when-donor-acceptor-pairs-are-present",
                },
                {
                    "name": "aromatic-hydrogen-bond-network",
                    "source": "feature:continuous-aromatic-hydrogen-bond-coordination",
                    "sense": "maximize",
                    "scale": 1.0,
                    "activation": "when-aromatic-rings-are-present",
                },
            ],
            "runs": runs,
            "postprocessing": {
                "owner": "CYPHER",
                "operation": (
                    "merge all repetitions and hard-basin archives, then return one "
                    "medoid per distinct minimum/cluster before L0 energy screening"
                ),
                "required_outputs": ["cypher_medoids", "cluster_assignments", "medoid_seeds"],
                "medoid_count_before_l0": "len(cypher_medoids)",
            },
        }
        self.state.presentation["exploration_plan"] = plan
        checkpoint = self.checkpoints.ensure(
            checkpoint_type="exploration_basin_partition",
            menu="exploration",
            prompt="Confermare la partizione KEYMAKER dei bacini hard",
            choices=runs,
            blocks=("exploitation",),
        )
        if checkpoint["status"] == "pending":
            self.checkpoints.resolve(
                checkpoint["checkpoint_id"],
                selection={"soft": soft, "hard": hard, "basin_count": len(runs)},
                rationale="partizione soft/hard e valori dei bacini confermati in KEYMAKER",
            )
        self.state.menus["exploration"].message = (
            f"KEYMAKER ha preparato {len(runs)} bacino/i hard con "
            f"{len(soft)} diedro/i soft attivo/i; GA separati pronti per SENTINEL"
        )
        self._write()
        return self.snapshot()

    def prepare_medoid_l0_targets(
        self,
        medoids: Sequence[Mapping[str, Any]],
        *,
        energy_window_kcal_mol: float = 5.0,
    ) -> dict[str, Any]:
        """Turn CYPHER medoids into fixed-geometry L0 screening targets.

        The L0 stage is a single point: it must not alter the medoid geometry.
        The relative-energy window is deliberately explicit and configurable;
        5 kcal/mol is only the initial operational default.
        """
        window = float(energy_window_kcal_mol)
        if not math.isfinite(window) or window < 0.0:
            raise ValueError("energy window must be a finite non-negative number")
        if not medoids:
            raise ValueError("at least one CYPHER medoid is required")
        targets: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, raw in enumerate(medoids, start=1):
            item = dict(raw)
            cluster = item.get("cluster", item.get("cluster_id", index))
            identifier = str(item.get("id", f"medoid-cluster-{int(cluster):03d}"))
            if identifier in seen:
                raise ValueError(f"duplicate medoid target: {identifier}")
            seen.add(identifier)
            if "coordinates_angstrom" not in item and "geometry_path" not in item:
                raise ValueError(f"medoid {identifier} needs coordinates_angstrom or geometry_path")
            targets.append(
                {
                    **item,
                    "id": identifier,
                    "cluster": cluster,
                    "stage": "L0_SINGLE_POINT_FIXED_GEOMETRY",
                    "geometry_policy": "FIXED",
                    "status": "pending",
                    "exploitation_target": False,
                    "energy_kcal_mol_relative": None,
                }
            )
        self.state.presentation["medoid_l0_screening"] = {
            "schema": "matrix.keymaker.medoid_l0_screening.v1",
            "owner": "KEYMAKER",
            "absolute_minimum_definition": "lowest finite L0 energy among all medoids",
            "energy_window_kcal_mol": window,
            "geometry_policy": "fixed medoid geometry; no optimization at L0",
            "targets": targets,
            "status": "pending",
            "retained_targets": [],
            "excluded_targets": [],
        }
        checkpoint = self.checkpoints.ensure(
            checkpoint_type="medoid_l0_threshold",
            menu="exploration",
            prompt="Confermare la soglia energetica dei target L0 dei medoidi",
            choices=[{"energy_window_kcal_mol": window, "target_count": len(targets)}],
            blocks=("exploitation",),
        )
        if checkpoint["status"] == "pending":
            self.checkpoints.resolve(
                checkpoint["checkpoint_id"],
                selection={"energy_window_kcal_mol": window},
                rationale="soglia operativa iniziale configurabile per il test dei medoidi",
            )
        self.state.menus["exploration"].message = (
            f"Preparati {len(targets)} target L0 a geometria fissa; "
            f"soglia energetica {window:g} kcal/mol"
        )
        self._write()
        return self.snapshot()

    def register_medoid_l0_results(
        self,
        results: Sequence[Mapping[str, Any]],
        *,
        energy_window_kcal_mol: float | None = None,
    ) -> dict[str, Any]:
        """Screen fixed-geometry L0 energies and promote retained medoids."""
        screening = self.state.presentation.get("medoid_l0_screening", {})
        targets = list(screening.get("targets", []))
        if not targets:
            raise ValueError("prepare_medoid_l0_targets must be called first")
        by_id = {str(item["id"]): item for item in targets}
        if {str(item.get("id", "")) for item in results} != set(by_id):
            raise ValueError("L0 results must contain exactly one result per medoid target")
        window = float(
            screening.get("energy_window_kcal_mol", 5.0)
            if energy_window_kcal_mol is None
            else energy_window_kcal_mol
        )
        if not math.isfinite(window) or window < 0.0:
            raise ValueError("energy window must be a finite non-negative number")
        hartree_to_kcal = 627.5094740631
        energies: dict[str, float] = {}
        for raw in results:
            identifier = str(raw.get("id", ""))
            if "energy_hartree" in raw:
                energy = float(raw["energy_hartree"])
            elif "energy_kcal_mol" in raw:
                energy = float(raw["energy_kcal_mol"]) / hartree_to_kcal
            else:
                raise ValueError(f"L0 result {identifier} needs energy_hartree or energy_kcal_mol")
            if not math.isfinite(energy):
                raise ValueError(f"L0 result {identifier} has a non-finite energy")
            if raw.get("geometry_policy", "FIXED") != "FIXED":
                raise ValueError(f"L0 result {identifier} must preserve fixed geometry")
            energies[identifier] = energy
        minimum = min(energies.values())
        retained: list[str] = []
        excluded: list[str] = []
        for identifier, target in by_id.items():
            relative = (energies[identifier] - minimum) * hartree_to_kcal
            keep = relative <= window + 1.0e-12
            target.update(
                {
                    "status": "retained" if keep else "excluded",
                    "energy_hartree": energies[identifier],
                    "energy_kcal_mol_relative": relative,
                    "exploitation_target": keep,
                    "reason": "within energy window" if keep else "outside energy window",
                }
            )
            (retained if keep else excluded).append(identifier)
        screening.update(
            {
                "energy_window_kcal_mol": window,
                "absolute_minimum_hartree": minimum,
                "targets": list(by_id.values()),
                "retained_targets": retained,
                "excluded_targets": excluded,
                "status": "complete",
            }
        )
        screening["exploitation_targets"] = [
            {**by_id[identifier], "exploitation_target_id": identifier} for identifier in retained
        ]
        self.state.presentation["medoid_l0_screening"] = screening
        self.state.menus["exploration"].message = (
            f"Screening L0 completato: {len(retained)} target exploitation mantenuti, "
            f"{len(excluded)} esclusi"
        )
        self._write()
        return self.snapshot()

    def create_decision_checkpoint(
        self,
        *,
        checkpoint_type: str,
        menu: str,
        prompt: str,
        choices: list[Mapping[str, Any]] | None = None,
        blocks: list[str] | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.checkpoints.ensure(
            checkpoint_type=checkpoint_type,
            menu=self._menu(menu),
            prompt=prompt,
            choices=choices or (),
            blocks=blocks or (),
            context=context,
        )
        return self.snapshot()

    def resolve_decision_checkpoint(
        self,
        checkpoint_id: str,
        *,
        selection: Any,
        rationale: str,
        actor: str = "user",
    ) -> dict[str, Any]:
        self.checkpoints.resolve(
            checkpoint_id,
            selection=selection,
            rationale=rationale,
            actor=actor,
        )
        return self.snapshot()

    def acknowledge_notification(self, notification_id: str) -> dict[str, Any]:
        self.notifications.acknowledge(notification_id)
        return self.snapshot()

    def configure_notifications(
        self,
        *,
        enabled: bool | None = None,
        minimum_severity: str | None = None,
        kinds: Mapping[str, bool] | None = None,
    ) -> dict[str, Any]:
        self.notifications.configure(
            enabled=enabled,
            minimum_severity=minimum_severity,
            kinds=kinds,
        )
        return self.snapshot()

    def request_presentation_detail(self, menu: str, detail: str) -> dict[str, Any]:
        normalized = self._menu(menu)
        requested = self.state.presentation.setdefault("requested_details", [])
        record = {
            "menu": normalized,
            "detail": str(detail).strip(),
            "requested_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if not record["detail"]:
            raise ValueError("presentation detail is required")
        if not any(
            item.get("menu") == normalized and item.get("detail") == record["detail"]
            for item in requested
        ):
            requested.append(record)
            self.decision_ledger.append(
                decision_type="presentation_detail",
                selection={"menu": normalized, "detail": record["detail"]},
                rationale="dettaglio richiesto esplicitamente",
            )
        self._write()
        return self.snapshot()

    def set_presentation_mode(self, enabled: bool) -> dict[str, Any]:
        self.state.presentation["mode"] = "presentation" if bool(enabled) else "interactive"
        self.state.presentation["mode_changed_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.decision_ledger.append(
            decision_type="presentation_mode",
            selection=self.state.presentation["mode"],
            rationale="preferenza di visualizzazione",
        )
        self._write()
        return self.snapshot()

    def register_existing_input(
        self,
        menu: str,
        *,
        role: str,
        path: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register a real artifact for independent entry into any later menu."""

        normalized = self._menu(menu)
        if normalized == "input":
            raise ValueError("use prepare_input for the Input menu")
        artifact = Path(path).expanduser().resolve()
        if not artifact.is_file():
            raise FileNotFoundError(f"pipeline input artifact not found: {artifact}")
        record = {
            "role": str(role).strip(),
            "path": str(artifact),
            **dict(metadata or {}),
        }
        if not record["role"]:
            raise ValueError("pipeline input role is required")
        entry = self.state.menus[normalized]
        entry.inputs = [
            item
            for item in entry.inputs
            if not (item.get("role") == record["role"] and item.get("path") == record["path"])
        ]
        entry.inputs.append(record)
        entry.inputs = self._register_existing_records(
            entry.inputs, producer="KEYMAKER independent entry"
        )
        entry.message = f"Artefatto indipendente registrato: {artifact}"
        self._write()
        return self.snapshot()

    def refresh_menu_result(self, menu: str) -> dict[str, Any]:
        """Accept only a versioned, matching and artifact-complete result."""

        normalized = self._menu(menu)
        entry = self.state.menus[normalized]
        if not entry.result_path:
            raise ValueError(f"{normalized} has no expected result path")
        result_path = Path(entry.result_path)
        if not result_path.is_file():
            job_path = result_path.with_name("background-job.json")
            job = read_background_job(job_path) if job_path.is_file() else {}
            # Remote Oracle launchers persist this sidecar after the submitting
            # shell exits.  Prefer it when the local monitor record is absent
            # or stale, so the UI cannot report a finished remote job as live.
            state_path = result_path.with_name("job-state.json")
            if state_path.is_file():
                try:
                    remote_state = read_remote_job_state(state_path)
                except ValueError:
                    remote_state = {}
                if remote_state.get("schema") == "matrix.remote_job_state.v1":
                    job = {
                        **job,
                        "status": str(
                            remote_state.get("status", job.get("status", "running"))
                        ).casefold(),
                    }
                    if remote_state.get("status") == "COMPLETED":
                        job["progress_detail"] = (
                            "Calcolo remoto completato; in attesa dell'artefatto promosso"
                        )
                    elif remote_state.get("status") == "FAILED":
                        job["progress_detail"] = "Calcolo remoto fallito: consultare il log Oracle"
            entry.status = str(job.get("status", "running"))
            current = int(job.get("progress_current", 0) or 0)
            total = int(job.get("progress_total", 0) or 0)
            detail = str(job.get("progress_detail", "")).strip()
            progress = f" {current}/{total}" if total else ""
            entry.message = (
                f"In attesa del risultato verificabile{progress}: {detail or result_path}"
            )
            self._write()
            return self.snapshot()
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if payload.get("schema") != "matrix.keymaker.menu_result.v1":
            raise ValueError("unsupported KEYMAKER menu result schema")
        if payload.get("menu") != normalized:
            raise ValueError("KEYMAKER result belongs to a different menu")
        outputs = [dict(value) for value in payload.get("outputs", [])]
        invalid_graphics = [
            (item, validate_graphic_artifact_contract(item))
            for item in outputs
            if item.get("role") in GRAPHIC_ROLES
            and not validate_graphic_artifact_contract(item)["valid"]
        ]
        if invalid_graphics:
            role, validation = (
                invalid_graphics[0][0].get("role", ""),
                invalid_graphics[0][1],
            )
            raise ValueError(
                f"graphic artifact {role} violates the standard contract: "
                + ", ".join(validation["missing"])
            )
        missing = [
            str(item.get("path", ""))
            for item in outputs
            if item.get("path") and not Path(str(item["path"])).expanduser().is_file()
        ]
        if missing:
            raise ValueError(f"result references missing artifact: {missing[0]}")
        status = str(payload.get("status", ""))
        if status not in {"complete", "blocked", "failed"}:
            raise ValueError("menu result status must be complete, blocked or failed")
        request = (
            json.loads(Path(entry.request_path).read_text(encoding="utf-8"))
            if entry.request_path and Path(entry.request_path).is_file()
            else {}
        )
        request_options = dict(request.get("options", {}))
        protocol_required = bool(
            request_options.get("frozen_fragment_protocol")
            or payload.get("frozen_fragment_protocol")
        )
        protocol_stages = payload.get("protocol_stages") or request_options.get(
            "protocol_stages", []
        )
        if protocol_required:
            if not protocol_stages:
                raise ValueError("frozen fragment result must declare protocol_stages")
            validate_frozen_keymaker_stage_sequence(protocol_stages)
        if status == "complete":
            expectations = dict(request.get("options", {})).get("handoff_expectations", {})
            receipt = commit_validated_handoff(
                result_path.with_name("handoff-receipt.json"),
                result_path=result_path,
                artifacts=outputs,
                producer=self._owner(normalized, payload.get("options", {})),
                consumer=(
                    MENU_ORDER[MENU_ORDER.index(normalized) + 1]
                    if normalized != FINAL_MENU
                    else "session report"
                ),
                expected_dimensions=dict(dict(expectations).get("expected_dimensions", {})),
                expected_conventions=dict(dict(expectations).get("expected_conventions", {})),
            )
            self.state.presentation["last_atomic_handoff"] = receipt
        entry.outputs = self._register_existing_records(
            outputs, producer=self._owner(normalized, payload.get("options", {}))
        )
        entry.status = status
        entry.message = str(payload.get("message", ""))
        if status == "complete" and entry.request_path:
            request = json.loads(Path(entry.request_path).read_text(encoding="utf-8"))
            self._cache_store(
                str(request.get("fingerprint", "")),
                result_path=result_path,
                outputs=entry.outputs,
                request=request,
            )
        roles = {str(item.get("role", "")) for item in entry.outputs}
        if (
            status == "complete"
            and normalized == "exploration"
            and roles
            & {
                "medoid_seeds",
                "cypher_medoids",
                "medoid_image",
            }
        ):
            self.checkpoints.ensure(
                checkpoint_type="medoid_selection",
                menu="exploration",
                prompt="Selezionare i medoidi CYPHER da promuovere",
                choices=entry.outputs,
                blocks=("exploitation",),
            )
        if (
            status == "complete"
            and normalized == FINAL_MENU
            and roles & {"excited_states", "uv_vis_spectrum", "spectrum_plot"}
        ):
            self.checkpoints.ensure(
                checkpoint_type="electronic_state_selection",
                menu=FINAL_MENU,
                prompt="Confermare gli stati elettronici assegnati",
                choices=entry.outputs,
                blocks=("report",),
            )
        self._write()
        return self.snapshot()

    def analyze_exploitation_hessian(self) -> dict[str, Any]:
        """Expose the resident MATRIX Cartesian/SONIC GF and PED analysis."""

        entry = self.state.menus["exploitation"]
        hessian_record = next(
            (item for item in entry.outputs if item.get("role") == "final_hessian"),
            None,
        )
        if hessian_record is None:
            raise FileNotFoundError("No final QM Hessian is available")
        hessian_path = Path(str(hessian_record.get("path", ""))).expanduser().resolve()
        if not hessian_path.is_file():
            raise FileNotFoundError(f"Final QM Hessian not found: {hessian_path}")

        perception = self.state.menus["perception"]
        xyzin = next(
            (
                Path(str(item.get("path", ""))).expanduser().resolve()
                for item in reversed(perception.outputs)
                if item.get("role") == "system_geometry"
                and Path(str(item.get("path", ""))).expanduser().is_file()
            ),
            None,
        )
        if xyzin is None:
            raise FileNotFoundError("The ORACLE/SMITH geometry is unavailable for SONIC analysis")

        request = (
            json.loads(Path(entry.request_path).read_text(encoding="utf-8"))
            if entry.request_path and Path(entry.request_path).is_file()
            else {}
        )
        options = dict(request.get("options", {}))
        engine = str(options.get("qm_program", options.get("program", ""))).strip().casefold()
        if engine in {"gdv", "g16"}:
            engine = "gaussian"
        elif engine in {"mrcc", "et"}:
            engine = "xyzin"

        import shutil
        import numpy as np
        from matrix_gf import (
            cartesian_normal_modes_from_hessian,
            run_xyzin_gf_report_from_hessian_input,
            validate_hessian_ped_invariants,
        )
        from matrix_qm import (
            cartesian_hessian_section_from_hessian_input,
            hessian_input_from_engine,
            write_cartesian_hessian_section,
        )

        companion = hessian_path.parent
        hessian_input = hessian_input_from_engine(
            engine,
            hessian_path,
            geometry=companion / "xtb.xyz" if engine == "xtb" else None,
            spectrum=companion / "vibspectrum" if engine == "xtb" else None,
            output=companion / "xtb.out" if engine == "xtb" else None,
        )
        report = run_xyzin_gf_report_from_hessian_input(
            hessian_input,
            hessian_path,
            xyzin,
            hessian_source=f"{engine} Hessian from KEYMAKER Exploitation",
        )
        modes = cartesian_normal_modes_from_hessian(
            hessian_input.cartesian_hessian,
            hessian_input.masses_amu,
            hessian_input.cartesian_coordinates_bohr,
            source=hessian_input.source,
        )

        attempt = Path(entry.request_path).parent
        viewer_xyzin = attempt / "hessian-normal-modes.xyzin"
        shutil.copy2(xyzin, viewer_xyzin)
        write_cartesian_hessian_section(
            viewer_xyzin,
            cartesian_hessian_section_from_hessian_input(hessian_input),
        )
        self.state.presentation["normal_mode_viewer_xyzin"] = str(viewer_xyzin)
        self._write()

        result = report.result
        invariant_report = validate_hessian_ped_invariants(
            hessian_input.cartesian_hessian,
            hessian_input.masses_amu,
            hessian_input.cartesian_coordinates_bohr,
            result,
            reported_cartesian_frequencies_cm=np.asarray(modes.frequencies_cm, dtype=float),
        )
        labels = (
            tuple(name or label for name, label in zip(result.gic_names, result.gic_labels))
            if len(result.gic_names) == len(result.gic_labels)
            else tuple(result.gic_labels)
        )
        analysis = {
            "schema": "matrix.keymaker.hessian_analysis.v1",
            "cartesian": {
                "matrix": np.asarray(hessian_input.cartesian_hessian, dtype=float).tolist(),
                "dimension": int(hessian_input.cartesian_hessian.shape[0]),
            },
            "sonic": {
                "matrix": np.asarray(result.force_constants, dtype=float).tolist(),
                "labels": list(labels),
                "dimension": int(result.force_constants.shape[0]),
            },
            "frequencies_cm": np.asarray(result.frequencies_cm, dtype=float).tolist(),
            "cartesian_mode_frequencies_cm": np.asarray(modes.frequencies_cm, dtype=float).tolist(),
            "ped": {
                "labels": list(labels),
                "values": np.asarray(result.ped.values, dtype=float).tolist(),
            },
            "viewer_xyzin": str(viewer_xyzin),
            "source": str(hessian_path),
            "invariants": asdict(invariant_report),
        }
        snapshot = self.snapshot()
        snapshot["hessian_analysis"] = analysis
        self.state.presentation["hessian_analysis"] = analysis
        self._write()
        return snapshot

    def write_properties_manifest(self) -> dict[str, Any]:
        target = self.root / "keymaker-pipeline" / FINAL_MENU / "final-manifest.json"
        warnings = [
            entry.message
            for entry in self.state.menus.values()
            if entry.status in {"blocked", "failed"} and entry.message
        ]
        write_final_manifest(
            target,
            registry=self.registry.snapshot(),
            menus={name: asdict(value) for name, value in self.state.menus.items()},
            warnings=warnings,
            uncertainties=[
                {
                    "artifact_id": item.get("artifact_id"),
                    "uncertainty": item.get("uncertainty"),
                }
                for item in self.registry.snapshot()["artifacts"]
                if item.get("uncertainty") is not None
            ],
            fallbacks=[
                {
                    "artifact_id": item.get("artifact_id"),
                    "fallback": item.get("fallback"),
                }
                for item in self.registry.snapshot()["artifacts"]
                if item.get("fallback")
            ],
            exclusions=[
                dict(item)
                for item in self.state.seed_funnel.get("records", [])
                if item.get("decision") == "excluded"
            ],
            decisions=self.decision_ledger.records(),
            decision_integrity=self.decision_ledger.verify(),
            scientific_validation=aggregate_keymaker_scientific_validation(
                self.registry.snapshot(),
                self.state.presentation,
            ),
            opt_hessian_runs=[
                json.loads(Path(str(item["path"])).read_text(encoding="utf-8"))
                for item in self.registry.snapshot()["artifacts"]
                if item.get("role") == "opt_hessian_manifest"
                and Path(str(item.get("path", ""))).is_file()
            ],
        )
        properties = self.state.menus[FINAL_MENU]
        manifest = self.registry.register(
            {
                "role": "final_manifest",
                "path": str(target),
                "schema": "matrix.keymaker.final_manifest.v1",
            },
            producer="KEYMAKER",
        )
        properties.outputs = [
            item for item in properties.outputs if item.get("role") != "final_manifest"
        ] + [manifest]
        self._write()
        return self.snapshot()

    def write_session_results_report(self) -> dict[str, Any]:
        """Generate the user-requested concise visual report in LaTeX and PDF."""

        pending = self.checkpoints.pending_for("report")
        if pending:
            raise ValueError(
                "il report richiede prima la risoluzione dei checkpoint: "
                + ", ".join(item["checkpoint_type"] for item in pending)
            )
        final = self.checkpoints.ensure(
            checkpoint_type="final_results_approval",
            menu=FINAL_MENU,
            prompt="Approvare i risultati principali da includere nel report",
            blocks=("report",),
        )
        if final["status"] == "pending":
            raise ValueError(f"approvazione finale richiesta: checkpoint {final['checkpoint_id']}")
        quality = self.run_visual_quality()["presentation"]["visual_quality"]
        if not quality["valid"]:
            raise ValueError(f"qualità visuale non valida: {quality['error_count']} errori")
        self.write_properties_manifest()
        report_dir = self.root / "keymaker-pipeline" / "session-report"
        paths = write_session_report(
            report_dir,
            registry=self.registry.snapshot(),
            menus={name: asdict(value) for name, value in self.state.menus.items()},
            species=self.state.species,
        )
        properties = self.state.menus[FINAL_MENU]
        report_records = [
            self.registry.register(
                {
                    "role": f"session_report_{kind}",
                    "path": str(path),
                    "format": kind,
                },
                producer="KEYMAKER",
            )
            for kind, path in paths.items()
        ]
        properties.outputs = [
            item
            for item in properties.outputs
            if not str(item.get("role", "")).startswith("session_report_")
        ] + report_records
        properties.message = f"Report della sessione disponibile in LaTeX e PDF: {paths['pdf']}"
        self._write()
        return self.snapshot()

    def write_molecule_scientific_report(
        self,
        molecule_id: str,
        records: Sequence[Mapping[str, Any]],
        *,
        artifacts: Sequence[Mapping[str, Any]] = (),
        protocol_stages: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Persist the canonical per-molecule exploitation report and register it."""

        report = build_molecule_scientific_report(
            molecule_id=molecule_id,
            records=records,
            artifacts=artifacts,
            protocol_stages=protocol_stages or FROZEN_KEYMAKER_STAGES,
        )
        target = self.root / "keymaker-pipeline" / "exploitation" / "scientific-report.json"
        write_molecule_scientific_report(target, report)
        entry = self.state.menus["exploitation"]
        entry.outputs = [
            item for item in entry.outputs if item.get("role") != "molecule_scientific_report"
        ]
        entry.outputs.append(
            {"role": "molecule_scientific_report", "path": str(target), "schema": report["schema"]}
        )
        self.state.presentation["molecule_scientific_report"] = report
        self._write()
        return self.snapshot()

    def run_visual_quality(self) -> dict[str, Any]:
        report = visual_quality_report(self.registry.snapshot()["artifacts"])
        target = self.root / "keymaker-pipeline" / FINAL_MENU / "visual-quality.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(target, report, ensure_ascii=False)
        record = self.registry.register(
            {"role": "visual_quality_report", "path": str(target)},
            producer="KEYMAKER",
        )
        self.state.presentation["visual_quality"] = report
        properties = self.state.menus[FINAL_MENU]
        properties.outputs = [
            item for item in properties.outputs if item.get("role") != "visual_quality_report"
        ] + [record]
        self._write()
        return self.snapshot()

    def compare_with_session(self, other_root: Path | str) -> dict[str, Any]:
        target = (
            self.root
            / "keymaker-pipeline"
            / "comparisons"
            / f"comparison-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        )
        comparison = compare_keymaker_sessions(self.root, other_root, output=target)
        record = self.registry.register(
            {
                "role": "session_comparison",
                "path": str(target),
                "summary": comparison["summary"],
            },
            producer="KEYMAKER",
        )
        self.state.presentation["session_comparison"] = {
            "path": str(target),
            "summary": comparison["summary"],
            "visual_pairs": comparison["visual_pairs"],
        }
        self.state.menus[FINAL_MENU].outputs.append(record)
        self._write()
        return self.snapshot()

    def export_session(self, target: Path | str = "") -> dict[str, Any]:
        destination = (
            Path(target).expanduser().resolve()
            if str(target).strip()
            else self.root / "keymaker-session.zip"
        )
        archive = export_session_archive(self.root, destination)
        record = self.registry.register(
            {"role": "session_archive", "path": str(archive)},
            producer="KEYMAKER",
        )
        self.state.menus[FINAL_MENU].outputs.append(record)
        self.state.menus[FINAL_MENU].message = f"Sessione esportata: {archive}"
        self._write()
        return self.snapshot()

    def import_session(
        self,
        archive_path: Path | str,
        destination: Path | str,
    ) -> dict[str, Any]:
        result = import_session_archive(archive_path, destination)
        self.state.presentation["last_session_import"] = result
        self._write()
        return self.snapshot()

    def promote_morpheus_to_wmsrot(self, artifact_id: str) -> dict[str, Any]:
        """Promote one validated MORPHEUS geometry without copying scientific data."""

        artifact = next(
            (
                dict(item)
                for item in self.registry.snapshot()["artifacts"]
                if item.get("artifact_id") == artifact_id
            ),
            None,
        )
        if artifact is None:
            raise ValueError("unknown MORPHEUS artifact")
        if artifact.get("role") not in {
            "semiexperimental_geometry",
            "morpheus_equilibrium_geometry",
            "validated_minimum",
        }:
            raise ValueError("selected artifact is not a MORPHEUS equilibrium geometry")
        promoted = {
            **artifact,
            "role": "semiexperimental_geometry",
            "handoff_from": "MORPHEUS",
            "handoff_to": "MATRIX ROVIB · WMS-Rot",
        }
        entry = self.state.menus[FINAL_MENU]
        entry.inputs = [
            item for item in entry.inputs if item.get("role") != "semiexperimental_geometry"
        ] + [promoted]
        self.state.presentation["morpheus_wmsrot_handoff"] = {
            "status": "accepted",
            "artifact_id": artifact_id,
            "path": artifact.get("path", ""),
        }
        self.decision_ledger.append(
            decision_type="morpheus_wmsrot_handoff",
            selection={"artifact_id": artifact_id},
            rationale="validated MORPHEUS geometry promoted to WMS-Rot",
        )
        self._write()
        return self.snapshot()

    def inspect_cache_impact(
        self,
        *,
        changed_artifact_ids: Sequence[str] = (),
        changed_option_keys: Sequence[str] = (),
        apply: bool = False,
    ) -> dict[str, Any]:
        payload = self._read_cache()
        impact = cache_impact(
            payload.get("entries", {}),
            changed_artifact_ids=changed_artifact_ids,
            changed_option_keys=changed_option_keys,
        )
        if apply:
            invalidated = {str(item["fingerprint"]) for item in impact["invalidated"]}
            payload["entries"] = {
                key: value
                for key, value in payload.get("entries", {}).items()
                if key not in invalidated
            }
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            impact["applied"] = True
            self.decision_ledger.append(
                decision_type="selective_cache_invalidation",
                selection={
                    "fingerprints": sorted(invalidated),
                    "changed_artifact_ids": list(changed_artifact_ids),
                    "changed_option_keys": list(changed_option_keys),
                },
                rationale="user-confirmed dependency impact",
            )
        else:
            impact["applied"] = False
        self.state.presentation["cache_impact"] = impact
        self._write()
        return self.snapshot()

    def prepare_properties_batch(
        self,
        branches: Sequence[str],
        *,
        shared_options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Prepare one deduplicated Prediction/Assignment batch for its tools."""

        selected = list(dict.fromkeys(str(value).strip() for value in branches if value))
        unknown = [value for value in selected if value not in PROPERTY_BRANCH_FORMS]
        if not selected or unknown:
            raise ValueError(
                "Prediction/Assignment batch requires supported branches"
                + (f": {', '.join(unknown)}" if unknown else "")
            )
        gate = self._readiness(FINAL_MENU)
        if not gate["ready"]:
            raise ValueError("Prediction/Assignment prerequisites are not available")
        options = dict(shared_options or {})
        validations = {
            branch: validate_property_branch(branch, artifacts=gate["available"], options=options)
            for branch in selected
        }
        invalid = [branch for branch, report in validations.items() if not report["valid"]]
        if invalid:
            raise ValueError(f"Prediction/Assignment branches are not ready: {', '.join(invalid)}")
        batch_dir = (
            self.root
            / "keymaker-pipeline"
            / FINAL_MENU
            / f"batch-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
        )
        batch_dir.mkdir(parents=True, exist_ok=False)
        request = {
            "schema": "matrix.keymaker.properties_batch.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "branches": selected,
            "shared_inputs": gate["available"],
            "shared_options": options,
            "children": [
                {
                    "branch": branch,
                    "owner": self._owner(FINAL_MENU, {"branch": branch}),
                    "action": self._workflow_action(FINAL_MENU, {"branch": branch}),
                    "validation": validations[branch],
                }
                for branch in selected
            ],
            "shared_artifact_roles": sorted(
                {str(item.get("role", "")) for item in gate["available"]}
            ),
            "execution_policy": {
                "background_required": True,
                "scheduler_managed": True,
                "reuse_shared_artifacts": True,
            },
        }
        request["resource_estimate"] = estimate_resources(
            "properties_batch",
            input_count=len(selected),
            options=options,
        )
        path = batch_dir / "request.json"
        path.write_text(
            json.dumps(request, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        batch = self.batch_executor.register(path)
        self.state.presentation["properties_batch"] = {
            "status": "prepared",
            "request_path": str(path),
            "batch_id": batch["batch_id"],
            "branches": selected,
            "shared_roles": request["shared_artifact_roles"],
        }
        self.decision_ledger.append(
            decision_type="properties_batch",
            selection={"branches": selected},
            rationale="shared Prediction/Assignment batch prepared",
        )
        self._write()
        return self.snapshot()

    def launch_properties_batch(
        self,
        batch_id: str,
        *,
        commands: Mapping[str, Sequence[str]] | None = None,
        max_parallel: int = 2,
    ) -> dict[str, Any]:
        self.batch_executor.launch(
            batch_id,
            commands=commands,
            max_parallel=max_parallel,
        )
        self.state.presentation["properties_batch"]["status"] = "running"
        self._write()
        return self.snapshot()

    def control_properties_batch_child(
        self, batch_id: str, branch: str, action: str
    ) -> dict[str, Any]:
        self.batch_executor.control(batch_id, branch, action)
        return self.snapshot()

    def fork_session(
        self,
        destination: Path | str,
        *,
        checkpoint_id: str = "",
        label: str = "",
    ) -> dict[str, Any]:
        result = self.forks.fork(
            destination,
            checkpoint_id=checkpoint_id,
            label=label,
        )
        self.archive_index.add(
            result["destination_root"],
            label=label or Path(result["destination_root"]).name,
            metadata={"status": "fork", "properties": ["KEYMAKER session"]},
        )
        self.state.presentation["last_session_fork"] = result
        self.decision_ledger.append(
            decision_type="session_fork",
            selection=result,
            rationale="session fork created from explicit checkpoint",
        )
        self._write()
        return self.snapshot()

    def undo_decision(self, decision_id: str = "") -> dict[str, Any]:
        result = self.undo_manager.undo(decision_id)
        self._apply_decision_overlay(result["target"], enabled=False)
        self.state.presentation["decision_undo"] = {
            "last_action": "undo",
            "decision_id": result["target"]["decision_id"],
        }
        self._write()
        return self.snapshot()

    def redo_decision(self) -> dict[str, Any]:
        result = self.undo_manager.redo()
        self._apply_decision_overlay(result["target"], enabled=True)
        self.state.presentation["decision_undo"] = {
            "last_action": "redo",
            "decision_id": result["target"]["decision_id"],
        }
        self._write()
        return self.snapshot()

    def migrate_session_state(self) -> dict[str, Any]:
        result = self.migrator.migrate()
        self.state.presentation["last_migration"] = result
        self._write()
        return self.snapshot()

    def inspect_storage(self, quota_gb: float = 20.0) -> dict[str, Any]:
        report = self.storage.report(quota_gb)
        self.state.presentation["storage_report"] = report
        self._write()
        return self.snapshot()

    def cleanup_storage(self, confirmation_token: str, quota_gb: float = 20.0) -> dict[str, Any]:
        report = self.storage.cleanup(confirmation_token, quota_gb)
        self.state.presentation["storage_report"] = report
        self.decision_ledger.append(
            decision_type="storage_cleanup",
            selection={"moved": report["moved"], "trash": report["trash"]},
            rationale="confirmed recoverable cleanup of regenerable files",
        )
        self._write()
        return self.snapshot()

    def refresh_remote_nodes(self) -> dict[str, Any]:
        self.remote_nodes.refresh()
        self.scheduler.snapshot()
        return self.snapshot()

    @staticmethod
    def _execution_requirements(payload: Mapping[str, Any]) -> dict[str, list[str]]:
        options = dict(payload.get("options", {}))

        def values(item: object) -> tuple[object, ...]:
            if isinstance(item, str):
                return (item,)
            return tuple(item) if isinstance(item, Sequence) else ()

        owner = (
            " "
            + "".join(
                character if character.isalnum() else " "
                for character in str(payload.get("owner", "")).upper()
            )
            + " "
        )
        inferred_packages = []
        for contract in PACKAGE_CAPABILITIES:
            token = (
                " " + " ".join(contract.package.removeprefix("matrix-").upper().split("-")) + " "
            )
            if token in owner:
                inferred_packages.append(contract.package)
        packages = values(options.get("required_packages", inferred_packages))
        capabilities = values(options.get("required_capabilities", ()))
        programs = list(values(options.get("required_programs", ())))
        qm_program = (
            str(options.get("qm_program", options.get("program", ""))).strip()
            if str(payload.get("menu", "")).strip().casefold() == "exploitation"
            else ""
        )
        if qm_program:
            programs.append(qm_program)
        if bool(options.get("generate_normal_modes_first", False)):
            reference_program = str(options.get("normal_mode_reference_program", "")).strip()
            if reference_program:
                programs.append(reference_program)
        native_backends = values(options.get("required_native_backends", ()))
        systems = values(options.get("required_systems", ()))
        architectures = values(options.get("required_architectures", ()))
        return {
            "packages": sorted({str(value) for value in packages if str(value)}),
            "capabilities": sorted(
                {str(value).strip().upper() for value in capabilities if str(value)}
            ),
            "programs": sorted({str(value).strip().casefold() for value in programs if str(value)}),
            "native_backends": sorted(
                {str(value).strip() for value in native_backends if str(value)}
            ),
            "systems": sorted({str(value) for value in systems if str(value)}),
            "architectures": sorted({str(value) for value in architectures if str(value)}),
        }

    def sign_session_artifact(self, path: Path | str) -> dict[str, Any]:
        result = self.signer.sign(path)
        self.state.presentation["last_signature"] = result
        self._write()
        return self.snapshot()

    def verify_session_signature(
        self, path: Path | str, signature_path: Path | str = ""
    ) -> dict[str, Any]:
        result = self.signer.verify(path, signature_path)
        self.state.presentation["last_signature_verification"] = result
        self._write()
        return self.snapshot()

    def add_session_to_archive(
        self,
        session_root: Path | str,
        *,
        label: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.archive_index.add(
            session_root,
            label=label,
            metadata=metadata,
        )
        return self.snapshot()

    def search_session_archive(self, query: str = "") -> dict[str, Any]:
        self.state.presentation["archive_search"] = self.archive_index.search(query)
        self._write()
        return self.snapshot()

    def run_global_preflight(self, quota_gb: float = 20.0) -> dict[str, Any]:
        report = self.global_preflight.run(
            menus={name: asdict(value) for name, value in self.state.menus.items()},
            registry_validation=self.registry.validate(),
            decision_integrity=self.decision_ledger.verify(),
            scheduler=self.scheduler.snapshot(),
            storage=self.storage.report(quota_gb),
        )
        self.state.presentation["global_preflight"] = report
        self._write()
        return self.snapshot()

    def audit_automatic_recovery(self, *, reconcile: bool = True) -> dict[str, Any]:
        report = self.recovery.audit()
        if reconcile:
            for item in report["jobs"]:
                menu = str(item.get("menu", ""))
                if (
                    item.get("recommended_action") == "reconcile"
                    and menu in MENU_ORDER
                    and self.state.menus[menu].result_path
                    and Path(self.state.menus[menu].result_path).is_file()
                ):
                    self.refresh_menu_result(menu)
        self.state.presentation["automatic_recovery"] = report
        self._write()
        return self.snapshot()

    def apply_recovery_action(self, menu: str, action: str) -> dict[str, Any]:
        normalized = self._menu(menu)
        operation = str(action).strip().casefold()
        if operation == "reconcile":
            return self.refresh_menu_result(normalized)
        if operation == "restart":
            return self.control_menu_job(normalized, action="restart")
        raise ValueError("recovery action must be reconcile or restart")

    def estimate_adaptive_runtime(
        self,
        *,
        action: str,
        target: str = "local",
        system_size: int = 1,
        fallback_seconds: float = 60.0,
    ) -> dict[str, Any]:
        result = self.runtime_estimator.estimate(
            action=action,
            target=target,
            system_size=system_size,
            fallback_seconds=fallback_seconds,
        )
        self.state.presentation["adaptive_runtime_estimate"] = result
        self._write()
        return self.snapshot()

    def compare_session_variants(self, other_root: Path | str) -> dict[str, Any]:
        result = self.variant_comparator.compare(self.root, other_root)
        self.state.presentation["variant_comparison"] = result
        self._write()
        return self.snapshot()

    def validate_session_units(
        self,
        expected_dimensions: Mapping[str, str] | None = None,
        expected_conventions: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        result = validate_unit_handoff(
            self.registry.snapshot()["artifacts"],
            expected_dimensions=expected_dimensions,
            expected_conventions=expected_conventions,
        )
        self.state.presentation["unit_coherence"] = result
        self._write()
        return self.snapshot()

    def inspect_credentials(self) -> dict[str, Any]:
        self.state.presentation["credential_diagnostics"] = self.credential_diagnostics.inspect()
        self._write()
        return self.snapshot()

    def build_reproducibility_package(self, target: Path | str = "") -> dict[str, Any]:
        result = self.reproducibility.build(target)
        self.state.presentation["reproducibility_package"] = result
        self._write()
        return self.snapshot()

    def validate_differential_results(
        self,
        baseline: Path | str,
        candidate: Path | str,
        *,
        absolute_tolerance: float = 1.0e-8,
        relative_tolerance: float = 1.0e-6,
    ) -> dict[str, Any]:
        result = self.differential_validator.validate(
            baseline,
            candidate,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
        )
        self.state.presentation["differential_validation"] = result
        self._write()
        return self.snapshot()

    def set_experience_mode(self, mode: str) -> dict[str, Any]:
        normalized = str(mode).strip().casefold()
        if normalized not in {"operator", "expert"}:
            raise ValueError("experience mode must be operator or expert")
        self.state.presentation["experience_mode"] = normalized
        self.decision_ledger.append(
            decision_type="experience_mode",
            selection=normalized,
            rationale="KEYMAKER interface density selected by the user",
        )
        self._write()
        return self.snapshot()

    def launch_remote_transfer(
        self,
        *,
        host: str,
        remote_path: str,
        destination: Path | str,
        expected_sha256: str,
    ) -> dict[str, Any]:
        result = self.remote_transfers.launch(
            host=host,
            remote_path=remote_path,
            destination=destination,
            expected_sha256=expected_sha256,
        )
        self.state.presentation["last_remote_transfer"] = result
        self._write()
        return self.snapshot()

    def resume_remote_transfer(self, transfer_id: str) -> dict[str, Any]:
        result = self.remote_transfers.resume(transfer_id)
        self.state.presentation["last_remote_transfer"] = result
        self._write()
        return self.snapshot()

    def save_operational_preset(
        self, name: str, *, branch: str, options: Mapping[str, Any]
    ) -> dict[str, Any]:
        self.presets.save(name, branch=branch, options=options)
        return self.snapshot()

    def delete_operational_preset(self, name: str) -> dict[str, Any]:
        self.presets.delete(name)
        return self.snapshot()

    def _apply_decision_overlay(self, decision: Mapping[str, Any], *, enabled: bool) -> None:
        decision_type = str(decision.get("decision_type", ""))
        selection = decision.get("selection", {})
        context = dict(decision.get("context", {}))
        checkpoint_id = str(context.get("checkpoint_id", ""))
        if checkpoint_id:
            if enabled:
                self.checkpoints.reapply(
                    checkpoint_id,
                    selection=selection,
                    rationale=str(decision.get("rationale", "")),
                    actor=str(decision.get("actor", "user")),
                )
            else:
                self.checkpoints.reopen(checkpoint_id)
        if decision_type == "morpheus_wmsrot_handoff":
            artifact_id = str(dict(selection).get("artifact_id", ""))
            entry = self.state.menus[FINAL_MENU]
            if enabled:
                artifact = next(
                    (
                        dict(item)
                        for item in self.registry.snapshot()["artifacts"]
                        if item.get("artifact_id") == artifact_id
                    ),
                    None,
                )
                if artifact:
                    entry.inputs = [
                        item
                        for item in entry.inputs
                        if item.get("role") != "semiexperimental_geometry"
                    ] + [{**artifact, "role": "semiexperimental_geometry"}]
            else:
                entry.inputs = [
                    item
                    for item in entry.inputs
                    if not (
                        item.get("role") == "semiexperimental_geometry"
                        and item.get("artifact_id") == artifact_id
                    )
                ]
                self.state.presentation.pop("morpheus_wmsrot_handoff", None)

    def configure_seed_funnel(
        self,
        seeds: list[Mapping[str, Any]],
        *,
        energy_window_kcal_mol: float = 5.0,
        equivalence_rmsd_angstrom: float = 0.10,
        imaginary_frequency_cutoff_cm1: float = -10.0,
    ) -> dict[str, Any]:
        """Persist the seed-reduction policy and one auditable record per seed."""

        if not seeds:
            raise ValueError("the exploitation funnel requires at least one seed")
        window = float(energy_window_kcal_mol)
        rmsd = float(equivalence_rmsd_angstrom)
        cutoff = float(imaginary_frequency_cutoff_cm1)
        if window < 0 or rmsd <= 0 or cutoff > 0:
            raise ValueError("invalid exploitation funnel threshold")
        records = []
        identifiers: set[str] = set()
        for index, raw in enumerate(seeds, start=1):
            item = dict(raw)
            identifier = str(item.get("id", "")).strip() or f"seed-{index:04d}"
            if identifier in identifiers:
                raise ValueError(f"duplicate seed identifier: {identifier}")
            identifiers.add(identifier)
            records.append(
                {
                    **item,
                    "id": identifier,
                    "stage": "initial",
                    "decision": "retained",
                    "reason": "",
                }
            )
        self.state.seed_funnel = {
            "schema": "matrix.keymaker.exploitation_funnel.v1",
            "thresholds": {
                "energy_window_kcal_mol": window,
                "equivalence_rmsd_angstrom": rmsd,
                "imaginary_frequency_cutoff_cm1": cutoff,
            },
            "stages": [
                "initial",
                "energy_screened",
                "l0_optimized",
                "harmonic_minimum",
                "unique_minimum",
                "promoted_l1",
                "refined_pl1",
            ],
            "records": records,
            "counts": self._funnel_counts(records),
        }
        self.decision_ledger.append(
            decision_type="seed_funnel_policy",
            selection=dict(self.state.seed_funnel["thresholds"]),
            rationale="soglie operative confermate",
        )
        self._write()
        return self.snapshot()

    def update_seed_funnel(
        self,
        stage: str,
        decisions: list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        funnel = self.state.seed_funnel
        stages = list(funnel.get("stages", []))
        normalized = str(stage).strip()
        if normalized not in stages[1:]:
            raise ValueError(f"unknown exploitation funnel stage: {stage}")
        records = list(funnel.get("records", []))
        by_id = {str(item["id"]): item for item in records}
        for raw in decisions:
            identifier = str(raw.get("id", "")).strip()
            if identifier not in by_id:
                raise ValueError(f"unknown exploitation seed: {identifier}")
            decision = str(raw.get("decision", "")).strip()
            if decision not in {"retained", "excluded"}:
                raise ValueError("seed decision must be retained or excluded")
            reason = str(raw.get("reason", "")).strip()
            if decision == "excluded" and not reason:
                raise ValueError("excluded seeds require an explicit reason")
            by_id[identifier].update(
                {
                    "stage": normalized,
                    "decision": decision,
                    "reason": reason,
                    **{
                        key: value
                        for key, value in dict(raw).items()
                        if key not in {"id", "stage", "decision", "reason"}
                    },
                }
            )
        funnel["records"] = records
        funnel["counts"] = self._funnel_counts(records)
        self.decision_ledger.append(
            decision_type="seed_funnel_decision",
            selection={
                "stage": normalized,
                "decisions": [dict(value) for value in decisions],
            },
            rationale="riduzione dei seed confermata",
        )
        self._write()
        return self.snapshot()

    def _validate_species(
        self,
        species: list[Mapping[str, Any]],
        molecule_count: int,
    ) -> list[dict[str, Any]]:
        if not species:
            return [
                {
                    "label": "system",
                    "count": molecule_count,
                    "charge": 0,
                    "multiplicity": 1,
                    "source_type": "SYSTEM_INPUT",
                    "source": "",
                }
            ]
        normalized = []
        for index, raw in enumerate(species, start=1):
            item = dict(raw)
            label = str(item.get("label", "")).strip()
            count = int(item.get("count", 0))
            multiplicity = int(item.get("multiplicity", 0))
            if not label or count < 1 or multiplicity < 1:
                raise ValueError(f"species {index} requires label, positive count and multiplicity")
            normalized.append(
                {
                    "label": label,
                    "count": count,
                    "charge": int(item.get("charge", 0)),
                    "multiplicity": multiplicity,
                    "source_type": str(item.get("source_type", "DECLARED")).upper(),
                    "source": str(item.get("source", "")).strip(),
                }
            )
        if sum(item["count"] for item in normalized) != molecule_count:
            raise ValueError("sum of species counts must equal molecule_count")
        return normalized

    def _readiness(self, menu: str) -> dict[str, Any]:
        requirements = {
            "input": ("system_geometry",),
            "perception": ("system_geometry",),
            "exploration": ("definitive_geometry|system_geometry",),
            "exploitation": ("medoid_seeds|system_geometry|seed_geometry",),
            FINAL_MENU: ("RRHO_results|final_hessian|validated_minimum|system_geometry",),
        }[menu]
        available = []
        for name in MENU_ORDER:
            entry = self.state.menus[name]
            if name != menu or menu in {"input", "perception"}:
                available.extend([dict(value) for value in entry.outputs])
            available.extend([dict(value) for value in entry.inputs])
        roles = {str(item.get("role", "")) for item in available}
        missing = []
        for requirement in requirements:
            alternatives = requirement.split("|")
            if not any(role in roles for role in alternatives):
                missing.append(requirement)
        if menu == "input" and self.state.species:
            declared = sum(int(item.get("count", 0)) for item in self.state.species)
            geometry = next(
                (item for item in available if item.get("role") == "system_geometry"),
                {},
            )
            if declared != int(geometry.get("molecule_count", 0)):
                missing.append("consistent molecular partition")
        if menu == "exploration":
            roles = {str(item.get("role", "")) for item in available}
            classification = self.state.presentation.get("sonic_classification", {})
            if "sonic_coordinates" in roles and classification.get("status") != "confirmed":
                missing.append("confirmed soft/hard SONIC classification")
        pending = self.checkpoints.pending_for(menu)
        missing.extend(f"decision checkpoint: {item['checkpoint_type']}" for item in pending)
        return {
            "ready": not missing,
            "missing": missing,
            "available": available,
            "semantic_validation": semantic_validate_artifacts(
                available, species=self.state.species
            ),
        }

    @staticmethod
    def _cartesian_symmetry_decision_missing(
        artifacts: Sequence[Mapping[str, Any]],
    ) -> str:
        report_record = next(
            (
                item
                for item in reversed(tuple(artifacts))
                if str(item.get("role", "")) == "oracle_report"
            ),
            None,
        )
        if report_record is None:
            return "resolved ORACLE Cartesian symmetry decision"
        report_path = Path(str(report_record.get("path", ""))).expanduser().resolve()
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            projection_status = str(dict(payload.get("geometry", {})).get("projection_status", ""))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return "readable ORACLE Cartesian symmetry report"
        if projection_status == "AWAITING_USER_CONFIRMATION":
            return "resolved ORACLE Cartesian symmetry decision"
        return ""

    def _register_existing_records(
        self,
        records: list[Mapping[str, Any]],
        *,
        producer: str,
    ) -> list[dict[str, Any]]:
        registered = []
        for raw in records:
            item = dict(raw)
            path = Path(str(item.get("path", ""))).expanduser()
            if path.is_file():
                dependencies = [str(value) for value in item.get("dependencies", []) if value]
                item = self.registry.register(
                    item,
                    producer=producer,
                    tool_version=str(item.get("tool_version", "")),
                    dependencies=dependencies,
                )
            registered.append(item)
        return registered

    def _operations_snapshot(self) -> dict[str, Any]:
        jobs = {}
        dags = {}
        dry_runs = {}
        compatibility_handshakes = {}
        for menu in MENU_ORDER[1:]:
            entry = self.state.menus[menu]
            if not entry.request_path:
                continue
            run_dir = Path(entry.request_path).parent
            job_path = run_dir / "background-job.json"
            if job_path.is_file():
                jobs[menu] = read_background_job(job_path)
            request = json.loads(Path(entry.request_path).read_text(encoding="utf-8"))
            dag = dict(request.get("dag", {}))
            if menu in jobs:
                dag = self._dag_progress(dag, jobs[menu])
            dags[menu] = dag
            dry_runs[menu] = request.get("dry_run", {})
            compatibility_handshakes[menu] = request.get("compatibility_handshake", {})
        promoted = self.scheduler.synchronize(jobs)
        for scheduled in promoted:
            menu = str(scheduled["menu"])
            job = self._authorize_or_stage_scheduled(
                scheduled,
                approved_plan_sha256="",
            )
            if job is None:
                self.state.menus[menu].status = "awaiting_authorization"
                self.state.menus[menu].message = (
                    f"Risorse disponibili su {scheduled['target']}; "
                    "autorizzare il piano esatto prima del lancio"
                )
            else:
                jobs[menu] = job
                self.state.menus[menu].status = "running"
                self.state.menus[
                    menu
                ].message = f"Job {job['job_id']} avviato dallo scheduler su {scheduled['target']}"
        for menu, job in jobs.items():
            if job.get("status") in {
                "complete",
                "failed",
                "cancelled",
                "interrupted",
            }:
                self.notifications.emit(
                    kind="job_terminal",
                    title=f"{menu.title()}: {job['status']}",
                    message=str(job.get("progress_detail", "")),
                    target_menu=menu,
                    severity="error" if job["status"] == "failed" else "info",
                    dedup_key=f"job:{job.get('job_id')}:{job['status']}",
                )
        for checkpoint in self.checkpoints.snapshot()["checkpoints"]:
            if checkpoint["status"] == "pending":
                self.notifications.emit(
                    kind="decision_required",
                    title="Scelta richiesta",
                    message=str(checkpoint["prompt"]),
                    target_menu=str(checkpoint["menu"]),
                    severity="attention",
                    dedup_key=f"checkpoint:{checkpoint['checkpoint_id']}",
                )
        registry = self.registry.snapshot()
        self.runtime_estimator.observe(list(jobs.values()))
        menu_payload = {name: asdict(value) for name, value in self.state.menus.items()}
        diagnostics = {}
        for menu, job in jobs.items():
            log_path = Path(str(job.get("log_path", "")))
            log_text = (
                log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            )
            diagnostics[menu] = diagnose_job(job, log_text=log_text)
        resource_estimates = {}
        qm_statuses = {}
        qm_logs = {}
        qm_telemetry = {}
        for menu, job in jobs.items():
            if menu == "exploitation":
                qm_statuses[menu] = build_qm_status_snapshot(job)
                qm_logs[menu] = read_job_log_tail(job.get("log_path", ""))
                qm_telemetry[menu] = read_qm_telemetry_tail(
                    job.get("telemetry_path", "")
                    or Path(str(job.get("log_path", ""))).parent / "matrix_qm_telemetry.jsonl"
                )
        for menu in MENU_ORDER[1:]:
            request_path = self.state.menus[menu].request_path
            if request_path and Path(request_path).is_file():
                request = json.loads(Path(request_path).read_text(encoding="utf-8"))
                resource_estimates[menu] = request.get("resource_estimate", {})
        return {
            "artifact_registry": registry,
            "artifact_validation": self.registry.validate(),
            "jobs": jobs,
            "qm_statuses": qm_statuses,
            "qm_logs": qm_logs,
            "qm_telemetry": qm_telemetry,
            "dags": dags,
            "dry_runs": dry_runs,
            "compatibility_handshakes": compatibility_handshakes,
            "cache_entries": len(self._read_cache().get("entries", {})),
            "presentation_policy": step_presentation_policy(),
            "automatic_views_available": self._automatic_views(registry),
            "checkpoints": self.checkpoints.snapshot(),
            "decision_history": self.decision_ledger.records(),
            "decision_history_integrity": self.decision_ledger.verify(),
            "scheduler": self.scheduler.snapshot(),
            "notifications": self.notifications.snapshot(),
            "property_branch_forms": PROPERTY_BRANCH_FORMS,
            "property_branch_validation": {
                branch: validate_property_branch(
                    branch, artifacts=registry["artifacts"], options={}
                )
                for branch in PROPERTY_BRANCH_FORMS
            },
            "provenance_graph": provenance_graph(registry["artifacts"]),
            "failure_diagnostics": diagnostics,
            "resource_estimates": resource_estimates,
            "storyboard": session_storyboard(menu_payload, registry["artifacts"]),
            "presets": self.presets.snapshot(),
            "graphic_accessibility": accessible_graphic_defaults(),
            "properties_batches": self.batch_executor.snapshot(),
            "decision_undo": self.undo_manager.snapshot(),
            "migration": self.migrator.inspect(),
            "storage": self.state.presentation.get("storage_report", {}),
            "remote_nodes": self.remote_nodes.snapshot(),
            "unified_viewer": unified_viewer_manifest(registry["artifacts"]),
            "session_archive": self.archive_index.snapshot(),
            "global_preflight": self.global_preflight.snapshot(),
            "automatic_recovery": self.recovery.snapshot(),
            "adaptive_runtime": self.runtime_estimator.snapshot(),
            "credential_diagnostics": self.credential_diagnostics.snapshot(),
            "remote_transfers": self.remote_transfers.snapshot(),
        }

    @staticmethod
    def _automatic_views(registry: Mapping[str, Any]) -> list[dict[str, Any]]:
        automatic_roles = {
            "system_geometry": "3D molecular system",
            "definitive_geometry": "definitive geometry",
            "sonic_coordinates": "SONIC coordinates",
            "cypher_medoids": "CYPHER medoids",
            "medoid_seeds": "CYPHER medoids",
            "final_manifest": "final auditable manifest",
            "structure_figure": "molecular structure",
            "fragment_map": "fragment map",
            "symmetry_overlay": "symmetry",
            "cm5_map": "CM5 charges",
            "mayer_map": "Mayer bond orders",
            "sonic_vector_plot": "SONIC coordinates",
            "sonic_soft_stiff_plot": "soft/hard map",
            "cluster_plot": "clusters",
            "medoid_image": "CYPHER medoid",
            "funnel_plot": "seed funnel",
            "geometry_comparison": "L0/L1/PL1",
            "spectrum_plot": "spectrum",
            "population_plot": "populations",
            "reaction_profile": "reaction profile",
            "zaff_residual_plot": "ZAFF residuals",
        }
        return [
            {
                "role": item.get("role"),
                "label": automatic_roles[item["role"]],
                "path": item.get("path"),
                "artifact_id": item.get("artifact_id"),
            }
            for item in registry.get("artifacts", [])
            if item.get("role") in automatic_roles
        ]

    @staticmethod
    def _dag_progress(dag: Mapping[str, Any], job: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(dag)
        nodes = [dict(value) for value in payload.get("nodes", [])]
        status = str(job.get("status", ""))
        active_id = str(job.get("node_id", ""))
        if status == "complete":
            for node in nodes:
                node["status"] = "complete"
                node["progress_current"] = node["progress_total"] = 1
        elif status in {"failed", "interrupted", "cancelled"}:
            target = next(
                (node for node in nodes if node["id"] == active_id),
                nodes[0] if nodes else None,
            )
            if target is not None:
                target["status"] = status
        elif nodes:
            target_index = next(
                (index for index, node in enumerate(nodes) if node["id"] == active_id),
                0,
            )
            for index, node in enumerate(nodes):
                node["status"] = (
                    "complete"
                    if index < target_index
                    else "running"
                    if index == target_index
                    else "pending"
                )
            nodes[target_index]["progress_current"] = int(job.get("progress_current", 0) or 0)
            nodes[target_index]["progress_total"] = int(job.get("progress_total", 0) or 0)
            nodes[target_index]["progress_detail"] = str(job.get("progress_detail", ""))
        payload["nodes"] = nodes
        return payload

    def _read_cache(self) -> dict[str, Any]:
        if not self.cache_path.is_file():
            self._cache_payload = {"schema": "matrix.keymaker.cache.v1", "entries": {}}
            self._cache_mtime_ns = None
            return self._cache_payload
        mtime_ns = self.cache_path.stat().st_mtime_ns
        if self._cache_payload is None or self._cache_mtime_ns != mtime_ns:
            self._cache_payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            self._cache_mtime_ns = mtime_ns
        return self._cache_payload

    def _cache_lookup(self, fingerprint: str) -> dict[str, Any]:
        item = dict(self._read_cache().get("entries", {}).get(fingerprint, {}))
        outputs = [dict(value) for value in item.get("outputs", [])]
        valid = bool(item) and all(
            Path(str(value.get("path", ""))).is_file()
            and (
                not value.get("sha256") or sha256_file(Path(str(value["path"]))) == value["sha256"]
            )
            for value in outputs
        )
        return {"hit": valid, **item} if valid else {"hit": False}

    def _cache_store(
        self,
        fingerprint: str,
        *,
        result_path: Path,
        outputs: list[Mapping[str, Any]],
        request: Mapping[str, Any] | None = None,
    ) -> None:
        if not fingerprint:
            return
        payload = self._read_cache()
        payload.setdefault("entries", {})[fingerprint] = {
            "result_path": str(result_path),
            "outputs": [dict(value) for value in outputs],
            "dependency_ids": [
                str(item.get("artifact_id", ""))
                for item in (request or {}).get("inputs", [])
                if item.get("artifact_id")
            ],
            "option_keys": sorted((request or {}).get("options", {}).keys()),
            "stored_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(self.cache_path, payload, ensure_ascii=False)
        self._cache_payload = payload
        self._cache_mtime_ns = self.cache_path.stat().st_mtime_ns

    @staticmethod
    def _owner(menu: str, options: Mapping[str, Any]) -> str:
        if menu == "perception":
            return (
                "SMITH" if str(options.get("phase", "oracle")).casefold() == "smith" else "ORACLE"
            )
        if menu == "exploration":
            return str(options.get("owner", "SENTINEL/MIFUNE + CYPHER"))
        if menu == "exploitation":
            return "LINK + CYPHER + TRINITY + ORACLE"
        branch = str(options.get("branch", ""))
        owners = {
            "rotational": "MATRIX ROVIB",
            "wms_rot": "MATRIX ROVIB · WMS-Rot",
            "morpheus": "MORPHEUS",
            "vibrational": "MATRIX ROVIB",
            "thermodynamics": "MATRIX THERMO",
            "kinetics": "LINK + MATRIX KINETICS",
            "electronic_uv_vis": "MATRIX ET",
            "zaff_force_field": "ARCHITECT",
        }
        return owners.get(branch, "MATRIX prediction/assignment")

    @staticmethod
    def _workflow_action(menu: str, options: Mapping[str, Any]) -> str:
        if menu == "perception":
            return (
                "smith.build_sonic"
                if str(options.get("phase", "oracle")).casefold() == "smith"
                else "oracle.perceive"
            )
        if menu == "exploration":
            return "sentinel_mifune.sample_then_cypher_cluster"
        if menu == "exploitation":
            return "keymaker.l0_l1_pl1_exploitation"
        branch = str(options.get("branch", "")).strip()
        actions = {
            "rotational": "rovib.ground_state_rotational_constants",
            "wms_rot": "rovib.wmsrot_simulate_and_render",
            "morpheus": "morpheus.fit_semiexperimental_geometry",
            "vibrational": "rovib.matched_ir_raman",
            "thermodynamics": "thermo.conformer_ensemble",
            "kinetics": "link.search_ts_then_kinetics.consume_handoff",
            "electronic_uv_vis": "et.excited_states_uv_vis",
            "zaff_force_field": "architect.fit_validate_zaff",
        }
        if branch not in actions:
            raise ValueError("Prediction/Assignment requires a supported branch")
        return actions[branch]

    @staticmethod
    def _properties_branch_missing(
        branch: str,
        available: Sequence[Mapping[str, Any]],
    ) -> list[str]:
        """Apply prerequisites owned by a selected Prediction/Assignment tool."""

        roles = {str(item.get("role", "")) for item in available}
        if branch == "morpheus" and not roles.intersection(
            {"isotopologue_observations", "morpheus_job", "msr_input"}
        ):
            return ["isotopologue_observations|morpheus_job|msr_input"]
        if branch == "wms_rot" and not roles.intersection(
            {
                "rotational_constants",
                "semiexperimental_geometry",
                "PL1_geometries",
                "validated_minimum",
                "system_geometry",
            }
        ):
            return [
                "rotational_constants|semiexperimental_geometry|PL1_geometries|validated_minimum|system_geometry"
            ]
        return []

    @staticmethod
    def _funnel_counts(records: list[Mapping[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {"total": len(records), "excluded": 0}
        for item in records:
            stage = str(item.get("stage", "initial"))
            if item.get("decision") == "excluded":
                counts["excluded"] += 1
            else:
                counts[stage] = counts.get(stage, 0) + 1
        return counts

    @staticmethod
    def _menu(menu: str) -> str:
        normalized = str(menu).strip().casefold()
        if normalized not in MENU_ORDER:
            raise ValueError(f"unknown KEYMAKER menu: {menu}")
        return normalized

    def _read(self) -> KeymakerPipelineState:
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if payload.get("schema") != PIPELINE_SCHEMA:
            raise ValueError("unsupported KEYMAKER five-menu pipeline schema")
        stored_menus = dict(payload.get("menus", {}))
        if FINAL_MENU not in stored_menus and LEGACY_FINAL_MENU in stored_menus:
            stored_menus[FINAL_MENU] = stored_menus[LEGACY_FINAL_MENU]
        menus = {name: MenuState(**dict(stored_menus.get(name, {}))) for name in MENU_ORDER}
        active_menu = str(payload.get("active_menu", "input"))
        if active_menu == LEGACY_FINAL_MENU:
            active_menu = FINAL_MENU
        return KeymakerPipelineState(
            active_menu=active_menu,
            menus=menus,
            species=[dict(value) for value in payload.get("species", [])],
            seed_funnel=dict(payload.get("seed_funnel", {})),
            presentation=dict(payload.get("presentation", {})),
        )

    def _write(self) -> None:
        atomic_json_write(self.state_path, self.snapshot(), ensure_ascii=False)


__all__ = [
    "KeymakerPipeline",
    "KeymakerPipelineState",
    "MENU_ORDER",
    "PIPELINE_SCHEMA",
    "keymaker_five_menu_protocol",
]
