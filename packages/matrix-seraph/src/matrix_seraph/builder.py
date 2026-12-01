"""Compatibility explicit-solvent construction and audited handoffs.

The legacy builder remains readable for existing artifacts.  New SERAPH
workflows coordinate the established MATRIX owners instead: SENTINEL owns
sampling and Pareto state, CYPHER owns ensemble reduction, ARCHITECT owns
solvent packing and cavity construction, ZAFF owns continuum potentials, and
LINK owns electronic-structure relaxation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from matrix_core import atomic_json_write
from matrix_chem import (
    build_topology_objects,
    continuous_hydrogen_bond_coordination,
    prepare_hydrogen_bond_recognition,
    read_xyz_atoms_coords,
)
from matrix_chem.topology.covalent_radii import covalent_radius
from matrix_chem.topology.elements import atomic_number
from matrix_chem.topology.elements import atomic_symbol
from matrix_chem.topology.vdw_radii import (
    descriptor_vdw_radius,
    uff_vdw_radius,
    uff_well_depth_kcal,
)
from .electronic import (
    ElectronicBackend,
    ElectronicRelaxationRequest,
)
from .kernels import carve_prebuilt_mask, score_candidates


SERAPH_REQUEST_SCHEMA = "matrix.seraph.request.v1"
SERAPH_BUILD_SCHEMA = "matrix.seraph.build.v1"
SERAPH_CHECKPOINT_SCHEMA = "matrix.seraph.checkpoint.v1"
_QUALITY_CANDIDATES = {"quick": 64, "normal": 192, "complete": 768}


def _radius(symbol: str) -> float:
    number = atomic_number(str(symbol))
    if number is None:
        raise ValueError(f"SERAPH does not recognize element {symbol!r}")
    value = descriptor_vdw_radius(number)
    if value is None:
        value = uff_vdw_radius(number)
    if value is None or float(value) <= 0.0:
        raise ValueError(f"SERAPH has no van der Waals radius for {symbol}")
    return float(value)


def _well_depth(symbol: str) -> float:
    number = atomic_number(str(symbol))
    value = None if number is None else uff_well_depth_kcal(number)
    if value is None or float(value) < 0.0:
        raise ValueError(f"SERAPH has no van der Waals well depth for {symbol}")
    return float(value)


def _rmin_half(symbol: str) -> float:
    number = atomic_number(str(symbol))
    value = None if number is None else uff_vdw_radius(number)
    if value is None or float(value) <= 0.0:
        raise ValueError(f"SERAPH has no ZAFF/UFF rmin/2 parameter for {symbol}")
    return float(value)


def _charge_width(symbol: str) -> float:
    number = atomic_number(str(symbol))
    value = None if number is None else covalent_radius(number)
    return float(value if value is not None and float(value) > 0.0 else 0.75)


def _array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != shape or np.any(~np.isfinite(result)):
        raise ValueError(f"{label} must have shape {shape} and finite values")
    return result.copy()


class _SpatialIndex:
    """Small construction-time cell list with bounded local queries."""

    def __init__(
        self,
        coordinates: np.ndarray,
        radii: np.ndarray,
        well_depths: np.ndarray,
        rmin_half: np.ndarray,
        charges: np.ndarray,
        charge_widths: np.ndarray,
        *,
        cell_size: float = 4.0,
    ) -> None:
        self.coordinates = np.asarray(coordinates, dtype=float)
        self.radii = np.asarray(radii, dtype=float)
        self.well_depths = np.asarray(well_depths, dtype=float)
        self.rmin_half = np.asarray(rmin_half, dtype=float)
        self.charges = np.asarray(charges, dtype=float)
        self.charge_widths = np.asarray(charge_widths, dtype=float)
        self.cell_size = float(cell_size)
        self.cells: dict[tuple[int, int, int], list[int]] = {}
        indices = np.floor(self.coordinates / self.cell_size).astype(int)
        for atom, cell in enumerate(indices):
            self.cells.setdefault(tuple(int(value) for value in cell), []).append(atom)

    def query(
        self, coordinates: np.ndarray, cutoff: float
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        index = self.query_indices(coordinates, cutoff)
        return (
            self.coordinates[index],
            self.radii[index],
            self.well_depths[index],
            self.rmin_half[index],
            self.charges[index],
            self.charge_widths[index],
        )

    def query_indices(self, coordinates: np.ndarray, cutoff: float) -> np.ndarray:
        """Return sorted local atom indices for one complete candidate molecule."""

        lower = np.floor((np.min(coordinates, axis=0) - cutoff) / self.cell_size).astype(int)
        upper = np.floor((np.max(coordinates, axis=0) + cutoff) / self.cell_size).astype(int)
        selected: set[int] = set()
        for i in range(int(lower[0]), int(upper[0]) + 1):
            for j in range(int(lower[1]), int(upper[1]) + 1):
                for k in range(int(lower[2]), int(upper[2]) + 1):
                    selected.update(self.cells.get((i, j, k), ()))
        if not selected:
            return np.empty(0, dtype=np.int64)
        index = np.fromiter(sorted(selected), dtype=int)
        candidate = self.coordinates[index]
        distance = np.linalg.norm(
            coordinates[:, None, :] - candidate[None, :, :], axis=2
        )
        keep = np.min(distance, axis=0) <= float(cutoff)
        return np.asarray(index[keep], dtype=np.int64)

    def candidate_neighbor_csr(
        self, candidates: Sequence[np.ndarray], cutoff: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build deterministic local-neighbor CSR arrays for a candidate batch."""

        blocks = [self.query_indices(candidate, cutoff) for candidate in candidates]
        offsets = np.zeros(len(blocks) + 1, dtype=np.int64)
        for index, block in enumerate(blocks):
            offsets[index + 1] = offsets[index] + len(block)
        indices = (
            np.concatenate(blocks).astype(np.int64, copy=False)
            if blocks and offsets[-1]
            else np.empty(0, dtype=np.int64)
        )
        return indices, offsets


@dataclass(frozen=True)
class SolventTemplate:
    """One rigid solvent molecule with construction-time observables."""

    name: str
    elements: tuple[str, ...]
    coordinates_angstrom: np.ndarray
    charges_e: np.ndarray
    vdw_radii_angstrom: np.ndarray | None = None
    vdw_epsilon_kcal_per_mol: np.ndarray | None = None
    vdw_rmin_half_angstrom: np.ndarray | None = None
    charge_widths_angstrom: np.ndarray | None = None
    conformers_angstrom: np.ndarray | None = None
    conformer_weights: np.ndarray | None = None
    charge: int = 0
    multiplicity: int = 1
    source: str = "custom"

    def __post_init__(self) -> None:
        elements = tuple(str(item) for item in self.elements)
        if not self.name.strip() or not elements:
            raise ValueError("a SERAPH solvent needs a name and at least one atom")
        coordinates = _array(
            self.coordinates_angstrom, (len(elements), 3), "solvent coordinates"
        )
        coordinates -= np.mean(coordinates, axis=0)
        charges = _array(self.charges_e, (len(elements),), "solvent charges")
        radii = (
            np.asarray([_radius(symbol) for symbol in elements])
            if self.vdw_radii_angstrom is None
            else _array(
                self.vdw_radii_angstrom, (len(elements),), "solvent van der Waals radii"
            )
        )
        epsilon = (
            np.asarray([_well_depth(symbol) for symbol in elements])
            if self.vdw_epsilon_kcal_per_mol is None
            else _array(
                self.vdw_epsilon_kcal_per_mol,
                (len(elements),),
                "solvent van der Waals well depths",
            )
        )
        rmin_half = (
            np.asarray([_rmin_half(symbol) for symbol in elements])
            if self.vdw_rmin_half_angstrom is None
            else _array(
                self.vdw_rmin_half_angstrom,
                (len(elements),),
                "solvent ZAFF rmin/2 parameters",
            )
        )
        widths = (
            np.asarray([_charge_width(symbol) for symbol in elements])
            if self.charge_widths_angstrom is None
            else _array(
                self.charge_widths_angstrom,
                (len(elements),),
                "solvent Gaussian charge widths",
            )
        )
        conformers = (
            coordinates[None, :, :].copy()
            if self.conformers_angstrom is None
            else np.asarray(self.conformers_angstrom, dtype=float).copy()
        )
        if (
            conformers.ndim != 3
            or conformers.shape[1:] != coordinates.shape
            or len(conformers) < 1
            or np.any(~np.isfinite(conformers))
        ):
            raise ValueError(
                "solvent conformers must have shape (conformers, atoms, 3)"
            )
        conformers -= np.mean(conformers, axis=1, keepdims=True)
        weights = (
            np.ones(len(conformers), dtype=float)
            if self.conformer_weights is None
            else _array(
                self.conformer_weights,
                (len(conformers),),
                "solvent conformer weights",
            )
        )
        if np.any(weights < 0.0) or float(np.sum(weights)) <= 0.0:
            raise ValueError("solvent conformer weights must be nonnegative")
        weights = weights / np.sum(weights)
        if (
            np.any(radii <= 0.0)
            or np.any(epsilon < 0.0)
            or np.any(rmin_half <= 0.0)
            or np.any(widths <= 0.0)
        ):
            raise ValueError("solvent van der Waals parameters are invalid")
        if not np.isclose(np.sum(charges), float(self.charge), atol=2.0e-5):
            raise ValueError("solvent charges do not sum to the declared charge")
        if int(self.multiplicity) < 1:
            raise ValueError("solvent multiplicity must be positive")
        for value in (
            coordinates,
            charges,
            radii,
            epsilon,
            rmin_half,
            widths,
            conformers,
            weights,
        ):
            value.setflags(write=False)
        object.__setattr__(self, "elements", elements)
        object.__setattr__(self, "coordinates_angstrom", coordinates)
        object.__setattr__(self, "charges_e", charges)
        object.__setattr__(self, "vdw_radii_angstrom", radii)
        object.__setattr__(self, "vdw_epsilon_kcal_per_mol", epsilon)
        object.__setattr__(self, "vdw_rmin_half_angstrom", rmin_half)
        object.__setattr__(self, "charge_widths_angstrom", widths)
        object.__setattr__(self, "conformers_angstrom", conformers)
        object.__setattr__(self, "conformer_weights", weights)


@dataclass(frozen=True)
class SeraphRequest:
    """Frozen construction controls shared by every SERAPH front end."""

    solute_elements: tuple[str, ...]
    solute_coordinates_angstrom: np.ndarray
    solute_charges_e: np.ndarray
    solvent: SolventTemplate
    solute_charge: int | None = None
    solute_multiplicity: int = 1
    target_count: int | None = None
    target_radius_angstrom: float | None = None
    mode: str = "growth"
    droplet: bool = False
    fixed_solute: bool = True
    vacuum_search: bool = False
    dielectric: float = 78.3553
    use_electrostatics: bool = True
    seed: int = 61453
    randomize: bool = False
    quality: str = "normal"
    candidates_per_step: int | None = None
    placement_policy: str = "auto"
    guided_candidate_fraction: float = 0.5
    electrostatic_cutoff_angstrom: float = 12.0
    nonbonded_model: str = "zaff_exppe"
    electrostatic_model: str = "gaussian_erf_all_pairs"
    radial_evaluation: str = "analytic"
    wall_model: str = "auto"
    wall_factor: float = 1.0
    wall_growth_factor: float = 1.08
    maximum_wall_expansions: int = 12
    clash_scale: float = 0.72
    energy_plateau_kcal_per_mol: float = 0.15
    plateau_window: int = 5
    surface_coverage_target: float | None = None
    stop_on_saturation: bool = False
    relaxation: str = "none"
    prebuilt_solvent_coordinates_angstrom: np.ndarray | None = None
    cavity_scale: float = 0.92
    repair_first_shell: bool = False
    fixed_solute_indices: tuple[int, ...] = ()
    print_level: str = "normal"
    maximum_trajectory_frames: int = 64
    compute_backend: str = "auto"
    workers: int = 0
    gpu_min_batch: int | None = None
    allow_mixed_precision: bool = True
    validate_accelerator: bool = True
    electronic_backend: str = "auto"
    checkpoint_path: str = ""
    checkpoint_interval: int = 1
    resume: bool = False
    schema: str = SERAPH_REQUEST_SCHEMA

    def __post_init__(self) -> None:
        elements = tuple(str(item) for item in self.solute_elements)
        if not elements:
            raise ValueError("SERAPH needs a non-empty solute")
        coordinates = _array(
            self.solute_coordinates_angstrom, (len(elements), 3), "solute coordinates"
        )
        charges = _array(self.solute_charges_e, (len(elements),), "solute charges")
        solute_charge = (
            int(round(float(np.sum(charges))))
            if self.solute_charge is None
            else int(self.solute_charge)
        )
        if not np.isclose(np.sum(charges), float(solute_charge), atol=2.0e-5):
            raise ValueError("solute charges do not sum to the declared charge")
        if int(self.solute_multiplicity) < 1:
            raise ValueError("solute multiplicity must be positive")
        mode = str(self.mode).strip().lower()
        quality = str(self.quality).strip().lower()
        print_level = str(self.print_level).strip().lower()
        compute_backend = str(self.compute_backend).strip().lower()
        electronic_backend = str(self.electronic_backend).strip()
        placement_policy = str(self.placement_policy).strip().lower()
        nonbonded_model = str(self.nonbonded_model).strip().lower()
        electrostatic_model = (
            str(self.electrostatic_model).strip().lower().replace("-", "_")
        )
        radial_evaluation = (
            str(self.radial_evaluation).strip().lower().replace("-", "_")
        )
        wall_model = str(self.wall_model).strip().lower()
        if mode not in {"growth", "stochastic", "carving", "hybrid"}:
            raise ValueError(
                "SERAPH mode must be growth, stochastic, carving, or hybrid"
            )
        if quality not in _QUALITY_CANDIDATES:
            raise ValueError("SERAPH quality must be quick, normal, or complete")
        if print_level not in {"low", "normal", "high"}:
            raise ValueError("SERAPH print level must be low, normal, or high")
        if compute_backend not in {
            "auto",
            "auto-gpu",
            "gpu",
            "cpu",
            "numpy",
            "mps",
            "torch-mps",
            "cuda",
            "torch-cuda",
        }:
            raise ValueError("SERAPH compute backend must be auto, cpu, gpu, mps, or cuda")
        if int(self.workers) < 0:
            raise ValueError("SERAPH worker count cannot be negative")
        if int(self.checkpoint_interval) < 1:
            raise ValueError("SERAPH checkpoint interval must be positive")
        if self.resume and not str(self.checkpoint_path).strip():
            raise ValueError("SERAPH resume needs an explicit checkpoint path")
        if self.gpu_min_batch is not None and int(self.gpu_min_batch) < 1:
            raise ValueError("SERAPH GPU batch threshold must be positive")
        if not electronic_backend:
            raise ValueError("SERAPH electronic backend cannot be empty")
        if placement_policy not in {"auto", "haar", "charge-guided"}:
            raise ValueError(
                "SERAPH placement policy must be auto, haar, or charge-guided"
            )
        if not 0.0 <= float(self.guided_candidate_fraction) <= 1.0:
            raise ValueError("SERAPH guided candidate fraction must lie in [0, 1]")
        if nonbonded_model not in {"zaff_exppe", "zaff_damped_exppe"}:
            raise ValueError(
                "SERAPH construction always uses the resident ZAFF Exp-PE model"
            )
        if electrostatic_model not in {
            "gaussian_erf_all_pairs",
            "point_charge_all_pairs",
        }:
            raise ValueError(
                "SERAPH electrostatic model must be gaussian_erf_all_pairs "
                "or point_charge_all_pairs"
            )
        if radial_evaluation not in {"analytic", "lookup"}:
            raise ValueError(
                "SERAPH radial evaluation must be analytic or lookup"
            )
        if wall_model not in {"auto", "zaff_morse_gaussian"}:
            raise ValueError("unsupported SERAPH NPBC wall model")
        if not self.use_electrostatics:
            raise ValueError(
                "SERAPH construction requires one of the selectable ZAFF "
                "electrostatic models"
            )
        prebuilt = self.prebuilt_solvent_coordinates_angstrom
        if mode in {"carving", "hybrid"}:
            if prebuilt is None:
                raise ValueError("top-down SERAPH construction needs a prebuilt solvent")
            prebuilt = np.asarray(prebuilt, dtype=float)
            expected = (len(self.solvent.elements), 3)
            if (
                prebuilt.ndim != 3
                or prebuilt.shape[1:] != expected
                or len(prebuilt) == 0
                or np.any(~np.isfinite(prebuilt))
            ):
                raise ValueError(
                    "prebuilt solvent must have shape (molecules, solvent atoms, 3)"
                )
            prebuilt = prebuilt.copy()
            prebuilt.setflags(write=False)
        elif prebuilt is not None:
            raise ValueError("a prebuilt solvent is only valid for carving or hybrid mode")
        if (self.target_count is None) == (self.target_radius_angstrom is None):
            raise ValueError("choose exactly one SERAPH target: count or radius")
        if self.target_count is not None and int(self.target_count) < 1:
            raise ValueError("SERAPH target count must be positive")
        if self.target_radius_angstrom is not None and (
            not math.isfinite(float(self.target_radius_angstrom))
            or float(self.target_radius_angstrom) <= 0.0
        ):
            raise ValueError("SERAPH target radius must be finite and positive")
        scalars = (
            self.dielectric,
            self.wall_factor,
            self.wall_growth_factor,
            self.clash_scale,
            self.energy_plateau_kcal_per_mol,
            self.cavity_scale,
            self.electrostatic_cutoff_angstrom,
        )
        if any(not math.isfinite(float(value)) or float(value) <= 0.0 for value in scalars):
            raise ValueError("SERAPH numerical controls must be finite and positive")
        if (
            self.candidates_per_step is not None
            and int(self.candidates_per_step) < 8
        ) or int(self.maximum_wall_expansions) < 0:
            raise ValueError("SERAPH candidate or wall controls are invalid")
        if int(self.plateau_window) < 2:
            raise ValueError("SERAPH plateau window must be at least two")
        if self.surface_coverage_target is not None and not (
            0.0 < float(self.surface_coverage_target) <= 1.0
        ):
            raise ValueError("SERAPH surface coverage target must lie in (0, 1]")
        fixed_indices = tuple(sorted({int(value) for value in self.fixed_solute_indices}))
        if any(value < 0 or value >= len(elements) for value in fixed_indices):
            raise ValueError("SERAPH fixed-solute atom index is out of range")
        if int(self.maximum_trajectory_frames) < 2:
            raise ValueError("SERAPH needs at least two trajectory-frame slots")
        coordinates.setflags(write=False)
        charges.setflags(write=False)
        object.__setattr__(self, "solute_elements", elements)
        object.__setattr__(self, "solute_coordinates_angstrom", coordinates)
        object.__setattr__(self, "solute_charges_e", charges)
        object.__setattr__(self, "solute_charge", solute_charge)
        object.__setattr__(self, "solute_multiplicity", int(self.solute_multiplicity))
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "quality", quality)
        object.__setattr__(self, "print_level", print_level)
        object.__setattr__(self, "compute_backend", compute_backend)
        object.__setattr__(self, "electronic_backend", electronic_backend)
        object.__setattr__(self, "placement_policy", placement_policy)
        object.__setattr__(
            self, "checkpoint_path", str(self.checkpoint_path).strip()
        )
        object.__setattr__(self, "nonbonded_model", nonbonded_model)
        object.__setattr__(self, "electrostatic_model", electrostatic_model)
        object.__setattr__(self, "radial_evaluation", radial_evaluation)
        object.__setattr__(self, "wall_model", wall_model)
        object.__setattr__(self, "fixed_solute_indices", fixed_indices)
        object.__setattr__(self, "prebuilt_solvent_coordinates_angstrom", prebuilt)


@dataclass(frozen=True)
class SeraphStep:
    index: int
    candidate_count: int
    accepted_score: float
    electrostatic_kcal_per_mol: float
    short_range_kcal_per_mol: float
    wall_kcal_per_mol: float
    interaction_kcal_per_mol: float
    delta_interaction_kcal_per_mol: float
    minimum_distance_angstrom: float
    cluster_radius_angstrom: float
    surface_coverage: float
    hydrogen_bonds: float
    wall_semiaxes_angstrom: tuple[float, float, float]
    wall_expansions: int
    placement_center_angstrom: tuple[float, float, float]
    solvent_conformer_index: int


@dataclass(frozen=True)
class SeraphBuild:
    request: SeraphRequest
    solvent_coordinates_angstrom: np.ndarray
    steps: tuple[SeraphStep, ...]
    frames_angstrom: tuple[np.ndarray, ...]
    frame_indices: tuple[int, ...]
    wall_center_angstrom: np.ndarray
    wall_semiaxes_angstrom: np.ndarray
    wall_rotation: np.ndarray
    termination: str
    handoff: Mapping[str, Any]
    schema: str = SERAPH_BUILD_SCHEMA

    @property
    def molecule_count(self) -> int:
        return int(len(self.solvent_coordinates_angstrom))

    @property
    def combined_elements(self) -> tuple[str, ...]:
        return self.request.solute_elements + self.request.solvent.elements * self.molecule_count

    @property
    def combined_coordinates_angstrom(self) -> np.ndarray:
        return np.vstack(
            (
                self.request.solute_coordinates_angstrom,
                self.solvent_coordinates_angstrom.reshape(-1, 3),
            )
        )


Relaxer = Callable[
    [tuple[str, ...], np.ndarray, tuple[int, ...]],
    np.ndarray,
]
ProgressCallback = Callable[[Mapping[str, Any]], None]


class SeraphBuilder:
    """Construct explicit-solvent environments with deterministic random streams."""

    def __init__(
        self,
        request: SeraphRequest,
        *,
        relaxer: Relaxer | None = None,
        electronic_adapter: ElectronicBackend | None = None,
        progress: ProgressCallback | None = None,
    ) -> None:
        if relaxer is not None and electronic_adapter is not None:
            raise ValueError("provide either relaxer or electronic_adapter, not both")
        self.request = request
        self.relaxer = relaxer
        self.electronic_adapter = electronic_adapter
        self.progress = progress
        self.realized_seed = (
            int(np.random.SeedSequence().entropy)
            if request.randomize
            else int(request.seed)
        )
        self.rng = np.random.default_rng(self.realized_seed)
        self._previous_growth_interaction: float | None = None
        self._kernel_execution: dict[str, Any] = {
            "backend": "not-yet-selected",
            "device": "none",
            "compiled": False,
            "parallel_workers": 0,
        }
        self._wall_model_used = "not-yet-selected"
        self._placement_policy_used = "not-yet-selected"
        self._last_candidate_conformer_indices: list[int] = []
        _cg, solute_graph, _rings, _synthons, _aromaticity = (
            build_topology_objects(
                request.solute_coordinates_angstrom,
                [atomic_number(symbol) for symbol in request.solute_elements],
            )
        )
        _cg, solvent_graph, _rings, _synthons, _aromaticity = (
            build_topology_objects(
                request.solvent.coordinates_angstrom,
                [atomic_number(symbol) for symbol in request.solvent.elements],
            )
        )
        self._solute_bonds = tuple(
            tuple(sorted((int(left), int(right))))
            for left, right in solute_graph.bonds
        )
        self._solvent_bonds = tuple(
            tuple(sorted((int(left), int(right))))
            for left, right in solvent_graph.bonds
        )
        solute = request.solute_coordinates_angstrom
        self.wall_center, self.wall_rotation = _deterministic_principal_frame(solute)
        centered = (solute - self.wall_center) @ self.wall_rotation
        solute_radii = np.asarray([_radius(symbol) for symbol in request.solute_elements])
        extent = np.max(np.abs(centered) + solute_radii[:, None], axis=0)
        solvent_extent = float(
            np.max(
                np.linalg.norm(request.solvent.coordinates_angstrom, axis=1)
                + request.solvent.vdw_radii_angstrom
            )
        )
        self.wall_axes = extent + float(request.wall_factor) * solvent_extent
        if request.prebuilt_solvent_coordinates_angstrom is not None:
            bulk = np.asarray(request.prebuilt_solvent_coordinates_angstrom, dtype=float)
            bulk_center = np.mean(np.mean(bulk, axis=1), axis=0)
            bulk_local = (bulk - bulk_center) @ self.wall_rotation
            bulk_extent = np.max(
                np.abs(bulk_local)
                + request.solvent.vdw_radii_angstrom[None, :, None],
                axis=(0, 1),
            )
            self.wall_axes = np.maximum(self.wall_axes, 1.01 * bulk_extent)

    def _checkpoint_fingerprint(self) -> str:
        """Hash every scientific input while excluding restart transport controls."""

        payload = _request_dict(self.request)
        for key in ("checkpoint_path", "checkpoint_interval", "resume"):
            payload.pop(key, None)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _write_checkpoint(
        self,
        placed: Sequence[np.ndarray],
        frames: Sequence[np.ndarray],
        frame_indices: Sequence[int],
        steps: Sequence[SeraphStep],
        termination: str,
        *,
        complete: bool,
    ) -> None:
        if not self.request.checkpoint_path:
            return
        path = Path(self.request.checkpoint_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "schema": SERAPH_CHECKPOINT_SCHEMA,
            "fingerprint_sha256": self._checkpoint_fingerprint(),
            "complete": bool(complete),
            "realized_seed": int(self.realized_seed),
            "rng_state": self.rng.bit_generator.state,
            "previous_growth_interaction_kcal_per_mol": (
                None
                if self._previous_growth_interaction is None
                else float(self._previous_growth_interaction)
            ),
            "wall_semiaxes_angstrom": self.wall_axes.tolist(),
            "placed_coordinates_angstrom": [
                np.asarray(molecule, dtype=float).tolist() for molecule in placed
            ],
            "steps": [asdict(step) for step in steps],
            "frames_angstrom": [
                np.asarray(frame, dtype=float).tolist() for frame in frames
            ],
            "frame_indices": [int(value) for value in frame_indices],
            "termination": str(termination),
        }
        atomic_json_write(path, record)

    def _load_checkpoint(
        self,
    ) -> tuple[
        list[np.ndarray],
        list[np.ndarray],
        list[int],
        list[SeraphStep],
        str,
    ]:
        path = Path(self.request.checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"SERAPH checkpoint does not exist: {path}")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != SERAPH_CHECKPOINT_SCHEMA:
            raise ValueError("unsupported or corrupt SERAPH checkpoint schema")
        if record.get("fingerprint_sha256") != self._checkpoint_fingerprint():
            raise ValueError(
                "SERAPH checkpoint scientific inputs do not match this request"
            )
        solvent_shape = (len(self.request.solvent.elements), 3)
        placed = [
            _array(value, solvent_shape, "checkpoint solvent coordinates")
            for value in record.get("placed_coordinates_angstrom", ())
        ]
        frames = []
        for value in record.get("frames_angstrom", ()):
            frame = np.asarray(value, dtype=float)
            if frame.ndim != 2 or frame.shape[1:] != (3,) or np.any(~np.isfinite(frame)):
                raise ValueError("SERAPH checkpoint contains an invalid trajectory frame")
            frames.append(frame.copy())
        frame_indices = [int(value) for value in record.get("frame_indices", ())]
        if len(frames) != len(frame_indices):
            raise ValueError("SERAPH checkpoint trajectory metadata is inconsistent")
        steps = []
        for raw in record.get("steps", ()):
            item = dict(raw)
            item["wall_semiaxes_angstrom"] = tuple(item["wall_semiaxes_angstrom"])
            item["placement_center_angstrom"] = tuple(
                item["placement_center_angstrom"]
            )
            steps.append(SeraphStep(**item))
        if steps and steps[-1].index != len(placed):
            raise ValueError("SERAPH checkpoint step count is inconsistent")
        axes = _array(
            record.get("wall_semiaxes_angstrom"),
            (3,),
            "checkpoint wall semiaxes",
        )
        if np.any(axes <= 0.0):
            raise ValueError("SERAPH checkpoint wall semiaxes are invalid")
        self.wall_axes = axes
        self.realized_seed = int(record["realized_seed"])
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = record["rng_state"]
        previous = record.get("previous_growth_interaction_kcal_per_mol")
        self._previous_growth_interaction = (
            None if previous is None else float(previous)
        )
        return placed, frames, frame_indices, steps, str(record["termination"])

    def build(self) -> SeraphBuild:
        request = self.request
        if (
            request.relaxation != "none"
            and self.relaxer is None
            and self.electronic_adapter is None
        ):
            raise RuntimeError(
                "SERAPH relaxation was requested but no electronic-structure "
                f"adapter is active for provider {request.electronic_backend!r}"
            )
        if request.resume:
            placed, frames, frame_indices, steps, termination = (
                self._load_checkpoint()
            )
        else:
            placed = (
                self._carve_prebuilt()
                if request.mode in {"carving", "hybrid"}
                else []
            )
            frames = []
            frame_indices = []
            steps = []
            termination = (
                "top-down-carving"
                if request.mode == "carving"
                else "target-count"
                if request.target_count is not None
                else "placement-exhausted"
            )
            if placed:
                frames.append(
                    np.vstack(
                        (
                            request.solute_coordinates_angstrom,
                            np.asarray(placed).reshape(-1, 3),
                        )
                    )
                )
                frame_indices.append(len(placed))
                steps.extend(self._carving_steps(placed))
        if request.mode == "carving":
            self._write_checkpoint(
                placed,
                frames,
                frame_indices,
                steps,
                termination,
                complete=True,
            )
            return self._finalize(placed, frames, frame_indices, steps, termination)
        maximum_count = (
            int(request.target_count)
            if request.target_count is not None
            else self._radius_count_ceiling(float(request.target_radius_angstrom))
        )
        trajectory_stride = max(
            1,
            int(math.ceil(maximum_count / int(request.maximum_trajectory_frames))),
        )
        additions = max(0, maximum_count - len(placed))
        for _addition in range(additions):
            index = len(placed) + 1
            accepted, metrics, expansions = self._place_one(placed)
            if accepted is None:
                termination = "placement-exhausted"
                break
            placed.append(accepted)
            combined = np.vstack(
                (
                    request.solute_coordinates_angstrom,
                    np.asarray(placed).reshape(-1, 3),
                )
            )
            if request.relaxation != "none":
                fixed_indices = (
                    tuple(range(len(request.solute_elements)))
                    if request.fixed_solute
                    else request.fixed_solute_indices
                )
                if self.electronic_adapter is not None:
                    electronic_result = self.electronic_adapter.relax(
                        ElectronicRelaxationRequest(
                            provider=request.electronic_backend,
                            level=request.relaxation,
                            elements=(
                                request.solute_elements
                                + request.solvent.elements * len(placed)
                            ),
                            coordinates_angstrom=combined.copy(),
                            charge=request.solute_charge
                            + request.solvent.charge * len(placed),
                            multiplicity=request.solute_multiplicity,
                            fixed_indices=fixed_indices,
                            metadata={
                                "construction_step": index,
                                "owner": "SERAPH",
                            },
                        )
                    )
                    relaxed = np.asarray(
                        electronic_result.coordinates_angstrom, dtype=float
                    )
                else:
                    assert self.relaxer is not None
                    relaxed = np.asarray(
                        self.relaxer(
                            request.solute_elements
                            + request.solvent.elements * len(placed),
                            combined.copy(),
                            fixed_indices,
                        ),
                        dtype=float,
                    )
                if relaxed.shape != combined.shape or np.any(~np.isfinite(relaxed)):
                    raise RuntimeError("SERAPH relaxer returned invalid coordinates")
                offset = len(request.solute_elements)
                solvent_count = len(request.solvent.elements)
                placed = [
                    relaxed[offset + i * solvent_count : offset + (i + 1) * solvent_count]
                    for i in range(len(placed))
                ]
                combined = relaxed
            if (
                index == 1
                or index % trajectory_stride == 0
                or index == maximum_count
            ):
                frames.append(combined.copy())
                frame_indices.append(index)
            coverage = self._surface_coverage(placed)
            radius = self._cluster_radius(placed)
            interaction = (
                metrics["electrostatic"]
                + metrics["short_range"]
                + metrics["wall"]
            )
            previous = steps[-1].interaction_kcal_per_mol if steps else 0.0
            steps.append(
                SeraphStep(
                    index=index,
                    candidate_count=int(metrics["candidate_count"]),
                    accepted_score=float(metrics["score"]),
                    electrostatic_kcal_per_mol=float(metrics["electrostatic"]),
                    short_range_kcal_per_mol=float(metrics["short_range"]),
                    wall_kcal_per_mol=float(metrics["wall"]),
                    interaction_kcal_per_mol=float(interaction),
                    delta_interaction_kcal_per_mol=float(interaction - previous),
                    minimum_distance_angstrom=float(metrics["minimum_distance"]),
                    cluster_radius_angstrom=float(radius),
                    surface_coverage=float(coverage),
                    hydrogen_bonds=self._hydrogen_bonds(placed),
                    wall_semiaxes_angstrom=tuple(float(value) for value in self.wall_axes),
                    wall_expansions=int(expansions),
                    placement_center_angstrom=tuple(
                        float(value) for value in np.mean(accepted, axis=0)
                    ),
                    solvent_conformer_index=int(metrics["conformer_index"]),
                )
            )
            if index % int(request.checkpoint_interval) == 0:
                self._write_checkpoint(
                    placed,
                    frames,
                    frame_indices,
                    steps,
                    termination,
                    complete=False,
                )
            if self.progress is not None:
                self.progress(
                    {
                        "schema": "matrix.seraph.progress.v1",
                        "current": index,
                        "target": maximum_count,
                        "interaction_kcal_per_mol": float(interaction),
                        "cluster_radius_angstrom": float(radius),
                        "surface_coverage": float(coverage),
                        "hydrogen_bonds": float(steps[-1].hydrogen_bonds),
                        "wall_expansions": int(expansions),
                    }
                )
            if request.target_radius_angstrom is not None and radius >= float(
                request.target_radius_angstrom
            ):
                termination = "target-radius"
                break
            if request.stop_on_saturation and self._saturated(steps):
                termination = "first-shell-saturation"
                break
        if placed and (not frame_indices or frame_indices[-1] != len(placed)):
            frames.append(
                np.vstack(
                    (
                        request.solute_coordinates_angstrom,
                        np.asarray(placed).reshape(-1, 3),
                    )
                )
            )
            frame_indices.append(len(placed))
        self._write_checkpoint(
            placed,
            frames,
            frame_indices,
            steps,
            termination,
            complete=True,
        )
        return self._finalize(
            placed, frames, frame_indices, steps, termination
        )

    def _finalize(
        self,
        placed: Sequence[np.ndarray],
        frames: Sequence[np.ndarray],
        frame_indices: Sequence[int],
        steps: Sequence[SeraphStep],
        termination: str,
    ) -> SeraphBuild:
        request = self.request
        solvent_array = np.asarray(placed, dtype=float).reshape(
            len(placed), len(request.solvent.elements), 3
        )
        handoff = {
            "schema": "matrix.seraph.handoff.v1",
            "owner": "SERAPH",
            "next_owners": ["SENTINEL", "MIFUNE", "CYPHER"],
            "recommended_search": (
                "rigid-intramolecular-minimum-search"
                if len(placed) > 0
                else "none"
            ),
            "boundary": {
                "kind": "sphere" if request.droplet else "ellipsoid",
                "center_angstrom": self.wall_center.tolist(),
                "semiaxes_angstrom": self.wall_axes.tolist(),
                "rotation": self.wall_rotation.tolist(),
                "freeze_before_production": True,
            },
            "seed": int(self.realized_seed),
            "randomized_seed": bool(request.randomize),
            "fixed_solute_during_construction": bool(request.fixed_solute),
            "fixed_solute_indices": list(
                range(len(request.solute_elements))
                if request.fixed_solute
                else request.fixed_solute_indices
            ),
            "vacuum_search": bool(request.vacuum_search),
            "relaxation": str(request.relaxation),
            "quality": request.quality,
            "electrostatic_model": request.electrostatic_model,
            "radial_evaluation": request.radial_evaluation,
            "electrostatic_pair_scope": "all pairs; asymptotically exact",
            "construction_hamiltonian": {
                "owner": "matrix-zaff",
                "short_range": "resident Exp-PE",
                "wall": (
                    "resident solvent UvdW polynomial translated to C2 "
                    "Morse-Gaussian; generic ZAFF C2 repulsive wall for custom solvents"
                ),
                "wall_model_used": self._wall_model_used,
                "continuity_contract": "nano-matrix.scientific-contract.v1",
            },
            "construction_direction": (
                "top-down"
                if request.mode == "carving"
                else "top-down-then-bottom-up"
                if request.mode == "hybrid"
                else "bottom-up"
            ),
            "bulk_source_preserved": request.mode in {"carving", "hybrid"},
            "electronic_backend": {
                "provider": request.electronic_backend,
                "provider_neutral": True,
                "interface": "MATRIX-QM evaluator/relaxer contract",
                "level": str(request.relaxation),
            },
            "execution": dict(self._kernel_execution),
            "placement_proposals": {
                "policy": self._placement_policy_used,
                "physical_score_unchanged": True,
                "owner": "SERAPH",
                "solvent_conformer_count": int(
                    len(request.solvent.conformers_angstrom)
                ),
                "conformer_selection": "seeded frozen-library importance sampling",
            },
        }
        return SeraphBuild(
            request=request,
            solvent_coordinates_angstrom=solvent_array,
            steps=tuple(steps),
            frames_angstrom=tuple(frames),
            frame_indices=tuple(int(value) for value in frame_indices),
            wall_center_angstrom=self.wall_center.copy(),
            wall_semiaxes_angstrom=self.wall_axes.copy(),
            wall_rotation=self.wall_rotation.copy(),
            termination=termination,
            handoff=handoff,
        )

    def _carve_prebuilt(self) -> list[np.ndarray]:
        """Carve a solute cavity from an existing bulk-solvent configuration."""

        request = self.request
        assert request.prebuilt_solvent_coordinates_angstrom is not None
        bulk = np.asarray(request.prebuilt_solvent_coordinates_angstrom, dtype=float)
        centers = np.mean(bulk, axis=1)
        bulk_origin = np.mean(centers, axis=0)
        translated = bulk + (self.wall_center - bulk_origin)
        solute = request.solute_coordinates_angstrom
        solute_radii = np.asarray([_radius(symbol) for symbol in request.solute_elements])
        solvent_radii = request.solvent.vdw_radii_angstrom
        (
            keep,
            center_distances,
            _minimum_distances,
        ), execution = carve_prebuilt_mask(
            np.ascontiguousarray(translated, dtype=np.float64),
            np.ascontiguousarray(solute, dtype=np.float64),
            np.ascontiguousarray(solvent_radii, dtype=np.float64),
            np.ascontiguousarray(solute_radii, dtype=np.float64),
            float(request.cavity_scale),
            np.ascontiguousarray(self.wall_center, dtype=np.float64),
            np.ascontiguousarray(self.wall_rotation, dtype=np.float64),
            np.ascontiguousarray(self.wall_axes, dtype=np.float64),
            workers=request.workers,
        )
        self._kernel_execution = execution
        accepted = [
            (float(center_distances[index]), translated[index].copy())
            for index in np.flatnonzero(keep)
        ]
        accepted.sort(key=lambda item: item[0])
        if request.target_count is not None:
            accepted = accepted[: int(request.target_count)]
        elif request.target_radius_angstrom is not None:
            radius = float(request.target_radius_angstrom)
            accepted = [item for item in accepted if item[0] <= radius]
        if request.mode == "hybrid" and request.repair_first_shell and len(accepted) > 1:
            repair_count = min(
                int(request.plateau_window),
                max(1, int(math.ceil(0.15 * len(accepted)))),
            )
            accepted = accepted[repair_count:]
        return [molecule for _distance, molecule in accepted]

    def _carving_steps(self, placed: Sequence[np.ndarray]) -> list[SeraphStep]:
        """Represent the top-down cut as an auditable initial trajectory event."""

        if not placed:
            return []
        return [
            SeraphStep(
                index=len(placed),
                candidate_count=len(
                    self.request.prebuilt_solvent_coordinates_angstrom  # type: ignore[arg-type]
                ),
                accepted_score=0.0,
                electrostatic_kcal_per_mol=0.0,
                short_range_kcal_per_mol=0.0,
                wall_kcal_per_mol=0.0,
                interaction_kcal_per_mol=0.0,
                delta_interaction_kcal_per_mol=0.0,
                minimum_distance_angstrom=self._minimum_solute_distance(placed),
                cluster_radius_angstrom=self._cluster_radius(placed),
                surface_coverage=self._surface_coverage(placed),
                hydrogen_bonds=self._hydrogen_bonds(placed),
                wall_semiaxes_angstrom=tuple(float(value) for value in self.wall_axes),
                wall_expansions=0,
                placement_center_angstrom=tuple(
                    float(value)
                    for value in np.mean(np.asarray(placed).reshape(-1, 3), axis=0)
                ),
                solvent_conformer_index=-1,
            )
        ]

    def _minimum_solute_distance(self, placed: Sequence[np.ndarray]) -> float:
        solvent = np.asarray(placed).reshape(-1, 3)
        solute = self.request.solute_coordinates_angstrom
        return float(
            np.min(np.linalg.norm(solvent[:, None, :] - solute[None, :, :], axis=2))
        )

    def _radius_count_ceiling(self, radius: float) -> int:
        solvent_radius = float(
            np.max(
                np.linalg.norm(self.request.solvent.coordinates_angstrom, axis=1)
                + self.request.solvent.vdw_radii_angstrom
            )
        )
        approximate_volume = 4.0 * math.pi * radius**3 / 3.0
        molecular_volume = max(4.0 * math.pi * solvent_radius**3 / 3.0, 1.0)
        return max(32, int(math.ceil(3.0 * approximate_volume / molecular_volume)))

    def _place_one(
        self, placed: Sequence[np.ndarray]
    ) -> tuple[np.ndarray | None, dict[str, float], int]:
        spatial = self._spatial_index(placed)
        for expansion in range(int(self.request.maximum_wall_expansions) + 1):
            candidates = self._candidates(placed)
            if candidates:
                cutoff = max(
                    float(self.request.electrostatic_cutoff_angstrom),
                    2.0 * float(np.max(self.request.solvent.vdw_radii_angstrom)),
                )
                neighbor_indices, neighbor_offsets = spatial.candidate_neighbor_csr(
                    candidates, cutoff
                )
                wall_penalties = self._wall_penalties(candidates)
                batch = score_candidates(
                    np.asarray(candidates, dtype=float),
                    spatial.coordinates,
                    spatial.radii,
                    spatial.well_depths,
                    spatial.rmin_half,
                    spatial.charges,
                    spatial.charge_widths,
                    self.request.solvent.vdw_radii_angstrom,
                    self.request.solvent.vdw_epsilon_kcal_per_mol,
                    self.request.solvent.vdw_rmin_half_angstrom,
                    self.request.solvent.charges_e,
                    self.request.solvent.charge_widths_angstrom,
                    neighbor_indices,
                    neighbor_offsets,
                    wall_penalties,
                    clash_scale=float(self.request.clash_scale),
                    electrostatic_cutoff=float(
                        self.request.electrostatic_cutoff_angstrom
                    ),
                    dielectric=(
                        1.0
                        if self.request.vacuum_search
                        else float(self.request.dielectric)
                    ),
                    stochastic=self.request.mode == "stochastic",
                    requested_backend=self.request.compute_backend,
                    electrostatic_model=self.request.electrostatic_model,
                    radial_evaluation=self.request.radial_evaluation,
                    workers=int(self.request.workers),
                    gpu_min_batch=self.request.gpu_min_batch,
                    allow_mixed_precision=bool(self.request.allow_mixed_precision),
                    validate_accelerator=bool(self.request.validate_accelerator),
                )
                self._kernel_execution = dict(batch.execution)
                admissible = np.flatnonzero(batch.valid)
            else:
                admissible = np.empty(0, dtype=int)
            if len(admissible):
                best = int(admissible[np.argmin(batch.score[admissible])])
                candidate = candidates[best]
                metrics = {
                    "score": float(batch.score[best]),
                    "electrostatic": float(batch.electrostatic[best]),
                    "short_range": float(batch.short_range[best]),
                    "wall": float(batch.wall[best]),
                    "minimum_distance": float(batch.minimum_distance[best]),
                    "conformer_index": float(
                        self._last_candidate_conformer_indices[best]
                    ),
                }
                interaction = (
                    metrics["electrostatic"]
                    + metrics["short_range"]
                    + metrics["wall"]
                )
                if (
                    self.request.mode in {"growth", "hybrid"}
                    and self._previous_growth_interaction is not None
                    and interaction > self._previous_growth_interaction
                    and expansion == 0
                ):
                    self.wall_axes *= float(self.request.wall_growth_factor)
                    continue
                metrics["candidate_count"] = float(len(candidates))
                self._previous_growth_interaction = float(interaction)
                return candidate, metrics, expansion
            self.wall_axes *= float(self.request.wall_growth_factor)
        return None, {}, int(self.request.maximum_wall_expansions)

    def _wall_penalties(self, candidates: Sequence[np.ndarray]) -> np.ndarray:
        """Evaluate the resident continuous ZAFF NPBC confinement."""

        from matrix_zaff import (
            available_glob_solvents,
            glob_uvdw_confinement,
        )
        from matrix_epoc import ellipsoidal_repulsive_site_boundary
        from matrix_zaff.tip3p_fb import (
            TIP3P_FB_UVDW_TYPE,
            tip3p_fb_uvdw_confinement,
        )

        bohr_to_angstrom = 0.52917721092
        kcal_per_hartree = 627.5094740631
        populations = np.asarray(candidates, dtype=float)
        center_bohr = self.wall_center / bohr_to_angstrom
        axes_bohr = self.wall_axes / bohr_to_angstrom
        name = self.request.solvent.name.strip().casefold()
        if name in {"water", "acqua", "h2o"}:
            try:
                field = tip3p_fb_uvdw_confinement(
                    center_bohr, axes_bohr, self.wall_rotation
                )
                energy = field.batch_energies(
                    populations[:, :1, :] / bohr_to_angstrom,
                    (TIP3P_FB_UVDW_TYPE,),
                )
                self._wall_model_used = "TIP3P-FB UvdW C2 Morse-Gaussian"
            except ValueError as exc:
                if "layer depth" not in str(exc):
                    raise
                field = ellipsoidal_repulsive_site_boundary(
                    center_bohr,
                    axes_bohr,
                    self.wall_rotation,
                    tuple(self.request.solvent.elements),
                )
                energy = field.batch_energies(
                    populations / bohr_to_angstrom,
                    tuple(self.request.solvent.elements),
                )
                self._wall_model_used = (
                    "ZAFF C2 repulsive wall; droplet smaller than calibrated "
                    "TIP3P-FB UvdW layer"
                )
        elif name in set(available_glob_solvents()):
            try:
                field = glob_uvdw_confinement(
                    name, center_bohr, axes_bohr, self.wall_rotation
                )
                energy = field.batch_energies(
                    populations[:, None, :, :] / bohr_to_angstrom
                )
                self._wall_model_used = "GLOB UvdW C2 Morse-Gaussian"
            except ValueError as exc:
                if "layer depth" not in str(exc):
                    raise
                labels = tuple(self.request.solvent.elements)
                field = ellipsoidal_repulsive_site_boundary(
                    center_bohr, axes_bohr, self.wall_rotation, labels
                )
                energy = field.batch_energies(
                    populations / bohr_to_angstrom, labels
                )
                self._wall_model_used = (
                    "ZAFF C2 repulsive wall; droplet smaller than calibrated "
                    "GLOB UvdW layer"
                )
        else:
            labels = tuple(self.request.solvent.elements)
            field = ellipsoidal_repulsive_site_boundary(
                center_bohr,
                axes_bohr,
                self.wall_rotation,
                labels,
            )
            energy = field.batch_energies(
                populations / bohr_to_angstrom,
                labels,
            )
            self._wall_model_used = "generic ZAFF C2 repulsive site wall"
        return np.asarray(energy, dtype=float) * kcal_per_hartree

    def _spatial_index(self, placed: Sequence[np.ndarray]) -> _SpatialIndex:
        request = self.request
        solvent = request.solvent
        coordinates = (
            request.solute_coordinates_angstrom
            if not placed
            else np.vstack((request.solute_coordinates_angstrom, *placed))
        )
        radii = np.concatenate(
            (
                np.asarray([_radius(symbol) for symbol in request.solute_elements]),
                np.tile(solvent.vdw_radii_angstrom, len(placed)),
            )
        )
        well_depths = np.concatenate(
            (
                np.asarray(
                    [_well_depth(symbol) for symbol in request.solute_elements]
                ),
                np.tile(solvent.vdw_epsilon_kcal_per_mol, len(placed)),
            )
        )
        rmin_half = np.concatenate(
            (
                np.asarray(
                    [_rmin_half(symbol) for symbol in request.solute_elements]
                ),
                np.tile(solvent.vdw_rmin_half_angstrom, len(placed)),
            )
        )
        charges = np.concatenate(
            (request.solute_charges_e, np.tile(solvent.charges_e, len(placed)))
        )
        charge_widths = np.concatenate(
            (
                np.asarray(
                    [_charge_width(symbol) for symbol in request.solute_elements]
                ),
                np.tile(solvent.charge_widths_angstrom, len(placed)),
            )
        )
        return _SpatialIndex(
            coordinates,
            radii,
            well_depths,
            rmin_half,
            charges,
            charge_widths,
        )

    def _candidates(self, placed: Sequence[np.ndarray]) -> list[np.ndarray]:
        template = self.request.solvent.coordinates_angstrom
        solvent_radius = float(
            np.max(
                np.linalg.norm(template, axis=1)
                + self.request.solvent.vdw_radii_angstrom
            )
        )
        existing = (
            self.request.solute_coordinates_angstrom
            if not placed
            else np.vstack((self.request.solute_coordinates_angstrom, *placed))
        )
        candidate_count = (
            _QUALITY_CANDIDATES[self.request.quality]
            if self.request.candidates_per_step is None
            else int(self.request.candidates_per_step)
        )
        rotations = _haar_rotations(self.rng, candidate_count)
        conformer_indices = self.rng.choice(
            len(self.request.solvent.conformers_angstrom),
            size=candidate_count,
            p=self.request.solvent.conformer_weights,
        )
        templates = self.request.solvent.conformers_angstrom[conformer_indices]
        local_orientations = np.einsum("caj,cij->cai", templates, rotations)
        oriented = local_orientations @ self.wall_rotation.T
        local_directions = self.rng.normal(size=(candidate_count, 3))
        local_directions /= np.linalg.norm(local_directions, axis=1)[:, None]
        directions = local_directions @ self.wall_rotation.T
        if self.request.mode in {"growth", "hybrid"} and not self.request.droplet:
            anchors = existing[self.rng.integers(len(existing), size=candidate_count)]
            distances = solvent_radius + self.rng.uniform(1.2, 2.8, size=candidate_count)
            centers = anchors + distances[:, None] * directions
        else:
            radial = self.rng.random(candidate_count) ** (1.0 / 3.0)
            axes = (
                np.full(3, np.min(self.wall_axes))
                if self.request.droplet
                else self.wall_axes
            )
            centers = self.wall_center + (
                radial[:, None] * axes[None, :] * local_directions
            ) @ self.wall_rotation.T
        guided = 0
        policy = self.request.placement_policy
        if (
            policy != "haar"
            and self.request.mode in {"growth", "hybrid"}
            and not self.request.droplet
        ):
            solvent_charge = np.asarray(self.request.solvent.charges_e, dtype=float)
            solvent_sites = np.flatnonzero(np.abs(solvent_charge) > 1.0e-6)
            existing_charge = np.concatenate(
                (
                    self.request.solute_charges_e,
                    np.tile(self.request.solvent.charges_e, len(placed)),
                )
            )
            existing_radii = np.concatenate(
                (
                    np.asarray(
                        [_radius(symbol) for symbol in self.request.solute_elements]
                    ),
                    np.tile(
                        self.request.solvent.vdw_radii_angstrom,
                        len(placed),
                    ),
                )
            )
            if len(solvent_sites) and np.any(np.abs(existing_charge) > 1.0e-6):
                guided = min(
                    candidate_count,
                    int(
                        round(
                            candidate_count
                            * float(self.request.guided_candidate_fraction)
                        )
                    ),
                )
                site_weights = np.abs(solvent_charge[solvent_sites])
                site_weights /= np.sum(site_weights)
                for candidate_index in range(guided):
                    site = int(self.rng.choice(solvent_sites, p=site_weights))
                    opposite = np.flatnonzero(
                        existing_charge * solvent_charge[site] < -1.0e-8
                    )
                    if not len(opposite):
                        continue
                    anchor_weights = np.abs(existing_charge[opposite])
                    anchor_weights /= np.sum(anchor_weights)
                    anchor = int(self.rng.choice(opposite, p=anchor_weights))
                    contact = (
                        0.82
                        * (
                            float(existing_radii[anchor])
                            + float(
                                self.request.solvent.vdw_radii_angstrom[site]
                            )
                        )
                        + self.rng.uniform(-0.15, 0.35)
                    )
                    desired_site = (
                        existing[anchor] + contact * directions[candidate_index]
                    )
                    centers[candidate_index] = (
                        desired_site - oriented[candidate_index, site]
                    )
        self._placement_policy_used = (
            f"charge-guided+Haar ({guided}/{candidate_count})"
            if guided
            else "seeded Haar"
        )
        candidates = oriented + centers[:, None, :]
        local = (
            (candidates - self.wall_center) @ self.wall_rotation
        ) / self.wall_axes
        inside = np.max(np.linalg.norm(local, axis=2), axis=1) < 0.999
        self._last_candidate_conformer_indices = [
            int(value) for value in conformer_indices[inside]
        ]
        return [candidate for candidate in candidates[inside]]

    def _cluster_radius(self, placed: Sequence[np.ndarray]) -> float:
        if not placed:
            return 0.0
        coordinates = np.vstack(placed)
        return float(
            np.max(
                np.linalg.norm(coordinates - self.wall_center, axis=1)
                + np.tile(
                    self.request.solvent.vdw_radii_angstrom,
                    len(placed),
                )
            )
        )

    def _surface_coverage(self, placed: Sequence[np.ndarray]) -> float:
        if not placed:
            return 0.0
        solute = self.request.solute_coordinates_angstrom
        origin = np.mean(solute, axis=0)
        centers = np.asarray([np.mean(item, axis=0) for item in placed])
        vectors = centers - origin
        norms = np.linalg.norm(vectors, axis=1)
        vectors = vectors[norms > 1.0e-10] / norms[norms > 1.0e-10, None]
        if len(vectors) == 0:
            return 0.0
        probes = _fibonacci_sphere(96)
        covered = np.max(probes @ vectors.T, axis=1) >= math.cos(math.radians(28.0))
        return float(np.mean(covered))

    def _hydrogen_bonds(self, placed: Sequence[np.ndarray]) -> float:
        if not placed:
            return 0.0
        request = self.request
        elements = request.solute_elements + request.solvent.elements * len(placed)
        solvent_atoms = len(request.solvent.elements)
        offset = len(request.solute_elements)
        bonds = list(self._solute_bonds)
        for molecule in range(len(placed)):
            base = offset + molecule * solvent_atoms
            bonds.extend(
                (base + left, base + right)
                for left, right in self._solvent_bonds
            )
        plan = prepare_hydrogen_bond_recognition(
            [atomic_number(symbol) for symbol in elements],
            bonds,
            selector_threshold=0.0,
            minimum_angle_degrees=0.0,
        )
        return continuous_hydrogen_bond_coordination(
            plan,
            np.vstack((request.solute_coordinates_angstrom, *placed)),
            intermolecular_only=True,
        )

    def _saturated(self, steps: Sequence[SeraphStep]) -> bool:
        request = self.request
        coverage_ok = (
            request.surface_coverage_target is None
            or steps[-1].surface_coverage >= float(request.surface_coverage_target)
        )
        if len(steps) < int(request.plateau_window):
            return False
        recent = steps[-int(request.plateau_window) :]
        plateau = all(
            abs(step.delta_interaction_kcal_per_mol)
            <= float(request.energy_plateau_kcal_per_mol)
            for step in recent
        )
        return bool(coverage_ok and plateau)


def _haar_rotation(rng: np.random.Generator) -> np.ndarray:
    return _haar_rotations(rng, 1)[0]


def _haar_rotations(rng: np.random.Generator, count: int) -> np.ndarray:
    """Generate a vectorized batch of Haar-distributed rotation matrices."""

    quaternion = rng.normal(size=(int(count), 4))
    quaternion /= np.linalg.norm(quaternion, axis=1)[:, None]
    w, x, y, z = quaternion.T
    rotations = np.empty((int(count), 3, 3), dtype=float)
    rotations[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotations[:, 0, 1] = 2.0 * (x * y - z * w)
    rotations[:, 0, 2] = 2.0 * (x * z + y * w)
    rotations[:, 1, 0] = 2.0 * (x * y + z * w)
    rotations[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotations[:, 1, 2] = 2.0 * (y * z - x * w)
    rotations[:, 2, 0] = 2.0 * (x * z - y * w)
    rotations[:, 2, 1] = 2.0 * (y * z + x * w)
    rotations[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rotations


def _deterministic_principal_frame(
    coordinates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a sign-canonical, right-handed principal frame."""

    xyz = np.asarray(coordinates, dtype=float)
    center = np.mean(xyz, axis=0)
    centered = xyz - center
    covariance = centered.T @ centered
    values, axes = np.linalg.eigh(covariance)
    if float(np.max(np.abs(values))) <= 1.0e-14:
        return center, np.eye(3)
    order = np.argsort(values)[::-1]
    axes = axes[:, order]
    projected = centered @ axes
    for axis in range(3):
        pivot = int(np.argmax(np.abs(projected[:, axis])))
        if projected[pivot, axis] < 0.0:
            axes[:, axis] *= -1.0
            projected[:, axis] *= -1.0
    if np.linalg.det(axes) < 0.0:
        axes[:, -1] *= -1.0
    return center, axes


def _fibonacci_sphere(count: int) -> np.ndarray:
    index = np.arange(count, dtype=float)
    z = 1.0 - 2.0 * (index + 0.5) / count
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    angle = math.pi * (3.0 - math.sqrt(5.0)) * index
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))


def load_xyz_template(
    path: Path | str,
    *,
    name: str | None = None,
    charges_e: Sequence[float] | None = None,
    charge: int | None = None,
    multiplicity: int | None = None,
) -> SolventTemplate:
    """Load a custom rigid solvent from XYZ without program-specific syntax."""

    source = Path(path).expanduser().resolve()
    elements, coordinates, comment = read_xyz_atoms_coords(source)
    tokens = str(comment).replace(",", " ").split()
    if charge is None:
        charge = int(tokens[0]) if tokens and tokens[0].lstrip("+-").isdigit() else 0
    if multiplicity is None:
        multiplicity = (
            int(tokens[1])
            if len(tokens) > 1 and tokens[1].lstrip("+").isdigit()
            else 1
        )
    charges = (
        np.zeros(len(elements), dtype=float)
        if charges_e is None
        else np.asarray(charges_e, dtype=float)
    )
    if charges_e is None and charge:
        charges[:] = float(charge) / len(elements)
    return SolventTemplate(
        name=name or source.stem,
        elements=tuple(elements),
        coordinates_angstrom=coordinates,
        charges_e=charges,
        charge=int(charge),
        multiplicity=int(multiplicity),
        source=str(source),
    )


def resident_solvent_template(name: str) -> SolventTemplate:
    """Resolve water or a resident GLOB solvent with MATRIX-native charges."""

    requested = str(name).strip().casefold()
    from matrix_zaff import resident_ion

    try:
        ion = resident_ion(requested)
    except KeyError:
        ion = None
    if ion is not None:
        return SolventTemplate(
            name=ion.name,
            elements=(ion.symbol,),
            coordinates_angstrom=np.zeros((1, 3), dtype=float),
            charges_e=np.asarray([float(ion.charge)]),
            charge=ion.charge,
            source=ion.provenance,
        )
    if requested in {"water", "acqua", "h2o"}:
        from matrix_zaff.tip3p_fb import tip3p_fb_parameters

        parameters = tip3p_fb_parameters()
        return SolventTemplate(
            name="water",
            elements=("O", "H", "H"),
            coordinates_angstrom=(
                parameters.reference_geometry_bohr() / 1.8897261254578281
            ),
            charges_e=parameters.charges_e,
            source="MATRIX resident TIP3P-FB",
        )
    from matrix_zaff import glob_solvent_model

    model = glob_solvent_model(requested)
    force_field = model.with_cm5_charges()
    return SolventTemplate(
        name=model.name,
        elements=tuple(atomic_symbol(int(value)) for value in force_field.atomic_numbers),
        coordinates_angstrom=model.reference_coordinates_angstrom,
        charges_e=force_field.cm5_charges_e,
        vdw_radii_angstrom=force_field.vdw_rmin_over_2_angstrom,
        vdw_rmin_half_angstrom=force_field.vdw_rmin_over_2_angstrom,
        vdw_epsilon_kcal_per_mol=force_field.vdw_epsilon_kcal_per_mol,
        source=(
            f"MATRIX resident GLOB/GAFF2/CM5; "
            f"{force_field.provenance.get('cm5_level', 'resident L0')}"
        ),
    )


def load_conformer_library(
    path: Path | str,
    template: SolventTemplate,
    *,
    temperature_kelvin: float = 298.15,
) -> SolventTemplate:
    """Attach a frozen SENTINEL-compatible conformer archive to a solvent."""

    source = Path(path).expanduser().resolve()
    record = json.loads(source.read_text(encoding="utf-8"))
    entries = record.get("conformers") if isinstance(record, dict) else record
    if not isinstance(entries, list) or not entries:
        raise ValueError("SERAPH conformer library is empty")
    coordinates = []
    explicit_weights = []
    energies = []
    for entry in entries:
        if not isinstance(entry, Mapping) or "coordinates_angstrom" not in entry:
            raise ValueError("SERAPH conformer library entry is invalid")
        coordinates.append(
            _array(
                entry["coordinates_angstrom"],
                (len(template.elements), 3),
                "solvent conformer",
            )
        )
        explicit_weights.append(entry.get("weight"))
        energies.append(entry.get("physical_energy_hartree"))
    if all(value is not None for value in explicit_weights):
        weights = np.asarray(explicit_weights, dtype=float)
    elif all(value is not None for value in energies):
        temperature = float(temperature_kelvin)
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("conformer-library temperature must be positive")
        relative = np.asarray(energies, dtype=float)
        relative -= np.min(relative)
        weights = np.exp(
            -relative * 627.5094740631 / (0.00198720425864083 * temperature)
        )
    else:
        weights = np.ones(len(coordinates), dtype=float)
    return SolventTemplate(
        name=template.name,
        elements=template.elements,
        coordinates_angstrom=template.coordinates_angstrom,
        charges_e=template.charges_e,
        vdw_radii_angstrom=template.vdw_radii_angstrom,
        vdw_epsilon_kcal_per_mol=template.vdw_epsilon_kcal_per_mol,
        vdw_rmin_half_angstrom=template.vdw_rmin_half_angstrom,
        charge_widths_angstrom=template.charge_widths_angstrom,
        conformers_angstrom=np.asarray(coordinates, dtype=float),
        conformer_weights=weights,
        charge=template.charge,
        multiplicity=template.multiplicity,
        source=f"{template.source}; conformers={source}",
    )


def _request_dict(request: SeraphRequest) -> dict[str, Any]:
    result = {
        "schema": request.schema,
        "solute_elements": list(request.solute_elements),
        "solute_coordinates_angstrom": request.solute_coordinates_angstrom.tolist(),
        "solute_charges_e": request.solute_charges_e.tolist(),
        "solvent": {
            "name": request.solvent.name,
            "elements": list(request.solvent.elements),
            "coordinates_angstrom": request.solvent.coordinates_angstrom.tolist(),
            "charges_e": request.solvent.charges_e.tolist(),
            "vdw_radii_angstrom": request.solvent.vdw_radii_angstrom.tolist(),
            "vdw_epsilon_kcal_per_mol": (
                request.solvent.vdw_epsilon_kcal_per_mol.tolist()
            ),
            "vdw_rmin_half_angstrom": (
                request.solvent.vdw_rmin_half_angstrom.tolist()
            ),
            "charge_widths_angstrom": request.solvent.charge_widths_angstrom.tolist(),
            "conformer_library": {
                "count": int(len(request.solvent.conformers_angstrom)),
                "weights": request.solvent.conformer_weights.tolist(),
                "sha256": hashlib.sha256(
                    request.solvent.conformers_angstrom.tobytes(order="C")
                ).hexdigest(),
            },
            "charge": request.solvent.charge,
            "multiplicity": request.solvent.multiplicity,
            "source": request.solvent.source,
        },
        **{
            key: value
            for key, value in asdict(request).items()
            if key
            not in {
                "solute_elements",
                "solute_coordinates_angstrom",
                "solute_charges_e",
                "solvent",
                "prebuilt_solvent_coordinates_angstrom",
            }
        },
    }
    if request.prebuilt_solvent_coordinates_angstrom is not None:
        bulk = np.asarray(request.prebuilt_solvent_coordinates_angstrom, dtype=float)
        result["prebuilt_solvent"] = {
            "molecule_count": int(len(bulk)),
            "shape": list(bulk.shape),
            "sha256": hashlib.sha256(bulk.tobytes(order="C")).hexdigest(),
        }
    return result


def write_seraph_build(build: SeraphBuild, directory: Path | str) -> dict[str, str]:
    """Write final XYZ, growth trajectory, diagnostics and handoff manifest."""

    target = Path(directory).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    final_xyz = target / "seraph-final.xyz"
    trajectory_xyz = target / "seraph-growth.xyz"
    manifest_path = target / "seraph-build.json"
    diagnostics_path = target / "seraph-steps.json"
    _write_xyz(
        final_xyz,
        build.combined_elements,
        build.combined_coordinates_angstrom,
        f"SERAPH {build.termination}; solvent molecules={build.molecule_count}",
    )
    with trajectory_xyz.open("w", encoding="utf-8") as handle:
        steps_by_index = {step.index: step for step in build.steps}
        for index, coordinates in zip(
            build.frame_indices, build.frames_angstrom, strict=True
        ):
            step = steps_by_index[index]
            elements = (
                build.request.solute_elements
                + build.request.solvent.elements * index
            )
            _write_xyz_frame(
                handle,
                elements,
                coordinates,
                (
                    f"SERAPH step={index} Einter={step.interaction_kcal_per_mol:.8f} "
                    f"coverage={step.surface_coverage:.6f}"
                ),
            )
    diagnostics_path.write_text(
        json.dumps([asdict(step) for step in build.steps], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": build.schema,
        "request": _request_dict(build.request),
        "termination": build.termination,
        "molecule_count": build.molecule_count,
        "wall_center_angstrom": build.wall_center_angstrom.tolist(),
        "wall_semiaxes_angstrom": build.wall_semiaxes_angstrom.tolist(),
        "wall_rotation": build.wall_rotation.tolist(),
        "handoff": dict(build.handoff),
        "artifacts": {
            "final_xyz": str(final_xyz),
            "trajectory_xyz": str(trajectory_xyz),
            "diagnostics": str(diagnostics_path),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "manifest": str(manifest_path),
        "final_xyz": str(final_xyz),
        "trajectory_xyz": str(trajectory_xyz),
        "diagnostics": str(diagnostics_path),
    }


def _write_xyz(
    path: Path, elements: Sequence[str], coordinates: np.ndarray, comment: str
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        _write_xyz_frame(handle, elements, coordinates, comment)


def _write_xyz_frame(
    handle: Any, elements: Sequence[str], coordinates: np.ndarray, comment: str
) -> None:
    handle.write(f"{len(elements)}\n{comment}\n")
    for symbol, xyz in zip(elements, np.asarray(coordinates), strict=True):
        handle.write(f"{symbol:<3s} {xyz[0]: .12f} {xyz[1]: .12f} {xyz[2]: .12f}\n")
