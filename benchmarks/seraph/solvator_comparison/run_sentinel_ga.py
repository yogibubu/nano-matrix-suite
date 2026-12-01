"""Run the simultaneous SENTINEL first-shell arm of the SOLVATOR comparison."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Mapping

import numpy as np


ROOT = Path(
    os.environ.get("MATRIX_ROOT", Path(__file__).resolve().parents[3])
).expanduser().resolve()
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))
if os.environ.get("MATRIX_SENTINEL_SRC"):
    sys.path.insert(0, str(Path(os.environ["MATRIX_SENTINEL_SRC"]).resolve()))

from matrix_cypher import (  # noqa: E402
    cluster_exploration_samples,
    cluster_phase_space,
    mixed_coordinate_embedding,
    reduce_optimized_structure_records,
)
from matrix_chem import (  # noqa: E402
    Structure,
    perceive_aromatic_ring_atoms,
    prepare_hydrogen_bond_recognition,
    read_xyz_atoms_coords,
    rotational_constants_MHz,
    rotation_matrix_from_vector,
    rotation_vector_from_matrix,
    validate_rigid_geometry,
)
from matrix_chem.topology.covalent_radii import covalent_radius  # noqa: E402
from matrix_chem.topology.elements import atomic_number  # noqa: E402
from matrix_chem.topology.metals import METAL_ATOMIC_NUMBERS  # noqa: E402
from matrix_chem.topology.vdw_radii import (  # noqa: E402
    descriptor_vdw_radius,
    uff_vdw_radius,
    uff_well_depth_kcal,
)
from matrix_link import (  # noqa: E402
    DockingContact,
    fit_rigid_docking_contacts,
    two_contact_closure_directions,
)
from matrix_sentinel import (  # noqa: E402
    aromatic_ring_hydrogen_bond_interactions,
    GeneticObjective,
    GeneticStrategy,
    InteractionOrientationSite,
    PointEvaluation,
    directional_pose_seeds,
    feature_constraint_violation,
    feature_objective_hartree,
    feature_objective_hartree_batch,
    hydrogen_bond_interaction_score,
    incremental_block_population,
    interfragment_clash_violations_batch,
    interaction_orientation_signature,
    molecular_integrity_report,
    orientation_migration,
    orientation_stratified_population,
    pi_center_hydrogen_bond_interactions,
)
from matrix_sentinel.genetic import (  # noqa: E402
    latin_hypercube_population,
    site_guided_population,
)
from matrix_zaff import (  # noqa: E402
    DirectionalExpPETypeLibrary,
    all_pair_candidate_csr,
    batch_candidate_interactions,
    batch_paired_candidate_interactions,
    cached_gfnff_fragment_metadata,
    compile_gfnff_exppe_pair_table,
    compile_uff_exppe_pair_table,
    ellipsoidal_molecular_constraint_violation,
    ellipsoidal_molecular_constraint_violations,
    ellipsoidal_repulsive_site_boundary,
    load_gfnff_parameter_bundle,
    resolve_zaff_monomer,
)
from matrix_epoc.cpcm import CPCMConfinement, CPCMReactionField  # noqa: E402

from matrix_seraph import (  # noqa: E402
    GasPhaseClusterModel,
    SolutionFirstShellModel,
    fragment_contact_connectivity_violations,
    fragment_centroid_distance_violations,
    load_xyz_template,
    resident_solvent_template,
)


CASES = {
    "imidazole": 3,
    "uracil": 5,
    "2-thiouracil": 5,
    "alpha-pinene": 1,
    "camphor": 3,
}

_POSE_SECTOR = re.compile(r"-p\d+-a\d+")


def _canonical_family_key(record: Mapping[str, object]) -> str:
    """Return the chemistry-level family key used for final medoid retention."""
    motif = str(record.get("experimental_motif_signature", "") or "")
    orientation = str(
        record.get(
            "initial_interaction_orientation_signature",
            record.get("interaction_orientation_signature", ""),
        )
        or ""
    )
    orientation = _POSE_SECTOR.sub("", orientation)
    return "|".join(sorted(token for token in (motif + "|" + orientation).split("|") if token)) or "unassigned"


def _retain_family_medoids(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """Keep one existing CYPHER geometric medoid per chemical family.

    ``cypher_member_count`` identifies the medoid cluster supporting each
    record.  Ties are resolved by absolute physical energy, then by stable
    record order.  This is deliberately after CYPHER's geometric reduction.
    """
    groups: dict[str, list[tuple[int, dict[str, object]]]] = {}
    for index, record in enumerate(records):
        groups.setdefault(_canonical_family_key(record), []).append((index, record))
    selected: list[dict[str, object]] = []
    for family, members in sorted(groups.items()):
        index, medoid = max(
            members,
            key=lambda item: (
                int(item[1].get("cypher_member_count", 0)),
                -float(item[1].get("physical_energy_hartree", 0.0)),
                -item[0],
            ),
        )
        result = dict(medoid)
        result["cypher_family_key"] = family
        result["cypher_family_medoid"] = True
        result["cypher_family_member_count"] = len(members)
        selected.append(result)
    return selected
EXPERIMENTAL_REFERENCES = {
    "uracil": {
        "citation": (
            "J. C. Lopez et al., Phys. Chem. Chem. Phys. 12 "
            "(2010) 14128-14134"
        ),
        "doi": "10.1039/C0CP00665C",
        "target": "gas-phase uracil-water monohydrate (uw1)",
        "observed_conformers": 1,
        "observed_motif": (
            "cyclic N-H_NB...O_w and H_w...O=C2 bifunctional "
            "hydrogen bonding"
        ),
        "rotational_constants_ground_state_mhz": {
            "A0": 3687.32760,
            "B0": 976.17712,
            "C0": 772.633766,
        },
    },
    "2-thiouracil": {
        "citation": (
            "C. Puzzarini et al., Phys. Chem. Chem. Phys. 15 "
            "(2013) 16965-16975"
        ),
        "doi": "10.1039/C3CP52347K",
        "target": "isolated 2-thiouracil monomer",
        "rotational_constants_ground_state_mhz": {
            "A0": 3555.18805,
            "B0": 1314.86002,
            "C0": 960.03086,
        },
        "scope_note": (
            "Monomer microwave reference; it does not contain experimental "
            "hydrate assignments."
        ),
    },
    "alpha-pinene": {
        "citation": (
            "A. S. Hazrah et al., J. Phys. Chem. Lett. 16 "
            "(2025) 7359-7368"
        ),
        "doi": "10.1021/acs.jpclett.5c01207",
        "target": "gas-phase alpha-pinene-water monohydrate",
        "observed_conformers": 2,
        "observed_families": ("anti", "syn"),
        "experimental_relative_abundance_percent": {
            "anti": 80.1,
            "syn": 19.9,
        },
        "scope_note": (
            "Both observed families are dominated by a soft O-H...alkene-pi "
            "contact and exhibit large-amplitude water motion."
        ),
    },
    "camphor": {
        "citation": (
            "C. Perez et al., J. Phys. Chem. Lett. 7 (2016) 154-160"
        ),
        "doi": "10.1021/acs.jpclett.5b02541",
        "target": "gas-phase camphor-water clusters with one to three waters",
        "observed_conformers_by_water_count": {
            "1": ("1w(I)", "1w(II)"),
            "2": ("2w(I)", "2w(II)"),
            "3": ("3w",),
        },
        "scope_note": (
            "Experimental r0 structures and rotational constants are "
            "validation targets only and are not used to seed the GA."
        ),
    },
}
ELLIPSOID_SEMIAXES_ANGSTROM = {
    "imidazole": np.asarray((5.99, 6.52, 4.56)),
    "uracil": np.asarray((6.76, 6.76, 4.56)),
    "2-thiouracil": np.asarray((7.60, 6.76, 4.56)),
    "alpha-pinene": np.asarray((7.60, 7.60, 5.40)),
    "camphor": np.asarray((7.60, 7.60, 5.40)),
}
CAVITY_PADDING_ANGSTROM = float(
    os.environ.get("SERAPH_BENCHMARK_CAVITY_PADDING_ANGSTROM", "0.0")
)
CAVITY_SHELL_COUNT = int(
    os.environ.get("SERAPH_BENCHMARK_CAVITY_SHELL_COUNT", "2")
)
if CAVITY_SHELL_COUNT < 1:
    raise ValueError("SERAPH_BENCHMARK_CAVITY_SHELL_COUNT must be >= 1")
CAVITATION_SURFACE_TENSION_KCAL_MOL_A2 = float(
    os.environ.get("SERAPH_BENCHMARK_CAVITATION_SURFACE_TENSION_KCAL_MOL_A2", "0.005")
)
if CAVITATION_SURFACE_TENSION_KCAL_MOL_A2 < 0.0:
    raise ValueError("cavitation surface tension must be non-negative")
CAVITY_DELTA_VDW_FACTOR = float(
    os.environ.get("SERAPH_BENCHMARK_CAVITY_DELTA_VDW_FACTOR", "1.0")
)
if CAVITY_DELTA_VDW_FACTOR < 0.0:
    raise ValueError("cavity delta/vdW factor must be non-negative")
CAVITY_TARGET = os.environ.get(
    "SERAPH_BENCHMARK_CAVITY_TARGET", "first-shell"
).strip().lower()
if CAVITY_TARGET not in {"solute", "first-shell"}:
    raise ValueError(
        "SERAPH_BENCHMARK_CAVITY_TARGET must be 'solute' or 'first-shell'"
    )
EXPLICIT_SOLUTE_PI_GROUPS = {
    # Zero-based C2=C3 atom indices in the SI geometry.
    "alpha-pinene": ((1, 2),),
}
GAS_PHASE_MAXIMUM_CENTROID_DISTANCE_ANGSTROM = float(
    os.environ.get("SERAPH_BENCHMARK_GAS_MAX_CENTROID_DISTANCE_ANGSTROM", "12.0")
)
GAS_PHASE_NONCOVALENT_CONTACT_SCALE = float(
    os.environ.get("SERAPH_BENCHMARK_GAS_NONCOVALENT_CONTACT_SCALE", "1.15")
)
BOHR_PER_ANGSTROM = 1.8897261254578281
HARTREE_TO_KCAL_PER_MOL = 627.5094740631
REFERENCE_DISTANCE_ANGSTROM = 2.70
REQUIRED_COVERAGE = 0.50
EXPERIMENT_PROFILE = os.environ.get(
    "SERAPH_BENCHMARK_PROFILE", "first-shell-confined"
).strip().lower()
if EXPERIMENT_PROFILE not in {
    "gas-phase",
    "first-shell-confined",
    "first-shell-cpcm",
    "first-shell-onsager",
    "first-shell-broad-wall",
}:
    raise ValueError(
        "SERAPH_BENCHMARK_PROFILE must be gas-phase, "
        "first-shell-confined, first-shell-cpcm, first-shell-onsager, or first-shell-broad-wall"
    )
PHYSICAL_MODEL = (
    GasPhaseClusterModel(
        maximum_fragment_centroid_distance_angstrom=(
            GAS_PHASE_MAXIMUM_CENTROID_DISTANCE_ANGSTROM
        ),
        noncovalent_contact_scale=GAS_PHASE_NONCOVALENT_CONTACT_SCALE,
    )
    if EXPERIMENT_PROFILE == "gas-phase"
    else SolutionFirstShellModel()
    if EXPERIMENT_PROFILE in {"first-shell-cpcm", "first-shell-onsager", "first-shell-broad-wall"}
    else None
)
HBOND_SAMPLING_POLICY = os.environ.get(
    "SERAPH_BENCHMARK_HBOND_SAMPLING_POLICY",
    "atomic+pi"
    if isinstance(PHYSICAL_MODEL, SolutionFirstShellModel)
    else "off",
).strip().lower()
if "SERAPH_BENCHMARK_USE_SOLVENT_CHAIN_FITNESS" in os.environ:
    HBOND_SAMPLING_POLICY = (
        "atomic+pi"
        if os.environ["SERAPH_BENCHMARK_USE_SOLVENT_CHAIN_FITNESS"]
        .strip()
        .lower()
        not in {"0", "false", "no", "off"}
        else "off"
    )
if HBOND_SAMPLING_POLICY == "atomic+ring":
    HBOND_SAMPLING_POLICY = "atomic+pi"
if HBOND_SAMPLING_POLICY not in {"off", "atomic", "atomic+pi"}:
    raise ValueError(
        "SERAPH_BENCHMARK_HBOND_SAMPLING_POLICY must be off, atomic, or atomic+pi"
    )
USE_HYDROGEN_BOND_FITNESS = HBOND_SAMPLING_POLICY != "off"
XB_FITNESS_REQUESTED = os.environ.get(
    "SERAPH_BENCHMARK_USE_XB_FITNESS", "1"
).strip().lower() not in {"0", "false", "no", "off"}
INITIALIZATION_PROVIDER = os.environ.get(
    "SERAPH_BENCHMARK_INITIALIZATION_PROVIDER",
    os.environ.get("SERAPH_BENCHMARK_INITIALIZATION_MODE", "hybrid"),
).strip().lower()
if INITIALIZATION_PROVIDER not in {
    "random",
    "latin-hypercube",
    "hypercube",
    "docking",
    "hybrid",
    "orientation-stratified",
}:
    raise ValueError(
        "SERAPH_BENCHMARK_INITIALIZATION_PROVIDER must be random, "
        "latin-hypercube, docking, hybrid, or orientation-stratified"
    )
GUIDED_FRACTION = {
    "random": 0.0,
    "latin-hypercube": 0.0,
    "hypercube": 0.0,
    "docking": 1.0,
    "hybrid": 0.75,
    "orientation-stratified": 0.75,
}[INITIALIZATION_PROVIDER]
ORIENTATION_COVERAGE = os.environ.get(
    "SERAPH_BENCHMARK_ORIENTATION_COVERAGE", "1"
).strip().lower() not in {"0", "false", "no", "off"}
ORIENTATION_AZIMUTH_SECTORS = int(
    os.environ.get("SERAPH_BENCHMARK_ORIENTATION_AZIMUTH_SECTORS", "8")
)
if ORIENTATION_AZIMUTH_SECTORS < 2:
    raise ValueError("orientation coverage needs at least two azimuth sectors")
HANDOFF_PROTOCOL = os.environ.get(
    "SERAPH_BENCHMARK_HANDOFF_PROTOCOL", "l0-screen"
).strip().lower()
if HANDOFF_PROTOCOL not in {
    "l0-screen",
    "gfnff-optimize",
    "zaff-fast-optimize",
}:
    raise ValueError(
        "SERAPH_BENCHMARK_HANDOFF_PROTOCOL must be l0-screen, "
        "gfnff-optimize, or zaff-fast-optimize"
    )
USE_SOLUTE_COVERAGE_FITNESS = os.environ.get(
    "SERAPH_BENCHMARK_USE_SOLUTE_COVERAGE_FITNESS", "1"
).strip().lower() not in {"0", "false", "no", "off"}
USE_NETWORK_COMPLETENESS_FITNESS = os.environ.get(
    "SERAPH_BENCHMARK_USE_NETWORK_COMPLETENESS_FITNESS", "1"
).strip().lower() not in {"0", "false", "no", "off"}
ENFORCE_DIRECT_SHELL = os.environ.get(
    "SERAPH_BENCHMARK_ENFORCE_DIRECT_SHELL", "1"
).strip().lower() not in {"0", "false", "no", "off"}
if isinstance(PHYSICAL_MODEL, GasPhaseClusterModel):
    USE_SOLUTE_COVERAGE_FITNESS = False
    ENFORCE_DIRECT_SHELL = False
elif isinstance(PHYSICAL_MODEL, SolutionFirstShellModel):
    USE_SOLUTE_COVERAGE_FITNESS = True
    ENFORCE_DIRECT_SHELL = True
PARETO_FITNESS_POLICY = {
    "physical_energy": "minimize",
    "hydrogen_bond_network": (
        "maximize (soft; " + HBOND_SAMPLING_POLICY + ")"
        if USE_HYDROGEN_BOND_FITNESS
        else "disabled"
    ),
    "direct_shell_coverage": (
        "maximize" if USE_SOLUTE_COVERAGE_FITNESS else "disabled"
    ),
    "solvent_chain_coverage": (
        "maximize; every rewarded solvent lies on a path between two "
        "distinct solute donor and/or acceptor sites"
        if USE_HYDROGEN_BOND_FITNESS
        else "disabled"
    ),
    "noncovalent_network_completeness": (
        "maximize (soft; direct anchors, connected solvent fraction, "
        "distinct solute sites, optional cycle closure)"
        if USE_NETWORK_COMPLETENESS_FITNESS
        else "disabled"
    ),
    "halogen_bond_network": (
        "maximize (soft; automatic XB)" if XB_FITNESS_REQUESTED else "disabled"
    ),
    # The network penalty is a feasibility term.  It must not be promoted to
    # an independent Pareto coordinate, otherwise a dangling solvent branch
    # could survive by trading penalty against energy or H-bond score.
    "solvent_network_penalty": (
        "hard feasibility constraint"
        if ENFORCE_DIRECT_SHELL
        else "gas fragment connectivity/dissociation constraint"
    ),
    "wall": (
        "CPCM/confinement contribution to physical energy"
        if isinstance(PHYSICAL_MODEL, SolutionFirstShellModel)
        else "anti-dissociation guard only"
    ),
    "cavitation_surface_area": (
        "analytic ellipsoid area only for flexible-solute/conformation moves; "
        "constant profile term for rigid solute-solvent GA"
    ),
}
POPULATION_SIZE_OVERRIDE = os.environ.get("SERAPH_BENCHMARK_POPULATION_SIZE")
OFFSPRING_SIZE_OVERRIDE = os.environ.get("SERAPH_BENCHMARK_OFFSPRING_SIZE")
MINIMUM_POPULATION_SIZE = int(
    os.environ.get("SERAPH_BENCHMARK_MINIMUM_POPULATION_SIZE", "64")
)
MAXIMUM_POPULATION_SIZE = int(
    os.environ.get("SERAPH_BENCHMARK_MAXIMUM_POPULATION_SIZE", "256")
)
POPULATION_PER_ACTIVE_VARIABLE = float(
    os.environ.get("SERAPH_BENCHMARK_POPULATION_PER_VARIABLE", "8.0")
)
OFFSPRING_FRACTION = float(
    os.environ.get("SERAPH_BENCHMARK_OFFSPRING_FRACTION", "0.75")
)
MINIMUM_POPULATION_TURNOVERS = float(
    os.environ.get("SERAPH_BENCHMARK_MINIMUM_POPULATION_TURNOVERS", "150")
)
DEPTH_CHECK_TURNOVERS = float(
    os.environ.get("SERAPH_BENCHMARK_DEPTH_CHECK_TURNOVERS", "75")
)
DEPTH_CYPHER_MIN_RMSD_ANGSTROM = float(
    os.environ.get("SERAPH_BENCHMARK_DEPTH_CYPHER_MIN_RMSD_ANGSTROM", "0.35")
)
DEPTH_CYPHER_MAX_RMSD_ANGSTROM = float(
    os.environ.get("SERAPH_BENCHMARK_DEPTH_CYPHER_MAX_RMSD_ANGSTROM", "2.0")
)
if (
    DEPTH_CYPHER_MIN_RMSD_ANGSTROM <= 0.0
    or DEPTH_CYPHER_MAX_RMSD_ANGSTROM < DEPTH_CYPHER_MIN_RMSD_ANGSTROM
):
    raise ValueError(
        "SERAPH depth CYPHER RMSD bounds must be positive and ordered"
    )
DEPTH_STABLE_CHECKS = int(
    os.environ.get("SERAPH_BENCHMARK_DEPTH_STABLE_CHECKS", "3")
)
MAXIMUM_GENERATIONS = int(
    os.environ.get("SERAPH_BENCHMARK_MAXIMUM_GENERATIONS", "3200")
)
ALLOW_UNDERBUDGET = os.environ.get(
    "SERAPH_BENCHMARK_ALLOW_UNDERBUDGET", "0"
).strip().lower() in {"1", "true", "yes", "on"}
GENERATIONS_PER_ACTIVE_VARIABLE = float(
    os.environ.get("SERAPH_BENCHMARK_GENERATIONS_PER_ACTIVE_VARIABLE", "8.0")
)
SOLUTION_POPULATION_SIZE = int(
    os.environ.get("SERAPH_BENCHMARK_SOLUTION_POPULATION_SIZE", "64")
)
SOLUTION_MAX_GENERATIONS_SMALL = int(
    os.environ.get("SERAPH_BENCHMARK_SOLUTION_MAX_GENERATIONS_SMALL", "300")
)
SOLUTION_MAX_GENERATIONS_LARGE = int(
    os.environ.get("SERAPH_BENCHMARK_SOLUTION_MAX_GENERATIONS_LARGE", "200")
)
SOLUTION_MINIMUM_TURNOVERS = float(
    os.environ.get("SERAPH_BENCHMARK_SOLUTION_MINIMUM_TURNOVERS", "75")
)
LARGE_CLUSTER_WATER_COUNT = int(
    os.environ.get("SERAPH_BENCHMARK_LARGE_CLUSTER_WATER_COUNT", "4")
)
LARGE_CLUSTER_MAXIMUM_GENERATIONS = int(
    os.environ.get("SERAPH_BENCHMARK_LARGE_CLUSTER_MAXIMUM_GENERATIONS", "1200")
)
LARGE_CLUSTER_POPULATION_PER_VARIABLE = float(
    os.environ.get("SERAPH_BENCHMARK_LARGE_CLUSTER_POPULATION_PER_VARIABLE", "4.0")
)
LARGE_CLUSTER_MINIMUM_TURNOVERS = float(
    os.environ.get("SERAPH_BENCHMARK_LARGE_CLUSTER_MINIMUM_TURNOVERS", "75")
)
DEPTH_ENERGY_WINDOW_KCAL_MOL = float(
    os.environ.get("SERAPH_BENCHMARK_DEPTH_ENERGY_WINDOW_KCAL_MOL", "5.0")
)
DEPTH_MAX_ENERGY_IMPROVEMENT_KCAL_MOL = float(
    os.environ.get("SERAPH_BENCHMARK_DEPTH_MAX_ENERGY_IMPROVEMENT_KCAL_MOL", "0.25")
)
REPLICAS = int(os.environ.get("SERAPH_BENCHMARK_GA_REPLICAS", "4"))
INCREMENTAL_SCAN = os.environ.get(
    "SERAPH_BENCHMARK_INCREMENTAL_SCAN", "1"
).strip().lower() not in {"0", "false", "no", "off"}
INHERITED_FRACTION = float(
    os.environ.get("SERAPH_BENCHMARK_INHERITED_FRACTION", "0.50")
)
BLOCK_RESET_PROBABILITY = float(
    os.environ.get("SERAPH_BENCHMARK_BLOCK_RESET_PROBABILITY", "0.08")
)
COLLECTIVE_POSE_PROBABILITY = float(
    os.environ.get("SERAPH_BENCHMARK_COLLECTIVE_POSE_PROBABILITY", "0.12")
)
SEED = int(os.environ.get("SERAPH_BENCHMARK_SEED", "20260729"))
HBOND_DISTANCE_CUTOFF_ANGSTROM = float(
    os.environ.get("SERAPH_BENCHMARK_HBOND_DISTANCE_CUTOFF_ANGSTROM", "2.5")
)
HBOND_DISTANCE_WIDTH_ANGSTROM = float(
    os.environ.get("SERAPH_BENCHMARK_HBOND_DISTANCE_WIDTH_ANGSTROM", "0.2")
)
HBOND_ANGLE_WIDTH_DEGREES = float(
    os.environ.get("SERAPH_BENCHMARK_HBOND_ANGLE_WIDTH_DEGREES", "25.0")
)
HBOND_PI_NORMAL_WIDTH_DEGREES = float(
    os.environ.get("SERAPH_BENCHMARK_HBOND_PI_NORMAL_WIDTH_DEGREES", "30.0")
)

if POPULATION_SIZE_OVERRIDE is not None and int(POPULATION_SIZE_OVERRIDE) < 2:
    raise ValueError("SERAPH_BENCHMARK_POPULATION_SIZE must be at least 2")
if OFFSPRING_SIZE_OVERRIDE is not None and int(OFFSPRING_SIZE_OVERRIDE) < 1:
    raise ValueError("SERAPH_BENCHMARK_OFFSPRING_SIZE must be at least 1")
if MINIMUM_POPULATION_SIZE < 2 or MAXIMUM_POPULATION_SIZE < MINIMUM_POPULATION_SIZE:
    raise ValueError("invalid SERAPH population-size bounds")
if POPULATION_PER_ACTIVE_VARIABLE <= 0.0 or OFFSPRING_FRACTION <= 0.0:
    raise ValueError("SERAPH population and offspring scales must be positive")
if MINIMUM_POPULATION_TURNOVERS <= 0.0 or MAXIMUM_GENERATIONS < 1:
    raise ValueError("SERAPH search budget must be positive")
if (
    HBOND_DISTANCE_CUTOFF_ANGSTROM <= 0.0
    or HBOND_DISTANCE_WIDTH_ANGSTROM <= 0.0
    or HBOND_ANGLE_WIDTH_DEGREES <= 0.0
    or HBOND_PI_NORMAL_WIDTH_DEGREES <= 0.0
):
    raise ValueError("hydrogen-bond kernel distances and widths must be positive")
XTB = shutil.which("xtb") or "/opt/homebrew/bin/xtb"
SEARCH_MODEL = os.environ.get("SERAPH_BENCHMARK_SEARCH_MODEL", "gfnff").strip().lower()
if SEARCH_MODEL not in {"gfnff", "gfn2", "zaff-rigid"}:
    raise ValueError(
        "SERAPH_BENCHMARK_SEARCH_MODEL must be 'gfnff', 'gfn2', or "
        "'zaff-rigid'"
    )
if HANDOFF_PROTOCOL == "zaff-fast-optimize" and SEARCH_MODEL != "zaff-rigid":
    raise ValueError(
        "zaff-fast-optimize requires SERAPH_BENCHMARK_SEARCH_MODEL=zaff-rigid"
    )
ZAFF_RADIAL_EVALUATION = os.environ.get(
    "SERAPH_BENCHMARK_ZAFF_RADIAL_EVALUATION", "analytic"
).strip().lower()
if ZAFF_RADIAL_EVALUATION not in {"analytic", "lookup"}:
    raise ValueError(
        "SERAPH_BENCHMARK_ZAFF_RADIAL_EVALUATION must be 'analytic' or "
        "'lookup'"
    )
ZAFF_PARAMETER_SOURCE = os.environ.get(
    "SERAPH_BENCHMARK_ZAFF_PARAMETER_SOURCE", "gfnff"
).strip().lower()
if ZAFF_PARAMETER_SOURCE not in {"uff", "gfnff"}:
    raise ValueError(
        "SERAPH_BENCHMARK_ZAFF_PARAMETER_SOURCE must be 'uff' or 'gfnff'"
    )
ZAFF_CHARGE_SOURCE = os.environ.get(
    "SERAPH_BENCHMARK_ZAFF_CHARGE_SOURCE", "cm5"
).strip().lower()
if ZAFF_CHARGE_SOURCE not in {"cm5", "gfnff"}:
    raise ValueError("SERAPH_BENCHMARK_ZAFF_CHARGE_SOURCE must be 'cm5' or 'gfnff'")
CM5_MONOMER_LIBRARY_OVERRIDE = os.environ.get(
    "SERAPH_BENCHMARK_CM5_MONOMER_LIBRARY"
)
ZAFF_DIRECTIONAL_LIBRARY_PATH = os.environ.get(
    "SERAPH_BENCHMARK_ZAFF_DIRECTIONAL_LIBRARY"
)
SEARCH_MODEL_LABEL = {
    "gfnff": "GFN-FF",
    "gfn2": "GFN2-xTB",
    "zaff-rigid": f"ZAFF rigid point-charge/{ZAFF_PARAMETER_SOURCE.upper()}→Exp-PE",
}[SEARCH_MODEL]
XTB_WORKERS = int(os.environ.get("SERAPH_BENCHMARK_XTB_WORKERS", "4"))
OPTIMIZATION_STARTS = int(
    os.environ.get(
        "SERAPH_BENCHMARK_OPTIMIZATION_STARTS",
        os.environ.get("SERAPH_BENCHMARK_LOCAL_REFINEMENT_STARTS", "24"),
    )
)
RETAINED_MINIMA = int(
    os.environ.get("SERAPH_BENCHMARK_RETAINED_MINIMA", "24")
)
LOCAL_REFINEMENT_MAX_EVALUATIONS = 1600
REFINEMENT_ENERGY_WINDOW_KCAL_MOL = float(
    os.environ.get("SERAPH_BENCHMARK_REFINEMENT_WINDOW_KCAL_MOL", "15.0")
)
RETENTION_MODE = os.environ.get(
    "SERAPH_BENCHMARK_RETENTION_MODE", "count"
).strip().lower()
if RETENTION_MODE not in {"count", "energy-window"}:
    raise ValueError(
        "SERAPH_BENCHMARK_RETENTION_MODE must be 'count' or 'energy-window'"
    )
RETENTION_POLICY = os.environ.get(
    "SERAPH_BENCHMARK_RETENTION_POLICY", "thermodynamic"
).strip().lower()
if RETENTION_POLICY not in {
    "thermodynamic",
    "pareto-experimental",
    "hybrid",
}:
    raise ValueError(
        "SERAPH_BENCHMARK_RETENTION_POLICY must be thermodynamic, "
        "pareto-experimental, or hybrid"
    )
MAXIMUM_EXPERIMENTAL_MINIMA = int(
    os.environ.get("SERAPH_BENCHMARK_MAXIMUM_EXPERIMENTAL_MINIMA", "12")
)
EXPERIMENT_TARGET = os.environ.get(
    "SERAPH_BENCHMARK_EXPERIMENT_TARGET",
    "solution-shell"
    if isinstance(PHYSICAL_MODEL, SolutionFirstShellModel)
    else "gas-cluster",
).strip().lower()
REQUESTED_CASES = tuple(
    value.strip()
    for value in os.environ.get("SERAPH_BENCHMARK_CASES", ",".join(CASES)).split(",")
    if value.strip()
)
MAXIMUM_WATER_COUNT = (
    int(os.environ["SERAPH_BENCHMARK_MAX_WATER_COUNT"])
    if os.environ.get("SERAPH_BENCHMARK_MAX_WATER_COUNT")
    else None
)


def _solute_path(name: str) -> Path:
    override = os.environ.get("SERAPH_BENCHMARK_SOLUTE_XYZ")
    if override:
        return Path(override).expanduser().resolve()
    if name == "alpha-pinene":
        return ROOT / "benchmarks/seraph/alpha_pinene_water/alpha_pinene.xyz"
    if name == "camphor":
        return ROOT / "benchmarks/seraph/camphor_water/camphor.xyz"
    return (
        ROOT
        / "packages/matrix-morpheus/src/matrix_morpheus/data/se_geometries/xyz"
        / f"{name}.xyz"
    )


def _solute_pi_groups(name: str) -> tuple[tuple[int, ...], ...]:
    """Return zero-based pi acceptors from a general JSON override or defaults."""
    raw = os.environ.get("SERAPH_BENCHMARK_SOLUTE_PI_GROUPS_JSON")
    selected: object = EXPLICIT_SOLUTE_PI_GROUPS.get(name, ())
    if raw:
        payload = json.loads(raw)
        selected = (
            payload.get(name, payload.get("*", ()))
            if isinstance(payload, dict)
            else payload
        )
    try:
        groups = tuple(tuple(int(atom) for atom in group) for group in selected)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "SERAPH_BENCHMARK_SOLUTE_PI_GROUPS_JSON must contain arrays of "
            "zero-based atom-index arrays"
        ) from exc
    if any(
        len(group) < 2
        or len(set(group)) != len(group)
        or min(group) < 0
        for group in groups
    ):
        raise ValueError(
            "each solute pi group needs at least two distinct non-negative atoms"
        )
    return groups


def _charges_path(name: str) -> Path:
    return ROOT / "benchmarks/seraph/microsolvation" / f"{name}_cm5_mayer.json"


def _cm5_monomer_charges(name: str) -> np.ndarray:
    if CM5_MONOMER_LIBRARY_OVERRIDE:
        payload = json.loads(
            Path(CM5_MONOMER_LIBRARY_OVERRIDE)
            .expanduser()
            .read_text(encoding="utf-8")
        )
        fragment = payload.get("fragments", {}).get(name)
        if fragment is None:
            raise KeyError(f"CM5 monomer charges are missing for {name!r}")
        values = fragment["cm5_charges_e"]
    else:
        values = resolve_zaff_monomer(
            name,
            require_definitive=True,
        )["intrinsic_cm5_charges_e"]
    charges = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(charges)):
        raise ValueError(f"invalid CM5 monomer charges for {name!r}")
    return charges


def _adaptive_cavity_geometry(
    solute: np.ndarray,
    solute_elements: tuple[str, ...],
    solvent,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build a cavity from solute principal axes and solvent vdW padding."""

    center = np.mean(solute, axis=0)
    relative = np.asarray(solute, dtype=float) - center
    weights = np.asarray(
        [max(atomic_number(symbol) or 1, 1) for symbol in solute_elements],
        dtype=float,
    )
    covariance = (relative * weights[:, None]).T @ relative / np.sum(weights)
    eigenvalues, rotation = np.linalg.eigh(covariance)
    rotation = rotation[:, np.argsort(eigenvalues)[::-1]]
    if np.linalg.det(rotation) < 0.0:
        rotation[:, -1] *= -1.0
    projected = relative @ rotation
    spans = np.max(projected, axis=0) - np.min(projected, axis=0)
    solvent_radii = [
        descriptor_vdw_radius(atomic_number(symbol) or 0)
        or uff_vdw_radius(atomic_number(symbol) or 0)
        or 1.5
        for symbol in solvent.elements
    ]
    solvent_radius = max(solvent_radii, default=1.5)
    # ``first-shell`` uses two solvent-radius layers (solute plus the
    # solvent vdW envelope).  Larger values are explicit outer envelopes for
    # snapshots carrying two or three solvent shells; they do not add solvent
    # molecules or alter the GA fitness.
    padding_layers = 1.0 if CAVITY_TARGET == "solute" else float(CAVITY_SHELL_COUNT)
    solvent_diameter = 2.0 * solvent_radius
    padding = (
        padding_layers * solvent_diameter
        + CAVITY_DELTA_VDW_FACTOR * solvent_radius
        + CAVITY_PADDING_ANGSTROM
    )
    # The aligned ellipsoid is defined directly from the principal-axis
    # extrema of the solute, expanded by the solvent vdW diameter per shell
    # and a configurable delta (one vdW radius by default).  No corner-factor
    # inflation is used; shell feasibility is enforced separately.
    semiaxes = 0.5 * spans + padding
    return center, semiaxes, rotation, padding


def _ellipsoid_area_knud_thomsen(axes: np.ndarray) -> float:
    """Return the analytic Knud-Thomsen area approximation in Å²."""
    a, b, c = np.asarray(axes, dtype=float)
    p = 1.6075
    return float(4.0 * math.pi * ((a**p * b**p + a**p * c**p + b**p * c**p) / 3.0) ** (1.0 / p))


def _bonds(elements: tuple[str, ...], coordinates: np.ndarray) -> tuple[tuple[int, int], ...]:
    bonds = []
    for left in range(len(elements)):
        left_radius = covalent_radius(atomic_number(elements[left]) or 0) or 0.75
        for right in range(left):
            right_radius = covalent_radius(atomic_number(elements[right]) or 0) or 0.75
            if np.linalg.norm(coordinates[left] - coordinates[right]) <= 1.22 * (
                left_radius + right_radius
            ):
                bonds.append((left, right))
    return tuple(bonds)


def _fibonacci_directions(count: int = 96) -> np.ndarray:
    index = np.arange(count, dtype=float)
    z = 1.0 - 2.0 * (index + 0.5) / count
    angle = np.pi * (3.0 - np.sqrt(5.0)) * index
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))


def _accessible_directions(
    coordinates: np.ndarray,
    site: int,
    *,
    probe_distance: float = 2.0,
) -> np.ndarray:
    directions = _fibonacci_directions()
    probe = coordinates[site] + probe_distance * directions
    other = np.delete(coordinates, site, axis=0)
    if not len(other):
        return directions
    clearance = np.min(np.linalg.norm(probe[:, None, :] - other[None, :, :], axis=2), axis=1)
    exposed = directions[clearance >= 1.35]
    return exposed if len(exposed) else directions


def _site_records(elements: tuple[str, ...], coordinates: np.ndarray) -> list[dict[str, object]]:
    numbers = tuple(atomic_number(symbol) or 0 for symbol in elements)
    plan = prepare_hydrogen_bond_recognition(numbers, _bonds(elements, coordinates))
    records = []
    for donor, hydrogen in plan.donor_hydrogens:
        direction = coordinates[hydrogen] - coordinates[donor]
        direction /= np.linalg.norm(direction)
        records.append(
            {
                "kind": "acid",
                "atom": hydrogen,
                "frame_atoms": (donor,),
                "directions": np.asarray((direction,)),
                "accessibility": 1.0,
            }
        )
    for acceptor in plan.acceptors:
        directions = _accessible_directions(coordinates, acceptor)
        frame_atoms = tuple(
            right if left == acceptor else left
            for left, right in _bonds(elements, coordinates)
            if left == acceptor or right == acceptor
        )
        records.append(
            {
                "kind": "base",
                "atom": acceptor,
                "frame_atoms": frame_atoms,
                "directions": directions,
                "accessibility": len(directions) / len(_fibonacci_directions()),
            }
        )
    return records


def _orientation_sites(
    solute_elements: tuple[str, ...],
    solute: np.ndarray,
    pi_groups: tuple[tuple[int, ...], ...],
) -> tuple[InteractionOrientationSite, ...]:
    """Build general local sites; no solvent identity enters this model."""

    solute_bonds = _bonds(solute_elements, solute)
    sites: list[InteractionOrientationSite] = []
    if HBOND_SAMPLING_POLICY in {"atomic", "atomic+pi"}:
        for number, record in enumerate(_site_records(solute_elements, solute)):
            atom = int(record["atom"])
            sites.append(
                InteractionOrientationSite(
                    name=f"{record['kind']}-atom-{atom}",
                    kind="atom",
                    atom_indices=(atom,),
                    frame_atom_indices=tuple(
                        int(index) for index in record.get("frame_atoms", ())
                    ),
                    azimuth_sectors=6,
                    polar_sectors=2,
                    approach_distance_angstrom=2.0,
                    maximum_contact_distance_angstrom=3.1,
                )
            )
    if HBOND_SAMPLING_POLICY == "atomic+pi":
        for number, group in enumerate(pi_groups):
            frame_atoms = tuple(
                sorted(
                    {
                        right if left in group else left
                        for left, right in solute_bonds
                        if (left in group) != (right in group)
                    }
                )
            )
            sites.append(
                InteractionOrientationSite(
                    name=f"pi-site-{number}",
                    kind="pi-bond" if len(group) == 2 else "ring",
                    atom_indices=group,
                    frame_atom_indices=frame_atoms,
                    azimuth_sectors=ORIENTATION_AZIMUTH_SECTORS,
                    polar_sectors=1,
                    approach_distance_angstrom=2.3,
                    maximum_contact_distance_angstrom=3.6,
                )
            )
    return tuple(sites)


def _orientation_model(
    sites: tuple[InteractionOrientationSite, ...],
    *,
    solute_atom_count: int,
    solvent_atom_count: int,
    solvent_count: int,
) -> dict[str, object]:
    return {
        "schema": "matrix.sentinel.interaction-orientation.v1",
        "soft": True,
        "energy_coefficient": 0.0,
        "sites": [site.to_dict() for site in sites],
        "probe_atom_groups": [
            list(
                range(
                    solute_atom_count + molecule * solvent_atom_count,
                    solute_atom_count + (molecule + 1) * solvent_atom_count,
                )
            )
            for molecule in range(solvent_count)
        ],
        "solvent_identity_assumption": None,
    }


def _orientation_signature(
    coordinates: np.ndarray,
    model: Mapping[str, object],
) -> str:
    sites = tuple(
        InteractionOrientationSite.from_mapping(item)
        for item in model.get("sites", ())
        if isinstance(item, Mapping)
    )
    if not sites:
        return "not-configured"
    return interaction_orientation_signature(
        coordinates,
        sites,
        tuple(
            tuple(int(index) for index in group)
            for group in model["probe_atom_groups"]  # type: ignore[index]
        ),
    )


def _axis_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    left = np.asarray(source, dtype=float)
    right = np.asarray(target, dtype=float)
    left /= np.linalg.norm(left)
    right /= np.linalg.norm(right)
    cross = np.cross(left, right)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
    if sine <= 1.0e-12:
        if cosine > 0.0:
            return np.eye(3)
        trial = np.asarray((1.0, 0.0, 0.0))
        if abs(left[0]) > 0.8:
            trial = np.asarray((0.0, 1.0, 0.0))
        axis = np.cross(left, trial)
        axis /= np.linalg.norm(axis)
        return rotation_matrix_from_vector(np.pi * axis)
    axis = cross / sine
    return rotation_matrix_from_vector(np.arctan2(sine, cosine) * axis)


def _haar_rotation(rng: np.random.Generator) -> np.ndarray:
    quaternion = rng.normal(size=4)
    quaternion /= np.linalg.norm(quaternion)
    scalar, vector = quaternion[0], quaternion[1:]
    skew = np.asarray(
        (
            (0.0, -vector[2], vector[1]),
            (vector[2], 0.0, -vector[0]),
            (-vector[1], vector[0], 0.0),
        )
    )
    return (scalar * scalar - np.dot(vector, vector)) * np.eye(3) + 2.0 * (
        np.outer(vector, vector) + scalar * skew
    )


def _space_filling_pose_population(
    count: int,
    bounds: np.ndarray,
    rotation_blocks: tuple[tuple[int, int, int], ...],
    rng: np.random.Generator,
    *,
    latin_hypercube: bool,
) -> np.ndarray:
    """Generate an unbiased pose population with Haar-distributed rotations."""
    if latin_hypercube:
        population = latin_hypercube_population(count, bounds, rng)
    else:
        population = rng.uniform(bounds[:, 0], bounds[:, 1], size=(count, len(bounds)))
    for sample in population:
        for block in rotation_blocks:
            sample[np.asarray(block)] = rotation_vector_from_matrix(_haar_rotation(rng))
    return population


def _candidate_pool(
    solute_elements: tuple[str, ...],
    solute: np.ndarray,
    solvent_elements: tuple[str, ...],
    solvent_template: np.ndarray,
    solvent_count: int,
    bounds: np.ndarray,
    rng: np.random.Generator,
    population_size: int = MINIMUM_POPULATION_SIZE,
    *,
    orientation_sites: tuple[InteractionOrientationSite, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    solute_sites = _site_records(solute_elements, solute)
    solvent_sites = _site_records(solvent_elements, solvent_template)
    compatible = [
        (left, right)
        for left in solute_sites
        for right in solvent_sites
        if left["kind"] != right["kind"]
    ]
    centered = solvent_template - np.mean(solvent_template, axis=0)
    pool = []
    scores = []

    # Seed simultaneous acid/base matches before the stochastic single-contact
    # pool.  This is true multi-contact docking: one rigid solvent pose is fit
    # to all declared targets at once, so cyclic motifs are not forced to arise
    # accidentally from mutation of a linear single H bond.
    solute_acids = [site for site in solute_sites if site["kind"] == "acid"]
    solute_bases = [site for site in solute_sites if site["kind"] == "base"]
    solvent_acids = [site for site in solvent_sites if site["kind"] == "acid"]
    solvent_bases = [site for site in solvent_sites if site["kind"] == "base"]
    paired_poses: list[tuple[np.ndarray, float]] = []
    if solvent_count >= 1:
        for solute_acid in solute_acids:
            acid_atom = int(solute_acid["atom"])
            acid_direction = np.asarray(solute_acid["directions"], dtype=float)[0]
            for solute_base in solute_bases:
                base_atom = int(solute_base["atom"])
                if np.linalg.norm(solute[acid_atom] - solute[base_atom]) > 4.25:
                    continue
                accessible_base_directions = np.asarray(
                    solute_base["directions"], dtype=float
                )
                for solvent_base in solvent_bases:
                    for solvent_acid in solvent_acids:
                        moving_separation = float(
                            np.linalg.norm(
                                centered[int(solvent_acid["atom"])]
                                - centered[int(solvent_base["atom"])]
                            )
                        )
                        moving_acceptor_target = (
                            solute[acid_atom] + 1.90 * acid_direction
                        )
                        base_directions = two_contact_closure_directions(
                            solute[base_atom],
                            moving_acceptor_target,
                            hydrogen_bond_length_angstrom=1.90,
                            moving_site_separation_angstrom=moving_separation,
                            accessible_directions=accessible_base_directions,
                        )
                        if not len(base_directions):
                            stride = max(
                                1, len(accessible_base_directions) // 24
                            )
                            base_directions = accessible_base_directions[::stride]
                        for base_direction in base_directions:
                            contacts = (
                                DockingContact(
                                    moving_atom=int(solvent_base["atom"]),
                                    target_position_angstrom=tuple(
                                        moving_acceptor_target
                                    ),
                                    fixed_accessibility=float(
                                        solute_acid["accessibility"]
                                    ),
                                    moving_accessibility=float(
                                        solvent_base["accessibility"]
                                    ),
                                ),
                                DockingContact(
                                    moving_atom=int(solvent_acid["atom"]),
                                    target_position_angstrom=tuple(
                                        solute[base_atom] + 1.90 * base_direction
                                    ),
                                    fixed_accessibility=float(
                                        solute_base["accessibility"]
                                    ),
                                    moving_accessibility=float(
                                        solvent_acid["accessibility"]
                                    ),
                                ),
                            )
                            pose = fit_rigid_docking_contacts(centered, contacts)
                            if pose.guidance_score <= 1.0e-6:
                                continue
                            fitted_rotation = rotation_matrix_from_vector(
                                pose.rotation_vector
                            )
                            values = np.concatenate(
                                (
                                    pose.translation_angstrom,
                                    rotation_vector_from_matrix(fitted_rotation.T),
                                )
                            )
                            if np.all(values >= bounds[:6, 0]) and np.all(
                                values <= bounds[:6, 1]
                            ):
                                paired_poses.append((values, pose.guidance_score))
        paired_poses.sort(key=lambda item: -item[1])

    # Directional pi seeds are generated from local orientation strata, not
    # from system-specific syn/anti labels.  The moving donor recognition is
    # generic and therefore works for any solvent carrying a declared X-H
    # donor; nonprotic solvents continue through their own site pairs and the
    # unguided population channel.
    solvent_plan = prepare_hydrogen_bond_recognition(
        tuple(atomic_number(symbol) or 0 for symbol in solvent_elements),
        _bonds(solvent_elements, solvent_template),
    )
    for site in orientation_sites:
        if site.normalized_kind not in {"pi-bond", "ring"}:
            continue
        for donor, hydrogen in solvent_plan.donor_hydrogens:
            for seed in directional_pose_seeds(
                solute,
                site,
                centered,
                moving_anchor_index=hydrogen,
                moving_direction_origin_index=donor,
                occluder_radii_angstrom=np.asarray(
                    [
                        covalent_radius(atomic_number(symbol) or 0) or 0.75
                        for symbol in solute_elements
                    ]
                ),
                probe_radius_angstrom=0.8,
                minimum_accessibility=0.05,
            ):
                translation = np.asarray(seed.translation_angstrom, dtype=float)
                rotation = np.asarray(seed.rotation_matrix, dtype=float)
                values = np.concatenate(
                    (translation, rotation_vector_from_matrix(rotation))
                )
                if np.all(values >= bounds[:6, 0]) and np.all(
                    values <= bounds[:6, 1]
                ):
                    paired_poses.append((values, seed.guidance_score))
    paired_poses.sort(key=lambda item: -item[1])

    # For several solvent molecules, combine the best bifunctional first pose
    # with the normal stochastic construction of the remaining solvent network.
    # The one-solvent case can enter the pool directly.
    if solvent_count == 1:
        for values, score in paired_poses:
            pool.append(values)
            scores.append(score)

    for _ in range(12 * population_size):
        genome = []
        pair_scores = []
        occupied_sites: set[int] = set()
        waters = []
        for _molecule in range(solvent_count):
            if paired_poses and (
                not compatible
                or (_molecule == 0 and rng.random() < 0.45)
            ):
                values, score = paired_poses[
                    int(rng.integers(0, min(len(paired_poses), 64)))
                ]
                translation = values[:3].copy()
                if _molecule:
                    translation += rng.normal(scale=0.45, size=3)
                rotation = rotation_matrix_from_vector(values[3:6])
                water = centered @ rotation.T + translation
                waters.append(water)
                genome.extend(translation.tolist())
                genome.extend(values[3:6].tolist())
                pair_scores.append(float(score))
                continue
            if not compatible:
                translation = rng.uniform(
                    bounds[6 * _molecule : 6 * _molecule + 3, 0],
                    bounds[6 * _molecule : 6 * _molecule + 3, 1],
                )
                rotation = _haar_rotation(rng)
                water = centered @ rotation.T + translation
                waters.append(water)
                genome.extend(translation.tolist())
                genome.extend(rotation_vector_from_matrix(rotation).tolist())
                pair_scores.append(0.0)
                continue
            available = [
                pair
                for pair in compatible
                if int(pair[0]["atom"]) not in occupied_sites
            ] or compatible
            weights = np.asarray(
                [
                    float(pair[0]["accessibility"])
                    * float(pair[1]["accessibility"])
                    for pair in available
                ]
            )
            weights /= np.sum(weights)
            solute_site, solvent_site = available[int(rng.choice(len(available), p=weights))]
            occupied_sites.add(int(solute_site["atom"]))
            directions = np.asarray(solute_site["directions"], dtype=float)
            outward = directions[int(rng.integers(0, len(directions)))]
            rotation = _haar_rotation(rng)
            solvent_atom = int(solvent_site["atom"])
            if solvent_site["kind"] == "acid":
                donor = next(
                    donor
                    for donor, hydrogen in prepare_hydrogen_bond_recognition(
                        tuple(atomic_number(symbol) or 0 for symbol in solvent_elements),
                        _bonds(solvent_elements, solvent_template),
                    ).donor_hydrogens
                    if hydrogen == solvent_atom
                )
                source = centered[solvent_atom] - centered[donor]
                rotation = _axis_rotation(source, -outward)
                azimuth = rotation_matrix_from_vector(
                    rng.uniform(-np.pi, np.pi) * outward
                )
                rotation = azimuth @ rotation
            oriented = centered @ rotation.T
            desired_site = (
                solute[int(solute_site["atom"])]
                + 1.90 * outward
            )
            translation = desired_site - oriented[solvent_atom]
            water = oriented + translation
            if (
                waters
                and solvent_elements == ("O", "H", "H")
                and rng.random() < 0.60
            ):
                # Include solvent-network motifs in the proposal pool without
                # relaxing direct solute membership.  This lets the GA test
                # water-water stabilization near the C_shell boundary rather
                # than seeding only isolated solute-site contacts.
                anchor = waters[int(rng.integers(0, len(waters)))]
                radial = anchor[0] - np.mean(solute, axis=0)
                radial += 0.55 * rng.normal(size=3)
                radial /= np.linalg.norm(radial)
                if rng.random() < 0.5:
                    # New water donates to the anchor oxygen.
                    hydrogen = int(rng.integers(1, 3))
                    source = centered[hydrogen] - centered[0]
                    rotation = _axis_rotation(source, -radial)
                    rotation = (
                        rotation_matrix_from_vector(
                            rng.uniform(-np.pi, np.pi) * radial
                        )
                        @ rotation
                    )
                    oriented = centered @ rotation.T
                    desired_hydrogen = anchor[0] + 1.85 * radial
                    translation = desired_hydrogen - oriented[hydrogen]
                else:
                    # New water accepts from one anchor O-H donor.
                    anchor_hydrogen = int(rng.integers(1, 3))
                    donor_axis = anchor[anchor_hydrogen] - anchor[0]
                    donor_axis /= np.linalg.norm(donor_axis)
                    rotation = _haar_rotation(rng)
                    oriented = centered @ rotation.T
                    desired_oxygen = anchor[anchor_hydrogen] + 1.85 * donor_axis
                    translation = desired_oxygen - oriented[0]
                water = oriented + translation
                direct_distances = np.linalg.norm(
                    water[:, None, :] - solute[None, :, :],
                    axis=2,
                )
                water_atom, solute_atom = np.unravel_index(
                    np.argmin(direct_distances),
                    direct_distances.shape,
                )
                closest = float(direct_distances[water_atom, solute_atom])
                if closest > 2.62:
                    toward_solute = solute[solute_atom] - water[water_atom]
                    toward_solute /= np.linalg.norm(toward_solute)
                    translation += (closest - 2.62) * toward_solute
                    water = oriented + translation
            if waters:
                minimum = min(
                    float(np.min(np.linalg.norm(water[:, None, :] - other[None, :, :], axis=2)))
                    for other in waters
                )
                if minimum < 1.25:
                    translation += 0.8 * outward
                    water = oriented + translation
            waters.append(water)
            genome.extend(translation.tolist())
            genome.extend(rotation_vector_from_matrix(rotation).tolist())
            pair_scores.append(
                float(solute_site["accessibility"])
                * float(solvent_site["accessibility"])
            )
        values = np.asarray(genome)
        if np.all(values >= bounds[:, 0]) and np.all(values <= bounds[:, 1]):
            pool.append(values)
            scores.append(min(pair_scores))
    if len(pool) < population_size:
        raise RuntimeError("site-guided candidate generation produced too few bounded poses")
    return np.asarray(pool), np.asarray(scores)


def _realize(values: np.ndarray, template: np.ndarray, count: int) -> np.ndarray:
    centered = template - np.mean(template, axis=0)
    waters = []
    for molecule in range(count):
        offset = 6 * molecule
        translation = values[offset : offset + 3]
        rotation = rotation_matrix_from_vector(values[offset + 3 : offset + 6])
        waters.append(centered @ rotation.T + translation)
    return np.asarray(waters)


@lru_cache(maxsize=64)
def _element_parameters(elements: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    epsilon = []
    rmin = []
    widths = []
    for symbol in elements:
        number = atomic_number(symbol) or 0
        epsilon.append(float(uff_well_depth_kcal(number) or 0.0))
        rmin.append(float(uff_vdw_radius(number) or 1.5))
        widths.append(float(covalent_radius(number) or 0.75))
    return np.asarray(epsilon), np.asarray(rmin), np.asarray(widths)


@lru_cache(maxsize=32)
def _cached_pair_candidates(candidate_count: int, environment_count: int):
    return all_pair_candidate_csr(candidate_count, environment_count)


@lru_cache(maxsize=1)
def _zaff_directional_library() -> DirectionalExpPETypeLibrary | None:
    if not ZAFF_DIRECTIONAL_LIBRARY_PATH:
        return None
    path = Path(ZAFF_DIRECTIONAL_LIBRARY_PATH).expanduser().resolve()
    record = json.loads(path.read_text(encoding="utf-8"))
    library = DirectionalExpPETypeLibrary.from_record(record)
    if library.type_namespace != "atomic_number":
        raise ValueError(
            "the rigid GFN-FF/UFF comparison requires an atomic_number "
            "directional library"
        )
    return library


@lru_cache(maxsize=128)
def _cached_directional_cross_fragment(
    solvent_numbers: tuple[int, ...],
    solvent_bonds: tuple[tuple[int, int], ...],
    existing_numbers: tuple[int, ...],
    existing_bonds: tuple[tuple[int, int], ...],
):
    library = _zaff_directional_library()
    if library is None:
        return None
    return library.resolve_cross_fragment(
        np.asarray(solvent_numbers, dtype=int),
        solvent_bonds,
        np.asarray(existing_numbers, dtype=int),
        existing_bonds,
    )


@lru_cache(maxsize=256)
def _cached_zaff_pair_table(
    source: str,
    candidate_numbers: tuple[int, ...],
    candidate_charges: tuple[float, ...],
    candidate_neighbors: tuple[int, ...],
    candidate_coordination: tuple[float, ...],
    environment_numbers: tuple[int, ...],
    environment_charges: tuple[float, ...],
    environment_neighbors: tuple[int, ...],
    environment_coordination: tuple[float, ...],
):
    if source == "uff":
        return compile_uff_exppe_pair_table(
            np.asarray(candidate_numbers), np.asarray(environment_numbers)
        )
    bundle = load_gfnff_parameter_bundle()
    return compile_gfnff_exppe_pair_table(
        candidate_numbers,
        candidate_charges,
        candidate_neighbors,
        candidate_coordination,
        environment_numbers,
        environment_charges,
        environment_neighbors,
        environment_coordination,
        repan_by_atomic_number=bundle.repan,
        repz_by_atomic_number=bundle.repz,
        sqrt_z_r4_over_r2_by_atomic_number=bundle.sqrt_z_r4_over_r2,
        effective_nuclear_charge_by_atomic_number=bundle.effective_nuclear_charge,
        hardness_by_atomic_number=bundle.hardness,
        reference_dispersion=bundle.reference_dispersion(
            candidate_numbers + environment_numbers
        ),
        metal_atomic_numbers=tuple(METAL_ATOMIC_NUMBERS),
    )


def _zaff_energy_batch(
    water_batches: np.ndarray,
    solute_elements: tuple[str, ...],
    solute: np.ndarray,
    solute_charges: np.ndarray,
    solvent,
    *,
    electrostatic_model: str = "gaussian_erf_all_pairs",
    radial_evaluation: str = "analytic",
) -> np.ndarray:
    batches = np.asarray(water_batches, dtype=float)
    if batches.ndim == 3:
        batches = batches[None, ...]
    if batches.ndim != 4 or batches.shape[-1] != 3:
        raise ValueError(
            "ZAFF solvent batches must have shape "
            "(candidate, solvent, atom, 3)"
        )
    solvent_elements = tuple(solvent.elements)
    solvent_numbers, solvent_neighbors, solvent_coordination, solvent_bonds = (
        cached_gfnff_fragment_metadata(
            solvent_elements,
            tuple(np.asarray(solvent.coordinates_angstrom, dtype=float).ravel()),
        )
    )
    solute_numbers, solute_neighbors, solute_coordination, solute_bonds = (
        cached_gfnff_fragment_metadata(
            solute_elements,
            tuple(np.asarray(solute, dtype=float).ravel()),
        )
    )

    def evaluate_batch(candidates: np.ndarray, existing_coordinates: np.ndarray,
                       existing_elements: tuple[str, ...],
                       existing_charges: np.ndarray,
                       existing_numbers: np.ndarray, existing_neighbors: np.ndarray,
                       existing_coordination: np.ndarray,
                       existing_bonds: tuple[tuple[int, int], ...]) -> np.ndarray:
        epsilon, rmin, widths = _element_parameters(existing_elements)
        indices, offsets = _cached_pair_candidates(
            len(candidates), len(existing_coordinates)
        )
        resolved_short_range = _cached_zaff_pair_table(
            ZAFF_PARAMETER_SOURCE,
            tuple(int(value) for value in solvent_numbers),
            tuple(float(value) for value in solvent.charges_e),
            tuple(int(value) for value in solvent_neighbors),
            tuple(float(value) for value in solvent_coordination),
            tuple(int(value) for value in existing_numbers),
            tuple(float(value) for value in existing_charges),
            tuple(int(value) for value in existing_neighbors),
            tuple(float(value) for value in existing_coordination),
        )
        resolved_directional = _cached_directional_cross_fragment(
            tuple(int(value) for value in solvent_numbers),
            tuple(solvent_bonds),
            tuple(int(value) for value in existing_numbers),
            tuple(existing_bonds),
        )
        result = batch_candidate_interactions(
            candidates,
            existing_coordinates,
            epsilon,
            rmin,
            existing_charges,
            widths,
            solvent.vdw_epsilon_kcal_per_mol,
            solvent.vdw_rmin_half_angstrom,
            solvent.charges_e,
            solvent.charge_widths_angstrom,
            indices,
            offsets,
            cutoff_angstrom=np.inf,
            dielectric=1.0,
            electrostatic_model=electrostatic_model,
            radial_evaluation=radial_evaluation,
            requested_backend="cpu",
            resolved_short_range=resolved_short_range,
            resolved_directional=resolved_directional,
        )
        return np.asarray(result.total_kcal_per_mol, dtype=float)

    candidate_count, solvent_count, solvent_atoms, _ = batches.shape
    # Evaluate every solvent--solute interaction for the complete GA
    # generation in one native vectorized call.  This also guarantees that
    # the fitted pair table is compiled once, before any threaded backend can
    # race on the cache miss.
    total = evaluate_batch(
        batches.reshape(candidate_count * solvent_count, solvent_atoms, 3),
        np.asarray(solute, dtype=float),
        solute_elements,
        np.asarray(solute_charges, dtype=float),
        solute_numbers,
        solute_neighbors,
        solute_coordination,
        solute_bonds,
    ).reshape(candidate_count, solvent_count).sum(axis=1)
    # Each solvent--solvent environment moves with its GA candidate.  The
    # paired ZAFF population kernel preserves this one-to-one association
    # while eliminating one Python/backend call per candidate and contact.
    for index in range(1, solvent_count):
        water_water_template = (
            resident_solvent_template("water")
            if str(solvent.name).strip().casefold() in {"water", "acqua", "h2o"}
            else solvent
        )
        if str(solvent.name).strip().casefold() in {"water", "acqua", "h2o"}:
            isolated_water_charges = _cm5_monomer_charges("water")
            tip3p_fb_charges = np.asarray(water_water_template.charges_e, dtype=float)
            central_fraction = min(index, 4) / 4.0
            central_water_charges = (
                isolated_water_charges
                + central_fraction * (tip3p_fb_charges - isolated_water_charges)
            )
            terminal_water_charges = isolated_water_charges
        else:
            central_water_charges = np.asarray(water_water_template.charges_e, dtype=float)
            terminal_water_charges = central_water_charges
        existing = batches[:, :index].reshape(
            candidate_count, index * solvent_atoms, 3
        )
        existing_elements = solvent_elements * index
        existing_charges = np.tile(terminal_water_charges, index)
        existing_charges[: len(central_water_charges)] = central_water_charges
        existing_numbers = np.tile(solvent_numbers, index)
        existing_neighbors = np.tile(solvent_neighbors, index)
        existing_coordination = np.tile(solvent_coordination, index)
        existing_bonds = tuple(
            (offset + left, offset + right)
            for offset in range(0, existing.shape[1], len(solvent_elements))
            for left, right in solvent_bonds
        )
        epsilon, rmin, widths = _element_parameters(existing_elements)
        resolved_short_range = _cached_zaff_pair_table(
            ZAFF_PARAMETER_SOURCE,
            tuple(int(value) for value in solvent_numbers),
            tuple(float(value) for value in terminal_water_charges),
            tuple(int(value) for value in solvent_neighbors),
            tuple(float(value) for value in solvent_coordination),
            tuple(int(value) for value in existing_numbers),
            tuple(float(value) for value in existing_charges),
            tuple(int(value) for value in existing_neighbors),
            tuple(float(value) for value in existing_coordination),
        )
        resolved_directional = _cached_directional_cross_fragment(
            tuple(int(value) for value in solvent_numbers),
            tuple(solvent_bonds),
            tuple(int(value) for value in existing_numbers),
            tuple(existing_bonds),
        )
        result = batch_paired_candidate_interactions(
            batches[:, index],
            existing,
            epsilon,
            rmin,
            existing_charges,
            widths,
            solvent.vdw_epsilon_kcal_per_mol,
            solvent.vdw_rmin_half_angstrom,
            terminal_water_charges,
            water_water_template.charge_widths_angstrom,
            dielectric=1.0,
            electrostatic_model=electrostatic_model,
            radial_evaluation=radial_evaluation,
            resolved_short_range=resolved_short_range,
            resolved_directional=resolved_directional,
        )
        total += result.total_kcal_per_mol
    return total


def _zaff_energy(
    waters: np.ndarray,
    solute_elements: tuple[str, ...],
    solute: np.ndarray,
    solute_charges: np.ndarray,
    solvent,
    *,
    electrostatic_model: str = "gaussian_erf_all_pairs",
    radial_evaluation: str = "analytic",
) -> float:
    return float(
        _zaff_energy_batch(
            np.asarray(waters, dtype=float)[None, ...],
            solute_elements,
            solute,
            solute_charges,
            solvent,
            electrostatic_model=electrostatic_model,
            radial_evaluation=radial_evaluation,
        )[0]
    )


def _xtb_energy(
    elements: tuple[str, ...],
    coordinates: np.ndarray,
    *,
    model: str | None = None,
    alpb_solvent: str | None = None,
) -> float:
    with tempfile.TemporaryDirectory(prefix="sentinel-gfn2-") as temporary:
        path = Path(temporary) / "candidate.xyz"
        lines = [str(len(elements)), "SENTINEL simultaneous candidate"]
        lines.extend(
            f"{symbol:2s} {xyz[0]: .12f} {xyz[1]: .12f} {xyz[2]: .12f}"
            for symbol, xyz in zip(elements, coordinates, strict=True)
        )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        selected_model = SEARCH_MODEL if model is None else str(model).lower()
        model_arguments = (
            ("--gfnff",) if selected_model == "gfnff" else ("--gfn", "2")
        )
        solvent_arguments = (
            () if alpb_solvent is None else ("--alpb", str(alpb_solvent))
        )
        result = subprocess.run(
            (XTB, path.name, *model_arguments, *solvent_arguments, "--sp"),
            cwd=temporary,
            env=environment,
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        if result.returncode != 0:
            return 1.0e6
        for line in reversed(result.stdout.splitlines()):
            if "TOTAL ENERGY" in line and "Eh" in line:
                return float(line.split()[3])
    return 1.0e6


def _gfnff_static_charges(
    elements: tuple[str, ...],
    coordinates: np.ndarray,
) -> np.ndarray:
    """Return one frozen GFN-FF charge set for a rigid ZAFF search."""

    with tempfile.TemporaryDirectory(prefix="sentinel-gfnff-charges-") as temporary:
        path = Path(temporary) / "fragment.xyz"
        lines = [str(len(elements)), "SENTINEL rigid ZAFF charge seed"]
        lines.extend(
            f"{symbol:2s} {xyz[0]: .12f} {xyz[1]: .12f} {xyz[2]: .12f}"
            for symbol, xyz in zip(elements, coordinates, strict=True)
        )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        result = subprocess.run(
            (XTB, path.name, "--gfnff", "--sp"),
            cwd=temporary,
            env=environment,
            capture_output=True,
            text=True,
            timeout=120.0,
        )
        charges_path = Path(temporary) / "gfnff_charges"
        if result.returncode != 0 or not charges_path.is_file():
            raise RuntimeError("GFN-FF could not provide rigid ZAFF seed charges")
        charges = np.asarray(np.loadtxt(charges_path), dtype=float).reshape(-1)
        if charges.shape != (len(elements),) or np.any(~np.isfinite(charges)):
            raise RuntimeError("GFN-FF returned an invalid rigid charge array")
        return charges


def _search_energy(
    waters: np.ndarray,
    coordinates: np.ndarray,
    solute_elements: tuple[str, ...],
    solute: np.ndarray,
    solute_charges: np.ndarray,
    solvent,
) -> float:
    """Evaluate one GA candidate with the explicitly selected alternative."""

    if SEARCH_MODEL == "zaff-rigid":
        return (
            _zaff_energy(
                waters,
                solute_elements,
                solute,
                solute_charges,
                solvent,
                electrostatic_model="point_charge_all_pairs",
                radial_evaluation=ZAFF_RADIAL_EVALUATION,
            )
            / HARTREE_TO_KCAL_PER_MOL
        )
    all_elements = solute_elements + tuple(solvent.elements) * len(waters)
    return _xtb_energy(all_elements, coordinates)


def _clash_violation(
    waters: np.ndarray,
    solute_elements: tuple[str, ...],
    solute: np.ndarray,
    solvent_elements: tuple[str, ...],
) -> float:
    """Return interfragment short-contact deficits in angstrom."""

    violation = 0.0

    def threshold(left: str, right: str) -> float:
        hydrogen_count = int(left == "H") + int(right == "H")
        if hydrogen_count == 2:
            return 1.20
        if hydrogen_count == 1:
            return 1.35
        return 2.20

    for water in waters:
        for solvent_atom, solvent_symbol in enumerate(solvent_elements):
            distances = np.linalg.norm(
                water[solvent_atom] - solute,
                axis=1,
            )
            for distance, solute_symbol in zip(
                distances,
                solute_elements,
                strict=True,
            ):
                violation += max(
                    0.0,
                    threshold(solvent_symbol, solute_symbol) - float(distance),
                )
    for left in range(len(waters)):
        for right in range(left):
            for left_atom, left_symbol in enumerate(solvent_elements):
                for right_atom, right_symbol in enumerate(solvent_elements):
                    distance = float(
                        np.linalg.norm(
                            waters[left, left_atom] - waters[right, right_atom]
                        )
                    )
                    violation += max(
                        0.0,
                        threshold(left_symbol, right_symbol) - distance,
                    )
    return violation


def _hydrogen_bond_interaction_groups(
    solute_elements: tuple[str, ...],
    solute: np.ndarray,
    solvent_elements: tuple[str, ...],
    solvent_template: np.ndarray,
    solvent_count: int,
    solute_pi_groups: tuple[tuple[int, ...], ...] = (),
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    solute_plan = prepare_hydrogen_bond_recognition(
        tuple(atomic_number(symbol) or 0 for symbol in solute_elements),
        _bonds(solute_elements, solute),
    )
    solvent_plan = prepare_hydrogen_bond_recognition(
        tuple(atomic_number(symbol) or 0 for symbol in solvent_elements),
        _bonds(solvent_elements, solvent_template),
    )
    solute_atoms = len(solute_elements)
    solvent_atoms = len(solvent_elements)
    atomic_interactions = []
    ring_interactions = []
    pi_interactions = []
    solute_rings = perceive_aromatic_ring_atoms(
        solute,
        tuple(atomic_number(symbol) or 0 for symbol in solute_elements),
    )
    solvent_rings = perceive_aromatic_ring_atoms(
        solvent_template,
        tuple(atomic_number(symbol) or 0 for symbol in solvent_elements),
    )

    def add(donor: int, hydrogen: int, acceptor: int) -> None:
        atomic_interactions.append(
            {
                "donor": donor,
                "hydrogen": hydrogen,
                "acceptor": acceptor,
                "index_base": 0,
            }
        )

    for molecule in range(solvent_count):
        offset = solute_atoms + molecule * solvent_atoms
        for donor, hydrogen in solute_plan.donor_hydrogens:
            for acceptor in solvent_plan.acceptors:
                add(donor, hydrogen, offset + acceptor)
        for donor, hydrogen in solvent_plan.donor_hydrogens:
            for acceptor in solute_plan.acceptors:
                add(offset + donor, offset + hydrogen, acceptor)
        ring_interactions.extend(
            aromatic_ring_hydrogen_bond_interactions(
                solvent_plan.donor_hydrogens,
                solute_rings,
                donor_offset=offset,
                index_base=0,
            )
        )
        pi_interactions.extend(
            pi_center_hydrogen_bond_interactions(
                solvent_plan.donor_hydrogens,
                solute_pi_groups,
                donor_offset=offset,
                index_base=0,
            )
        )
        ring_interactions.extend(
            aromatic_ring_hydrogen_bond_interactions(
                solute_plan.donor_hydrogens,
                solvent_rings,
                acceptor_offset=offset,
                index_base=0,
            )
        )
    for left in range(solvent_count):
        left_offset = solute_atoms + left * solvent_atoms
        for right in range(left):
            right_offset = solute_atoms + right * solvent_atoms
            for donor, hydrogen in solvent_plan.donor_hydrogens:
                for acceptor in solvent_plan.acceptors:
                    add(
                        left_offset + donor,
                        left_offset + hydrogen,
                        right_offset + acceptor,
                    )
                    add(
                        right_offset + donor,
                        right_offset + hydrogen,
                        left_offset + acceptor,
                    )
            ring_interactions.extend(
                aromatic_ring_hydrogen_bond_interactions(
                    solvent_plan.donor_hydrogens,
                    solvent_rings,
                    donor_offset=left_offset,
                    acceptor_offset=right_offset,
                    index_base=0,
                )
            )
            ring_interactions.extend(
                aromatic_ring_hydrogen_bond_interactions(
                    solvent_plan.donor_hydrogens,
                    solvent_rings,
                    donor_offset=right_offset,
                    acceptor_offset=left_offset,
                    index_base=0,
                )
            )
    return atomic_interactions, ring_interactions, pi_interactions


def _feature_config(
    solute_elements: tuple[str, ...],
    solute: np.ndarray,
    solvent_count: int,
    solvent_elements: tuple[str, ...],
    solvent_template: np.ndarray,
    *,
    hbond_sampling_policy: str,
    solute_pi_groups: tuple[tuple[int, ...], ...] = (),
    include_shell_coverage: bool = True,
    include_diagnostic_features: bool = True,
    include_xb: bool = False,
) -> dict[str, object]:
    solute_atoms = len(solute_elements)
    solvent_atoms = len(solvent_elements)
    all_elements = solute_elements + tuple(solvent_elements) * solvent_count
    all_bonds: list[tuple[int, int]] = list(_bonds(solute_elements, solute))
    for molecule in range(solvent_count):
        offset = solute_atoms + molecule * solvent_atoms
        all_bonds.extend(
            (left + offset, right + offset)
            for left, right in _bonds(solvent_elements, solvent_template)
        )
    direct_interactions = []
    solvent_interactions = []
    solvent_molecules = []
    for molecule in range(solvent_count):
        atoms = [
            solute_atoms + molecule * solvent_atoms + atom
            for atom in range(solvent_atoms)
        ]
        solvent_molecules.append(atoms)
        direct_interactions.extend(
            {
                "kind": "coordination",
                "atoms": [solute_atom, solvent_atom],
                "reference_distance_angstrom": REFERENCE_DISTANCE_ANGSTROM,
                "exponent": 6,
                "index_base": 0,
            }
            for solute_atom in range(solute_atoms)
            for solvent_atom in atoms
        )
    for left_molecule in range(solvent_count):
        left_atoms = solvent_molecules[left_molecule]
        for right_molecule in range(left_molecule):
            right_atoms = solvent_molecules[right_molecule]
            solvent_interactions.extend(
                {
                    "kind": "coordination",
                    "atoms": [left_atom, right_atom],
                    "reference_distance_angstrom": REFERENCE_DISTANCE_ANGSTROM,
                    "exponent": 6,
                    "index_base": 0,
                }
                for left_atom in left_atoms
                for right_atom in right_atoms
            )
    atomic_hbonds, ring_hbonds, pi_hbonds = _hydrogen_bond_interaction_groups(
        solute_elements,
        solute,
        solvent_elements,
        solvent_template,
        solvent_count,
        solute_pi_groups,
    )
    combined_hbonds = (
        atomic_hbonds
        if hbond_sampling_policy == "atomic"
        else atomic_hbonds + ring_hbonds + pi_hbonds
    )
    chain_direct_hbonds = []
    chain_solvent_hbonds = []
    for interaction in atomic_hbonds:
        donor_is_solute = int(interaction["donor"]) < solute_atoms
        acceptor_is_solute = int(interaction["acceptor"]) < solute_atoms
        if donor_is_solute != acceptor_is_solute:
            chain_direct_hbonds.append(interaction)
        elif not donor_is_solute:
            chain_solvent_hbonds.append(interaction)
    hbond_kernel = {
        "distance_cutoff_angstrom": HBOND_DISTANCE_CUTOFF_ANGSTROM,
        "distance_width_angstrom": HBOND_DISTANCE_WIDTH_ANGSTROM,
        "angle_center_degrees": 180.0,
        "angle_width_degrees": HBOND_ANGLE_WIDTH_DEGREES,
        "ring_normal_width_degrees": HBOND_PI_NORMAL_WIDTH_DEGREES,
        "pi_normal_width_degrees": HBOND_PI_NORMAL_WIDTH_DEGREES,
    }
    features = []
    if include_xb:
        features.append(
            {
                "name": "halogen-bond-network",
                "kind": "automatic-xb",
                "elements": list(all_elements),
                "covalent_bonds": [list(pair) for pair in all_bonds],
                "index_base": 0,
                "aggregation": "sum",
                "coefficient_kcal_mol": 0.0,
            }
        )
    if include_shell_coverage:
        # Prefer the directional definition whenever the isolated fragments
        # expose H-bond sites.  The coordination fallback keeps the same
        # first-shell feature usable for non-protic solvents.
        coverage_direct_interactions = (
            chain_direct_hbonds if chain_direct_hbonds else direct_interactions
        )
        coverage_solvent_interactions = (
            chain_solvent_hbonds
            if chain_direct_hbonds
            else solvent_interactions
        )
        features.append(
            {
                "name": "direct-shell-coverage",
                "kind": "solute-anchored-solvent-network-coverage",
                "index_base": 0,
                "solute_atoms": list(range(solute_atoms)),
                "solvent_molecules": solvent_molecules,
                "direct_interactions": coverage_direct_interactions,
                "solvent_interactions": coverage_solvent_interactions,
                "aggregation": "minimum",
                "required_minimum": REQUIRED_COVERAGE,
                "coefficient_kcal_mol": 0.0,
                **hbond_kernel,
            }
        )
    features.append(
            {
                "name": "hydrogen-bond-network",
                "kind": "hydrogen-bond-network",
                "index_base": 0,
                "interactions": combined_hbonds,
                "aggregation": "sum",
                "coefficient_kcal_mol": 0.0,
                **hbond_kernel,
            }
    )
    if chain_direct_hbonds and not include_shell_coverage:
        features.append(
            {
                "name": "solvent-chain-coverage",
                "kind": "solute-anchored-solvent-network-coverage",
                "index_base": 0,
                "solute_atoms": list(range(solute_atoms)),
                "solvent_molecules": solvent_molecules,
                "direct_interactions": chain_direct_hbonds,
                "solvent_interactions": chain_solvent_hbonds,
                "aggregation": "minimum",
                "coefficient_kcal_mol": 0.0,
                **hbond_kernel,
            }
        )
    if USE_NETWORK_COMPLETENESS_FITNESS and (chain_direct_hbonds or direct_interactions):
        features.append(
            {
                "name": "noncovalent-network-completeness",
                "kind": "noncovalent-network-completeness",
                "index_base": 0,
                "solute_atoms": list(range(solute_atoms)),
                "solvent_molecules": solvent_molecules,
                "direct_interactions": (
                    chain_direct_hbonds if chain_direct_hbonds else direct_interactions
                ),
                "solvent_interactions": (
                    chain_solvent_hbonds if chain_direct_hbonds else solvent_interactions
                ),
                "target_direct_anchors": 2,
                "target_anchor_sites": 2,
                "target_cycle_rank": 0,
                "coefficient_kcal_mol": 0.0,
                **hbond_kernel,
            }
        )
    if include_diagnostic_features:
        features.append(
            {
                "name": "atomic-hydrogen-bond-network",
                "kind": "hydrogen-bond-network",
                "index_base": 0,
                "interactions": atomic_hbonds,
                "aggregation": "sum",
                "coefficient_kcal_mol": 0.0,
                **hbond_kernel,
            }
        )
    if include_diagnostic_features and ring_hbonds:
        features.append(
            {
                "name": "ring-centred-hydrogen-bond-network",
                "kind": "hydrogen-bond-network",
                "index_base": 0,
                "interactions": ring_hbonds,
                "aggregation": "sum",
                "coefficient_kcal_mol": 0.0,
                **hbond_kernel,
            }
        )
    if include_diagnostic_features and pi_hbonds:
        features.append(
            {
                "name": "pi-centred-hydrogen-bond-network",
                "kind": "hydrogen-bond-network",
                "index_base": 0,
                "interactions": pi_hbonds,
                "aggregation": "sum",
                "coefficient_kcal_mol": 0.0,
                **hbond_kernel,
            }
        )
    return {
        "features": features,
        "distance_cutoff_angstrom": HBOND_DISTANCE_CUTOFF_ANGSTROM,
        "distance_width_angstrom": HBOND_DISTANCE_WIDTH_ANGSTROM,
        "angle_center_degrees": 180.0,
        "angle_width_degrees": HBOND_ANGLE_WIDTH_DEGREES,
        "ring_normal_width_degrees": HBOND_PI_NORMAL_WIDTH_DEGREES,
        "pi_normal_width_degrees": HBOND_PI_NORMAL_WIDTH_DEGREES,
        "batch_directional_features": os.environ.get(
            "SERAPH_BENCHMARK_BATCH_DIRECTIONAL_FEATURES", "1"
        ).strip().lower() not in {"0", "false", "no", "off"},
    }


def _hbond_motif_signature(
    config: dict[str, object],
    coordinates: np.ndarray,
    *,
    solute_atoms: int,
    threshold: float = 0.35,
) -> str:
    """Return a solvent-permutation-invariant active H-bond motif signature.

    The categorical handoff is deliberately softer than a near-linear H-bond
    classifier: the experimental uracil-water ``uw1`` angle is about 146
    degrees and must remain in its two-contact family.  The continuous score,
    not this threshold, remains the Pareto descriptor.
    """
    defaults = {
        "distance_cutoff_angstrom": HBOND_DISTANCE_CUTOFF_ANGSTROM,
        "distance_width_angstrom": HBOND_DISTANCE_WIDTH_ANGSTROM,
        "angle_center_degrees": 180.0,
        "angle_width_degrees": HBOND_ANGLE_WIDTH_DEGREES,
        "ring_normal_width_degrees": HBOND_PI_NORMAL_WIDTH_DEGREES,
        "pi_normal_width_degrees": HBOND_PI_NORMAL_WIDTH_DEGREES,
    }
    counts: dict[str, int] = {}
    raw_features = config.get("features", [])
    for raw in raw_features:
        if not isinstance(raw, dict) or raw.get("name") not in {
            "atomic-hydrogen-bond-network",
            "ring-centred-hydrogen-bond-network",
            "pi-centred-hydrogen-bond-network",
        }:
            continue
        for interaction in raw.get("interactions", []):
            score = hydrogen_bond_interaction_score(
                interaction,
                coordinates=coordinates,
                index_base=0,
                defaults=defaults,
            )
            if score < threshold:
                continue
            donor = int(interaction["donor"])
            if (
                "acceptor_pi_group" in interaction
                or "acceptor_ring" in interaction
            ):
                pi_group = tuple(
                    int(atom)
                    for atom in interaction.get(
                        "acceptor_pi_group",
                        interaction.get("acceptor_ring", ()),
                    )
                )
                label = (
                    "solvent-donor>solute-pi:"
                    + ",".join(map(str, pi_group))
                    if all(atom < solute_atoms for atom in pi_group)
                    else "solute-donor>solvent-pi"
                    if donor < solute_atoms
                    else "solvent-donor>solvent-pi"
                )
            else:
                acceptor = int(interaction["acceptor"])
                label = (
                    f"solvent-donor>solute-atom:{acceptor}"
                    if acceptor < solute_atoms
                    else f"solute-donor:{donor}>solvent-atom"
                    if donor < solute_atoms
                    else "solvent-donor>solvent-atom"
                )
            counts[label] = counts.get(label, 0) + 1
    return (
        "|".join(f"{label}*{count}" for label, count in sorted(counts.items()))
        or "NONE"
    )


def _write_xyz(
    path: Path,
    solute_elements: tuple[str, ...],
    solute: np.ndarray,
    solvent_elements: tuple[str, ...],
    solvent_reference: np.ndarray,
    waters: np.ndarray,
    comment: str,
) -> None:
    validate_rigid_geometry(solvent_reference, waters)
    elements = solute_elements + solvent_elements * len(waters)
    coordinates = np.vstack((solute, waters.reshape(-1, 3)))
    lines = [str(len(elements)), comment]
    lines.extend(
        f"{symbol:2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
        for symbol, xyz in zip(elements, coordinates, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _resolve_budget(
    active_variable_count: int,
    population_size: int,
    offspring_size: int,
    *,
    turnover_target: float,
    maximum_generations: int,
    label: str,
) -> tuple[int, int, int]:
    """Return (generations, minimum_generations, turnover_budget).

    The previous runner used ``MAXIMUM_GENERATIONS`` as an accidental upper
    bound even for smoke-test values, while the turnover setting only
    controlled depth checks.  That allowed a run to finish after fewer than
    one effective population turnover and to report an empty feasible archive.
    A normal run now fails fast when its declared cap is under the minimum;
    ``ALLOW_UNDERBUDGET`` is reserved for explicitly labelled smoke tests.
    """
    turnover_budget = max(
        1,
        int(math.ceil(turnover_target * population_size / offspring_size)),
    )
    dimensional_budget = max(
        1,
        int(math.ceil(GENERATIONS_PER_ACTIVE_VARIABLE * active_variable_count)),
    )
    minimum_generations = max(turnover_budget, dimensional_budget)
    if maximum_generations < minimum_generations and not ALLOW_UNDERBUDGET:
        raise ValueError(
            f"SERAPH {label} generation cap is below the declared minimum "
            f"({maximum_generations} < {minimum_generations}); use a larger "
            "SERAPH_BENCHMARK_MAXIMUM_GENERATIONS or explicitly set "
            "SERAPH_BENCHMARK_ALLOW_UNDERBUDGET=1 for a smoke test"
        )
    generations = min(maximum_generations, minimum_generations)
    return generations, minimum_generations, turnover_budget


def run_case(
    name: str,
    solvent_count: int,
    output: Path,
    *,
    previous_population: np.ndarray | None = None,
) -> tuple[dict[str, object], np.ndarray]:
    continuation_npz = os.environ.get("SERAPH_BENCHMARK_CONTINUATION_POPULATION_NPZ")
    if previous_population is None and continuation_npz:
        archive = np.load(Path(continuation_npz), allow_pickle=False)
        if "population" not in archive:
            raise ValueError("continuation archive must contain a population array")
        previous_population = np.asarray(archive["population"], dtype=float)
        if previous_population.ndim != 2 or previous_population.shape[1] % 6:
            raise ValueError("continuation population must have 6 variables per rigid block")
    elements, solute, _comment = read_xyz_atoms_coords(_solute_path(name))
    solute_elements = tuple(elements)
    solute_charges = (
        _cm5_monomer_charges(name)
        if SEARCH_MODEL == "zaff-rigid" and ZAFF_CHARGE_SOURCE == "cm5"
        else _gfnff_static_charges(solute_elements, solute)
        if SEARCH_MODEL == "zaff-rigid"
        else np.asarray(
            json.loads(_charges_path(name).read_text(encoding="utf-8"))[
                "cm5_charges_e"
            ],
            dtype=float,
        )
        if isinstance(PHYSICAL_MODEL, SolutionFirstShellModel)
        else np.zeros(len(solute), dtype=float)
    )
    solvent_override = os.environ.get("SERAPH_BENCHMARK_SOLVENT_XYZ")
    solvent = (
        load_xyz_template(solvent_override, name="rigid-solvent")
        if solvent_override
        else resident_solvent_template("water")
    )
    if SEARCH_MODEL == "zaff-rigid" and ZAFF_CHARGE_SOURCE == "cm5":
        water_charges = _cm5_monomer_charges("water")
        solvent = replace(
            solvent,
            charges_e=tuple(float(value) for value in water_charges),
            source=f"{solvent.source}; B3LYP/6-31+G* GD3BJ CM5 charges",
        )
    elif SEARCH_MODEL == "zaff-rigid":
        solvent = replace(
            solvent,
            charges_e=_gfnff_static_charges(
                tuple(solvent.elements),
                np.asarray(solvent.coordinates_angstrom, dtype=float),
            ),
            source=f"{solvent.source}; frozen GFN-FF charges",
        )
    orientation_sites = (
        _orientation_sites(
            solute_elements,
            solute,
            _solute_pi_groups(name),
        )
        if ORIENTATION_COVERAGE
        else ()
    )
    orientation_model = _orientation_model(
        orientation_sites,
        solute_atom_count=len(solute),
        solvent_atom_count=len(solvent.elements),
        solvent_count=solvent_count,
    )
    center = np.mean(solute, axis=0)
    # Gas-phase runs do not define or apply an ellipsoidal cavity.  Axes are
    # constructed only by the solution-profile cavity builder below.
    shell_axes = np.zeros(3, dtype=float)
    active_axes = shell_axes
    cavity_rotation = np.eye(3)
    cavity_padding = 0.0
    if isinstance(PHYSICAL_MODEL, SolutionFirstShellModel):
        center, shell_axes, cavity_rotation, cavity_padding = (
            _adaptive_cavity_geometry(solute, solute_elements, solvent)
        )
        active_axes = shell_axes
    onsager_profile = EXPERIMENT_PROFILE == "first-shell-onsager"
    broad_wall_profile = EXPERIMENT_PROFILE == "first-shell-broad-wall"
    onsager_radius_angstrom = float(np.cbrt(np.prod(shell_axes))) if onsager_profile else 0.0
    if onsager_profile:
        # A fixed spherical envelope is deliberately broader than the tight
        # family cavity; it permits solvent rearrangement during exploration.
        onsager_radius_angstrom = max(onsager_radius_angstrom, float(np.max(shell_axes)))
        active_axes = np.full(3, onsager_radius_angstrom, dtype=float)
    wall = (
        None
        if isinstance(PHYSICAL_MODEL, GasPhaseClusterModel)
        else ellipsoidal_repulsive_site_boundary(
            center * BOHR_PER_ANGSTROM,
            active_axes * BOHR_PER_ANGSTROM,
            cavity_rotation,
            solute_elements + tuple(solvent.elements) * solvent_count,
        )
    )
    cpcm_field = (
        CPCMReactionField.compile(
            CPCMConfinement(
                center_bohr=center * BOHR_PER_ANGSTROM,
                semiaxes_bohr=shell_axes * BOHR_PER_ANGSTROM,
                rotation=cavity_rotation,
                dielectric=PHYSICAL_MODEL.dielectric,
                maximum_degree=6,
            )
        )
        if isinstance(PHYSICAL_MODEL, SolutionFirstShellModel)
        and not onsager_profile and not broad_wall_profile
        else None
    )
    cavity_area_angstrom2 = (
        _ellipsoid_area_knud_thomsen(shell_axes)
        if isinstance(PHYSICAL_MODEL, SolutionFirstShellModel)
        else 0.0
    )
    cavitation_energy_hartree = (
        CAVITATION_SURFACE_TENSION_KCAL_MOL_A2
        * cavity_area_angstrom2
        / HARTREE_TO_KCAL_PER_MOL
        if isinstance(PHYSICAL_MODEL, SolutionFirstShellModel)
        else 0.0
    )
    water_cm5 = np.asarray(solvent.charges_e, dtype=float)
    cpcm_charges = np.concatenate(
        (solute_charges, np.tile(water_cm5, solvent_count))
    )
    gas_contact_radii = np.asarray(
        [
            descriptor_vdw_radius(atomic_number(symbol) or 0)
            or uff_vdw_radius(atomic_number(symbol) or 0)
            or 1.5
            for symbol in solute_elements + tuple(solvent.elements) * solvent_count
        ],
        dtype=float,
    )

    def boundary_energy(
        coordinates: np.ndarray,
        all_elements: tuple[str, ...],
    ) -> float:
        if wall is None:
            return 0.0
        coordinates_bohr = coordinates * BOHR_PER_ANGSTROM
        value = float(wall.evaluate(coordinates_bohr, all_elements).energy_hartree)
        if onsager_profile:
            relative = coordinates_bohr - center[None, :] * BOHR_PER_ANGSTROM
            dipole = np.sum(relative * cpcm_charges[:, None], axis=0)
            dielectric_factor = (PHYSICAL_MODEL.dielectric - 1.0) / (2.0 * PHYSICAL_MODEL.dielectric + 1.0)
            value += -0.5 * dielectric_factor * float(np.dot(dipole, dipole)) / (onsager_radius_angstrom * BOHR_PER_ANGSTROM) ** 3
        elif cpcm_field is not None:
            value += float(cpcm_field.reaction_energy(coordinates_bohr, cpcm_charges))
            value += cavitation_energy_hartree
        return value

    def boundary_violation(coordinates: np.ndarray) -> float:
        if isinstance(PHYSICAL_MODEL, GasPhaseClusterModel):
            groups = (tuple(range(len(solute))),) + tuple(
                tuple(
                    range(
                        len(solute) + molecule * len(solvent.elements),
                        len(solute) + (molecule + 1) * len(solvent.elements),
                    )
                )
                for molecule in range(solvent_count)
            )
            return float(
                fragment_centroid_distance_violations(
                    coordinates[None, :, :],
                    groups,
                    PHYSICAL_MODEL.maximum_fragment_centroid_distance_angstrom,
                )[0]
                + fragment_contact_connectivity_violations(
                    coordinates[None, :, :],
                    groups,
                    gas_contact_radii,
                    contact_scale=PHYSICAL_MODEL.noncovalent_contact_scale,
                )[0]
            )
        return ellipsoidal_molecular_constraint_violation(
            coordinates * BOHR_PER_ANGSTROM,
            center * BOHR_PER_ANGSTROM,
            active_axes * BOHR_PER_ANGSTROM,
            np.eye(3),
        )
    translation_limit = (
        PHYSICAL_MODEL.maximum_fragment_centroid_distance_angstrom
        if isinstance(PHYSICAL_MODEL, GasPhaseClusterModel)
        else 6.0
    )
    z_translation_limit = translation_limit if isinstance(
        PHYSICAL_MODEL, GasPhaseClusterModel
    ) else 4.5
    bounds = np.tile(np.asarray((
        (-translation_limit, translation_limit),
        (-translation_limit, translation_limit),
        (-z_translation_limit, z_translation_limit),
        (-np.pi, np.pi), (-np.pi, np.pi), (-np.pi, np.pi),
    )), (solvent_count, 1))
    for molecule in range(solvent_count):
        bounds[6 * molecule : 6 * molecule + 3] += center[:, None]
    rotation_blocks = tuple(
        (6 * molecule + 3, 6 * molecule + 4, 6 * molecule + 5)
        for molecule in range(solvent_count)
    )
    rigid_pose_blocks = tuple(
        tuple(range(6 * molecule, 6 * molecule + 6))
        for molecule in range(solvent_count)
    )
    solution_profile = isinstance(PHYSICAL_MODEL, SolutionFirstShellModel)
    large_cluster = solvent_count >= LARGE_CLUSTER_WATER_COUNT
    population_per_variable = (
        LARGE_CLUSTER_POPULATION_PER_VARIABLE
        if large_cluster
        else POPULATION_PER_ACTIVE_VARIABLE
    )
    if POPULATION_SIZE_OVERRIDE is not None:
        population_size = int(POPULATION_SIZE_OVERRIDE)
    elif solution_profile:
        population_size = SOLUTION_POPULATION_SIZE
    else:
        population_size = int(
            np.clip(
                np.ceil(population_per_variable * len(bounds)),
                MINIMUM_POPULATION_SIZE,
                MAXIMUM_POPULATION_SIZE,
            )
        )
    offspring_size = (
        int(OFFSPRING_SIZE_OVERRIDE)
        if OFFSPRING_SIZE_OVERRIDE is not None
        else max(1, int(round(OFFSPRING_FRACTION * population_size)))
    )
    minimum_turnovers = (
        SOLUTION_MINIMUM_TURNOVERS
        if solution_profile
        else LARGE_CLUSTER_MINIMUM_TURNOVERS
        if large_cluster
        else MINIMUM_POPULATION_TURNOVERS
    )
    minimum_generations = max(
        1, int(math.ceil(minimum_turnovers * population_size / offspring_size))
    )
    gas_phase_generations, gas_phase_minimum_generations, gas_phase_turnover_budget = (
        _resolve_budget(
            len(bounds),
            population_size,
            offspring_size,
            turnover_target=(
                LARGE_CLUSTER_MINIMUM_TURNOVERS
                if large_cluster
                else MINIMUM_POPULATION_TURNOVERS
            ),
            maximum_generations=(
                LARGE_CLUSTER_MAXIMUM_GENERATIONS
                if large_cluster
                else MAXIMUM_GENERATIONS
            ),
            label="gas-phase",
        )
        if not solution_profile
        else (0, 0, 0)
    )
    solution_generations, solution_minimum_generations, solution_turnover_budget = (
        _resolve_budget(
            len(bounds),
            population_size,
            offspring_size,
            turnover_target=SOLUTION_MINIMUM_TURNOVERS,
            maximum_generations=(
                SOLUTION_MAX_GENERATIONS_LARGE
                if solvent_count >= LARGE_CLUSTER_WATER_COUNT
                else SOLUTION_MAX_GENERATIONS_SMALL
            ),
            label="solution",
        )
        if solution_profile
        else (0, 0, 0)
    )
    depth_check_interval = max(
        1,
        int(math.ceil(DEPTH_CHECK_TURNOVERS * population_size / offspring_size)),
    )
    rng = np.random.default_rng(SEED + solvent_count)
    if INITIALIZATION_PROVIDER in {
        "docking",
        "hybrid",
        "orientation-stratified",
    }:
        candidates, scores = _candidate_pool(
            solute_elements,
            solute,
            tuple(solvent.elements),
            solvent.coordinates_angstrom,
            solvent_count,
            bounds,
            rng,
            population_size,
            orientation_sites=orientation_sites,
        )
        signatures = [
            _orientation_signature(
                np.vstack(
                    (
                        solute,
                        _realize(
                            candidate,
                            solvent.coordinates_angstrom,
                            solvent_count,
                        ).reshape(-1, 3),
                    )
                ),
                orientation_model,
            )
            for candidate in candidates
        ]
        initial = (
            orientation_stratified_population(
                candidates,
                signatures,
                scores,
                population_size * REPLICAS,
                bounds,
                rng,
                guided_fraction=GUIDED_FRACTION,
                rotation_blocks=rotation_blocks,
            )
            if orientation_sites
            else site_guided_population(
                candidates,
                scores,
                population_size * REPLICAS,
                bounds,
                rng,
                guided_fraction=GUIDED_FRACTION,
                rotation_blocks=rotation_blocks,
            )
        )
    else:
        initial = _space_filling_pose_population(
            population_size * REPLICAS,
            bounds,
            rotation_blocks,
            rng,
            latin_hypercube=INITIALIZATION_PROVIDER
            in {"latin-hypercube", "hypercube"},
        )
    if previous_population is not None:
        previous_block_count = previous_population.shape[1] // 6
        added_block_count = solvent_count - previous_block_count
        if added_block_count < 1 or previous_population.shape[1] + 6 * added_block_count != 6 * solvent_count:
            raise ValueError("incremental continuation has incompatible frozen/active block counts")
        initial = incremental_block_population(
            previous_population,
            candidates[:, -6 * added_block_count :],
            initial,
            population_size * REPLICAS,
            rng,
            inherited_fraction=INHERITED_FRACTION,
        )
    xb_active = XB_FITNESS_REQUESTED and any(
        str(symbol).strip().upper() in {"F", "CL", "BR", "I"}
        for symbol in solute_elements + tuple(solvent.elements)
    )
    config = _feature_config(
        solute_elements,
        solute,
        solvent_count,
        tuple(solvent.elements),
        solvent.coordinates_angstrom,
        hbond_sampling_policy=HBOND_SAMPLING_POLICY,
        solute_pi_groups=_solute_pi_groups(name),
        include_shell_coverage=(
            ENFORCE_DIRECT_SHELL or USE_SOLUTE_COVERAGE_FITNESS
        ),
        include_diagnostic_features=False,
        include_xb=xb_active,
    )
    reporting_config = _feature_config(
        solute_elements,
        solute,
        solvent_count,
        tuple(solvent.elements),
        solvent.coordinates_angstrom,
        hbond_sampling_policy=HBOND_SAMPLING_POLICY,
        solute_pi_groups=_solute_pi_groups(name),
        include_xb=xb_active,
    )
    objectives_list = [
        GeneticObjective("physical-energy", source="physical-energy"),
    ]
    active_pareto_fitness_policy = dict(PARETO_FITNESS_POLICY)
    if not xb_active:
        active_pareto_fitness_policy["halogen_bond_network"] = "disabled (no XB-capable site)"
    if USE_HYDROGEN_BOND_FITNESS:
        objectives_list.append(
            GeneticObjective(
                "hydrogen-bond-network",
                source="feature:hydrogen-bond-network",
                sense="maximize",
                resolution=1.0e-10,
            )
        )
        if any(
            str(feature.get("name")) == "solvent-chain-coverage"
            for feature in config.get("features", ())
            if isinstance(feature, dict)
        ):
            objectives_list.append(
                GeneticObjective(
                    "solvent-chain-coverage",
                    source="feature:solvent-chain-coverage",
                    sense="maximize",
                    resolution=1.0e-10,
                )
            )
    if USE_SOLUTE_COVERAGE_FITNESS:
        objectives_list.append(
            GeneticObjective(
                "direct-shell-coverage",
                source="feature:direct-shell-coverage",
                sense="maximize",
                resolution=1.0e-10,
            )
        )
    if USE_NETWORK_COMPLETENESS_FITNESS and any(
        str(feature.get("name")) == "noncovalent-network-completeness"
        for feature in config.get("features", ())
        if isinstance(feature, dict)
    ):
        objectives_list.append(
            GeneticObjective(
                "noncovalent-network-completeness",
                source="feature:noncovalent-network-completeness",
                sense="maximize",
                resolution=1.0e-10,
            )
        )
    if xb_active:
        objectives_list.append(
            GeneticObjective(
                "halogen-bond-network",
                source="feature:halogen-bond-network",
                sense="maximize",
                resolution=1.0e-10,
            )
        )
    objectives = tuple(objectives_list)
    strategy = GeneticStrategy(
        bounds,
        population_size=population_size,
        offspring_size=offspring_size,
        generations=(
            solution_generations
            if solution_profile
            else LARGE_CLUSTER_MAXIMUM_GENERATIONS
            if large_cluster
            else gas_phase_generations
        ),
        islands=REPLICAS,
        migration_interval=10 if REPLICAS > 1 else 0,
        migration_size=2,
        initialization="site-guided",
        initial_population=initial,
        rotation_blocks=rotation_blocks,
        rigid_pose_blocks=rigid_pose_blocks,
        block_reset_probability=BLOCK_RESET_PROBABILITY,
        collective_pose_probability=COLLECTIVE_POSE_PROBABILITY,
        collective_translation_scale=0.04,
        collective_rotation_scale=0.20,
        collective_pose_center=center,
        objectives=objectives,
        seed=SEED,
    )
    def clash_threshold(left: str, right: str) -> float:
        hydrogen_count = int(left == "H") + int(right == "H")
        return 1.20 if hydrogen_count == 2 else 1.35 if hydrogen_count == 1 else 2.20

    solvent_elements = tuple(solvent.elements)
    moving_fixed_clash_thresholds = np.asarray(
        [
            [clash_threshold(moving, fixed) for fixed in solute_elements]
            for moving in solvent_elements
        ],
        dtype=float,
    )
    moving_moving_clash_thresholds = np.asarray(
        [
            [clash_threshold(left, right) for right in solvent_elements]
            for left in solvent_elements
        ],
        dtype=float,
    )
    all_elements = solute_elements + solvent_elements * solvent_count
    gas_fragment_groups = (tuple(range(len(solute))),) + tuple(
        tuple(
            range(
                len(solute) + molecule * len(solvent.elements),
                len(solute) + (molecule + 1) * len(solvent.elements),
            )
        )
        for molecule in range(solvent_count)
    )
    evaluations = 0
    backend_evaluations = 0
    depth_snapshots: list[dict[str, float | int]] = []
    depth_cluster_threshold: float | None = None
    previous_depth_medoids: np.ndarray | None = None
    depth_stable_counter = 0
    single_seed_converged = False
    single_seed_stop_reason = "maximum generation ceiling reached"
    started = time.perf_counter()
    executor = (
        None
        if SEARCH_MODEL == "zaff-rigid"
        else ThreadPoolExecutor(max_workers=XTB_WORKERS)
    )
    while not strategy.complete:
        proposals = strategy.propose()
        realized = []
        for proposal in proposals:
            waters = _realize(
                np.asarray(proposal.values),
                solvent.coordinates_angstrom,
                solvent_count,
            )
            coordinates = np.vstack((solute, waters.reshape(-1, 3)))
            realized.append((proposal, waters, coordinates))
        _feature_energies, feature_rows = feature_objective_hartree_batch(
            tuple(
                {"cartesian": {"coordinates_angstrom": coordinates.tolist()}}
                for _proposal, _waters, coordinates in realized
            ),
            config=config,
        )
        water_population = np.stack([item[1] for item in realized])
        coordinate_population = np.stack([item[2] for item in realized])
        clash_violations = interfragment_clash_violations_batch(
            water_population,
            solute,
            moving_fixed_clash_thresholds,
            moving_moving_clash_thresholds,
        )
        boundary_violations = (
            fragment_centroid_distance_violations(
                coordinate_population,
                gas_fragment_groups,
                PHYSICAL_MODEL.maximum_fragment_centroid_distance_angstrom,
            )
            + fragment_contact_connectivity_violations(
                coordinate_population,
                gas_fragment_groups,
                gas_contact_radii,
                contact_scale=PHYSICAL_MODEL.noncovalent_contact_scale,
            )
            if isinstance(PHYSICAL_MODEL, GasPhaseClusterModel)
            else ellipsoidal_molecular_constraint_violations(
                coordinate_population * BOHR_PER_ANGSTROM,
                center * BOHR_PER_ANGSTROM,
                active_axes * BOHR_PER_ANGSTROM,
                np.eye(3),
            )
        )
        prepared = []
        for row_index, ((proposal, waters, coordinates), features) in enumerate(zip(
            realized, feature_rows, strict=True
        )):
            violation = (
                feature_constraint_violation(features, config=config)
                if ENFORCE_DIRECT_SHELL
                else 0.0
            )
            violation += float(clash_violations[row_index])
            violation += float(boundary_violations[row_index])
            prepared.append(
                (
                    proposal,
                    waters,
                    coordinates,
                    features,
                    violation,
                )
            )

        feasible_indices = [
            index for index, item in enumerate(prepared) if item[4] <= 0.0
        ]
        boundary_values = np.zeros(len(prepared), dtype=float)
        if feasible_indices and wall is not None:
            feasible_coordinates_bohr = coordinate_population[
                feasible_indices
            ] * BOHR_PER_ANGSTROM
            local = (
                feasible_coordinates_bohr - wall.center_bohr
            ) @ wall.rotation
            rho = np.linalg.norm(local / wall.semiaxes_bohr, axis=2)
            inside = np.all(rho < 1.0, axis=1)
            valid_local = feasible_coordinates_bohr[inside]
            if len(valid_local):
                feasible_boundary = wall.batch_energies(valid_local, all_elements)
                if cpcm_field is not None:
                    feasible_boundary = feasible_boundary + cpcm_field.reaction_batch_energies(
                        valid_local, cpcm_charges
                    )
                mapped = np.asarray(feasible_indices)[inside]
                boundary_values[mapped] = feasible_boundary
            outside = np.asarray(feasible_indices)[~inside]
            boundary_values[outside] = 1.0e6
        prepared = [
            (*item, float(boundary_values[index]))
            for index, item in enumerate(prepared)
        ]

        def evaluate_energy(item) -> tuple[float, bool]:
            _proposal, _waters, coordinates, _features, violation, wall_energy = item
            if violation > 0.0:
                return 1.0e6, False
            energy = _search_energy(
                _waters,
                coordinates,
                solute_elements,
                solute,
                solute_charges,
                solvent,
            )
            energy += wall_energy
            return energy, True

        if SEARCH_MODEL == "zaff-rigid":
            energies_list: list[tuple[float, bool]] = [
                (1.0e6, False) for _item in prepared
            ]
            if feasible_indices:
                feasible_waters = np.stack(
                    [prepared[index][1] for index in feasible_indices]
                )
                zaff_energies = _zaff_energy_batch(
                    feasible_waters,
                    solute_elements,
                    solute,
                    solute_charges,
                    solvent,
                    electrostatic_model="point_charge_all_pairs",
                    radial_evaluation=ZAFF_RADIAL_EVALUATION,
                ) / HARTREE_TO_KCAL_PER_MOL
                for feasible_index, energy_hartree in zip(
                    feasible_indices, zaff_energies, strict=True
                ):
                    coordinates = prepared[feasible_index][2]
                    energies_list[feasible_index] = (
                        float(energy_hartree)
                        + prepared[feasible_index][5],
                        True,
                    )
            energies = tuple(energies_list)
        else:
            assert executor is not None
            energies = tuple(executor.map(evaluate_energy, prepared))
        batch = []
        for item, (energy_hartree, evaluated) in zip(
            prepared,
            energies,
            strict=True,
        ):
            proposal, _waters, _coordinates, features, violation, _wall = item
            backend_evaluations += int(evaluated)
            batch.append(
                PointEvaluation(
                    proposal.point_id,
                    energy_hartree,
                    physical_energy_hartree=energy_hartree,
                    features=features,
                    constraint_violation=violation,
                )
            )
        evaluations += len(batch)
        strategy.update(batch)
        completed_generations = len(strategy.generation_best_energy_hartree)
        if (
            completed_generations >= minimum_generations
            and completed_generations % depth_check_interval == 0
            and len(strategy.archive_population) > 0
        ):
            archive_energy = np.asarray(strategy.archive_values[:, 0], dtype=float)
            cutoff = float(np.min(archive_energy)) + (
                DEPTH_ENERGY_WINDOW_KCAL_MOL / HARTREE_TO_KCAL_PER_MOL
            )
            eligible = archive_energy <= cutoff
            descriptor = mixed_coordinate_embedding(
                strategy.archive_population[eligible],
                bounds,
                rotation_blocks=rotation_blocks,
                exchangeable_pose_groups=(
                    (rigid_pose_blocks,) if solvent_count > 1 else ()
                ),
            )
            clustering = cluster_phase_space(
                descriptor,
                geometric_rms_threshold=depth_cluster_threshold,
            )
            if depth_cluster_threshold is None:
                estimated_threshold = float(clustering.geometric_rms_threshold)
                depth_cluster_threshold = float(
                    np.clip(
                        estimated_threshold,
                        DEPTH_CYPHER_MIN_RMSD_ANGSTROM,
                        DEPTH_CYPHER_MAX_RMSD_ANGSTROM,
                    )
                )
                # Freeze the bounded threshold before recording the first
                # checkpoint.  Otherwise a very dense initial archive can
                # produce a sub-picometre cutoff and thousands of artificial
                # families, making the single-seed depth test impossible to
                # satisfy.
                clustering = cluster_phase_space(
                    descriptor,
                    geometric_rms_threshold=depth_cluster_threshold,
                )
            family_count = int(len(clustering.representative_frame_indices))
            current_depth_medoids = descriptor[
                clustering.representative_frame_indices
            ]
            best_energy = float(np.min(archive_energy))
            previous = depth_snapshots[-1] if depth_snapshots else None
            improvement_kcal = (
                None
                if previous is None
                else (
                    float(previous["best_energy_hartree"]) - best_energy
                ) * HARTREE_TO_KCAL_PER_MOL
            )
            family_set_drift = None
            if (
                previous_depth_medoids is not None
                and len(previous_depth_medoids) == len(current_depth_medoids)
            ):
                pair_rms = np.sqrt(
                    np.mean(
                        (
                            previous_depth_medoids[:, None, :]
                            - current_depth_medoids[None, :, :]
                        )
                        ** 2,
                        axis=2,
                    )
                )
                family_set_drift = float(
                    max(
                        np.max(np.min(pair_rms, axis=0)),
                        np.max(np.min(pair_rms, axis=1)),
                    )
                )
            family_identity_stable = (
                family_set_drift is not None
                and family_set_drift <= float(depth_cluster_threshold)
            )
            if (
                previous is not None
                and family_count == int(previous["family_count"])
                and family_identity_stable
                and (improvement_kcal or 0.0)
                <= DEPTH_MAX_ENERGY_IMPROVEMENT_KCAL_MOL
            ):
                depth_stable_counter += 1
            else:
                depth_stable_counter = 0
            depth_snapshots.append(
                {
                    "generations": completed_generations,
                    "family_count": family_count,
                    "best_energy_hartree": best_energy,
                    "energy_improvement_kcal_mol": (
                        0.0 if improvement_kcal is None else improvement_kcal
                    ),
                    "stable_counter": depth_stable_counter,
                    "family_set_drift_rms": family_set_drift,
                }
            )
            previous_depth_medoids = current_depth_medoids.copy()
            if depth_stable_counter >= DEPTH_STABLE_CHECKS:
                single_seed_converged = True
                single_seed_stop_reason = "CYPHER family/energy saturation"
                strategy.stop_reason = single_seed_stop_reason
                break
    if executor is not None:
        executor.shutdown(wait=True)
    if not len(strategy.archive_population):
        raise RuntimeError(f"{name} GA produced no feasible archive member")
    energy_column = strategy.archive_values[:, 0]
    winner = int(np.argmin(energy_column))
    values = strategy.archive_population[winner]
    energy_hartree = float(strategy.archive_values[winner, 0])
    winner_waters = _realize(values, solvent.coordinates_angstrom, solvent_count)
    winner_coordinates = np.vstack((solute, winner_waters.reshape(-1, 3)))
    _feature_energy, winner_features = feature_objective_hartree(
        {"cartesian": {"coordinates_angstrom": winner_coordinates.tolist()}},
        config=reporting_config,
    )
    coverage = float(
        next(
            value
            for feature_name, value, _contribution in winner_features
            if feature_name == "direct-shell-coverage"
        )
    )
    eligible_indices = np.arange(len(energy_column), dtype=int)
    objective_loss = strategy.archive_values.copy()
    objective_loss[:, 1:] *= -1.0
    cypher_selection = cluster_exploration_samples(
        strategy.archive_population[eligible_indices],
        bounds,
        energy_column[eligible_indices],
        sampler="GENETIC_ALGORITHM",
        objectives=objective_loss,
        rotation_blocks=rotation_blocks,
        exchangeable_pose_groups=(
            (rigid_pose_blocks,) if solvent_count > 1 else ()
        ),
        maximum_representatives=OPTIMIZATION_STARTS,
    )
    archive_order = eligible_indices[cypher_selection.selected_sample_indices]

    def refine(start_values: np.ndarray) -> tuple[np.ndarray, float, float, int]:
        from scipy.optimize import minimize

        calls = 0
        source_values = np.asarray(start_values, dtype=float)
        source_waters = _realize(
            source_values,
            solvent.coordinates_angstrom,
            solvent_count,
        )
        source_coordinates = np.vstack((solute, source_waters.reshape(-1, 3)))
        source_motif = _hbond_motif_signature(
            reporting_config,
            source_coordinates,
            solute_atoms=len(solute),
        )

        def target(candidate: np.ndarray) -> float:
            nonlocal calls
            local_waters = _realize(
                np.asarray(candidate),
                solvent.coordinates_angstrom,
                solvent_count,
            )
            local_coordinates = np.vstack((solute, local_waters.reshape(-1, 3)))
            _feature_energy, local_features = feature_objective_hartree(
                {"cartesian": {"coordinates_angstrom": local_coordinates.tolist()}},
                config=config,
            )
            violation = (
                feature_constraint_violation(local_features, config=config)
                if ENFORCE_DIRECT_SHELL
                else 0.0
            )
            violation += _clash_violation(
                local_waters,
                solute_elements,
                solute,
                tuple(solvent.elements),
            )
            violation += boundary_violation(local_coordinates)
            if violation > 0.0:
                return -20.0 + 1000.0 * violation
            calls += 1
            all_elements = solute_elements + tuple(solvent.elements) * solvent_count
            energy = _search_energy(
                local_waters,
                local_coordinates,
                solute_elements,
                solute,
                solute_charges,
                solvent,
            )
            energy += boundary_energy(local_coordinates, all_elements)
            return energy

        optimized = minimize(
            target,
            source_values,
            method="Powell",
            bounds=tuple(map(tuple, bounds)),
            options={
                "maxfev": LOCAL_REFINEMENT_MAX_EVALUATIONS,
                "xtol": 2.0e-3,
                "ftol": 1.0e-7,
            },
        )
        refined_values = np.asarray(optimized.x, dtype=float)
        refined_waters = _realize(
            refined_values,
            solvent.coordinates_angstrom,
            solvent_count,
        )
        refined_coordinates = np.vstack((solute, refined_waters.reshape(-1, 3)))
        _feature_energy, refined_features = feature_objective_hartree(
            {"cartesian": {"coordinates_angstrom": refined_coordinates.tolist()}},
            config=reporting_config,
        )
        refined_violation = (
            feature_constraint_violation(refined_features, config=config)
            if ENFORCE_DIRECT_SHELL
            else 0.0
        )
        refined_violation += _clash_violation(
            refined_waters,
            solute_elements,
            solute,
            tuple(solvent.elements),
        )
        refined_violation += boundary_violation(refined_coordinates)
        refined_coverage = next(
            value
            for feature_name, value, _contribution in refined_features
            if feature_name == "direct-shell-coverage"
        )
        refined_motif = _hbond_motif_signature(
            reporting_config,
            refined_coordinates,
            solute_atoms=len(solute),
        )
        if refined_violation > 0.0:
            refined_energy = 1.0e6
        else:
            all_elements = solute_elements + tuple(solvent.elements) * solvent_count
            refined_energy = _search_energy(
                refined_waters,
                refined_coordinates,
                solute_elements,
                solute,
                solute_charges,
                solvent,
            )
            refined_energy += boundary_energy(refined_coordinates, all_elements)
            calls += 1
        source_energy = target(source_values)
        # Rigid medoid refinement is an exploitation step inside one Pareto
        # basin.  Never accept a higher-energy pose or a migration to another
        # noncovalent motif; retain the original medoid in either case.
        if refined_energy > source_energy + 1.0e-12 or refined_motif != source_motif:
            source_features = feature_objective_hartree(
                {"cartesian": {"coordinates_angstrom": source_coordinates.tolist()}},
                config=reporting_config,
            )[1]
            source_coverage = next(
                value
                for feature_name, value, _contribution in source_features
                if feature_name == "direct-shell-coverage"
            )
            return source_values, source_energy, float(source_coverage), calls
        return refined_values, refined_energy, float(refined_coverage), calls

    if HANDOFF_PROTOCOL in {"gfnff-optimize", "zaff-fast-optimize"}:
        with ThreadPoolExecutor(
            max_workers=min(XTB_WORKERS, len(archive_order))
        ) as executor:
            refinements = tuple(
                executor.map(
                    refine,
                    (
                        strategy.archive_population[index]
                        for index in archive_order
                    ),
                )
            )
        geometry_stage = (
            "post-zaff-fast-rigid-optimization"
            if HANDOFF_PROTOCOL == "zaff-fast-optimize"
            else "post-gfnff-optimization"
        )
    else:
        refinements_list = []
        for archive_index in archive_order:
            raw_values = np.asarray(
                strategy.archive_population[archive_index], dtype=float
            )
            raw_waters = _realize(
                raw_values,
                solvent.coordinates_angstrom,
                solvent_count,
            )
            raw_coordinates = np.vstack((solute, raw_waters.reshape(-1, 3)))
            _feature_energy, raw_features = feature_objective_hartree(
                {
                    "cartesian": {
                        "coordinates_angstrom": raw_coordinates.tolist()
                    }
                },
                config=reporting_config,
            )
            raw_coverage = next(
                value
                for feature_name, value, _contribution in raw_features
                if feature_name == "direct-shell-coverage"
            )
            refinements_list.append(
                (
                    raw_values,
                    float(energy_column[archive_index]),
                    float(raw_coverage),
                    0,
                )
            )
        refinements = tuple(refinements_list)
        geometry_stage = "pre-l0-screen"
    refinement_backend_evaluations = sum(item[3] for item in refinements)
    backend_evaluations += refinement_backend_evaluations
    optimized_records = []
    all_elements = solute_elements + tuple(solvent.elements) * solvent_count
    for start_index, (
        refined_values,
        refined_energy,
        refined_coverage,
        _calls,
    ) in enumerate(refinements):
        if refined_energy >= 1.0e6:
            continue
        refined_waters = _realize(
            refined_values,
            solvent.coordinates_angstrom,
            solvent_count,
        )
        refined_coordinates = np.vstack(
            (solute, refined_waters.reshape(-1, 3))
        )
        source_values = np.asarray(
            strategy.archive_population[int(archive_order[start_index])],
            dtype=float,
        )
        source_waters = _realize(
            source_values,
            solvent.coordinates_angstrom,
            solvent_count,
        )
        source_coordinates = np.vstack((solute, source_waters.reshape(-1, 3)))
        solvent_bonds = _bonds(
            tuple(solvent.elements),
            solvent.coordinates_angstrom,
        )
        required_bonds = list(_bonds(solute_elements, solute))
        required_bonds.extend(
            (
                len(solute) + molecule * len(solvent.elements) + left,
                len(solute) + molecule * len(solvent.elements) + right,
            )
            for molecule in range(solvent_count)
            for left, right in solvent_bonds
        )
        fragment_groups = [tuple(range(len(solute)))]
        fragment_groups.extend(
            tuple(
                range(
                    len(solute) + molecule * len(solvent.elements),
                    len(solute) + (molecule + 1) * len(solvent.elements),
                )
            )
            for molecule in range(solvent_count)
        )
        integrity = molecular_integrity_report(
            all_elements,
            source_coordinates,
            refined_coordinates,
            required_bonds,
            fragment_atom_groups=fragment_groups,
        )
        if not integrity.valid:
            continue
        initial_orientation_signature = _orientation_signature(
            source_coordinates,
            orientation_model,
        )
        final_orientation_signature = _orientation_signature(
            refined_coordinates,
            orientation_model,
        )
        orientation_change = orientation_migration(
            initial_orientation_signature,
            final_orientation_signature,
        )
        _feature_energy, optimized_features = feature_objective_hartree(
            {
                "cartesian": {
                    "coordinates_angstrom": refined_coordinates.tolist()
                }
            },
            config=reporting_config,
        )
        optimized_feature_values = {
            feature_name: float(value)
            for feature_name, value, _contribution in optimized_features
        }
        optimized_records.append(
            {
                "point_id": f"handoff-{start_index:06d}",
                "physical_energy_hartree": float(refined_energy),
                "elements": all_elements,
                "coordinates_angstrom": refined_coordinates,
                "pose_values": np.asarray(refined_values, dtype=float),
                "direct_shell_coverage": float(refined_coverage),
                "solvent_chain_coverage_score": float(refined_coverage),
                "noncovalent_network_completeness_score": optimized_feature_values.get(
                    "noncovalent-network-completeness", 0.0
                ),
                "hydrogen_bond_network_score": optimized_feature_values[
                    "hydrogen-bond-network"
                ],
                "atomic_hydrogen_bond_network_score": (
                    optimized_feature_values[
                        "atomic-hydrogen-bond-network"
                    ]
                ),
                "ring_centred_hydrogen_bond_network_score": (
                    optimized_feature_values.get(
                        "ring-centred-hydrogen-bond-network",
                        0.0,
                    )
                ),
                "pi_centred_hydrogen_bond_network_score": (
                    optimized_feature_values.get(
                        "pi-centred-hydrogen-bond-network",
                        0.0,
                    )
                ),
                "experimental_motif_signature": _hbond_motif_signature(
                    reporting_config,
                    refined_coordinates,
                    solute_atoms=len(solute),
                ),
                "interaction_orientation_signature": (
                    final_orientation_signature
                ),
                "initial_interaction_orientation_signature": (
                    initial_orientation_signature
                ),
                "interaction_orientation_migration": (
                    orientation_change.status
                ),
                "interaction_orientation_model": orientation_model,
                "molecular_integrity": {
                    "valid": integrity.valid,
                    "broken_bonds": list(integrity.broken_bonds),
                    "compressed_bonds": list(integrity.compressed_bonds),
                    "unexpected_interfragment_bonds": list(
                        integrity.unexpected_interfragment_bonds
                    ),
                },
                "rotational_constants_mhz": dict(
                    zip(
                        ("A", "B", "C"),
                        rotational_constants_MHz(
                            Structure(
                                list(all_elements),
                                [
                                    tuple(map(float, row))
                                    for row in refined_coordinates
                                ],
                            )
                        ),
                        strict=True,
                    )
                ),
                "source_archive_index": int(archive_order[start_index]),
                "source_physical_energy_hartree": float(
                    energy_column[int(archive_order[start_index])]
                ),
                "source_experimental_motif_signature": _hbond_motif_signature(
                    reporting_config,
                    source_coordinates,
                    solute_atoms=len(solute),
                ),
                "geometry_stage": geometry_stage,
                "next_stage": (
                    "L0 single-point screening"
                    if HANDOFF_PROTOCOL == "l0-screen"
                    else "CYPHER optimized-minimum retention"
                ),
                "source_pareto_member": bool(
                    int(cypher_selection.selected_sample_indices[start_index])
                    in set(map(int, cypher_selection.pareto_sample_indices))
                ),
                "source_objective_extreme": bool(
                    int(cypher_selection.selected_sample_indices[start_index])
                    in set(map(int, cypher_selection.objective_extreme_indices))
                ),
            }
        )
    if not optimized_records:
        raise RuntimeError(f"{name} produced no optimizable CYPHER representative")
    water_path = Path(
        os.environ.get(
            "SERAPH_BENCHMARK_SOLVENT_XYZ",
            str(
                ROOT
                / "packages/matrix-morpheus/src/matrix_morpheus/data/se_geometries/xyz"
                / "water.xyz"
            ),
        )
    ).expanduser().resolve()
    minimum_reduction = reduce_optimized_structure_records(
        optimized_records,
        [
            {"xyz_path": str(_solute_path(name)), "count": 1},
            {"xyz_path": str(water_path), "count": solvent_count},
        ],
        rmsd_threshold_angstrom=0.35,
        maximum_minima=RETAINED_MINIMA if RETENTION_MODE == "count" else None,
        relative_energy_window=(
            REFINEMENT_ENERGY_WINDOW_KCAL_MOL / 627.5094740631
            if RETENTION_MODE == "energy-window"
            else None
        ),
        retention_policy=RETENTION_POLICY,
        experimental_feature_keys=(
            (
                "atomic_hydrogen_bond_network_score",
                "solvent_chain_coverage_score",
                "ring_centred_hydrogen_bond_network_score",
                "pi_centred_hydrogen_bond_network_score",
            )
            if RETENTION_POLICY != "thermodynamic"
            else ()
        ),
        experimental_signature_keys=(
            (
                "experimental_motif_signature",
                "interaction_orientation_signature",
                # Preserve the basin sampled before any local refinement.
                # L0 relaxation may migrate a weak pi contact; retaining only
                # the final signature would erase a syn/anti family that was
                # actually explored by SENTINEL.
                "initial_interaction_orientation_signature",
            )
            if RETENTION_POLICY != "thermodynamic"
            else ()
        ),
        maximum_experimental_minima=(
            MAXIMUM_EXPERIMENTAL_MINIMA
            if RETENTION_POLICY != "thermodynamic"
            else None
        ),
    )
    retained_records = _retain_family_medoids(
        [dict(record) for record in minimum_reduction.records]
    )
    if EXPERIMENT_PROFILE == "gas-phase":
        run_label = "gas-phase; distant anti-dissociation wall"
        xyz_suffix = "_gas_phase"
    elif EXPERIMENT_PROFILE == "first-shell-cpcm":
        run_label = "first-shell; ellipsoidal CPCM and confinement"
        xyz_suffix = "_cpcm_shell"
    else:
        run_label = (
            "shell-constrained" if ENFORCE_DIRECT_SHELL else "unconstrained"
        )
        xyz_suffix = "" if ENFORCE_DIRECT_SHELL else "_unconstrained"
    candidate_records = []
    minimum_retained_energy = min(
        float(item["physical_energy_hartree"]) for item in retained_records
    )
    for number, retained_record in enumerate(retained_records, start=1):
        candidate_path = output / (
            f"{name}_{solvent_count}w_sentinel_ga{xyz_suffix}"
            f"_candidate{number:02d}.xyz"
        )
        _write_xyz(
            candidate_path,
            solute_elements,
            solute,
            tuple(solvent.elements),
            solvent.coordinates_angstrom,
            np.asarray(
                retained_record["coordinates_angstrom"],
                dtype=float,
            )[len(solute) :].reshape(solvent_count, -1, 3),
            (
                f"SENTINEL GFN-FF candidate ({run_label}); "
                f"CYPHER {geometry_stage}; "
                f"coverage={float(retained_record['direct_shell_coverage']):.8f}; "
                f"energy={float(retained_record['physical_energy_hartree']):.12f} Eh"
            ),
        )
        try:
            candidate_xyz_record = str(candidate_path.relative_to(ROOT))
        except ValueError:
            candidate_xyz_record = str(candidate_path)
        candidate_records.append(
            {
                "candidate": number,
                "xyz": candidate_xyz_record,
                "physical_energy_hartree": float(
                    retained_record["physical_energy_hartree"]
                ),
                "source_physical_energy_hartree": float(
                    retained_record["source_physical_energy_hartree"]
                ),
                "source_experimental_motif_signature": str(
                    retained_record["source_experimental_motif_signature"]
                ),
                "relative_energy_kcal_mol": (
                    float(retained_record["physical_energy_hartree"])
                    - minimum_retained_energy
                )
                * 627.5094740631,
                "atomic_hydrogen_bond_network_score": float(
                    retained_record["atomic_hydrogen_bond_network_score"]
                ),
                "solvent_chain_coverage_score": float(
                    retained_record["solvent_chain_coverage_score"]
                ),
                "noncovalent_network_completeness_score": float(
                    retained_record.get("noncovalent_network_completeness_score", 0.0)
                ),
                "ring_centred_hydrogen_bond_network_score": float(
                    retained_record[
                        "ring_centred_hydrogen_bond_network_score"
                    ]
                ),
                "pi_centred_hydrogen_bond_network_score": float(
                    retained_record["pi_centred_hydrogen_bond_network_score"]
                ),
                "experimental_motif_signature": str(
                    retained_record["experimental_motif_signature"]
                ),
                "interaction_orientation_signature": str(
                    retained_record["interaction_orientation_signature"]
                ),
                "initial_interaction_orientation_signature": str(
                    retained_record[
                        "initial_interaction_orientation_signature"
                    ]
                ),
                "interaction_orientation_migration": str(
                    retained_record["interaction_orientation_migration"]
                ),
                "interaction_orientation_model": retained_record[
                    "interaction_orientation_model"
                ],
                "molecular_integrity": retained_record[
                    "molecular_integrity"
                ],
                "rotational_constants_mhz": {
                    key: float(value)
                    for key, value in dict(
                        retained_record["rotational_constants_mhz"]
                    ).items()
                },
                "retention_channels": list(
                    retained_record.get("cypher_retention_channels", ())
                ),
                "geometry_stage": str(retained_record["geometry_stage"]),
                "next_stage": str(retained_record["next_stage"]),
            }
        )
    best_retained = min(
        retained_records,
        key=lambda record: float(record["physical_energy_hartree"]),
    )
    if float(best_retained["physical_energy_hartree"]) < energy_hartree:
        values = np.asarray(best_retained["pose_values"], dtype=float)
        energy_hartree = float(best_retained["physical_energy_hartree"])
        coverage = float(best_retained["direct_shell_coverage"])
    waters = _realize(values, solvent.coordinates_angstrom, solvent_count)
    final_coordinates = np.vstack((solute, waters.reshape(-1, 3)))
    _feature_energy, final_features = feature_objective_hartree(
        {"cartesian": {"coordinates_angstrom": final_coordinates.tolist()}},
        config=reporting_config,
    )
    coverage = float(
        next(
            value
            for feature_name, value, _contribution in final_features
            if feature_name == "direct-shell-coverage"
        )
    )
    feature_values = {
        feature_name: float(value)
        for feature_name, value, _contribution in final_features
    }
    hydrogen_bond_score = feature_values["hydrogen-bond-network"]
    atomic_hydrogen_bond_score = feature_values[
        "atomic-hydrogen-bond-network"
    ]
    ring_hydrogen_bond_score = feature_values.get(
        "ring-centred-hydrogen-bond-network",
        0.0,
    )
    pi_hydrogen_bond_score = feature_values.get(
        "pi-centred-hydrogen-bond-network",
        0.0,
    )
    network_completeness_score = feature_values.get(
        "noncovalent-network-completeness", 0.0
    )
    elapsed = time.perf_counter() - started
    final_coordinates_bohr = final_coordinates * BOHR_PER_ANGSTROM
    wall_energy_hartree = (
        0.0
        if wall is None
        else float(wall.evaluate(final_coordinates_bohr, all_elements).energy_hartree)
    )
    cpcm_reaction_energy_hartree = (
        float(cpcm_field.reaction_energy(final_coordinates_bohr, cpcm_charges))
        if cpcm_field is not None
        else 0.0
    )
    zaff_energy = _zaff_energy(
        waters,
        solute_elements,
        solute,
        solute_charges,
        solvent,
    )
    xyz_path = output / f"{name}_{solvent_count}w_sentinel_ga{xyz_suffix}.xyz"
    _write_xyz(
        xyz_path,
        solute_elements,
        solute,
        tuple(solvent.elements),
        solvent.coordinates_angstrom,
        waters,
        (
            f"SENTINEL simultaneous GA ({run_label}); coverage={coverage:.8f}; "
            f"{SEARCH_MODEL_LABEL}"
            f"={energy_hartree:.12f} Eh"
        ),
    )
    try:
        xyz_record = str(xyz_path.relative_to(ROOT))
    except ValueError:
        xyz_record = str(xyz_path)
    archive_path = output / (
        f"{name}_{solvent_count}w_sentinel_ga{xyz_suffix}_archive.npz"
    )
    np.savez_compressed(
        archive_path,
        population=strategy.archive_population,
        objective_values=strategy.archive_values,
        refinement_indices=archive_order,
    )
    try:
        archive_record = str(archive_path.relative_to(ROOT))
    except ValueError:
        archive_record = str(archive_path)
    record = {
        "solute": name,
        "water_count": solvent_count,
        "population_size": population_size,
        "replicas": REPLICAS,
        "offspring_size": offspring_size,
        "generations": len(strategy.generation_best_energy_hartree),
        "maximum_generations": (
            solution_generations
            if solution_profile
            else LARGE_CLUSTER_MAXIMUM_GENERATIONS
            if large_cluster
            else gas_phase_generations
        ),
        "budget": {
            "budget_policy": "maximum_of_turnover_and_dimensional_budget",
            "allow_underbudget": ALLOW_UNDERBUDGET,
            "minimum_generations": (
                gas_phase_minimum_generations if not solution_profile else solution_minimum_generations
            ),
            "turnover_generation_budget": (
                gas_phase_turnover_budget if not solution_profile else solution_turnover_budget
            ),
            "active_variable_count": len(bounds),
            "population_size": population_size,
            "offspring_size": offspring_size,
            "effective_population_turnovers": (
                (gas_phase_generations * offspring_size / population_size)
                if not solution_profile
                else (solution_generations * offspring_size / population_size)
            ),
        },
        "single_seed_converged": single_seed_converged,
        "single_seed_stop_reason": single_seed_stop_reason,
        "single_seed_depth_snapshots": depth_snapshots,
        "single_seed_depth_policy": {
            "active_variable_count": len(bounds),
            "generation_budget_formula": (
                "ceil(generations_per_active_variable * active_variables)"
            ),
            "generations_per_active_variable": GENERATIONS_PER_ACTIVE_VARIABLE,
            "population_formula": (
                "explicit SERAPH_BENCHMARK_POPULATION_SIZE override"
                if POPULATION_SIZE_OVERRIDE is not None
                else "clip(8 * active_variables, 64, 256)"
            ),
            "population_turnover_definition": (
                "offspring evaluations divided by population size"
            ),
            "minimum_population_turnovers": MINIMUM_POPULATION_TURNOVERS,
            "checkpoint_interval_population_turnovers": DEPTH_CHECK_TURNOVERS,
            "minimum_generations": minimum_generations,
            "checkpoint_interval_generations": depth_check_interval,
            "required_consecutive_stable_checkpoints": DEPTH_STABLE_CHECKS,
            "family_energy_window_kcal_mol": DEPTH_ENERGY_WINDOW_KCAL_MOL,
            "maximum_best_energy_improvement_kcal_mol": (
                DEPTH_MAX_ENERGY_IMPROVEMENT_KCAL_MOL
            ),
            "frozen_cypher_geometric_rms_threshold": depth_cluster_threshold,
            "family_identity_test": (
                "symmetric medoid-set RMS drift no larger than the frozen "
                "CYPHER threshold"
            ),
        },
        "evaluations": evaluations,
        "backend_evaluations": backend_evaluations,
        "local_refinement_backend_evaluations": refinement_backend_evaluations,
        "local_refinement_starts": OPTIMIZATION_STARTS,
        "local_refinement_distinct_starts": len(archive_order),
        "retention_mode": RETENTION_MODE,
        "retention_policy": RETENTION_POLICY,
        "initialization_provider": INITIALIZATION_PROVIDER,
        "available_initialization_providers": [
            "random",
            "latin-hypercube",
            "docking",
            "hybrid",
            "orientation-stratified",
            "sequential-scan (SENTINEL strategy alternative)",
        ],
        "docking_guided_fraction": GUIDED_FRACTION,
        "interaction_orientation_coverage": {
            "enabled": bool(orientation_sites),
            "soft": True,
            "energy_coefficient": 0.0,
            "site_count": len(orientation_sites),
            "azimuth_sectors": ORIENTATION_AZIMUTH_SECTORS,
            "solvent_specific": False,
        },
        "handoff_protocol": HANDOFF_PROTOCOL,
        "geometry_optimization_during_handoff": (
            "ZAFF-fast rigid"
            if HANDOFF_PROTOCOL == "zaff-fast-optimize"
            else "GFN-FF"
            if HANDOFF_PROTOCOL == "gfnff-optimize"
            else None
        ),
        "l0_screening_level": (
            "B3LYP/6-31+G*+D3BJ"
            if HANDOFF_PROTOCOL == "l0-screen"
            else None
        ),
        "maximum_experimental_minima": (
            MAXIMUM_EXPERIMENTAL_MINIMA
            if RETENTION_POLICY != "thermodynamic"
            else None
        ),
        "retained_minima_target": (
            RETAINED_MINIMA if RETENTION_MODE == "count" else None
        ),
        "retention_energy_window_kcal_mol": (
            REFINEMENT_ENERGY_WINDOW_KCAL_MOL
            if RETENTION_MODE == "energy-window"
            else None
        ),
        "cypher_pareto_candidates": len(
            cypher_selection.pareto_sample_indices
        ),
        "cypher_optimized_minima_before_retention": (
            minimum_reduction.original_count
        ),
        "cypher_optimized_minima_retained": minimum_reduction.unique_count,
        "cypher_family_medoids_retained": len(retained_records),
        "cypher_optimized_minimum_rmsd_threshold_angstrom": (
            minimum_reduction.rmsd_threshold_angstrom
        ),
        "retained_candidate_records": candidate_records,
        "incremental_parent_population_used": previous_population is not None,
        "incremental_frozen_block_count": (
            int(previous_population.shape[1] // 6) if previous_population is not None else 0
        ),
        "incremental_added_block_count": (
            int(solvent_count - previous_population.shape[1] // 6)
            if previous_population is not None else int(solvent_count)
        ),
        "inherited_fraction": (
            INHERITED_FRACTION if previous_population is not None else 0.0
        ),
        "block_reset_probability": BLOCK_RESET_PROBABILITY,
        "collective_pose_probability": COLLECTIVE_POSE_PROBABILITY,
        "block_reset_events": strategy.block_reset_events,
        "collective_pose_events": strategy.collective_pose_events,
        "experiment_profile": EXPERIMENT_PROFILE,
        "boundary": (
            "ellipsoidal-cpcm"
            if cpcm_field is not None
            else "vacuum-with-fragment-centroid-dissociation-guard"
            if EXPERIMENT_PROFILE == "gas-phase"
            else "vacuum-with-ellipsoidal-confinement"
        ),
        "ellipsoid_semiaxes_angstrom": (
            None
            if isinstance(PHYSICAL_MODEL, GasPhaseClusterModel)
            else active_axes.tolist()
        ),
        "maximum_fragment_centroid_distance_angstrom": (
            PHYSICAL_MODEL.maximum_fragment_centroid_distance_angstrom
            if isinstance(PHYSICAL_MODEL, GasPhaseClusterModel)
            else None
        ),
        "gas_fragment_connectivity": (
            {
                "required": True,
                "edge_definition": "interfragment atom contact",
                "radius_source": "descriptor-vdw with UFF fallback",
                "contact_scale": PHYSICAL_MODEL.noncovalent_contact_scale,
            }
            if isinstance(PHYSICAL_MODEL, GasPhaseClusterModel)
            else None
        ),
        "wall_role": (
            "anti-dissociation-only"
            if EXPERIMENT_PROFILE == "gas-phase"
            else "first-shell-confinement"
        ),
        "cpcm_dielectric": 80.2 if cpcm_field is not None else None,
        "cpcm_charge_model": (
            "isolated PBE0/def2-TZVP CM5 solute and water"
            if cpcm_field is not None
            else None
        ),
        "physical_objective": SEARCH_MODEL_LABEL,
        "search_model": SEARCH_MODEL,
        "zaff_electrostatic_model": (
            "point_charge_all_pairs" if SEARCH_MODEL == "zaff-rigid" else None
        ),
        "zaff_radial_evaluation": (
            ZAFF_RADIAL_EVALUATION if SEARCH_MODEL == "zaff-rigid" else None
        ),
        "zaff_parameter_source": (
            ZAFF_PARAMETER_SOURCE if SEARCH_MODEL == "zaff-rigid" else None
        ),
        "zaff_charge_source": (
            ZAFF_CHARGE_SOURCE if SEARCH_MODEL == "zaff-rigid" else None
        ),
        "cavity_geometry": (
            "principal-axis-bounding-box-plus-solvent-vdw"
            if isinstance(PHYSICAL_MODEL, SolutionFirstShellModel)
            else "not-used-gas-phase"
        ),
        "cavity_semiaxes_angstrom": (
            None
            if isinstance(PHYSICAL_MODEL, GasPhaseClusterModel)
            else [float(value) for value in shell_axes]
        ),
        "cavity_padding_angstrom": float(cavity_padding),
        "cavity_delta_vdw_factor": float(CAVITY_DELTA_VDW_FACTOR),
        "cavity_surface_area_angstrom2": float(cavity_area_angstrom2),
        "cavitation_surface_tension_kcal_mol_a2": (
            float(CAVITATION_SURFACE_TENSION_KCAL_MOL_A2)
            if cpcm_field is not None else None
        ),
        "cavitation_energy_hartree": float(cavitation_energy_hartree),
        "cavity_target": CAVITY_TARGET,
        "zaff_directional_library": (
            ZAFF_DIRECTIONAL_LIBRARY_PATH if SEARCH_MODEL == "zaff-rigid" else None
        ),
        "active_pareto_objectives": [
            objective.name for objective in objectives
        ],
        "pareto_fitness_policy": active_pareto_fitness_policy,
        "experiment_target": EXPERIMENT_TARGET,
        "experimental_reference": EXPERIMENTAL_REFERENCES.get(name),
        "starting_solute_rotational_constants_mhz": dict(
            zip(
                ("A", "B", "C"),
                rotational_constants_MHz(
                    Structure(
                        list(solute_elements),
                        [tuple(map(float, row)) for row in solute],
                    )
                ),
                strict=True,
            )
        ),
        "hbond_sampling_policy": HBOND_SAMPLING_POLICY,
        "hbond_kernel": {
            "distance_cutoff_angstrom": HBOND_DISTANCE_CUTOFF_ANGSTROM,
            "distance_width_angstrom": HBOND_DISTANCE_WIDTH_ANGSTROM,
            "angle_width_degrees": HBOND_ANGLE_WIDTH_DEGREES,
            "pi_normal_width_degrees": HBOND_PI_NORMAL_WIDTH_DEGREES,
        },
        "hydrogen_bond_fitness_enabled": USE_HYDROGEN_BOND_FITNESS,
        "xb_fitness_enabled": xb_active,
        "solvent_chain_fitness_enabled": USE_HYDROGEN_BOND_FITNESS,
        "solute_coverage_fitness_enabled": USE_SOLUTE_COVERAGE_FITNESS,
        "network_completeness_fitness_enabled": USE_NETWORK_COMPLETENESS_FITNESS,
        "direct_shell_constraint_enforced": ENFORCE_DIRECT_SHELL,
        "wall_seconds": elapsed,
        "feasible_archive_size": len(strategy.archive_population),
        "pareto_size": len(strategy.pareto_population),
        "direct_shell_coverage": coverage,
        "hydrogen_bond_network_score": hydrogen_bond_score,
        "atomic_hydrogen_bond_network_score": atomic_hydrogen_bond_score,
        "ring_centred_hydrogen_bond_network_score": ring_hydrogen_bond_score,
        "pi_centred_hydrogen_bond_network_score": pi_hydrogen_bond_score,
        "noncovalent_network_completeness_score": network_completeness_score,
        "physical_energy_hartree": energy_hartree,
        "electronic_energy_hartree": (
            energy_hartree
            - wall_energy_hartree
            - cpcm_reaction_energy_hartree
        ),
        "wall_energy_hartree": wall_energy_hartree,
        "cpcm_reaction_energy_hartree": cpcm_reaction_energy_hartree,
        "gfn2_cluster_energy_hartree": energy_hartree,
        "zaff_interaction_kcal_per_mol": zaff_energy,
        "xyz": xyz_record,
        "archive": archive_record,
    }
    return record, strategy.archive_population.copy()


def main() -> None:
    output = Path(
        os.environ.get(
            "SERAPH_BENCHMARK_OUTPUT",
            ROOT / "benchmarks/seraph/solvator_comparison",
        )
    ).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    case_records = []
    for name in REQUESTED_CASES:
        previous_population = None
        scan_records = []
        case_limit = CASES.get(name)
        if case_limit is None:
            if MAXIMUM_WATER_COUNT is None:
                raise ValueError(
                    f"unknown case {name!r}: provide --max-solvent-count or "
                    "SERAPH_BENCHMARK_MAX_WATER_COUNT"
                )
            case_limit = MAXIMUM_WATER_COUNT
        maximum_count = (
            min(case_limit, MAXIMUM_WATER_COUNT)
            if MAXIMUM_WATER_COUNT is not None
            else case_limit
        )
        counts = (
            range(1, maximum_count + 1)
            if INCREMENTAL_SCAN
            else (maximum_count,)
        )
        final_record = None
        for solvent_count in counts:
            final_record, previous_population = run_case(
                name,
                solvent_count,
                output,
                previous_population=previous_population,
            )
            scan_records.append(final_record)
            checkpoint = {
                "schema": "matrix.seraph.composition-scan.checkpoint.v1",
                "solute": name,
                "experiment_profile": EXPERIMENT_PROFILE,
                "completed_water_counts": [
                    int(item["water_count"]) for item in scan_records
                ],
                "records": scan_records,
            }
            checkpoint_path = output / (
                f"{name}_{EXPERIMENT_PROFILE.replace('-', '_')}"
                "_composition_records.json"
            )
            checkpoint_path.write_text(
                json.dumps(checkpoint, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        if final_record is None:
            raise RuntimeError(f"no GA composition generated for {name}")
        final_record["composition_scan"] = [
            {
                "water_count": item["water_count"],
                "wall_seconds": item["wall_seconds"],
                "direct_shell_coverage": item["direct_shell_coverage"],
                "hydrogen_bond_network_score": item[
                    "hydrogen_bond_network_score"
                ],
                "atomic_hydrogen_bond_network_score": item[
                    "atomic_hydrogen_bond_network_score"
                ],
                "ring_centred_hydrogen_bond_network_score": item[
                    "ring_centred_hydrogen_bond_network_score"
                ],
                "pi_centred_hydrogen_bond_network_score": item[
                    "pi_centred_hydrogen_bond_network_score"
                ],
                "noncovalent_network_completeness_score": item.get(
                    "noncovalent_network_completeness_score", 0.0
                ),
                "gfn2_cluster_energy_hartree": item[
                    "gfn2_cluster_energy_hartree"
                ],
                "electronic_energy_hartree": item[
                    "electronic_energy_hartree"
                ],
                "wall_energy_hartree": item["wall_energy_hartree"],
                "cpcm_reaction_energy_hartree": item[
                    "cpcm_reaction_energy_hartree"
                ],
                "xyz": item["xyz"],
            }
            for item in scan_records
        ]
        case_records.append(final_record)
    results = {
        "schema": "matrix.seraph.solvator_comparison.sentinel_ga.v2",
        "seed": SEED,
        "search_model": SEARCH_MODEL,
        "zaff_radial_evaluation": (
            ZAFF_RADIAL_EVALUATION if SEARCH_MODEL == "zaff-rigid" else None
        ),
        "coverage_reference_distance_angstrom": REFERENCE_DISTANCE_ANGSTROM,
        "coverage_required_minimum": (
            REQUIRED_COVERAGE if ENFORCE_DIRECT_SHELL else None
        ),
        "experiment_target": EXPERIMENT_TARGET,
        "hbond_sampling_policy": HBOND_SAMPLING_POLICY,
        "hydrogen_bond_fitness_enabled": USE_HYDROGEN_BOND_FITNESS,
        "xb_fitness_enabled": XB_FITNESS_REQUESTED,
        "solvent_chain_fitness_enabled": USE_HYDROGEN_BOND_FITNESS,
        "solute_coverage_fitness_enabled": USE_SOLUTE_COVERAGE_FITNESS,
        "network_completeness_fitness_enabled": USE_NETWORK_COMPLETENESS_FITNESS,
        "direct_shell_constraint_enforced": ENFORCE_DIRECT_SHELL,
        "retention_mode": RETENTION_MODE,
        "retention_policy": RETENTION_POLICY,
        "initialization_provider": INITIALIZATION_PROVIDER,
        "available_initialization_providers": [
            "random",
            "latin-hypercube",
            "docking",
            "hybrid",
            "orientation-stratified",
            "sequential-scan (SENTINEL strategy alternative)",
        ],
        "docking_guided_fraction": GUIDED_FRACTION,
        "interaction_orientation_coverage_enabled": ORIENTATION_COVERAGE,
        "handoff_protocol": HANDOFF_PROTOCOL,
        "maximum_experimental_minima": (
            MAXIMUM_EXPERIMENTAL_MINIMA
            if RETENTION_POLICY != "thermodynamic"
            else None
        ),
        "incremental_scan": INCREMENTAL_SCAN,
        "replicas": REPLICAS,
        "cases": case_records,
    }
    filename = {
        "gas-phase": "sentinel_ga_results_gas_phase.json",
        "first-shell-cpcm": "sentinel_ga_results_cpcm_shell.json",
    }.get(
        EXPERIMENT_PROFILE,
        (
            "sentinel_ga_results.json"
            if ENFORCE_DIRECT_SHELL
            else "sentinel_ga_results_unconstrained.json"
        ),
    )
    path = output / filename
    path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
