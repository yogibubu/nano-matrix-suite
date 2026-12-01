"""Ownership-only routes for finite solvent environments.

This module does not implement construction or sampling.  It records which
existing MATRIX owner must be used for each scientific goal so front ends do
not duplicate placement, clash handling, sampling, or clustering.
"""

from __future__ import annotations

from dataclasses import dataclass


ENVIRONMENT_ROUTE_SCHEMA = "matrix.environment.route.v1"


@dataclass(frozen=True)
class EnvironmentRoute:
    """One immutable composition of existing MATRIX services."""

    goal: str
    owners: tuple[str, ...]
    steps: tuple[str, ...]
    existing_apis: tuple[str, ...]
    seraph_role: str = "none"
    schema: str = ENVIRONMENT_ROUTE_SCHEMA

    @property
    def uses_seraph(self) -> bool:
        return self.seraph_role != "none"

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "goal": self.goal,
            "owners": list(self.owners),
            "steps": list(self.steps),
            "existing_apis": list(self.existing_apis),
            "seraph_role": self.seraph_role,
            "uses_seraph": self.uses_seraph,
        }


_ROUTES = {
    "microsolvation-minima": EnvironmentRoute(
        goal="microsolvation-minima",
        owners=("SENTINEL", "CYPHER", "LINK", "ZAFF"),
        steps=(
            "SERAPH freezes boundary, structural fitness and retention profile",
            "SENTINEL Latin-hypercube/Haar population and Pareto genetic search",
            "CYPHER selects distinct optimization starts",
            "LINK optimizes every selected structure at the common final level",
            "CYPHER merges equivalent minima and applies count or energy window",
            "ZAFF supplies the optional coupled CPCM reaction field and wall",
        ),
        existing_apis=(
            "matrix_sentinel.GeneticStrategy",
            "matrix_cypher.cluster_exploration_samples",
            "matrix_link.optimize_geometry",
            "matrix_cypher.reduce_optimized_structure_records",
            "matrix_zaff.CPCMReactionField",
        ),
        seraph_role="experiment-profile-and-handoff",
    ),
    "finite-library-shell": EnvironmentRoute(
        goal="finite-library-shell",
        owners=("ARCHITECT", "ZAFF", "SENTINEL_OR_MIFUNE", "CYPHER"),
        steps=(
            "ARCHITECT density-controlled library/lattice shell construction",
            "ZAFF resident finite-domain potential",
            "SENTINEL sampling or MIFUNE dynamics",
            "CYPHER clustering and medoid selection",
        ),
        existing_apis=(
            "matrix_architect.build_tip3p_fb_ice_shell",
            "matrix_architect.build_molecular_solvent_shell",
            "matrix_sentinel.GeneticStrategy",
            "matrix_mifune.run_dynamics",
            "matrix_cypher.cluster_exploration_samples",
        ),
        seraph_role="experiment-profile-and-handoff",
    ),
    "solvent-cavity-equilibration": EnvironmentRoute(
        goal="solvent-cavity-equilibration",
        owners=("ARCHITECT", "SENTINEL_OR_MIFUNE", "ZAFF", "CYPHER"),
        steps=(
            "ARCHITECT removes whole clashing molecules and compensates shell density",
            "SENTINEL MC or MIFUNE MD equilibrates the environment",
            "ARCHITECT freezes any warm-up-calibrated ZAFF field before production",
            "CYPHER clustering and medoid selection",
        ),
        existing_apis=(
            "matrix_architect.build_tip3p_fb_ice_shell",
            "matrix_architect.build_molecular_solvent_shell",
            "matrix_architect.VdwWarmupCalibrator",
            "matrix_sentinel.MonteCarloStrategy",
            "matrix_mifune.run_dynamics",
            "matrix_cypher.cluster_exploration_samples",
        ),
        seraph_role="experiment-profile-and-handoff",
    ),
    "hybrid-cavity-repair": EnvironmentRoute(
        goal="hybrid-cavity-repair",
        owners=("ARCHITECT", "SENTINEL_OR_MIFUNE", "ZAFF", "LINK", "CYPHER"),
        steps=(
            "ARCHITECT constructs the carved density-compensated environment",
            "SENTINEL MC or MIFUNE MD equilibrates it",
            "SENTINEL/LINK explores the first shell when minima are requested",
            "CYPHER clustering and medoid selection",
        ),
        existing_apis=(
            "matrix_architect.build_tip3p_fb_ice_shell",
            "matrix_architect.build_molecular_solvent_shell",
            "matrix_architect.VdwWarmupCalibrator",
            "matrix_sentinel.GeneticStrategy",
            "matrix_mifune.run_dynamics",
            "matrix_link.run_external_driver_loop",
            "matrix_cypher.cluster_exploration_samples",
        ),
        seraph_role="experiment-profile-and-handoff",
    ),
    "surface-interface": EnvironmentRoute(
        goal="surface-interface",
        owners=("ZAFF", "SENTINEL", "LINK", "CYPHER"),
        steps=(
            "SERAPH freezes the surface-site experiment profile and handoff",
            "ZAFF provides the half-ellipsoidal surface/interface domain",
            "SENTINEL samples distinct sites and adsorbate poses",
            "LINK optimizes every CYPHER-selected representative",
            "CYPHER reduces the optimized site/pose ensemble",
        ),
        existing_apis=(
            "matrix_seraph.cut_solid_surface",
            "matrix_seraph.automatic_surface_sites",
            "matrix_seraph.SeraphSurfaceBuilder",
            "matrix_zaff.attach_interfacial_pcm_reaction_field",
            "matrix_link.run_external_driver_loop",
        ),
        seraph_role="experiment-profile-and-handoff",
    ),
}

_ALIASES = {
    "microsolvation": "microsolvation-minima",
    "microsolvation-minima": "microsolvation-minima",
    "minimum-search": "microsolvation-minima",
    "finite-shell": "finite-library-shell",
    "library-shell": "finite-library-shell",
    "finite-library-shell": "finite-library-shell",
    "top-down": "solvent-cavity-equilibration",
    "carving": "solvent-cavity-equilibration",
    "prebuilt-bulk-cavity": "solvent-cavity-equilibration",
    "solvent-cavity": "solvent-cavity-equilibration",
    "solvent-cavity-equilibration": "solvent-cavity-equilibration",
    "hybrid": "hybrid-cavity-repair",
    "hybrid-cavity-repair": "hybrid-cavity-repair",
    "surface": "surface-interface",
    "interface": "surface-interface",
    "surface-interface": "surface-interface",
}


def environment_route(goal: str) -> EnvironmentRoute:
    """Return the frozen owner path for an environment-construction goal."""

    normalized = str(goal).strip().casefold().replace("_", "-")
    canonical = _ALIASES.get(normalized)
    if canonical is None:
        raise ValueError(f"unknown finite-environment goal: {goal}")
    return _ROUTES[canonical]


__all__ = [
    "ENVIRONMENT_ROUTE_SCHEMA",
    "EnvironmentRoute",
    "environment_route",
]
