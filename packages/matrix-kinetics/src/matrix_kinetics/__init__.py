"""BANE: Barrierless and Activated Network Evaluation for nano-MATRIX.

BANE-A treats activated reactions, BANE-B capture, and BANE-N networks.
The established matrix_kinetics imports and commands remain available.
"""

from .contracts import (
    read_kinetics_section,
    read_network_manifest,
    write_kinetics_section,
    write_network_manifest,
)
from .models import (
    KINETICS_SECTION_SCHEMA,
    NETWORK_SCHEMA,
    KineticSpecies,
    KineticsNetwork,
    KineticsSection,
    ReactionChannel,
    RRKMPoint,
    SingleReactionResult,
    CollisionRateResult,
    GorinCaptureResult,
    NonadiabaticTSTResult,
)
from .pipeline import run_single_reaction
from .link_handoff import (
    LINK_TS_HANDOFF_SCHEMA,
    LinkTransitionStateHandoff,
    read_link_transition_state_handoff,
)
from .rates import (
    canonical_tst_rate,
    canonical_rate_from_rrkm,
    partition_function_from_binned_dos,
    rrkm_microcanonical_rates,
    wigner_tunneling_factor,
    hard_sphere_collision_rate,
    gorin_capture_rate,
    nonadiabatic_tst_rate,
)

from .transverse_regularization import regularized_transverse_potential, regularized_mode_levels

from .tunneling_workflow import run_advanced_tunneling_workflow, run_advanced_tunneling_request

__all__ = [
    "MillerActionChannel", "ActionLogitCurve", "PollakC1Continuation", "miller_action_decomposition",
    "miller_hdc_frozen_observables",
    "QuantumNormalFormEckart", "CoherentChannelContinuation",
    "MixedTransverseModel", "mixed_from_gvpt2", "mixed_transverse_partition",
    "regularized_transverse_potential", "regularized_mode_levels",
    "run_advanced_tunneling_workflow",
    "run_advanced_tunneling_request",
    "KINETICS_SECTION_SCHEMA",
    "LINK_TS_HANDOFF_SCHEMA",
    "NETWORK_SCHEMA",
    "KineticSpecies",
    "CollisionRateResult",
    "GorinCaptureResult",
    "NonadiabaticTSTResult",
    "KineticsNetwork",
    "KineticsSection",
    "LinkTransitionStateHandoff",
    "RRKMPoint",
    "ReactionChannel",
    "SingleReactionResult",
    "canonical_tst_rate",
    "hard_sphere_collision_rate",
    "gorin_capture_rate",
    "nonadiabatic_tst_rate",
    "canonical_rate_from_rrkm",
    "partition_function_from_binned_dos",
    "read_network_manifest",
    "read_kinetics_section",
    "read_link_transition_state_handoff",
    "rrkm_microcanonical_rates",
    "run_single_reaction",
    "wigner_tunneling_factor",
    "write_kinetics_section",
    "write_network_manifest",
]


def __getattr__(name):
    if name in {"MillerActionChannel", "ActionLogitCurve", "PollakC1Continuation", "miller_action_decomposition"}:
        from importlib import import_module
        value = getattr(import_module("matrix_kinetics.pollak_continuation"), name)
        globals()[name] = value
        return value
    # Advanced statistics stay optional for a base KINETICS installation.
    if name=="miller_hdc_frozen_observables":
        from .advanced_tunneling import miller_hdc_frozen_observables
        globals()[name]=miller_hdc_frozen_observables
        return miller_hdc_frozen_observables
    if name in {"QuantumNormalFormEckart", "CoherentChannelContinuation"}:
        from importlib import import_module
        value = getattr(import_module("matrix_kinetics.coherent_continuation"), name)
        globals()[name] = value
        return value
    if name in {"MixedTransverseModel", "mixed_from_gvpt2", "mixed_transverse_partition"}:
        from importlib import import_module
        value = getattr(import_module("matrix_trinity.mixed_statistical"), name)
        globals()[name] = value
        return value

    if name in {"CovariantChannelSurface", "coupled_block_transmission", "coupled_channel_transmission", "plan_primary_channels", "qualify_coupled_surface", "convolve_coupled_sectors", "run_coupled_operator_request"}:
        from importlib import import_module
        module = {"CovariantChannelSurface": "covariant_channels", "coupled_block_transmission": "coupled_channels", "coupled_channel_transmission": "coupled_channels", "plan_primary_channels": "primary_channel_policy",
                  "qualify_coupled_surface": "coupled_workflow", "convolve_coupled_sectors": "coupled_workflow", "run_coupled_operator_request": "coupled_workflow"}[name]
        value = getattr(import_module("matrix_kinetics." + module), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__.extend(("CovariantChannelSurface", "coupled_block_transmission", "coupled_channel_transmission", "plan_primary_channels", "qualify_coupled_surface", "convolve_coupled_sectors", "run_coupled_operator_request"))

from .variational_tunnelling import (
    classical_step_thermal_integrals as classical_step_thermal_integrals,
    factorized_vtst_tunnelling as factorized_vtst_tunnelling,
    scaled_residual_recrossing as scaled_residual_recrossing,
    apply_residual_recrossing as apply_residual_recrossing,
    ts_flux_scaled_recrossing as ts_flux_scaled_recrossing,
    rescale_variational_fluxes as rescale_variational_fluxes,
    channel_reweighted_variational_fluxes as channel_reweighted_variational_fluxes,
)

__all__.extend(("classical_step_thermal_integrals", "factorized_vtst_tunnelling"))
__all__.extend(("scaled_residual_recrossing", "apply_residual_recrossing"))
__all__.append("ts_flux_scaled_recrossing")
__all__.append("rescale_variational_fluxes")
__all__.append("channel_reweighted_variational_fluxes")

# VRC dependencies beyond NumPy/SciPy are loaded only when their adapters run.
from .vrc_tst import CanonicalVRC as CanonicalVRC, FluxEstimate as FluxEstimate, PivotFacet as PivotFacet, PlaneFacet as PlaneFacet, RigidFragment as RigidFragment
from .vrc_normalization import CaptureNormalization as CaptureNormalization
from .vrc_dynamics import RecrossingEstimate as RecrossingEstimate, canonical_recrossing as canonical_recrossing, recrossing_evaluator as recrossing_evaluator
from .vrc_workflow import (
    ZaffInteraction as ZaffInteraction, check_rigid_motion_invariance as check_rigid_motion_invariance, fit_zaff_capture_residual as fit_zaff_capture_residual,
    run_exploration as run_exploration, run_link_pose_exploration as run_link_pose_exploration, run_dynamics_exploration as run_dynamics_exploration,
)
__all__.extend((
    "CanonicalVRC", "FluxEstimate", "PivotFacet", "PlaneFacet", "RigidFragment",
    "CaptureNormalization", "RecrossingEstimate", "canonical_recrossing", "recrossing_evaluator",
    "ZaffInteraction", "check_rigid_motion_invariance", "fit_zaff_capture_residual",
    "run_exploration", "run_link_pose_exploration", "run_dynamics_exploration",
))

from .vrc_coordinates import OracleSmithVRCSurfaces as OracleSmithVRCSurfaces, compile_oracle_smith_surfaces as compile_oracle_smith_surfaces
__all__.extend(("OracleSmithVRCSurfaces", "compile_oracle_smith_surfaces"))
from .vrc_domains import ContactDomainPartition as ContactDomainPartition
from .vrc_interfaces import resolved_domain_interfaces as resolved_domain_interfaces, variational_domain_interfaces as variational_domain_interfaces
__all__.extend(("ContactDomainPartition", "resolved_domain_interfaces", "variational_domain_interfaces"))

from .vrc_workflow import RigidWaterDimerInteraction as RigidWaterDimerInteraction
__all__.append("RigidWaterDimerInteraction")

from .vrc_workflow import reference_corrected_vrc_energies as reference_corrected_vrc_energies
__all__.append("reference_corrected_vrc_energies")

from .vrc_quantum import VRCChannelSurface as VRCChannelSurface, VRCQuantumSector as VRCQuantumSector, run_vrc_quantum_channels as run_vrc_quantum_channels
__all__.extend(("VRCChannelSurface", "VRCQuantumSector", "run_vrc_quantum_channels"))

from .vrc_resolved import (ResolvedSurfaceFlux as ResolvedSurfaceFlux, resolved_surface_flux as resolved_surface_flux,
    variational_resolved_flux as variational_resolved_flux, thermal_resolved_rate as thermal_resolved_rate, rigid_partition_per_cm3 as rigid_partition_per_cm3,
    combine_electronic_capture_sectors as combine_electronic_capture_sectors)
__all__.extend(('ResolvedSurfaceFlux','resolved_surface_flux','variational_resolved_flux',
    'thermal_resolved_rate','rigid_partition_per_cm3','combine_electronic_capture_sectors'))
