"""Perturbatively dressed selected VCI with contracted one-mode bases."""

__version__ = "0.1.0rc9"

from .reduced_internal import perturbative_stretch_mode, solve_reduced_pdvci, reduced_potential_terms

from .mcscf import (ModalMCSCFSettings, ModalMCSCFResult, ModalMCSCFIteration,
                    state_averaged_mcscf)
from .grouped import (GroupedSelectionSettings, GroupedSelectionResult, SelectedSpace,
                      solve_grouped_selected_vci, grouped_transition_matrix)
from .archive import load_mode_archive, save_mode_archive
from .basis import ContractedModeBasis, contracted_dvr_mode, harmonic_mode
from .curvilinear import CurvilinearMetricExpansion, curvilinear_metric_terms
from .effective import (
    CanonicalWaveOperator,
    canonical_wave_operator,
    external_property_strength_scores,
    second_order_effective_property,
    second_order_transition_property,
)
from .operators import (ProductOperator, ProductTerm, lam_sam_quadratic_terms,
                        product_states)
from .selection import (
    DressedIteration,
    DressedSelectionResult,
    DressedSelectionSettings,
    dressed_transition_matrix,
    solve_dressed_selected_vci,
)
from .symmetry import ProductSymmetry
from .self_energy import SelfEnergyEvaluation, feshbach_self_energy, quasiparticle_weight

__all__ = [
    "perturbative_stretch_mode", "solve_reduced_pdvci", "reduced_potential_terms",
    "ModalMCSCFSettings", "ModalMCSCFResult", "ModalMCSCFIteration",
    "state_averaged_mcscf",
    "GroupedSelectionSettings", "GroupedSelectionResult", "SelectedSpace",
    "solve_grouped_selected_vci", "grouped_transition_matrix",
    "ContractedModeBasis",
    "CanonicalWaveOperator",
    "CurvilinearMetricExpansion",
    "DressedIteration",
    "DressedSelectionResult",
    "DressedSelectionSettings",
    "ProductOperator",
    "ProductSymmetry",
    "ProductTerm",
    "SelfEnergyEvaluation",
    "contracted_dvr_mode",
    "canonical_wave_operator",
    "curvilinear_metric_terms",
    "dressed_transition_matrix",
    "external_property_strength_scores",
    "feshbach_self_energy",
    "harmonic_mode",
    "lam_sam_quadratic_terms",
    "load_mode_archive",
    "product_states",
    "quasiparticle_weight",
    "save_mode_archive",
    "second_order_effective_property",
    "second_order_transition_property",
    "solve_dressed_selected_vci",
    "__version__",
]

# Existing complete-reference algebraic production owner.
from .algebraic import PDVCI, AlgebraicPDVCI
from .product_algebraic import product_reference_with_accurate_modes
from .vp2td_input import save_reference, load_reference
__all__ += ["PDVCI", "AlgebraicPDVCI", "product_reference_with_accurate_modes", "save_reference", "load_reference"]
