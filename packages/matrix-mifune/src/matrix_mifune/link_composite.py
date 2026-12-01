"""MIFUNE analytic-force adapter for the resident LINK composite surface."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM

from .capabilities import EvaluatorCapabilities
from .cartesian import AnalyticEvaluation


class LinkCompositeMifuneEvaluator:
    """Evaluate LINK's composite once per MIFUNE force request."""

    def __init__(self, session: Any) -> None:
        if not callable(getattr(session, "evaluate", None)):
            raise TypeError("LINK composite session must implement evaluate")
        self.session = session

    @classmethod
    def from_force_field(
        cls, atoms: Sequence[str], *, force_field: Path | str,
        charge: int = 0, multiplicity: int = 1,
        required_fit_protocol_id: str | None = None,
    ) -> LinkCompositeMifuneEvaluator:
        from matrix_core import ACTIVE_GFN2_ZAFF_FIT_PROTOCOL_ID
        from matrix_link.gfn2_zaff_composite import Gfn2ZaffCompositeSession

        return cls(Gfn2ZaffCompositeSession(
            atoms, force_field=force_field, charge=charge,
            multiplicity=multiplicity,
            required_fit_protocol_id=(
                required_fit_protocol_id or ACTIVE_GFN2_ZAFF_FIT_PROTOCOL_ID
            ),
        ))

    @property
    def mifune_capabilities(self) -> EvaluatorCapabilities:
        return EvaluatorCapabilities(
            analytic_gradient=True, persistent_long_range=False,
            dynamic_pair_list=False, thread_safe=False,
            backend="LINK/GFN2-XTB+Delta(ZAFF)",
        )

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not np.all(np.isfinite(coordinates)):
            raise ValueError("MIFUNE composite coordinates must be finite natoms x 3")
        result = self.session.evaluate(coordinates * BOHR_TO_ANGSTROM, hessian=False)
        return AnalyticEvaluation(
            energy_hartree=float(result.energy_hartree),
            gradient_hartree_per_bohr=np.asarray(
                result.gradient_hartree_per_bohr, dtype=float,
            ).reshape(coordinates.shape),
        )

    def bond_order_matrix(self, coordinates_bohr: np.ndarray) -> np.ndarray:
        """Expose LINK's native GFN2 orders in MIFUNE's Cartesian frame."""

        coordinates = np.asarray(coordinates_bohr, dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not np.all(np.isfinite(coordinates)):
            raise ValueError("MIFUNE composite coordinates must be finite natoms x 3")
        return np.asarray(
            self.session.bond_order_matrix(coordinates * BOHR_TO_ANGSTROM),
            dtype=float,
        )


def link_composite_factory(settings: Mapping[str, Any]) -> LinkCompositeMifuneEvaluator:
    """Build the immutable LINK composite from a KeyMaker engine record."""
    atoms = settings.get("atoms")
    force_field = settings.get("force_field")
    if not isinstance(atoms, (list, tuple)) or not atoms or not all(
        isinstance(atom, str) for atom in atoms
    ) or not isinstance(force_field, str) or not force_field:
        raise ValueError("LINK composite MD needs atoms and force_field settings")
    return LinkCompositeMifuneEvaluator.from_force_field(
        atoms, force_field=force_field,
        charge=int(settings.get("charge", 0)),
        multiplicity=int(settings.get("multiplicity", 1)),
        required_fit_protocol_id=(
            None if settings.get("required_fit_protocol_id") is None
            else str(settings["required_fit_protocol_id"])
        ),
    )


__all__ = ["LinkCompositeMifuneEvaluator", "link_composite_factory"]
