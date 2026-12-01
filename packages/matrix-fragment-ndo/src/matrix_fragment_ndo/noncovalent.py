"""Complete GFN2 interaction energy for intact noncovalent fragments."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Sequence

import numpy as np

from .model import (
    FragmentNDOError,
    FragmentSpec,
    evaluate_isolated_fragment_reference,
    validate_partition,
)


@dataclass(frozen=True)
class FullGFN2NoncovalentInteraction:
    complex_energy_hartree: float
    isolated_energy_hartree: float
    interaction_energy_hartree: float
    complex_gradient_hartree_per_bohr: np.ndarray
    isolated_gradient_hartree_per_bohr: np.ndarray
    interaction_gradient_hartree_per_bohr: np.ndarray


def evaluate_full_gfn2_noncovalent_interaction(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    monomers: Sequence[FragmentSpec],
    *,
    total_charge: int = 0,
    total_multiplicity: int = 1,
) -> FullGFN2NoncovalentInteraction:
    """Subtract isolated monomers from the full-complex GFN2 result.

    The monomers are intact molecules with a disjoint atom partition. Their
    geometries are the coordinates they have in the complex. The returned
    interaction includes the complete GFN2 SCC, short-range, repulsion, ATM,
    and D4 terms through the ordinary whole-complex calculator.
    """
    from matrix_gfn2 import GFN2Calculator

    symbols = tuple(str(atom) for atom in atoms)
    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    if coordinates.shape != (len(symbols), 3) or not np.all(np.isfinite(coordinates)):
        raise FragmentNDOError("noncovalent coordinates must be a finite atom_count by 3 array")
    if len(monomers) < 2:
        raise FragmentNDOError("noncovalent interaction requires at least two monomers")
    validate_partition(len(symbols), monomers, total_charge=total_charge)

    complex_calculator = GFN2Calculator(
        symbols, charge=total_charge, multiplicity=total_multiplicity,
        temperature_kelvin=0.0, density_solver="diagonalization",
    )
    complex_result = complex_calculator.evaluate(
        coordinates, compute_bond_orders=False, collect_telemetry=False,
    )
    if not complex_result.converged:
        raise FragmentNDOError("complete GFN2 complex calculation did not converge")
    isolated = evaluate_isolated_fragment_reference(
        symbols, coordinates, monomers,
        total_charge=total_charge, localize_orbitals=False,
        calculator_factory=partial(GFN2Calculator, density_solver="diagonalization"),
    )
    complex_energy = float(complex_result.energy_hartree)
    isolated_energy = float(isolated.energy_hartree)
    complex_gradient = np.asarray(complex_result.gradient_hartree_per_bohr, dtype=float)
    isolated_gradient = np.asarray(isolated.gradient_hartree_per_bohr, dtype=float)
    if (complex_gradient.shape != coordinates.shape or isolated_gradient.shape != coordinates.shape
            or not np.all(np.isfinite(complex_gradient)) or not np.all(np.isfinite(isolated_gradient))):
        raise FragmentNDOError("complete GFN2 interaction gradients have an invalid shape or value")
    return FullGFN2NoncovalentInteraction(
        complex_energy_hartree=complex_energy,
        isolated_energy_hartree=isolated_energy,
        interaction_energy_hartree=complex_energy - isolated_energy,
        complex_gradient_hartree_per_bohr=complex_gradient.copy(),
        isolated_gradient_hartree_per_bohr=isolated_gradient.copy(),
        interaction_gradient_hartree_per_bohr=complex_gradient - isolated_gradient,
    )
