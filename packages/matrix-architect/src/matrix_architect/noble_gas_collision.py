"""A transferable ZAFF0 molecule and a neutral noble gas for MIFUNE."""

from math import sqrt

import numpy as np

from matrix_chem.topology.elements import atomic_number
from matrix_zaff.dispersion_tail import ExpPEDispersionPair
from matrix_zaff.periodic_parameters import zaff_periodic_element_prior
from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime

from .model import BOHR_TO_ANGSTROM
from .seed_compiler import KCAL_MOL_TO_HARTREE


class Zaff0NobleGasCollision:
    """Keep charge response within the molecule and add neutral dispersion.

    The incoming gas is the last atom. It has zero net charge at every pose.
    Atom-specific induction and corrections to the transferable dispersion
    coefficient can be acquired on the same geometry order.
    """

    def __init__(self, molecular_seed, gas_symbol):
        z = atomic_number(gas_symbol)
        if z not in (2, 10, 18, 36, 54, 86, 118):
            raise ValueError("a neutral noble-gas atom is required")
        gas = zaff_periodic_element_prior(z)
        gas_depth = gas.vdw_well_depth_kcal_per_mol * KCAL_MOL_TO_HARTREE
        self.molecule = ZaffSeedDynamicsRuntime(molecular_seed)
        self.pairs = tuple(
            ExpPEDispersionPair(
                sqrt(gas_depth * atom["epsilon_hartree"]),
                (gas.vdw_radius_angstrom + atom["rmin_half_angstrom"]) / BOHR_TO_ANGSTROM,
            )
            for atom in molecular_seed["nonbonded_atoms"]
        )
        self.gas_prior = gas

    def interaction_energy_gradient(self, coordinates_bohr):
        """Return the analytic intermolecular energy and Cartesian gradient."""
        xyz = np.asarray(coordinates_bohr, dtype=float)
        if xyz.shape != (len(self.pairs) + 1, 3) or not np.all(np.isfinite(xyz)):
            raise ValueError("coordinates must contain the molecule followed by the noble gas")
        displacement = xyz[:-1] - xyz[-1]
        distances = np.linalg.norm(displacement, axis=1)
        terms = [
            pair.energy_gradient(distance)
            for pair, distance in zip(self.pairs, distances, strict=True)
        ]
        energy, radial = np.asarray(terms).T
        gradient = displacement * (radial / distances)[:, None]
        return energy.sum(), np.vstack((gradient, -gradient.sum(axis=0)))

    def energy_gradient(self, coordinates_bohr):
        from matrix_mifune.cartesian import AnalyticEvaluation

        xyz = np.asarray(coordinates_bohr, dtype=float)
        interaction, gradient = self.interaction_energy_gradient(xyz)
        isolated = self.molecule.evaluate(xyz[:-1] * BOHR_TO_ANGSTROM)
        gradient[:-1] += isolated.gradient_hartree_per_bohr.reshape(-1, 3)
        return AnalyticEvaluation(isolated.energy_hartree + interaction, gradient)
