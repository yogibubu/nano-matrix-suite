"""Analytic MIFUNE evaluator for the rigid Bordat united-atom DMSO model."""

from __future__ import annotations

import math
import numpy as np
from scipy.special import erf

from matrix_zaff import (
    glob_solvent_model,
    glob_uvdw_confinement_from_polynomial_data,
    glob_uvdw_confinement_from_profile,
)
from matrix_zaff.nonbonded import (
    PersistentGaussianElectrostaticOperator,
    PersistentVerletNeighborList,
)
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR
from matrix_zaff.radial import exppe_from_minimum, mie_minimum_derivatives

from .cartesian import AnalyticEvaluation
from .capabilities import EvaluatorCapabilities


KCAL_PER_MOL_TO_HARTREE = 1.0 / 627.5094740631
AMU_TO_ELECTRON_MASS = 1822.888486209


def _exppe_pair_value_derivative(
    distance: np.ndarray,
    rmin: np.ndarray,
    epsilon: np.ndarray,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Undamped Exp-PE energy and radial derivative in atomic units."""
    x = distance / rmin
    af = alpha * (1.0 - x)
    full = np.exp(af)
    half = np.exp(0.5 * af)
    polynomial = x**4 - 2.0 * x**2 + 3.0
    polynomial_prime = 4.0 * x**3 - 4.0 * x
    numerator = full - polynomial * half
    numerator_prime = -alpha * full - polynomial_prime * half + 0.5 * alpha * polynomial * half
    value = epsilon * numerator
    derivative = epsilon * numerator_prime / rmin
    return value, derivative


class BordatDmsoMifuneEvaluator:
    """Rigid four-site Bordat DMSO E+G for finite non-periodic dynamics.

    The molecular geometry is maintained by MIFUNE distance constraints. The
    evaluator contains only intermolecular Lennard--Jones and Gaussian-charge
    terms, plus a molecular-centre GLOB wall.  The wall can be initialized from
    another solvent profile (methanol for the first calibration stage).
    """

    def __init__(
        self,
        molecule_count: int,
        sphere_radius_angstrom: float,
        *,
        wall_profile: str = "methanol",
        wall_profile_data: dict[str, object] | None = None,
        pair_switch_angstrom: float = 10.0,
        pair_cutoff_angstrom: float = 12.0,
        pair_skin_angstrom: float = 1.0,
        pair_model: str = "lj",
        electrostatic_backend: str = "direct",
        fmm_precision: float = 1.0e-10,
        fmm_minimum_sites: int = 256,
    ) -> None:
        if int(molecule_count) < 1:
            raise ValueError("Bordat DMSO needs at least one molecule")
        if not 0.0 < float(pair_switch_angstrom) < float(pair_cutoff_angstrom):
            raise ValueError("DMSO pair switch must lie inside the cutoff")
        if float(sphere_radius_angstrom) <= 15.4:
            raise ValueError("the methanol seed wall needs a sphere larger than its 15.4 A layer")
        self.molecule_count = int(molecule_count)
        self.wall_profile = str(wall_profile)
        self.wall_profile_data = wall_profile_data
        self.site_count = 4
        if pair_model not in {"lj", "exppe"}:
            raise ValueError("DMSO pair_model must be 'lj' or 'exppe'")
        self.pair_model = pair_model
        self.sphere_radius_bohr = float(sphere_radius_angstrom) * ANGSTROM_TO_BOHR
        model = glob_solvent_model("DMSO")
        self.reference_geometry_bohr = model.reference_coordinates_angstrom * ANGSTROM_TO_BOHR
        self.site_masses_electron = model.masses_dalton * AMU_TO_ELECTRON_MASS
        self.site_charges = np.asarray(model.record["force_field"]["charges_e"], dtype=float)
        self.charges = np.tile(self.site_charges, self.molecule_count)
        force_field = model.record["force_field"]
        sigma_bohr = np.asarray(force_field["sigma_nm"], dtype=float) * 10.0 * ANGSTROM_TO_BOHR
        epsilon = np.asarray(force_field["epsilon_kj_per_mol"], dtype=float) / 4.184 * KCAL_PER_MOL_TO_HARTREE
        self.sigma_bohr = sigma_bohr
        self.epsilon_hartree = epsilon
        exppe = model.record.get("exppe_nonbonded")
        if exppe is None:
            raise ValueError("resident DMSO model lacks exppe_nonbonded data")
        self.exppe_epsilon_hartree = np.asarray(exppe["epsilon_kcal_per_mol"], dtype=float) * KCAL_PER_MOL_TO_HARTREE
        self.exppe_rmin_bohr = np.asarray(exppe["r_min_angstrom"], dtype=float) * ANGSTROM_TO_BOHR
        self.exppe_alpha = np.asarray(exppe["alpha"], dtype=float)
        self.pair_switch_bohr = float(pair_switch_angstrom) * ANGSTROM_TO_BOHR
        self.pair_cutoff_bohr = float(pair_cutoff_angstrom) * ANGSTROM_TO_BOHR
        self.pairs = PersistentVerletNeighborList(
            cutoff_bohr=self.pair_cutoff_bohr,
            skin_bohr=float(pair_skin_angstrom) * ANGSTROM_TO_BOHR,
        )
        self.electrostatics = PersistentGaussianElectrostaticOperator(
            self.charges,
            np.tile(np.asarray((16, 8, 6, 6), dtype=np.int64), self.molecule_count),
            backend=electrostatic_backend,
            fmm_precision=float(fmm_precision),
            fmm_minimum_atoms=int(fmm_minimum_sites),
        )
        if wall_profile_data is None:
            self.confinement = glob_uvdw_confinement_from_profile(
                "DMSO", wall_profile, np.zeros(3),
                np.full(3, self.sphere_radius_bohr), np.eye(3)
            )
        else:
            self.confinement = glob_uvdw_confinement_from_polynomial_data(
                "DMSO", wall_profile_data, np.zeros(3),
                np.full(3, self.sphere_radius_bohr), np.eye(3)
            )
        self.intramolecular_electrostatic_hartree = self._internal_electrostatic_energy()
        self.evaluation_count = 0
        self.last_components_hartree: dict[str, float] = {}

    @property
    def mifune_capabilities(self) -> EvaluatorCapabilities:
        return EvaluatorCapabilities(
            analytic_gradient=True,
            persistent_long_range=self.electrostatics.persistent_fmm,
            dynamic_pair_list=True,
            thread_safe=False,
            backend=(
                f"bordat-dmso-{self.electrostatics.selected_backend}-"
                "gaussian-erf-verlet"
            ),
        )

    def _internal_electrostatic_energy(self) -> float:
        energy = 0.0
        widths = self.electrostatics.widths_bohr[: self.site_count]
        for left in range(self.site_count):
            for right in range(left + 1, self.site_count):
                distance = np.linalg.norm(
                    self.reference_geometry_bohr[left] - self.reference_geometry_bohr[right]
                )
                beta = 1.0 / math.sqrt(
                    2.0 * (widths[left] ** 2 + widths[right] ** 2)
                )
                energy += (
                    self.site_charges[left]
                    * self.site_charges[right]
                    * math.erf(beta * distance)
                    / distance
                )
        return float(self.molecule_count * energy)

    def _validate_geometry(self, coordinates_bohr: np.ndarray) -> np.ndarray:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        if coordinates.shape != (self.molecule_count * self.site_count, 3) or np.any(~np.isfinite(coordinates)):
            raise ValueError("Bordat DMSO coordinates have the wrong shape")
        molecules = coordinates.reshape(self.molecule_count, self.site_count, 3)
        reference = np.asarray(
            [
                np.linalg.norm(self.reference_geometry_bohr[left] - self.reference_geometry_bohr[right])
                for left in range(self.site_count)
                for right in range(left + 1, self.site_count)
            ]
        )
        current = np.asarray(
            [
                np.linalg.norm(molecules[:, left] - molecules[:, right], axis=1)
                for left in range(self.site_count)
                for right in range(left + 1, self.site_count)
            ]
        ).T
        if not np.allclose(current, reference[None, :], atol=3.0e-3, rtol=0.0):
            raise ValueError("Bordat DMSO coordinates are not rigid")
        return molecules

    def _switch(self, distance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        switch = np.ones_like(distance)
        derivative = np.zeros_like(distance)
        switch[distance >= self.pair_cutoff_bohr] = 0.0
        active = (distance > self.pair_switch_bohr) & (distance < self.pair_cutoff_bohr)
        reduced = (distance[active] - self.pair_switch_bohr) / (self.pair_cutoff_bohr - self.pair_switch_bohr)
        switch[active] = 1.0 - 10.0 * reduced**3 + 15.0 * reduced**4 - 6.0 * reduced**5
        derivative[active] = (-30.0 * reduced**2 + 60.0 * reduced**3 - 30.0 * reduced**4) / (self.pair_cutoff_bohr - self.pair_switch_bohr)
        return switch, derivative

    def _lennard_jones(self, coordinates: np.ndarray) -> tuple[float, np.ndarray]:
        gradient = np.zeros_like(coordinates)
        pairs = np.asarray(self.pairs.pairs(coordinates), dtype=np.intp).reshape(-1, 2)
        if not len(pairs):
            return 0.0, gradient
        molecule_of = np.arange(len(coordinates), dtype=np.int64) // self.site_count
        pairs = pairs[molecule_of[pairs[:, 0]] != molecule_of[pairs[:, 1]]]
        if not len(pairs):
            return 0.0, gradient
        delta = coordinates[pairs[:, 0]] - coordinates[pairs[:, 1]]
        distance = np.linalg.norm(delta, axis=1)
        if np.any(distance <= 1.0e-12):
            raise ValueError("coincident Bordat DMSO sites")
        left_site = pairs[:, 0] % self.site_count
        right_site = pairs[:, 1] % self.site_count
        sigma = 0.5 * (self.sigma_bohr[left_site] + self.sigma_bohr[right_site])
        epsilon = np.sqrt(self.epsilon_hartree[left_site] * self.epsilon_hartree[right_site])
        if self.pair_model == "exppe":
            bare, bare_derivative = _exppe_pair_value_derivative(
                distance,
                self.exppe_rmin_bohr[left_site, right_site],
                self.exppe_epsilon_hartree[left_site, right_site],
                self.exppe_alpha[left_site, right_site],
            )
        else:
            ratio6 = (sigma / distance) ** 6
            bare = 4.0 * epsilon * (ratio6**2 - ratio6)
            bare_derivative = 24.0 * epsilon * (ratio6 - 2.0 * ratio6**2) / distance
        switch, switch_derivative = self._switch(distance)
        radial = bare_derivative * switch + bare * switch_derivative
        pair_gradient = radial[:, None] * delta / distance[:, None]
        np.add.at(gradient, pairs[:, 0], pair_gradient)
        np.add.at(gradient, pairs[:, 1], -pair_gradient)
        return float(np.sum(bare * switch)), gradient

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        molecules = self._validate_geometry(coordinates_bohr)
        coordinates = molecules.reshape(-1, 3)
        electrostatic = self.electrostatics.evaluate(coordinates)
        electrostatic_energy = electrostatic.energy_hartree - self.intramolecular_electrostatic_hartree
        gradient = electrostatic.gradient_hartree_per_bohr.reshape(coordinates.shape)
        lj_energy, lj_gradient = self._lennard_jones(coordinates)
        gradient += lj_gradient
        wall = self.confinement.evaluate(molecules)
        gradient += wall.gradient_hartree_per_bohr.reshape(coordinates.shape)
        total = electrostatic_energy + lj_energy + wall.energy_hartree
        self.evaluation_count += 1
        self.last_components_hartree = {
            "electrostatic": float(electrostatic_energy),
            ("exppe_nonbonded" if self.pair_model == "exppe" else "lennard_jones"): float(lj_energy),
            "uvdw": float(wall.energy_hartree),
            "total": float(total),
        }
        return AnalyticEvaluation(float(total), gradient)

    def clone(self) -> BordatDmsoMifuneEvaluator:
        return type(self)(
            self.molecule_count,
            self.sphere_radius_bohr / ANGSTROM_TO_BOHR,
            wall_profile=self.wall_profile,
            wall_profile_data=self.wall_profile_data,
            pair_switch_angstrom=self.pair_switch_bohr / ANGSTROM_TO_BOHR,
            pair_cutoff_angstrom=self.pair_cutoff_bohr / ANGSTROM_TO_BOHR,
            pair_skin_angstrom=self.pairs.skin_bohr / ANGSTROM_TO_BOHR,
            pair_model=self.pair_model,
            electrostatic_backend=self.electrostatics.selected_backend,
            fmm_precision=self.electrostatics.fmm_precision,
            fmm_minimum_sites=2 if self.electrostatics.persistent_fmm else 10**9,
        )


class SaccharinDmsoMifuneEvaluator(BordatDmsoMifuneEvaluator):
    """Rigid PPCS2-saccarin/DMSO evaluator with an explicit cross block.

    The first rigid body is the 17-site saccharin molecule; all following
    bodies are four-site Bordat DMSO molecules.  Saccharin--DMSO
    electrostatics use fixed CM5 Gaussian charges. Cross van der Waals terms are
    undamped Exp-PE pairs obtained by Lorentz--Berthelot mixing of the ZAFF
    saccharin atomic parameters with the Bordat DMSO parameters.  The parent
    evaluator remains the sole owner of DMSO--DMSO, GLOB confinement and the
    DMSO intramolecular subtraction.
    """

    def __init__(
        self,
        molecule_count: int,
        sphere_radius_angstrom: float,
        *,
        solute_reference_geometry_bohr: np.ndarray,
        solute_atomic_numbers: np.ndarray,
        solute_charges_e: np.ndarray,
        solute_epsilon_hartree: np.ndarray,
        solute_rmin_half_angstrom: np.ndarray,
        wall_profile: str = "methanol",
        wall_profile_data: dict[str, object] | None = None,
        pair_switch_angstrom: float = 10.0,
        pair_cutoff_angstrom: float = 12.0,
        pair_skin_angstrom: float = 1.0,
        electrostatic_backend: str = "direct",
        fmm_precision: float = 1.0e-10,
        fmm_minimum_sites: int = 256,
        hydrogen_oxygen_alpha: float | None = None,
    ) -> None:
        super().__init__(
            molecule_count,
            sphere_radius_angstrom,
            wall_profile=wall_profile,
            wall_profile_data=wall_profile_data,
            pair_switch_angstrom=pair_switch_angstrom,
            pair_cutoff_angstrom=pair_cutoff_angstrom,
            pair_skin_angstrom=pair_skin_angstrom,
            pair_model="exppe",
            electrostatic_backend=electrostatic_backend,
            fmm_precision=fmm_precision,
            fmm_minimum_sites=fmm_minimum_sites,
        )
        geometry = np.asarray(solute_reference_geometry_bohr, dtype=float)
        atomic_numbers = np.asarray(solute_atomic_numbers, dtype=np.int64).reshape(-1)
        charges = np.asarray(solute_charges_e, dtype=float).reshape(-1)
        epsilon = np.asarray(solute_epsilon_hartree, dtype=float).reshape(-1)
        rmin_half = np.asarray(solute_rmin_half_angstrom, dtype=float).reshape(-1)
        if (
            geometry.ndim != 2
            or geometry.shape[1] != 3
            or len(geometry) != len(atomic_numbers)
            or len(geometry) != len(charges)
            or len(charges) != len(epsilon)
            or len(epsilon) != len(rmin_half)
            or len(geometry) < 1
            or np.any(~np.isfinite(geometry))
            or np.any(atomic_numbers <= 0)
            or np.any(~np.isfinite(charges))
            or np.any(~np.isfinite(epsilon))
            or np.any(epsilon <= 0.0)
            or np.any(~np.isfinite(rmin_half))
            or np.any(rmin_half <= 0.0)
        ):
            raise ValueError("saccharin cross parameters have inconsistent dimensions")
        if not np.isclose(np.sum(charges), 0.0, atol=2.0e-5):
            raise ValueError("saccharin CM5 charges must be neutral after normalization")
        self.solute_site_count = len(geometry)
        self.solute_reference_geometry_bohr = geometry.copy()
        self.solute_atomic_numbers = atomic_numbers.copy()
        self.solute_charges = charges.copy()
        self.solute_epsilon_hartree = epsilon.copy()
        self.solute_rmin_half_angstrom = rmin_half.copy()
        dmso_rmin_half_angstrom = (
            np.sqrt(2.0) ** (1.0 / 3.0)
            * np.asarray(self.sigma_bohr, dtype=float)
            / (2.0 * ANGSTROM_TO_BOHR)
        )
        pair_rmin_bohr = (
            rmin_half[:, None] + dmso_rmin_half_angstrom[None, :]
        ) * ANGSTROM_TO_BOHR
        pair_epsilon = np.sqrt(
            epsilon[:, None] * self.epsilon_hartree[None, :]
        )
        pair_alpha = np.empty_like(pair_epsilon)
        for left in range(len(epsilon)):
            for right in range(self.site_count):
                pair_alpha[left, right] = exppe_from_minimum(
                    mie_minimum_derivatives(
                        pair_epsilon[left, right],
                        pair_rmin_bohr[left, right],
                        12.0,
                        6.0,
                    )
                ).alpha
        if hydrogen_oxygen_alpha is not None:
            if not np.isfinite(hydrogen_oxygen_alpha) or hydrogen_oxygen_alpha <= 0.0:
                raise ValueError("the H--O Exp-PE steepness must be finite and positive")
            pair_alpha[atomic_numbers == 1, 1] = float(hydrogen_oxygen_alpha)
        self.cross_epsilon_hartree = pair_epsilon
        self.cross_rmin_bohr = pair_rmin_bohr
        self.cross_alpha = pair_alpha
        hydrogen_rows = np.flatnonzero(atomic_numbers == 1)
        self.hydrogen_oxygen_alpha = (
            float(pair_alpha[hydrogen_rows[0], 1]) if len(hydrogen_rows) else None
        )
        solute_gaussian = PersistentGaussianElectrostaticOperator(
            charges,
            atomic_numbers,
            backend="direct",
            fmm_minimum_atoms=10**9,
        )
        self.solute_gaussian_widths_bohr = solute_gaussian.widths_bohr.copy()
        self.dmso_gaussian_widths_bohr = (
            self.electrostatics.widths_bohr[: self.site_count].copy()
        )

    @staticmethod
    def _exppe_value_derivative(
        distance: np.ndarray,
        rmin: np.ndarray,
        epsilon: np.ndarray,
        alpha: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        x = distance / rmin
        af = alpha * (1.0 - x)
        full = np.exp(af)
        half = np.exp(0.5 * af)
        polynomial = x**4 - 2.0 * x**2 + 3.0
        polynomial_prime = 4.0 * x**3 - 4.0 * x
        numerator = full - polynomial * half
        numerator_prime = (
            -alpha * full
            - polynomial_prime * half
            + 0.5 * alpha * polynomial * half
        )
        value = epsilon * numerator
        derivative = epsilon * numerator_prime / rmin
        return value, derivative

    def _cross_interaction(
        self, solute: np.ndarray, solvent: np.ndarray
    ) -> tuple[float, np.ndarray, float, float]:
        delta = solute[:, None, :] - solvent.reshape(-1, 3)[None, :, :]
        distance = np.linalg.norm(delta, axis=2)
        if np.any(distance <= 1.0e-12):
            raise ValueError("coincident saccharin--DMSO sites")
        switch, switch_derivative = self._switch(distance)
        charge_product = self.solute_charges[:, None] * self.charges[None, :]
        solvent_widths = np.tile(
            self.dmso_gaussian_widths_bohr,
            self.molecule_count,
        )
        beta = 1.0 / np.sqrt(
            2.0
            * (
                self.solute_gaussian_widths_bohr[:, None] ** 2
                + solvent_widths[None, :] ** 2
            )
        )
        argument = beta * distance
        gaussian = np.exp(-(argument**2))
        error_function = erf(argument)
        coulomb = charge_product * error_function / distance
        coulomb_derivative = charge_product * (
            2.0 * beta * gaussian / (np.sqrt(np.pi) * distance)
            - error_function / distance**2
        )
        vdw_epsilon = np.tile(self.cross_epsilon_hartree, (1, self.molecule_count))
        vdw_rmin = np.tile(self.cross_rmin_bohr, (1, self.molecule_count))
        vdw_alpha = np.tile(self.cross_alpha, (1, self.molecule_count))
        vdw, vdw_derivative = self._exppe_value_derivative(
            distance, vdw_rmin, vdw_epsilon, vdw_alpha
        )
        coulomb_energy = float(np.sum(coulomb * switch))
        vdw_energy = float(np.sum(vdw * switch))
        radial = (coulomb_derivative + vdw_derivative) * switch + (
            coulomb + vdw
        ) * switch_derivative
        pair_gradient = radial[:, :, None] * delta / distance[:, :, None]
        gradient_solute = np.sum(pair_gradient, axis=1)
        gradient_solvent = -pair_gradient.reshape(
            self.solute_site_count, self.molecule_count, self.site_count, 3
        ).sum(axis=0).reshape(-1, 3)
        gradient = np.concatenate((gradient_solute, gradient_solvent), axis=0)
        return coulomb_energy + vdw_energy, gradient, coulomb_energy, vdw_energy

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        expected = self.solute_site_count + self.molecule_count * self.site_count
        if coordinates.shape != (expected, 3):
            raise ValueError("saccharin--DMSO coordinates have the wrong shape")
        solute = coordinates[: self.solute_site_count]
        solvent = coordinates[self.solute_site_count :]
        solvent_result = super().energy_gradient(solvent)
        cross_energy, cross_gradient, coulomb, vdw = self._cross_interaction(
            solute, solvent
        )
        gradient = np.asarray(solvent_result.gradient_hartree_per_bohr).copy()
        gradient = np.concatenate((np.zeros((self.solute_site_count, 3)), gradient))
        gradient += cross_gradient
        total = float(solvent_result.energy_hartree + cross_energy)
        self.last_components_hartree.update(
            {
                "saccharin_dmso_coulomb": coulomb,
                "saccharin_dmso_exppe": vdw,
                "total": total,
            }
        )
        return AnalyticEvaluation(total, gradient)

    def clone(self) -> "SaccharinDmsoMifuneEvaluator":
        return type(self)(
            self.molecule_count,
            self.sphere_radius_bohr / ANGSTROM_TO_BOHR,
            solute_reference_geometry_bohr=self.solute_reference_geometry_bohr,
            solute_atomic_numbers=self.solute_atomic_numbers,
            solute_charges_e=self.solute_charges,
            solute_epsilon_hartree=self.solute_epsilon_hartree,
            solute_rmin_half_angstrom=self.solute_rmin_half_angstrom,
            wall_profile=self.wall_profile,
            wall_profile_data=self.wall_profile_data,
            pair_switch_angstrom=self.pair_switch_bohr / ANGSTROM_TO_BOHR,
            pair_cutoff_angstrom=self.pair_cutoff_bohr / ANGSTROM_TO_BOHR,
            pair_skin_angstrom=self.pairs.skin_bohr / ANGSTROM_TO_BOHR,
            electrostatic_backend=self.electrostatics.selected_backend,
            fmm_precision=self.electrostatics.fmm_precision,
            fmm_minimum_sites=2 if self.electrostatics.persistent_fmm else 10**9,
            hydrogen_oxygen_alpha=self.hydrogen_oxygen_alpha,
        )


__all__ = ["BordatDmsoMifuneEvaluator", "SaccharinDmsoMifuneEvaluator"]
