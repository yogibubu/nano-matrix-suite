"""Rigid TIP3P-FB plus ellipsoidal CPCM resident evaluator."""

from __future__ import annotations

import numpy as np

from matrix_epoc.cpcm import CPCMConfinement, CPCMReactionField
from matrix_zaff.nonbonded import (
    PersistentPointChargeElectrostaticOperator,
    PersistentVerletNeighborList,
)
from matrix_zaff.native_kernels import (
    native_zaff_backend,
    switched_lj_energy_gradient,
)
from matrix_zaff.tip3p_fb import (
    ANGSTROM_TO_BOHR,
    TIP3P_FB_RIGID_SITE_BARRIER_TYPE,
    TIP3P_FB_UVDW_TYPE,
    tip3p_fb_parameters,
    tip3p_fb_rigid_site_confinement,
    tip3p_fb_uvdw_confinement,
)


KCAL_PER_MOL_TO_HARTREE = 1.0 / 627.5094740631


class Tip3pFbMifuneEvaluator:
    """Analytic full-system E+G for finite rigid TIP3P-FB water ensembles."""

    def __init__(
        self,
        water_count: int,
        semiaxes_angstrom: np.ndarray,
        *,
        dielectric: float = 78.4,
        maximum_degree: int = 3,
        pair_switch_angstrom: float = 10.0,
        pair_cutoff_angstrom: float = 12.0,
        pair_skin_angstrom: float = 1.0,
        fmm_precision: float = 1.0e-9,
        fmm_minimum_sites: int = 256,
        require_fmm_for_large_systems: bool = True,
        molecular_boundary: bool = True,
    ) -> None:
        if int(water_count) < 1:
            raise ValueError("TIP3P-FB MIFUNE needs at least one water")
        if not 0.0 < float(pair_switch_angstrom) < float(pair_cutoff_angstrom):
            raise ValueError("water pair switch must lie inside the cutoff")
        self.water_count = int(water_count)
        self.molecular_boundary = bool(molecular_boundary)
        self.fmm_minimum_sites = int(fmm_minimum_sites)
        self.require_fmm_for_large_systems = bool(require_fmm_for_large_systems)
        if self.fmm_minimum_sites < 2:
            raise ValueError("the FMM activation threshold must be at least two sites")
        self.semiaxes_bohr = (
            np.asarray(semiaxes_angstrom, dtype=float).reshape(3)
            * ANGSTROM_TO_BOHR
        )
        if np.any(~np.isfinite(self.semiaxes_bohr)) or np.any(
            self.semiaxes_bohr <= 0.0
        ):
            raise ValueError("ellipsoid semiaxes must be finite and positive")
        parameters = tip3p_fb_parameters()
        self.reference_geometry_bohr = parameters.reference_geometry_bohr()
        self.site_charges = parameters.charges_e
        self.charges = np.tile(self.site_charges, self.water_count)
        self.sigma_bohr = parameters.oxygen_sigma_angstrom * ANGSTROM_TO_BOHR
        self.epsilon_hartree = (
            parameters.oxygen_epsilon_kcal_per_mol * KCAL_PER_MOL_TO_HARTREE
        )
        self.pair_switch_bohr = float(pair_switch_angstrom) * ANGSTROM_TO_BOHR
        self.pair_cutoff_bohr = float(pair_cutoff_angstrom) * ANGSTROM_TO_BOHR
        self.electrostatics = PersistentPointChargeElectrostaticOperator(
            self.charges,
            backend="auto",
            fmm_precision=float(fmm_precision),
            fmm_minimum_atoms=self.fmm_minimum_sites,
        )
        if (
            len(self.charges) >= self.fmm_minimum_sites
            and self.require_fmm_for_large_systems
            and not self.electrostatics.persistent_fmm
        ):
            raise RuntimeError(
                "large-system MIFUNE dynamics requires the FMM backend; "
                "install matrix-zaff[fmm] instead of using the quadratic "
                "direct electrostatic fallback"
            )
        self.oxygen_pairs = PersistentVerletNeighborList(
            cutoff_bohr=self.pair_cutoff_bohr,
            skin_bohr=float(pair_skin_angstrom) * ANGSTROM_TO_BOHR,
        )
        self.reaction_field = CPCMReactionField.compile(
            CPCMConfinement(
                center_bohr=np.zeros(3),
                semiaxes_bohr=self.semiaxes_bohr,
                rotation=np.eye(3),
                dielectric=float(dielectric),
                maximum_degree=int(maximum_degree),
            )
        )
        self.confinement = tip3p_fb_uvdw_confinement(
            np.zeros(3),
            self.semiaxes_bohr,
            np.eye(3),
        )
        # MC rejects a rigid-water proposal whenever any O/H site crosses the
        # dielectric surface.  Continuous dynamics needs the differentiable
        # counterpart of that molecular hard wall, in addition to the
        # published oxygen UvdW term.  A compact repulsive Morse branch acts
        # only in the outermost 1.5 A and supplies analytic E/G/H through the
        # general ellipsoidal confinement implementation.
        self.site_boundary = tip3p_fb_rigid_site_confinement(
            np.zeros(3),
            self.semiaxes_bohr,
            np.eye(3),
        )
        self.intramolecular_electrostatic_hartree = (
            self.water_count * self._single_water_internal_energy()
        )
        self.evaluation_count = 0
        self.lj_backend = "python"
        self.last_lj_pair_count = 0
        self.last_components_hartree: dict[str, float] = {}

    @property
    def mifune_capabilities(self):
        from .capabilities import EvaluatorCapabilities

        return EvaluatorCapabilities(
            analytic_gradient=True,
            persistent_long_range=getattr(self.electrostatics, 'persistent_long_range',
                                          self.electrostatics.persistent_fmm),
            dynamic_pair_list=True,
            thread_safe=False,
            backend=(
                "tip3p-fb-cpcm-"
                f"{self.electrostatics.selected_backend}-verlet"
            ),
        )

    def _single_water_internal_energy(self) -> float:
        energy = 0.0
        for left in range(3):
            for right in range(left + 1, 3):
                distance = float(
                    np.linalg.norm(
                        self.reference_geometry_bohr[left]
                        - self.reference_geometry_bohr[right]
                    )
                )
                energy += self.site_charges[left] * self.site_charges[right] / distance
        return energy

    def _validate_rigid_geometry(self, waters: np.ndarray) -> None:
        reference = np.asarray(
            (
                np.linalg.norm(
                    self.reference_geometry_bohr[0]
                    - self.reference_geometry_bohr[1]
                ),
                np.linalg.norm(
                    self.reference_geometry_bohr[0]
                    - self.reference_geometry_bohr[2]
                ),
                np.linalg.norm(
                    self.reference_geometry_bohr[1]
                    - self.reference_geometry_bohr[2]
                ),
            )
        )
        current = np.column_stack(
            (
                np.linalg.norm(waters[:, 0] - waters[:, 1], axis=1),
                np.linalg.norm(waters[:, 0] - waters[:, 2], axis=1),
                np.linalg.norm(waters[:, 1] - waters[:, 2], axis=1),
            )
        )
        if not np.allclose(current, reference[None, :], atol=2.0e-7, rtol=0.0):
            raise ValueError("TIP3P-FB MIFUNE coordinates are not rigid waters")

    def _switch_and_derivative(
        self,
        distance_bohr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        switch = np.ones_like(distance_bohr)
        derivative = np.zeros_like(distance_bohr)
        switch[distance_bohr >= self.pair_cutoff_bohr] = 0.0
        transition = (distance_bohr > self.pair_switch_bohr) & (
            distance_bohr < self.pair_cutoff_bohr
        )
        reduced = (
            distance_bohr[transition] - self.pair_switch_bohr
        ) / (self.pair_cutoff_bohr - self.pair_switch_bohr)
        switch[transition] = (
            1.0
            - 10.0 * reduced**3
            + 15.0 * reduced**4
            - 6.0 * reduced**5
        )
        derivative[transition] = (
            -30.0 * reduced**2
            + 60.0 * reduced**3
            - 30.0 * reduced**4
        ) / (self.pair_cutoff_bohr - self.pair_switch_bohr)
        return switch, derivative

    def _oxygen_lj(
        self,
        oxygen_bohr: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        gradient = np.zeros_like(oxygen_bohr)
        candidates = self.oxygen_pairs.native_candidates(oxygen_bohr)
        backend = native_zaff_backend(len(candidates))
        if backend.accelerated:
            energy, gradient, pair_count = switched_lj_energy_gradient(
                oxygen_bohr,
                candidates,
                self.sigma_bohr,
                self.epsilon_hartree,
                self.pair_switch_bohr,
                self.pair_cutoff_bohr,
            )
            self.lj_backend = backend.name
            self.last_lj_pair_count = pair_count
            return energy, gradient
        cutoff_squared = self.pair_cutoff_bohr**2
        pairs = tuple(
            (int(left), int(right))
            for left, right in candidates
            if float(
                np.dot(
                    oxygen_bohr[left] - oxygen_bohr[right],
                    oxygen_bohr[left] - oxygen_bohr[right],
                )
            )
            <= cutoff_squared
        )
        self.lj_backend = "python"
        self.last_lj_pair_count = len(pairs)
        if not pairs:
            return 0.0, gradient
        indices = np.asarray(pairs, dtype=int)
        left = indices[:, 0]
        right = indices[:, 1]
        displacement = oxygen_bohr[left] - oxygen_bohr[right]
        distance = np.linalg.norm(displacement, axis=1)
        if np.any(distance <= 1.0e-12):
            raise ValueError("coincident TIP3P-FB oxygens")
        ratio6 = (self.sigma_bohr / distance) ** 6
        bare = 4.0 * self.epsilon_hartree * (ratio6**2 - ratio6)
        switch, switch_derivative = self._switch_and_derivative(distance)
        energy = float(np.sum(bare * switch))
        radial_derivative = (
            24.0
            * self.epsilon_hartree
            * (ratio6 - 2.0 * ratio6**2)
            / distance
            * switch
            + bare * switch_derivative
        )
        pair_gradient = radial_derivative[:, None] * displacement / distance[:, None]
        np.add.at(gradient, left, pair_gradient)
        np.add.at(gradient, right, -pair_gradient)
        return energy, gradient

    def energy_gradient(self, coordinates_bohr: np.ndarray, *, include_reaction_field: bool = True):
        """Evaluate the MC-equivalent physical potential with analytic forces."""

        from .cartesian import AnalyticEvaluation

        coordinates = np.asarray(coordinates_bohr, dtype=float)
        if (
            coordinates.shape != (3 * self.water_count, 3)
            or np.any(~np.isfinite(coordinates))
        ):
            raise ValueError("TIP3P-FB MIFUNE geometry has the wrong shape")
        waters = coordinates.reshape(self.water_count, 3, 3)
        self._validate_rigid_geometry(waters)
        electrostatic = self.electrostatics.evaluate(coordinates)
        electrostatic_energy = (
            electrostatic.energy_hartree
            - self.intramolecular_electrostatic_hartree
        )
        gradient = electrostatic.gradient_hartree_per_bohr.reshape(
            coordinates.shape
        ).copy()
        lj_energy, lj_gradient = self._oxygen_lj(waters[:, 0])
        gradient[0::3] += lj_gradient
        if include_reaction_field:
            cpcm_energy, cpcm_gradient = self.reaction_field.reaction_energy_gradient(
                coordinates,
                self.charges,
            )
            gradient += cpcm_gradient
        else:
            # Composed solute/water fields supply the same full-system
            # reaction field once, avoiding evaluation then cancellation.
            cpcm_energy = 0.0
        confinement = self.confinement.evaluate_single_type(
            waters[:, 0],
            TIP3P_FB_UVDW_TYPE,
        )
        gradient[0::3] += confinement.gradient_hartree_per_bohr.reshape(-1, 3)
        if self.molecular_boundary:
            site_boundary = self.site_boundary.evaluate_single_type(
                coordinates,
                TIP3P_FB_RIGID_SITE_BARRIER_TYPE,
            )
            gradient += site_boundary.gradient_hartree_per_bohr.reshape(-1, 3)
            boundary_energy = float(site_boundary.energy_hartree)
        else:
            boundary_energy = 0.0
        total = (
            electrostatic_energy
            + lj_energy
            + cpcm_energy
            + confinement.energy_hartree
            + boundary_energy
        )
        self.evaluation_count += 1
        self.last_components_hartree = {
            "electrostatic": float(electrostatic_energy),
            "lennard_jones": float(lj_energy),
            "cpcm": float(cpcm_energy),
            "uvdw": float(confinement.energy_hartree),
            "rigid_site_boundary": boundary_energy,
            "total": float(total),
        }
        return AnalyticEvaluation(float(total), gradient)

    def clone(self) -> Tip3pFbMifuneEvaluator:
        """Return an independent evaluator with identical physical controls."""

        return type(self)(
            self.water_count,
            self.semiaxes_bohr / ANGSTROM_TO_BOHR,
            dielectric=self.reaction_field.confinement.dielectric,
            maximum_degree=self.reaction_field.confinement.maximum_degree,
            pair_switch_angstrom=self.pair_switch_bohr / ANGSTROM_TO_BOHR,
            pair_cutoff_angstrom=self.pair_cutoff_bohr / ANGSTROM_TO_BOHR,
            pair_skin_angstrom=self.oxygen_pairs.skin_bohr / ANGSTROM_TO_BOHR,
            fmm_precision=self.electrostatics.fmm_precision,
            fmm_minimum_sites=(
                2
                if self.electrostatics.selected_backend == "fmm"
                else 10**9
            ),
            require_fmm_for_large_systems=self.require_fmm_for_large_systems,
            molecular_boundary=self.molecular_boundary,
        )


__all__ = ["Tip3pFbMifuneEvaluator"]
