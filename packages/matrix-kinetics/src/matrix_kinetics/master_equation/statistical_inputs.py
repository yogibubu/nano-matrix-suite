"""Qualified frozen-WL inventories and shared SAM/LAM/rotation convolution."""

from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np
from .states import StateMeasure


@dataclass(frozen=True)
class StatisticalInventory:
    owner_result: dict
    absolute_origin_cm: float
    energy_reference: str
    provenance: dict

    @classmethod
    def from_windowed_wang_landau(
        cls, result, *, electronic_energy_cm, zero_point_cm, energy_reference
    ):
        """Consume TRINITY's frozen replica-exchange WL result, without resampling."""
        if (
            not isinstance(result, Mapping)
            or result.get("schema") != "matrix.trinity.hdc_windowed_wang_landau.v1"
        ):
            raise ValueError("resident TRINITY windowed Wang-Landau result required")
        sampled = result["sampling"]
        diagnostics = sampled.diagnostics
        if (
            not result.get("converged")
            or not result.get("zero_point_counted_once")
            or not diagnostics.get("measurement_complete")
            or diagnostics.get("energy_range_truncated", False)
        ):
            raise ValueError("converged complete frozen WL measurement and explicit ZPE required")
        origin = float(electronic_energy_cm) + float(zero_point_cm)
        if not np.isfinite(origin) or not energy_reference:
            raise ValueError("finite absolute electronic/ZPE origin and common reference required")
        payload = {
            key: result[key]
            for key in (
                "temperatures_K",
                "log_partition_vibrational",
                "internal_energy_kj_mol",
                "entropy_j_mol_K",
                "heat_capacity_j_mol_K",
            )
        }
        payload.update(
            energy_bin_edges_cm=np.array(sampled.energy_bin_edges_cm, copy=True),
            density_of_states=np.array(sampled.density_of_states, copy=True),
            included_sectors=("SAM",),
            zero_point_cm=float(zero_point_cm),
        )
        return cls(
            payload,
            origin,
            energy_reference,
            dict(
                owner=result["schema"],
                frozen_measurement=True,
                sampling_diagnostics=dict(diagnostics),
                occupation_domain="upstream finite qualified domain",
            ),
        )

    def convolve_spectrum(self, energies_cm, weights, *, sector, zero_point_cm, certificate):
        """Use the common ROVIB owner for completed DVR/rotational spectra."""
        from matrix_rovib.statistical_convolution import convolve_discrete_levels

        if not isinstance(certificate, Mapping) or certificate.get("qualified") is not True:
            raise ValueError("qualified upstream spectral certificate required")
        if not certificate.get("provenance"):
            raise ValueError("spectral certificate must identify its upstream calculation")
        combined = convolve_discrete_levels(
            self.owner_result,
            energies_cm,
            weights,
            sector=sector,
            zero_point_cm=zero_point_cm,
            algorithm="positive_direct",
        )
        combined["accumulated_spectral_zpe_cm"] = (
            self.owner_result.get("accumulated_spectral_zpe_cm", 0.0) + zero_point_cm
        )
        return StatisticalInventory(
            combined,
            self.absolute_origin_cm + zero_point_cm,
            self.energy_reference,
            dict(self.provenance, last_spectrum_certificate=dict(certificate)),
        )

    def state_measure(self, well):
        # ROVIB histogram energies include the added spectral ZPE as an actual
        # displacement. SAM ZPE is absent from its excitation histogram.
        histogram_origin = self.absolute_origin_cm
        histogram_origin -= self.owner_result.get("accumulated_spectral_zpe_cm", 0.0)
        return StateMeasure.from_rovibrational_counts(
            well, self.owner_result, origin_cm=histogram_origin, reference=self.energy_reference
        )
