"""Conservative replacements of explicitly selected site--site potentials.

Coordinates include any virtual sites supplied by the existing host runtime.
That runtime retains responsibility for their coordinate Jacobians.  This
owner changes neither electrostatics nor unselected pairs, including solvent
--solvent interactions. Energies and coordinates use hartree and bohr.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np

from .radial import (
    PiecewiseInverseDistancePotential, SignedInversePowerPotential,
    signed_radial_from_fit_record,
)


def pair_parameter_id(record: dict) -> str:
    """Content identity of the fitted scalar and its replaced parent."""
    fields = {key: record[key] for key in ("site_index", "parent", "replacement")}
    if "replacement_evaluation" in record:
        fields["replacement_evaluation"] = record["replacement_evaluation"]
    fields["replacement_kind"] = record.get("replacement_kind", "signed_inverse_power")
    return hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class SelectedPairReplacement:
    """Add V_new - V_parent only to the declared cross pairs."""

    site_index: int
    partner_indices: tuple[int, ...]
    parent: SignedInversePowerPotential
    replacement: SignedInversePowerPotential

    def __post_init__(self) -> None:
        partners = tuple(int(i) for i in self.partner_indices)
        if self.site_index < 0 or not partners or len(set(partners)) != len(partners):
            raise ValueError("unique nonnegative selected-pair sites are required")
        if min(partners) < 0 or self.site_index in partners:
            raise ValueError("self interactions are not selected-pair replacements")
        if self.parent.asymptote != 0.0 or self.replacement.asymptote != 0.0:
            raise ValueError("a pair replacement must retain the zero dissociation limit")
        object.__setattr__(self, "partner_indices", partners)

    @classmethod
    def from_fit(cls, record: dict, partner_indices, *, require_qualified: bool = True):
        if record.get("schema") != "matrix.architect.water_pair_fit.result.v1":
            raise ValueError("unsupported selected-pair fit record")
        if require_qualified and not record.get("accepted", False):
            raise ValueError("an unqualified pair fit cannot enter the MD runtime")
        if record.get("parameter_id") != pair_parameter_id(record):
            raise ValueError("selected-pair parameters changed after qualification")
        replacement = (PiecewiseInverseDistancePotential(**record["replacement"])
            if record.get("replacement_kind") == "piecewise_inverse_distance" else
            signed_radial_from_fit_record(record["replacement_evaluation"])
            if "replacement_evaluation" in record else
            SignedInversePowerPotential(**record["replacement"]))
        return cls(
            int(record["site_index"]), tuple(partner_indices),
            SignedInversePowerPotential(**record["parent"]),
            replacement,
        )

    def energy_gradient(self, coordinates_bohr):
        xyz = np.asarray(coordinates_bohr, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("finite Cartesian site coordinates are required")
        if max(self.site_index, *self.partner_indices) >= len(xyz):
            raise ValueError("selected pair is outside the host site map")
        gradient = np.zeros_like(xyz)
        energy = 0.0
        for partner in self.partner_indices:
            delta = xyz[self.site_index] - xyz[partner]
            distance = float(np.linalg.norm(delta))
            old = self.parent.jet(distance, 1)
            new = self.replacement.jet(distance, 1)
            energy += new[0] - old[0]
            force_gradient = (new[1] - old[1]) * delta / distance
            gradient[self.site_index] += force_gradient
            gradient[partner] -= force_gradient
        return float(energy), gradient

    def to_dict(self):
        return dict(site_index=self.site_index, partner_indices=list(self.partner_indices),
                    parent=asdict(self.parent), replacement=asdict(self.replacement))
