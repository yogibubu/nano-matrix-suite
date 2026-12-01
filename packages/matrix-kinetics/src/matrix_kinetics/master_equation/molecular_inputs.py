"""Microcanonical flux handoffs from resident tunnelling/statistics tools.

A cumulative reaction probability is transferred on its supplied energy grid,
with declared statistical sectors and absolute origin. Canonical rates are
never relabelled as microcanonical input to the master equation.
"""

from dataclasses import dataclass
import numpy as np
from .states import rates_from_crp


def average_resolved_crp(energy_cm, crp, grain_centers_cm, grain_widths_cm, *, closed_below_support=False):
    """Integrate the supplied piecewise-linear CRP over each finite grain.

    This is the conservative averaging used by the molecular pressure-rate
    workflow. Zero below source support requires an explicit closed-channel
    declaration; upper-tail extrapolation is forbidden.
    """
    if any(np.iscomplexobj(a) for a in (energy_cm, crp, grain_centers_cm, grain_widths_cm)):
        raise ValueError('real CRP and grain arrays required')
    x=np.asarray(energy_cm,float);y=np.asarray(crp,float)
    centers=np.asarray(grain_centers_cm,float);widths=np.asarray(grain_widths_cm,float)
    if (x.ndim!=1 or len(x)<2 or y.shape!=x.shape or centers.ndim!=1 or widths.shape!=centers.shape
        or not all(np.all(np.isfinite(a)) for a in (x,y,centers,widths))
        or np.any(np.diff(x)<=0) or np.any(y<0) or np.any(widths<=0)
        or not isinstance(closed_below_support,bool)):
        raise ValueError('ordered source CRP, nonnegative counts and positive grain widths required')
    left=centers-widths/2;right=centers+widths/2
    if np.any(right>x[-1]+1e-10) or (np.any(left<x[0]-1e-10) and not closed_below_support):
        raise ValueError('grain outside qualified source support')
    dx=np.diff(x);prefix=np.r_[0.,np.cumsum(.5*(y[:-1]+y[1:])*dx)]
    def primitive(z):
        j=np.clip(np.searchsorted(x,z,side='right')-1,0,len(x)-2)
        t=np.clip(z,x[0],x[-1])-x[j]
        result=prefix[j]+y[j]*t+.5*(y[j+1]-y[j])/dx[j]*t*t
        return np.where(z<=x[0],0.,result)
    return (primitive(right)-primitive(left))/widths


@dataclass(frozen=True)
class MicrocanonicalFlux:
    energy_cm: np.ndarray
    crp: np.ndarray
    reference: str
    included_sectors: tuple
    provenance: dict

    def __post_init__(self):
        energy = np.array(self.energy_cm, float, copy=True)
        crp = np.array(self.crp, float, copy=True)
        if (
            energy.ndim != 1
            or len(energy) < 2
            or crp.shape != energy.shape
            or not np.all(np.isfinite(energy))
            or not np.all(np.isfinite(crp))
            or np.any(np.diff(energy) <= 0)
            or np.any(crp < 0)
            or not self.reference
            or not self.included_sectors
            or len(set(self.included_sectors)) != len(self.included_sectors)
        ):
            raise ValueError(
                "ordered finite energies and matched nonnegative CRP with explicit reference/sectors required"
            )
        energy.setflags(write=False)
        crp.setflags(write=False)
        object.__setattr__(self, "energy_cm", energy)
        object.__setattr__(self, "crp", crp)
        object.__setattr__(self, "included_sectors", tuple(self.included_sectors))
        object.__setattr__(self, "provenance", dict(self.provenance))

    def rates(self, states, *, degeneracy=1.0):
        if self.reference != states.reference or set(self.included_sectors) != set(states.sectors):
            raise ValueError(
                "microcanonical flux and DOS must share energy reference and statistical sectors"
            )
        if states.j is not None:
            raise ValueError(
                "an energy-only flux cannot supply a J-resolved DOS without resolved channel weights"
            )
        indices = np.searchsorted(self.energy_cm, states.energy_cm)
        if np.any(indices >= len(self.energy_cm)) or not np.allclose(
            self.energy_cm[np.minimum(indices, len(self.energy_cm) - 1)],
            states.energy_cm,
            rtol=0,
            atol=1e-9,
        ):
            raise ValueError(
                "ME grains require qualified CRPs at their energies; implicit extrapolation/interpolation forbidden"
            )
        return rates_from_crp(states, self.crp[indices], degeneracy=degeneracy)

    def convolve_spectrum(self, energies_cm, weights, *, sector, zero_point_cm):
        """Use the resident common positive spectral convolution for LAM/rotors."""
        from matrix_rovib.statistical_convolution import convolve_discrete_measure

        if sector not in {"SAM", "LAM", "rotation", "LAM-rotation"}:
            raise ValueError("explicit spectral sector required")
        additions = ("LAM", "rotation") if sector == "LAM-rotation" else (sector,)
        if any(name in self.included_sectors for name in additions):
            raise ValueError("statistical sector already included; double counting forbidden")
        step = float(self.energy_cm[1] - self.energy_cm[0])
        if not np.allclose(
            np.diff(self.energy_cm), step, rtol=1e-10, atol=1e-10
        ) or not np.isfinite(zero_point_cm):
            raise ValueError("uniform source energy grid and finite sector ZPE required")
        spectrum = np.asarray(energies_cm, float) + zero_point_cm
        combined = convolve_discrete_measure(
            self.crp, step, spectrum, weights, algorithm="positive_direct"
        )
        # Retain only energies where every populated shifted channel has
        # supplied source support; the finite grid is not a zero-energy tail.
        active = np.asarray(weights, float) > 0
        lower = int(np.max(np.ceil(spectrum[active] / step)))
        upper = len(self.crp) - 1 + int(np.min(np.floor(spectrum[active] / step)))
        if upper - lower < 1:
            raise ValueError("insufficient common energy support for spectral convolution")
        selected = combined[lower : upper + 1]
        return MicrocanonicalFlux(
            self.energy_cm[0] + step * np.arange(lower, upper + 1),
            selected,
            self.reference,
            self.included_sectors + additions,
            dict(
                self.provenance,
                convolution_owner="matrix_rovib.statistical_convolution.convolve_discrete_measure",
                added_sector=sector,
                sector_zero_point_cm=float(zero_point_cm),
                support_policy="intersection of all populated shifted source domains",
            ),
        )

    @classmethod
    def from_miller(cls, result, *, reference, included_sectors, energy_offset_cm=0.0):
        """Consume Miller cumulative output including a qualified frozen WL bath.

        This validates the transfer, not occupation/action-grid convergence.
        Upstream certificates retain ownership of truncation and completion.
        """
        if "energies_cm" not in result or "cumulative_probability" not in result:
            raise ValueError(
                "microcanonical Miller output required; canonical rates are not sufficient"
            )
        sampling = result.get("sampling")
        if sampling is not None:
            diagnostics = sampling.diagnostics
            if not diagnostics.get("measurement_complete") or diagnostics.get(
                "energy_range_truncated", False
            ):
                raise ValueError("complete qualified frozen WL occupation measurement required")
        return cls(
            np.asarray(result["energies_cm"]) + energy_offset_cm,
            result["cumulative_probability"],
            reference,
            tuple(included_sectors),
            dict(
                upstream_owner="matrix_kinetics.advanced_tunneling",
                upstream_schema=result.get("schema"),
                energy_offset_cm=float(energy_offset_cm),
                finite_action_transmission=result.get("finite_action_transmission", True),
                sampling_present=sampling is not None,
            ),
        )


@dataclass(frozen=True)
class ResolvedMicrocanonicalFlux:
    """Microcanonical SCTST/SCT flux resolved on a common ``(E,J)`` grid.

    Energies are absolute and repeated for independent angular-momentum
    sectors.  No interpolation, J degeneracy, or missing channel weight is
    inferred at this handoff; those quantities must already be present in the
    supplied CRP and state measure.
    """

    energy_cm: np.ndarray
    j: np.ndarray
    crp: np.ndarray
    reference: str
    included_sectors: tuple
    provenance: dict

    def __post_init__(self):
        energy = np.asarray(self.energy_cm, float).copy()
        angular = np.asarray(self.j, float).copy()
        crp = np.asarray(self.crp, float).copy()
        if (not (energy.ndim == angular.ndim == crp.ndim == 1)
                or not energy.size or energy.shape != angular.shape
                or energy.shape != crp.shape or not np.all(np.isfinite(energy))
                or not np.all(np.isfinite(angular)) or not np.all(np.isfinite(crp))
                or np.any(crp < 0) or np.any(angular < 0)
                or not np.allclose(2 * angular, np.rint(2 * angular), atol=1e-12, rtol=0)
                or not self.reference or not self.included_sectors
                or len(set(self.included_sectors)) != len(self.included_sectors)):
            raise ValueError("finite nonnegative CRP and integer/half-integer J required")
        # Each J block must be ordered and non-overlapping before it reaches ME.
        for label in np.unique(angular):
            block = np.flatnonzero(angular == label)
            if block.size > 1 and np.any(np.diff(energy[block]) <= 0):
                raise ValueError("energies must increase within every J sector")
        energy.setflags(write=False); angular.setflags(write=False); crp.setflags(write=False)
        object.__setattr__(self, "energy_cm", energy)
        object.__setattr__(self, "j", angular)
        object.__setattr__(self, "crp", crp)
        object.__setattr__(self, "included_sectors", tuple(self.included_sectors))
        object.__setattr__(self, "provenance", dict(self.provenance))

    @property
    def size(self):
        return self.energy_cm.size

    def rates(self, states, *, degeneracy=1.0):
        """Return ``k(E,J)`` without implicit interpolation or J summation."""
        from .states import rates_from_crp
        if (self.reference != states.reference
                or set(self.included_sectors) != set(states.sectors)
                or states.j is None):
            raise ValueError("resolved flux and DOS must share reference, sectors and J")
        lookup = {(float(e), float(j)): float(c)
                  for e, j, c in zip(self.energy_cm, self.j, self.crp)}
        try:
            crp = np.array([lookup[(float(e), float(j))]
                            for e, j in zip(states.energy_cm, states.j)])
        except KeyError as exc:
            raise ValueError("ME grains require qualified CRPs at every (E,J)") from exc
        return rates_from_crp(states, crp, degeneracy=degeneracy)


def link_sctst_sct_resolved(sctst, sct, *, source="SCTST-SCT resolved envelope"):
    """Build the common conservative SCTST--SCT flux on an ``(E,J)`` grid.

    The two inputs must be independently evaluated on exactly the same grid.
    The returned envelope uses the lower positive channel flux at each state,
    which is the resolved analogue of the variational minimum and avoids
    double counting when the SCT continuation overlaps local SCTST.
    """
    if not isinstance(sctst, ResolvedMicrocanonicalFlux) or not isinstance(sct, ResolvedMicrocanonicalFlux):
        raise TypeError("both SCTST and SCT inputs must be ResolvedMicrocanonicalFlux")
    if (sctst.reference != sct.reference
            or set(sctst.included_sectors) != set(sct.included_sectors)
            or not np.array_equal(sctst.energy_cm, sct.energy_cm)
            or not np.array_equal(sctst.j, sct.j)):
        raise ValueError("SCTST and SCT require identical absolute (E,J) grids")
    envelope = np.minimum(sctst.crp, sct.crp)
    return ResolvedMicrocanonicalFlux(
        sctst.energy_cm, sctst.j, envelope, sctst.reference,
        sctst.included_sectors,
        dict(sctst.provenance, continuation_owner=source,
             sctst_crp_max=float(np.max(sctst.crp)),
             sct_crp_max=float(np.max(sct.crp)),
             selected_sctst=int(np.count_nonzero(sctst.crp <= sct.crp)),
             selected_sct=int(np.count_nonzero(sct.crp < sctst.crp))))
