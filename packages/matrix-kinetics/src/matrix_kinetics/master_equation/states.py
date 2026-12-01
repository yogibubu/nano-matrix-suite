"""Finite-grain state measures shared by chemical master-equation providers.

Counts are integrated statistical weights in a grain, never DOS per cm-1.
All blocks in a network share an explicitly named absolute energy reference.
J-resolved weights include their declared magnetic/spin factors exactly once.
"""

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
from scipy.special import logsumexp

from ..rates import HC_OVER_KB_CM_K, C_CM_S as C_CM_S


def _vector(values, name):
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real")
    result = np.array(values, dtype=float, copy=True)
    if result.ndim != 1 or not result.size or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite nonempty real vector")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class StateMeasure:
    """Occupied grains of one well, with optional integer/half-integer J.

    Bin-center Boltzmann factors define this finite-grain discretization;
    refinement against temperatures of interest remains a separate check.
    Empty bins are omitted. No zero-point or symmetry factor is added here.
    """

    well: str
    energy_cm: np.ndarray
    width_cm: np.ndarray
    log_counts: np.ndarray
    reference: str
    sectors: tuple[str, ...]
    j: np.ndarray | None = None
    kind: str = "grains"

    def __post_init__(self):
        object.__setattr__(self, "sectors", tuple(self.sectors))
        if self.kind not in {"grains", "levels"}:
            raise ValueError("state measure kind must be grains or levels")
        if not self.well or not self.reference or not self.sectors:
            raise ValueError("well, common energy reference and statistical sectors required")
        if len(set(self.sectors)) != len(self.sectors):
            raise ValueError("a statistical sector cannot be counted twice")
        for name in ("energy_cm", "width_cm", "log_counts"):
            object.__setattr__(self, name, _vector(getattr(self, name), name))
        if not self.energy_cm.shape == self.width_cm.shape == self.log_counts.shape:
            raise ValueError("energies, widths and log counts must have equal shapes")
        if np.any(self.width_cm <= 0):
            raise ValueError("positive grain widths required")
        if self.j is not None:
            object.__setattr__(self, "j", _vector(self.j, "J"))
            if (
                self.j.shape != self.energy_cm.shape
                or np.any(self.j < 0)
                or not np.allclose(2 * self.j, np.rint(2 * self.j), atol=1e-12, rtol=0)
            ):
                raise ValueError("J must contain nonnegative integers or half-integers")
        labels = np.zeros(self.size) if self.j is None else self.j
        for label in np.unique(labels):
            selected = np.flatnonzero(labels == label)
            order = selected[np.argsort(self.energy_cm[selected])]
            lower = self.energy_cm[order] - self.width_cm[order] / 2
            upper = self.energy_cm[order] + self.width_cm[order] / 2
            if self.kind == "grains" and np.any(lower[1:] < upper[:-1] - 1e-10):
                raise ValueError("energy grains at a given J must not overlap")

    @property
    def size(self):
        return self.energy_cm.size

    def thermal_log_weights(self, temperature_K):
        if not np.isfinite(temperature_K) or temperature_K <= 0:
            raise ValueError("positive finite temperature required")
        return self.log_counts - HC_OVER_KB_CM_K * self.energy_cm / temperature_K

    @classmethod
    def from_rovibrational_counts(cls, well, result, *, origin_cm, reference, j=None):
        """Adapt the resident ROVIB convolution output without redoing statistics.

        The caller supplies the absolute ground-level origin. The ROVIB
        ``density_of_states`` field stores bin counts, not density per cm-1.
        One output per J can be passed with a scalar J and combined explicitly.
        """
        get = result.__getitem__ if isinstance(result, Mapping) else lambda k: getattr(result, k)
        edges = _vector(get("energy_bin_edges_cm"), "energy bin edges")
        counts = _vector(get("density_of_states"), "state counts")
        if (
            edges.size != counts.size + 1
            or np.any(np.diff(edges) <= 0)
            or np.any(counts < 0)
            or not np.any(counts > 0)
            or not np.isfinite(origin_cm)
        ):
            raise ValueError("increasing bin edges and nonnegative counts required")
        active = counts > 0
        return cls(
            well,
            origin_cm + (edges[:-1][active] + edges[1:][active]) / 2,
            np.diff(edges)[active],
            np.log(counts[active]),
            reference,
            tuple(get("included_sectors")),
            None if j is None else np.full(np.count_nonzero(active), j),
        )


def equilibrium_population(blocks, temperature_K):
    """Normalized thermal masses across wells on the common absolute origin."""
    blocks = tuple(blocks)
    if not blocks or len({b.reference for b in blocks}) != 1:
        raise ValueError("all wells must share a named energy reference")
    values = np.concatenate([b.thermal_log_weights(temperature_K) for b in blocks])
    log_population = values - logsumexp(values)
    # Rates and reverse collision factors use log weights, so negligible
    # thermal masses may safely round to zero in this presentation array.
    with np.errstate(under="ignore"):
        return np.exp(log_population)


def rates_from_crp(states, cumulative_reaction_probability, *, degeneracy=1.0):
    """k(E,J) = c * grain_width * N(E,J) / grain_state_count, in s-1.

    N must be sampled/averaged on these same absolute-energy grains, with
    compatible J and statistical factors. It may include SCTST+SCT tunneling.
    """
    if states.kind != "grains":
        raise ValueError("CRP/DOS rates require energy grains, not resolved levels")
    if np.iscomplexobj(cumulative_reaction_probability):
        raise ValueError("CRP must be real")
    values = np.asarray(cumulative_reaction_probability, dtype=float)
    if (
        values.shape != states.energy_cm.shape
        or not np.all(np.isfinite(values))
        or np.any(values < 0)
        or not np.isfinite(degeneracy)
        or degeneracy <= 0
    ):
        raise ValueError("nonnegative grain-resolved CRP and positive degeneracy required")
    rates = np.zeros(states.size)
    positive = values > 0
    with np.errstate(over="raise", invalid="raise"):
        from ..rates import microcanonical_log_rate_from_bin_counts

        rates[positive] = np.exp(
            microcanonical_log_rate_from_bin_counts(
                states.log_counts[positive],
                np.log(values[positive]),
                np.log(states.width_cm[positive]),
                log_path_degeneracy=np.log(degeneracy),
            )
        )
    if np.any(rates[positive] == 0):
        raise FloatingPointError(
            "nonzero microcanonical rates underflow; higher precision required"
        )
    return rates


def capture_source_from_dissociation(states, dissociation_rates_s1, temperature_K, *, total_source):
    """Thermal capture injection from the same microcanonical reverse flux.

    The energy/J distribution is proportional to g(E,J) exp(-beta E) k_diss.
    ``total_source`` must be supplied by a separately qualified canonical
    capture calculation times reagent concentrations, in population/time.
    This routine does not invent translational standard states or k_capture.
    """
    if np.iscomplexobj(dissociation_rates_s1):
        raise ValueError("dissociation rates must be real")
    states.thermal_log_weights(temperature_K)
    rates = np.asarray(dissociation_rates_s1, dtype=float)
    if (
        rates.shape != (states.size,)
        or np.any(rates < 0)
        or not np.all(np.isfinite(rates))
        or not np.isfinite(total_source)
        or total_source < 0
    ):
        raise ValueError("nonnegative reverse dissociation rates and total source required")
    source = np.zeros(states.size)
    if total_source == 0:
        return source
    active = rates > 0
    if not np.any(active):
        raise ValueError("nonzero capture source requires a reverse dissociation channel")
    log_flux = states.thermal_log_weights(temperature_K)[active] + np.log(rates[active])
    source[active] = total_source * np.exp(log_flux - logsumexp(log_flux))
    return source


def association_from_shared_crp(states, crp, temperature_K, *, reactant_log_partition_per_cm3):
    """Canonical association and reverse k(E,J) from exactly one flux.

    The reactant-pair partition density is q_A q_B / V_thermal in cm-3,
    on the SAME absolute energy reference as the complex state measure.
    It includes fragment rovibronic, spin and symmetry weights once. This
    explicit thermochemical input prevents an arbitrary capture normalization.
    Return (k_capture in cm3 molecule-1 s-1, normalized incoming distribution,
    reverse dissociation rates in s-1).
    """
    if not np.isfinite(reactant_log_partition_per_cm3):
        raise ValueError("finite reactant-pair log partition density required")
    reverse = rates_from_crp(states, crp)
    active = reverse > 0
    incoming = np.zeros(states.size)
    if not np.any(active):
        return 0.0, incoming, reverse
    flux = states.thermal_log_weights(temperature_K)[active] + np.log(reverse[active])
    total = logsumexp(flux)
    incoming[active] = np.exp(flux - total)
    with np.errstate(over="raise"):
        rate = float(np.exp(total - reactant_log_partition_per_cm3))
    return rate, incoming, reverse
