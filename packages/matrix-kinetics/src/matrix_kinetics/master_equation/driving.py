"""Resolved photon driving and concentration-controlled reservoir exchange.

Upstream molecular tools retain ownership of transition dipoles, spontaneous
Einstein A values and assigned state identities. This layer only composes
those rates with chemical/collisional dynamics and a specified photon field.
"""

from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from .states import HC_OVER_KB_CM_K, association_from_shared_crp


@dataclass(frozen=True)
class RadiativeCoupling:
    photon_wavenumbers_cm: np.ndarray
    emission_observable: object
    absorption_observable: object
    downward_rates_s1: np.ndarray
    upward_rates_s1: np.ndarray
    provenance: dict


@dataclass(frozen=True)
class ReservoirExchange:
    source_cm3_s: np.ndarray
    capture_rate_cm3_molecule_s: float
    return_channel: str
    reactant_concentrations_cm3: tuple[float, float]


def add_radiative_transitions(
    builder,
    well,
    pairs,
    einstein_A_s1,
    *,
    radiation_temperature_K=0.0,
    photon_occupations=None,
    dilution=1.0,
    level_degeneracies=None,
    level_energies_cm=None,
    grain_indices=None,
    provenance=None,
):
    """Compose resolved A rates with spontaneous/stimulated emission/absorption.

    A is the mean rate per upper multiplet member and degeneracies supply the
    Einstein reverse factor. Individually resolved GVPT2 states have g=1.
    For energy grains, supply actual line endpoints and their grain indices.
    Each level is populated in proportion to its degeneracy within its grain.
    Explicit photon occupations permit nonthermal radiation; a thermal field
    and an explicit occupation cannot both be requested.
    """
    block, offset = builder._block(well)
    if block.kind == "levels":
        if level_energies_cm is not None or grain_indices is not None:
            raise ValueError("resolved levels already define photon endpoints")
        energy = block.energy_cm
        endpoint = np.arange(block.size)
    else:
        if level_energies_cm is None or grain_indices is None:
            raise ValueError("radiation requires individually resolved levels or a line-to-grain assignment")
        energy = np.asarray(level_energies_cm)
        endpoint = np.asarray(grain_indices)
        if (energy.ndim != 1 or not energy.size or np.iscomplexobj(energy)
                or not np.all(np.isfinite(energy)) or endpoint.shape != energy.shape
                or endpoint.dtype.kind not in "iu" or np.any(endpoint < 0)
                or np.any(endpoint >= block.size)):
            raise ValueError("finite level energies and valid grain indices required")
        if np.any(abs(energy - block.energy_cm[endpoint]) > block.width_cm[endpoint] / 2 + 1e-10):
            raise ValueError("photon endpoint energy lies outside its assigned grain")
    if any(
        np.iscomplexobj(value) for value in (einstein_A_s1, level_degeneracies, photon_occupations)
    ):
        raise ValueError("radiative rates, degeneracies and occupations must be real")
    pair = np.asarray(pairs)
    rates = np.asarray(einstein_A_s1, float)
    if (
        pair.ndim != 2
        or pair.shape[1] != 2
        or not len(pair)
        or pair.dtype.kind not in "iu"
        or np.any(pair < 0)
        or np.any(pair >= len(energy))
        or np.any(pair[:, 0] == pair[:, 1])
        or rates.shape != (len(pair),)
        or not np.all(np.isfinite(rates))
        or np.any(rates < 0)
        or len({tuple(sorted(p)) for p in pair}) != len(pair)
    ):
        raise ValueError("distinct valid radiative pairs and finite nonnegative A rates required")
    degeneracies = (
        np.ones(len(energy)) if level_degeneracies is None else np.asarray(level_degeneracies, float)
    )
    if (
        degeneracies.shape != energy.shape
        or not np.all(np.isfinite(degeneracies))
        or np.any(degeneracies <= 0)
    ):
        raise ValueError("a finite positive degeneracy is required for each photon endpoint")
    if block.kind == "levels" and not np.allclose(
        np.log(degeneracies), block.log_counts, rtol=0, atol=1e-10
    ):
        raise ValueError("resolved state counts and level degeneracies must match exactly once")
    fractions = np.exp(np.log(degeneracies) - block.log_counts[endpoint])
    if np.any(np.bincount(endpoint, weights=fractions, minlength=block.size) > 1 + 1e-10):
        raise ValueError("radiative level weights exceed the corresponding grain state counts")
    a, b = pair.T
    high = np.where(energy[a] >= energy[b], a, b)
    low = np.where(high == a, b, a)
    gaps = energy[high] - energy[low]
    if np.any((gaps == 0) & (rates > 0)):
        raise ValueError("zero-gap spontaneous transitions must have zero rate")
    down, up = _einstein_rates(
        gaps, rates, degeneracies[high], degeneracies[low],
        radiation_temperature_K, photon_occupations, dilution,
    )
    down *= fractions[high]
    up *= fractions[low]
    high, low = endpoint[high], endpoint[low]
    transfer = high != low
    if np.any(transfer):
        builder.add_directed_transitions(well, well, high[transfer], low[transfer], down[transfer])
        builder.add_directed_transitions(well, well, low[transfer], high[transfer], up[transfer])
    return _radiative_coupling(builder, gaps, high + offset, low + offset, down, up, provenance)


def _einstein_rates(gaps, rates, upper_weights, lower_weights,
                    radiation_temperature_K, photon_occupations, dilution):
    if (not np.isfinite(radiation_temperature_K) or radiation_temperature_K < 0
            or not np.isfinite(dilution) or not 0 <= dilution <= 1):
        raise ValueError("nonnegative photon temperature and dilution in [0,1] required")
    occupation = np.zeros(len(gaps))
    if photon_occupations is not None:
        if radiation_temperature_K:
            raise ValueError("choose a thermal or explicit photon occupation field")
        if np.iscomplexobj(photon_occupations):
            raise ValueError("photon occupations must be real")
        occupation = np.asarray(photon_occupations, float)
        if (
            occupation.shape != rates.shape
            or not np.all(np.isfinite(occupation))
            or np.any(occupation < 0)
        ):
            raise ValueError("finite nonnegative photon occupation per transition required")
        occupation = occupation * dilution
    elif radiation_temperature_K and dilution:
        active = gaps > 0
        x = HC_OVER_KB_CM_K * gaps[active] / radiation_temperature_K
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            occupation[active] = dilution * np.exp(-x) / (-np.expm1(-x))
    with np.errstate(over="raise", invalid="raise"):
        down = rates * (1 + occupation)
        up = np.zeros_like(rates)
        active = (rates > 0) & (occupation > 0)
        up[active] = np.exp(
            np.log(rates[active])
            + np.log(occupation[active])
            + np.log(upper_weights[active])
            - np.log(lower_weights[active])
        )
    return down, up


def _radiative_coupling(builder, gaps, high, low, down, up, provenance):
    shape = (len(gaps), builder.size)
    row = np.arange(len(gaps))
    emission = coo_matrix((down, (row, high)), shape=shape).tocsc()
    absorption = coo_matrix((up, (row, low)), shape=shape).tocsc()
    return RadiativeCoupling(gaps, emission, absorption, down, up, dict(provenance or {}))


def add_vibronic_radiation(builder, upper_well, lower_well, vibronic_result,
                           upper_levels, lower_levels, *, radiation_temperature_K=0.,
                           photon_occupations=None, dilution=1.):
    """Consume native spontaneous rates on assigned electronic and vibrational levels.

    Harmonic assignments list the quanta at each kinetic level. Common-VCI
    assignments give kinetic level indices in the native state order.
    """
    upper, upper_offset = builder._block(upper_well)
    lower, lower_offset = builder._block(lower_well)
    if upper.kind != "levels" or lower.kind != "levels":
        raise ValueError("the native vibronic adapter requires resolved kinetic levels")
    schema = vibronic_result.get("schema")
    if schema == "matrix.trinity.harmonic_radiative_rate.v1":
        if len(upper_levels) != upper.size or len(lower_levels) != lower.size:
            raise ValueError("one harmonic assignment is required per kinetic level")
        upper_map = {tuple(q): i for i, q in enumerate(upper_levels)}
        lower_map = {tuple(q): i for i, q in enumerate(lower_levels)}
        if len(upper_map) != upper.size or len(lower_map) != lower.size:
            raise ValueError("harmonic assignments must be unique within each manifold")
        try:
            lines = vibronic_result["lines"]
            high = np.array([upper_map[tuple(line["initial_quanta"])] for line in lines], int)
            low = np.array([lower_map[tuple(line["final_quanta"])] for line in lines], int)
            rates = np.array([line["einstein_A_s1"] for line in lines], float)
            photons = np.array([line["wavenumber_cm"] for line in lines], float)
        except KeyError as exc:
            raise ValueError("each line requires assigned endpoints and an unweighted Einstein A") from exc
    elif schema == "matrix.trinity.common_vci_radiative_rate.v1":
        a = np.asarray(vibronic_result.get("einstein_A_s1"))
        grid = np.asarray(vibronic_result["lines"]["wavenumbers_cm"], float)
        i, j = np.asarray(upper_levels), np.asarray(lower_levels)
        if (a.ndim != 2 or a.shape != grid.shape or a.shape != (len(j), len(i))
                or i.ndim != 1 or j.ndim != 1 or i.dtype.kind not in "iu"
                or j.dtype.kind not in "iu" or np.any(i < 0) or np.any(i >= upper.size)
                or np.any(j < 0) or np.any(j >= lower.size)
                or len(set(i)) != len(i) or len(set(j)) != len(j)):
            raise ValueError("common VCI requires unweighted line rates and unique kinetic level indices")
        lower_index, upper_index = np.where(grid > 0)
        high, low = i[upper_index], j[lower_index]
        rates = a[lower_index, upper_index]
        photons = grid[lower_index, upper_index]
    else:
        raise ValueError("vibronic input requires native state-resolved spontaneous rates")
    gaps = upper.energy_cm[high] - lower.energy_cm[low]
    if (not len(gaps) or np.any(gaps <= 0) or np.iscomplexobj(rates)
            or not np.all(np.isfinite(rates)) or np.any(rates < 0)
            or not np.allclose(gaps, photons, atol=1e-5, rtol=1e-10)):
        raise ValueError("vibronic energies and unweighted rates must match the kinetic endpoints")
    if len(set(zip(high, low))) != len(gaps):
        raise ValueError("vibronic line endpoints must be unique within a radiation entry")
    down, up = _einstein_rates(
        gaps, rates, np.exp(upper.log_counts[high]), np.exp(lower.log_counts[low]),
        radiation_temperature_K, photon_occupations, dilution,
    )
    builder.add_directed_transitions(upper_well, lower_well, high, low, down)
    builder.add_directed_transitions(lower_well, upper_well, low, high, up)
    provenance = dict(schema=schema, source=vibronic_result.get("provenance"))
    return _radiative_coupling(builder, gaps, high + upper_offset, low + lower_offset,
                               down, up, provenance)


def add_gvpt2_radiation(builder, well, reference, *, energy_offset_cm=0.0, **photon_field):
    """Consume the existing TRINITY GVPT2RateReference without new dipoles."""
    block, _ = builder._block(well)
    if np.asarray(reference.energies_cm).shape != (block.size,) or not np.allclose(
        reference.energies_cm + energy_offset_cm, block.energy_cm, rtol=0, atol=1e-8
    ):
        raise ValueError("GVPT2 endpoints must match the resolved kinetic state inventory")
    if np.any(np.asarray(reference.rates_s_inverse)[~np.asarray(reference.allowed)] != 0):
        raise ValueError("symmetry-forbidden GVPT2 rates must vanish")
    return add_radiative_transitions(
        builder,
        well,
        reference.pairs,
        reference.rates_s_inverse,
        provenance=dict(
            coordinate_id=reference.coordinate_id,
            reference=reference.provenance,
            upstream_owner="matrix_trinity.gvpt2_rates",
        ),
        **photon_field,
    )


def add_association_reservoir(
    builder, well, crp, *, reactant_log_partition_per_cm3, concentrations_cm3, return_channel
):
    """Fixed/pseudo-first-order reagent concentrations with the same reverse CRP.

    The returned source is passed to evolve/stationary. It is not folded into
    a population-dependent matrix. Finite reagent depletion requires an outer
    nonlinear concentration system; concentrations are fixed in this adapter.
    """
    concentrations = np.asarray(concentrations_cm3, float)
    if (
        concentrations.shape != (2,)
        or not np.all(np.isfinite(concentrations))
        or np.any(concentrations < 0)
        or not return_channel
    ):
        raise ValueError(
            "two finite nonnegative reservoir concentrations and a return name required"
        )
    block, offset = builder._block(well)
    rate, incoming, reverse = association_from_shared_crp(
        block,
        crp,
        builder.temperature_K,
        reactant_log_partition_per_cm3=reactant_log_partition_per_cm3,
    )
    builder.add_sink(well, return_channel, reverse)
    with np.errstate(over="raise", invalid="raise"):
        source = np.zeros(builder.size)
        source[offset : offset + block.size] = rate * concentrations.prod() * incoming
    return ReservoirExchange(source, float(rate), return_channel, tuple(concentrations.tolist()))
