"""Exact low/high-pressure limits of a single-complex steady-source model."""

import numpy as np
from scipy.special import logsumexp
from .states import C_CM_S, HC_OVER_KB_CM_K


def pressure_limits(
    energy_cm, width_cm, capture_crp, product_crps, temperature_K, *, reactant_log_partition_per_cm3
):
    """Evaluate channel competition before/after complete internal equilibration.

    The complex DOS cancels from both limits. Intermediate pressures still
    require that DOS and a collision kernel. The energy domain must include
    accessible sub-asymptotic complex energies; it must not automatically be
    cut at separated-reagent zero. All J/statistical factors occur once in the
    supplied CRPs. A metastable complex at finite observation time requires
    time evolution rather than these eventual steady-state yields.
    """
    energy = np.asarray(energy_cm, float)
    width = np.asarray(width_cm, float)
    capture = np.asarray(capture_crp, float)
    names = tuple(product_crps)
    if not names:
        raise ValueError("at least one tight product channel required")
    products = np.stack([np.asarray(product_crps[name], float) for name in names])
    if (
        energy.ndim != 1
        or not energy.size
        or width.shape != energy.shape
        or capture.shape != energy.shape
        or products.shape != (len(names), len(energy))
        or np.any(width <= 0)
        or np.any(capture < 0)
        or np.any(products < 0)
        or not all(np.all(np.isfinite(v)) for v in (energy, width, capture, products))
        or not np.isfinite(temperature_K)
        or temperature_K <= 0
        or not np.isfinite(reactant_log_partition_per_cm3)
    ):
        raise ValueError("finite common-energy measures, nonnegative CRPs and positive T required")
    all_crp = np.vstack((capture, products))
    with np.errstate(divide="ignore"):
        logN = np.log(all_crp)
    log_total = logsumexp(logN, axis=0)
    log_measure = (
        np.log(C_CM_S)
        + np.log(width)
        - HC_OVER_KB_CM_K * energy / temperature_K
        - reactant_log_partition_per_cm3
    )
    integrals = logsumexp(logN + log_measure[None, :], axis=1)
    kcapture = float(np.exp(integrals[0]))
    active = np.isfinite(log_total)
    low = {}
    high = {}
    denominator = logsumexp(integrals)
    for i, name in enumerate(names, 1):
        low[name] = float(
            np.exp(
                logsumexp(
                    log_measure[active] + logN[0, active] + logN[i, active] - log_total[active]
                )
            )
        )
        high[name] = (
            float(kcapture * np.exp(integrals[i] - denominator))
            if np.isfinite(denominator)
            else 0.0
        )
    return dict(
        capture_rate_cm3_molecule_s=kcapture,
        low_pressure_rates_cm3_molecule_s=low,
        high_pressure_rates_cm3_molecule_s=high,
        model="single-complex eventual yields; common microscopic capture/reverse flux",
    )


def thermal_network_limit(chemical):
    """Exact infinite intrawell-equilibration limit for a supplied network.

    Each well is assumed to equilibrate over every supplied E,J state before
    chemistry. This limit requires fully communicating bath dynamics; a
    fixed-J bath needs a separate limit for each conserved J sector instead.
    The microscopic chemical generator and all named exits remain unchanged.
    """
    from scipy.sparse import csc_matrix
    from .network import ChemicalMasterEquation
    from .states import StateMeasure

    if not hasattr(chemical.generator, "tocsc"):
        raise ValueError("supply the sparse chemical generator before bath addition")
    blocks = chemical.blocks
    wells = len(blocks)
    embedding = np.zeros((chemical.size, wells))
    offset = 0
    log_partitions = []
    reduced_blocks = []
    for i, block in enumerate(blocks):
        logs = block.thermal_log_weights(chemical.temperature_K)
        normal = float(logsumexp(logs))
        embedding[offset : offset + block.size, i] = np.exp(logs - normal)
        offset += block.size
        log_partitions.append(normal)
        reduced_blocks.append(
            StateMeasure(
                block.well, [0.0], [1.0], [normal], block.reference, block.sectors, kind="levels"
            )
        )
    offsets = np.r_[0, np.cumsum([b.size for b in blocks])]
    action = chemical.generator @ embedding
    rates = np.stack([action[offsets[i] : offsets[i + 1]].sum(axis=0) for i in range(wells)])
    sinks = {name: row @ embedding for name, row in chemical.sink_rates.items()}
    result = ChemicalMasterEquation(
        tuple(reduced_blocks), csc_matrix(rates), sinks, chemical.temperature_K
    )
    return dict(
        equation=result,
        state_embedding=embedding,
        well_log_partitions=np.array(log_partitions),
        assumption="complete thermal equilibration within each well before chemistry",
    )


def multiwell_pressure_limits(chemical, source):
    """Zero-bath and infinite-thermalization steady yields from identical inputs.

    A source-reachable closed component has no finite residence time; the
    stationary owner rejects it rather than inventing a permanent sink.
    """
    from .dynamics import absorption_probabilities

    source = np.asarray(source, float)
    if (
        source.shape != (chemical.size,)
        or not np.all(np.isfinite(source))
        or np.any(source < 0)
        or source.sum() <= 0
    ):
        raise ValueError("finite nonzero microscopic source required")
    low = absorption_probabilities(chemical, source)
    high = thermal_network_limit(chemical)
    offsets = np.r_[0, np.cumsum([b.size for b in chemical.blocks])]
    well_source = np.array(
        [source[offsets[i] : offsets[i + 1]].sum() for i in range(len(chemical.blocks))]
    )
    upper = absorption_probabilities(high["equation"], well_source)
    return dict(
        zero_bath=low,
        complete_intrawell_thermalization=upper,
        high_pressure_assumption=high["assumption"],
    )
