"""Bimolecular energy and angular momentum transfer from MIFUNE trajectories."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import physical_constants
from scipy.special import expit, logsumexp
from scipy.spatial.transform import Rotation

from .master_equation.collisions import tabulated_joint_bath_operator
from .master_equation.states import StateMeasure
from .rates import hard_sphere_collision_rate


_BOHR_ANGSTROM = physical_constants["Bohr radius"][0] * 1e10
_CM_PER_HARTREE = physical_constants["hartree-inverse meter relationship"][0] / 100


@dataclass(frozen=True)
class CollisionEstimate:
    """Rates per bath molecule and raw transition counts for statistical checks."""

    table: dict
    counts: dict
    coefficients_cm3_molecule_s: dict
    maximum_energy_drift_hartree: float
    maximum_angular_momentum_drift_hbar: float
    samples: "CollisionSamples | None" = None


@dataclass(frozen=True)
class CollisionSamples:
    """Fixed E,J preparations and the relative kinetic energy of each encounter."""

    state_measure: StateMeasure
    temperature_K: float
    impact_limit_angstrom: float
    separation_angstrom: float
    timestep_fs: float
    masses_amu: tuple
    events: tuple


def reversible_collision_table(states, temperature_K, counts, encounter_rate_cm3_molecule_s):
    """Pool the two directions of each observed transition using thermal balance.

    Counts include unchanged grains. For each unordered pair, divide the
    combined count by the combined exposure, expressing the lower-grain
    exposure in units of upper-grain exposure with the thermal weight ratio.
    This is a pairwise Poisson estimate. A row probability above one signals
    an inconsistent estimate and is rejected by the BANE-N operator.
    """
    if not np.isfinite(encounter_rate_cm3_molecule_s) or encounter_rate_cm3_molecule_s <= 0:
        raise ValueError("a positive encounter coefficient is required")
    for count in counts.values():
        if not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError("positive integer trajectory counts required")
    return _pool_collision_counts(states, temperature_K, counts, encounter_rate_cm3_molecule_s)


def _pool_collision_counts(states, temperature_K, counts, encounter_rate_cm3_molecule_s):
    totals = np.zeros(states.size)
    pairs = set()
    for (source, target), count in counts.items():
        if (not isinstance(source, (int, np.integer)) or not isinstance(target, (int, np.integer))
                or not 0 <= source < states.size or not 0 <= target < states.size
                or not np.isfinite(count) or count <= 0):
            raise ValueError("positive transition counts on the declared state grid required")
        totals[source] += count
        if source != target:
            pairs.add(tuple(sorted((source, target), key=lambda i: (states.energy_cm[i], i))))
    if np.any(totals == 0):
        raise ValueError("trajectory sampling is required for every source grain")

    log_weights = states.thermal_log_weights(temperature_K)
    log_totals = np.log(totals)
    lower, upper, probabilities = [], [], []
    for i, j in sorted(pairs):
        log_exposure = np.logaddexp(log_totals[j], log_totals[i] + log_weights[j] - log_weights[i])
        probability = np.exp(np.log(counts.get((j, i), 0) + counts.get((i, j), 0)) - log_exposure)
        lower.append(i)
        upper.append(j)
        probabilities.append(float(probability))
    table = dict(temperature_K=float(temperature_K), lower_indices=lower, upper_indices=upper,
                 downward_probabilities=probabilities,
                 encounter_rate_cm3_molecule_s=float(encounter_rate_cm3_molecule_s))
    bath = tabulated_joint_bath_operator(
        states, temperature_K, frequency_s1=encounter_rate_cm3_molecule_s,
        lower_indices=lower, upper_indices=upper, downward_probabilities=probabilities,
    )
    edges = bath.connectivity.tocoo()
    coefficients = {(int(j), int(i)): float(rate) for i, j, rate in zip(edges.row, edges.col, edges.data)}
    return table, coefficients


def reweight_collision_trajectories(
    states, temperature_K, samples, *, minimum_effective_samples,
    temperature_independent_bath_preparation=False, max_normalization_error=.20,
):
    """Reuse collision velocities from a mixture of sampled temperatures.

    The internal preparation of each source grain and bath must be invariant
    across the supplied temperatures. For a Maxwell incident flux the
    relative collision energy has a gamma distribution with shape two.
    """
    from matrix_mifune.cartesian import KB_HARTREE_PER_KELVIN

    samples = tuple(samples)
    if (not temperature_independent_bath_preparation or not samples
            or not np.isfinite(temperature_K) or temperature_K <= 0
            or not np.isfinite(max_normalization_error) or not 0 < max_normalization_error < 1
            or not np.isfinite(minimum_effective_samples) or minimum_effective_samples < 1):
        raise ValueError("temperature-invariant internal preparations and a finite sample floor required")
    reference = samples[0]
    def same_grains(other):
        return ((states.well, states.reference, states.sectors, states.kind) ==
                (other.well, other.reference, other.sectors, other.kind)
                and all(np.array_equal(getattr(states, key), getattr(other, key))
                        for key in ("energy_cm", "width_cm", "log_counts", "j")))

    if any(not same_grains(s.state_measure) or
           (s.impact_limit_angstrom, s.separation_angstrom, s.timestep_fs, s.masses_amu) !=
           (reference.impact_limit_angstrom, reference.separation_angstrom,
            reference.timestep_fs, reference.masses_amu)
           or not np.isfinite(s.temperature_K) or s.temperature_K <= 0
           for s in samples):
        raise ValueError("reweighting requires identical grains, masses, and propagation controls")
    observations = np.asarray([(*event, k) for k, s in enumerate(samples) for event in s.events])
    if observations.ndim != 2 or observations.shape[1] != 4 or not np.all(np.isfinite(observations)):
        raise ValueError("relative collision energy and both endpoints required for each encounter")
    indices = observations[:, [0, 1, 3]]
    if (np.any(indices != np.floor(indices)) or np.any(indices < 0)
            or np.any(indices[:, :2] >= states.size) or np.any(observations[:, 2] < 0)):
        raise ValueError("invalid recorded collision sample")
    source, target, proposal = indices.astype(int).T
    energy = observations[:, 2]
    kt = KB_HARTREE_PER_KELVIN * np.array([s.temperature_K for s in samples])
    target_kt = KB_HARTREE_PER_KELVIN * temperature_K
    order = np.argsort(source, kind="stable")
    limits = np.searchsorted(source[order], np.arange(states.size + 1))
    counts, effective, normalizations = {}, [], []
    for i in range(states.size):
        members = order[limits[i]:limits[i+1]]
        if not len(members):
            raise ValueError("collision samples required in every source grain")
        exposure = np.bincount(proposal[members], minlength=len(samples))
        used = exposure > 0
        # The common factor of energy in the incident densities cancels.
        mixture = logsumexp(
            np.log(exposure[used] / len(members)) - 2*np.log(kt[used])
            - energy[members, None]/kt[used], axis=1,
        )
        log_weight = -2*np.log(target_kt) - energy[members]/target_kt - mixture
        normalization = logsumexp(log_weight)
        weight = np.exp(log_weight - normalization)
        ess = float(1 / (weight @ weight))
        if ess + 1e-10 < minimum_effective_samples:
            raise ValueError(f"insufficient effective collision samples in grain {i}: {ess:.3g}")
        ratio = float(np.exp(normalization - np.log(len(members))))
        if abs(ratio - 1) > max_normalization_error:
            raise ValueError(f"incident collision ensemble does not cover target temperature in grain {i}")
        effective.append(ess)
        normalizations.append(ratio)
        destinations, inverse = np.unique(target[members], return_inverse=True)
        for j, value in zip(destinations, np.bincount(inverse, weights=weight), strict=True):
            if value > 0:
                counts[i, j] = ess * value
    ma, mb = map(sum, reference.masses_amu)
    encounter = hard_sphere_collision_rate(
        ma, mb, reference.impact_limit_angstrom/2, reference.impact_limit_angstrom/2,
        temperature_K, convention="standard",
    ).rate_cm3_molecule_s
    table, coefficients = _pool_collision_counts(states, temperature_K, counts, encounter)
    table["effective_trajectories_per_grain"] = effective
    table["mean_importance_weight_per_grain"] = normalizations
    return table, coefficients


def allocate_collision_trajectories(states, temperature_K, pilot_counts, population,
                                    sink_probability, *, budget, minimum_per_grain):
    """Allocate a finite confirmation budget for a selected kinetic observable."""
    _check_budget(states, budget, minimum_per_grain)
    population = np.asarray(population, float)
    probability = np.asarray(sink_probability, float)
    if (population.shape != (states.size,) or probability.shape != population.shape
            or not np.all(np.isfinite(population)) or not np.all(np.isfinite(probability))
            or np.any(population < 0) or np.any((probability < 0) | (probability > 1))):
        raise ValueError("valid residence and sink probability per collision grain required")
    totals = np.zeros(states.size, dtype=int)
    for (i, j), n in pilot_counts.items():
        if (not all(isinstance(v, (int, np.integer)) for v in (i, j, n))
                or not (0 <= i < states.size and 0 <= j < states.size and n > 0)):
            raise ValueError("positive pilot counts with valid source and target indices required")
        totals[i] += n
    if np.any(totals == 0):
        raise ValueError("pilot counts required in every grain")
    thermal = states.thermal_log_weights(temperature_K)
    log_totals = np.log(totals)
    mean = np.zeros(states.size)
    square = np.zeros(states.size)
    for (i, j), n in pilot_counts.items():
        if i == j:
            continue
        # Sensitivity of the jointly estimated forward and reverse transition.
        log_ratio = log_totals[i] - log_totals[j] - thermal[i] + thermal[j]
        influence = (probability[j] - probability[i]) * (
            population[i] * expit(log_ratio)
            - population[j] * (totals[i] / totals[j]) * expit(-log_ratio)
        )
        weight = n / totals[i]
        mean[i] += weight * influence
        square[i] += weight * influence**2
    deviation = np.sqrt(np.maximum(0., square - mean**2))
    weights = deviation / deviation.sum() if np.any(deviation) else np.full(states.size, 1/states.size)
    quota = (budget - states.size * minimum_per_grain) * weights
    counts = np.floor(quota).astype(int) + minimum_per_grain
    order = np.argsort(-(quota - np.floor(quota)), kind="stable")
    counts[order[:budget - int(counts.sum())]] += 1
    return counts


def _check_budget(states, budget, minimum_per_grain):
    if (type(budget) is not int or type(minimum_per_grain) is not int
            or minimum_per_grain < 1 or budget < states.size * minimum_per_grain):
        raise ValueError("collision budget must cover the minimum in every grain")


def sample_adaptive_collision_trajectories(
    states, temperature_K, evaluator, isolated_evaluators, fragment_masses_amu,
    sample_well, sample_bath, *, pilot_per_grain, budget, minimum_per_grain,
    population, sink_probability, seed=0, **controls,
):
    """Use the pilot for allocation and independent trajectories for final rates."""
    if type(pilot_per_grain) is not int or pilot_per_grain < 2:
        raise ValueError("at least two pilot trajectories per grain required")
    _check_budget(states, budget, minimum_per_grain)
    pilot_seed, final_seed = np.random.SeedSequence(seed).spawn(2)
    args = (states, temperature_K, evaluator, isolated_evaluators, fragment_masses_amu,
            sample_well, sample_bath)
    pilot = sample_collision_trajectories(*args, trajectories_per_grain=pilot_per_grain,
                                         seed=pilot_seed, _counts_only=True, **controls)
    allocation = allocate_collision_trajectories(
        states, temperature_K, pilot.counts, population, sink_probability,
        budget=budget, minimum_per_grain=minimum_per_grain,
    )
    result = sample_collision_trajectories(*args, trajectories_per_grain=allocation,
                                          seed=final_seed, **controls)
    return replace(result, table={
        **result.table,
        "sampling": {"pilot_per_grain": pilot_per_grain,
                     "production_per_grain": allocation.tolist()},
    })


def _internal_state(state, group, isolated_evaluator):
    masses = state.masses_electron[group]
    xyz = state.coordinates_bohr[group]
    velocities = state.velocities_bohr_per_atomic_time[group]
    center = np.average(xyz, axis=0, weights=masses)
    velocity = np.average(velocities, axis=0, weights=masses)
    relative_v = velocities - velocity
    momenta = masses[:, None] * relative_v
    internal_energy = (isolated_evaluator.energy_gradient(xyz).energy_hartree
                       + .5 * np.sum(momenta * relative_v))
    angular = np.linalg.norm(np.sum(np.cross(xyz - center, momenta), axis=0))
    return internal_energy, (np.sqrt(1 + 4 * angular**2) - 1) / 2


def sample_collision_trajectories(
    states, temperature_K, evaluator, isolated_evaluators, fragment_masses_amu,
    sample_well, sample_bath, *, well_energy_offset_cm, impact_limit_angstrom,
    separation_angstrom, trajectories_per_grain, time_step_fs, max_steps,
    energy_tolerance_hartree, interaction_tolerance_hartree,
    angular_momentum_tolerance_hbar=1e-6, j_width=1., seed=0,
    record_relative_energies=False, _counts_only=False,
):
    """Launch and bin nonreactive binary collisions using Cartesian MIFUNE NVE.

    The samplers return coordinates and velocities in atomic units, conditioned
    on the well grain (sample_well(index, rng)) and on the bath temperature
    (sample_bath(temperature_K, rng)). Isolated evaluators use the same energy
    zero as the complex evaluator, with the well origin added separately for
    binning. J bins are centered on the supplied labels, in units of hbar.

    Use the returned table in BANE-N as a joint_transfer entry with
    energy_model="tabulated_joint_ej" and collision_model="trajectory". The
    encounter coefficient uses the entire sampled impact disk, including
    unchanged grains. Convergence with its radius, launch separation, time
    step and sample count must be checked for the molecular potential.
    """
    from matrix_mifune.cartesian import (
        AMU_TO_ELECTRON_MASS, KB_HARTREE_PER_KELVIN, CartesianState, VelocityVerlet,
    )

    if type(trajectories_per_grain) is int:
        trajectories_per_grain = np.full(states.size, trajectories_per_grain)
    counts_per_grain = np.asarray(trajectories_per_grain)
    positive = (temperature_K, impact_limit_angstrom, separation_angstrom, time_step_fs,
                energy_tolerance_hartree, interaction_tolerance_hartree,
                angular_momentum_tolerance_hbar, j_width)
    if (states.j is None or states.kind != "grains"
            or not all(np.isfinite(v) and v > 0 for v in positive)
            or not np.isfinite(well_energy_offset_cm)
            or separation_angstrom <= impact_limit_angstrom
            or counts_per_grain.shape != (states.size,) or counts_per_grain.dtype.kind not in "iu"
            or np.any(counts_per_grain < 1)
            or type(max_steps) is not int or max_steps < 1):
        raise ValueError("J-resolved grains, positive collision controls and separation beyond impact limit required")
    ma, mb = (np.asarray(values, dtype=float) * AMU_TO_ELECTRON_MASS
              for values in fragment_masses_amu)
    if any(m.ndim != 1 or not m.size or np.any(~np.isfinite(m)) or np.any(m <= 0) for m in (ma, mb)):
        raise ValueError("positive masses for each of the two fragments required")
    iso_a, iso_b = isolated_evaluators
    groups = slice(0, len(ma)), slice(len(ma), None)
    masses = np.concatenate((ma, mb))
    mobile = np.ones(len(masses), dtype=bool)
    mass_a, mass_b = ma.sum(), mb.sum()
    reduced_mass = mass_a * mass_b / (mass_a + mass_b)
    radius = separation_angstrom / _BOHR_ANGSTROM
    b_max = impact_limit_angstrom / _BOHR_ANGSTROM
    kt = KB_HARTREE_PER_KELVIN * temperature_K
    rng = np.random.default_rng(seed)
    integrator = VelocityVerlet.from_femtoseconds(time_step_fs)
    labels = np.unique(states.j)
    if np.any(np.diff(labels) < j_width):
        raise ValueError("angular grain intervals overlap")
    grids = {}
    for label in labels:
        indices = np.flatnonzero(states.j == label)
        indices = indices[np.argsort(states.energy_cm[indices])]
        energy = states.energy_cm[indices]
        half_width = .5 * states.width_cm[indices]
        grids[label] = (indices, energy - half_width, energy + half_width)

    def grain(internal):
        energy = well_energy_offset_cm + internal[0] * _CM_PER_HARTREE
        angular = internal[1]
        j_index = np.searchsorted(labels - j_width / 2, angular, side="right") - 1
        if j_index < 0 or angular >= labels[j_index] + j_width / 2:
            return None
        indices, lower, upper = grids[labels[j_index]]
        i = np.searchsorted(lower, energy, side="right") - 1
        return int(indices[i]) if i >= 0 and energy < upper[i] else None

    def pose(point, mass):
        xyz, velocity = (np.asarray(values, dtype=float) for values in point)
        if xyz.shape != (len(mass), 3) or velocity.shape != xyz.shape:
            raise ValueError("a phase point needs one position and velocity per fragment atom")
        rotation = Rotation.random(random_state=rng)
        return (rotation.apply(xyz - np.average(xyz, axis=0, weights=mass)),
                rotation.apply(velocity - np.average(velocity, axis=0, weights=mass)))

    def verify_asymptote(state, internal_a):
        internal_b = _internal_state(state, groups[1], iso_b)[0]
        va, vb = (np.average(state.velocities_bohr_per_atomic_time[g], axis=0,
                             weights=masses[g]) for g in groups)
        internal_energy = internal_a[0] + internal_b
        relative_kinetic = .5 * reduced_mass * np.sum((vb - va)**2)
        total = state.energy_hartree + .5 * np.sum(masses[:, None] * state.velocities_bohr_per_atomic_time**2)
        if abs(total - internal_energy - relative_kinetic) > interaction_tolerance_hartree:
            raise ValueError("non-negligible interaction at the collision launch or exit")
        return total

    def total_angular_momentum(state):
        momenta = masses[:, None] * state.velocities_bohr_per_atomic_time
        return np.sum(np.cross(state.coordinates_bohr, momenta), axis=0)

    counts = Counter()
    events = []
    maximum_drift = 0.
    maximum_angular_drift = 0.
    for source in range(states.size):
        for _ in range(counts_per_grain[source]):
            xa, va = pose(sample_well(source, rng), ma)
            xb, vb = pose(sample_bath(temperature_K, rng), mb)
            b = b_max * np.sqrt(rng.random())
            phi = rng.uniform(0., 2 * np.pi)
            displacement = np.array([b * np.cos(phi), b * np.sin(phi), -np.sqrt(radius**2 - b**2)])
            # The collision flux weights the Maxwell speed density by v.
            relative_energy = kt * rng.gamma(2.)
            speed = np.sqrt(2 * relative_energy / reduced_mass)
            relative_velocity = np.array([0., 0., speed])
            fa, fb = mass_b / (mass_a + mass_b), mass_a / (mass_a + mass_b)
            xyz = np.concatenate((xa - fa * displacement, xb + fb * displacement))
            velocity = np.concatenate((va - fa * relative_velocity, vb + fb * relative_velocity))
            evaluation = evaluator.energy_gradient(xyz)
            state = CartesianState(xyz, velocity, masses, mobile, evaluation.energy_hartree,
                                   evaluation.gradient_hartree_per_bohr)
            initial = _internal_state(state, groups[0], iso_a)
            if grain(initial) != source:
                raise ValueError(f"initial well phase point is outside source grain {source}")
            total = verify_asymptote(state, initial)
            initial_angular = total_angular_momentum(state)
            previous_radius = radius
            for _ in range(max_steps):
                state, diagnostic = integrator.step(state, evaluator)
                drift = abs(diagnostic.total_energy_hartree - total)
                maximum_drift = max(maximum_drift, drift)
                if drift > energy_tolerance_hartree:
                    raise FloatingPointError(f"NVE energy tolerance exceeded for source grain {source}")
                ca, cb = (np.average(state.coordinates_bohr[g], axis=0, weights=masses[g]) for g in groups)
                distance = np.linalg.norm(cb - ca)
                if distance >= radius and distance > previous_radius:
                    break
                previous_radius = distance
            else:
                raise ValueError(f"unresolved encounter for source grain {source}")
            final = _internal_state(state, groups[0], iso_a)
            verify_asymptote(state, final)
            angular_drift = np.linalg.norm(total_angular_momentum(state) - initial_angular)
            maximum_angular_drift = max(maximum_angular_drift, angular_drift)
            if angular_drift > angular_momentum_tolerance_hbar:
                raise FloatingPointError(f"NVE angular momentum tolerance exceeded for source grain {source}")
            target = grain(final)
            if target is None:
                raise ValueError(f"collision from grain {source} leaves the declared state grid")
            counts[source, target] += 1
            if record_relative_energies:
                events.append((source, target, float(relative_energy)))

    encounter = hard_sphere_collision_rate(
        mass_a / AMU_TO_ELECTRON_MASS, mass_b / AMU_TO_ELECTRON_MASS,
        impact_limit_angstrom / 2, impact_limit_angstrom / 2, temperature_K,
        convention="standard",
    ).rate_cm3_molecule_s
    if _counts_only:
        table, coefficients = {}, {}
    else:
        table, coefficients = reversible_collision_table(states, temperature_K, counts, encounter)
    samples = None
    if record_relative_energies:
        masses_amu = tuple(tuple(float(m / AMU_TO_ELECTRON_MASS) for m in group)
                           for group in (ma, mb))
        samples = CollisionSamples(states, float(temperature_K), float(impact_limit_angstrom),
                                   float(separation_angstrom), float(time_step_fs), masses_amu,
                                   tuple(events))
    return CollisionEstimate(table, dict(counts), coefficients, float(maximum_drift),
                             float(maximum_angular_drift), samples)
