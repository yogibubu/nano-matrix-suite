"""Canonical flux-side recrossing with paired rigid-body trajectories."""
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import Boltzmann, atomic_mass, electron_mass, physical_constants
from scipy.special import softmax
from scipy.stats import qmc

from .vrc_tst import HARTREE_J, surface_signed_scores

_BOHR_A = physical_constants['Bohr radius'][0]*1.e10


@dataclass(frozen=True)
class CanonicalFluxLaunchSample:
    """Launch-sampling diagnostics; no propagated transmission is estimated."""
    temperature_kelvin: float
    pairs: int
    seed: int
    sampling_power: int
    launch_effective_sample_size: float
    distinct_launch_configurations: int


@dataclass(frozen=True)
class RecrossingEstimate:
    temperature_kelvin: float
    time_fs: tuple
    transmission: tuple
    standard_error: tuple
    plateau: float
    plateau_standard_error: float
    converged: bool
    maximum_energy_drift_hartree: float
    pairs: int
    seed: int
    channels: dict
    sampling_power: int
    plateau_window_fs: tuple[float, float]
    earlier_plateau: float
    plateau_change: float
    plateau_change_standard_error: float
    launch_effective_sample_size: float
    distinct_launch_configurations: int
    propagation: str
    fates: dict
    internal_launch: dict


def _topology(engine):
    from matrix_mifune.rigid import RigidBodyTopology

    fragments = engine.a, engine.b
    coordinates = [f.coordinates_angstrom/_BOHR_A for f in fragments]
    masses = tuple(f.masses_amu*(atomic_mass/electron_mass) for f in fragments)
    frames, moments = [], []
    for xyz, mass in zip(coordinates, masses):
        tensor = np.eye(3)*np.sum(mass[:, None]*xyz**2) - (xyz.T*mass)@xyz
        eigenvalues, frame = np.linalg.eigh(tensor)
        if np.linalg.det(frame) < 0:
            frame[:, 0] *= -1
        eigenvalues[eigenvalues <= 1.e-12*max(1., eigenvalues[-1])] = 0
        frames.append(frame)
        moments.append(eigenvalues)
    topology = RigidBodyTopology(tuple(x@f for x, f in zip(coordinates, frames)),
                                masses, np.array([m.sum() for m in masses]), np.array(moments))
    return topology, np.array(frames)


def recrossing_evaluator(potential, *, atom_order=None):
    """Bind a Cartesian interaction to MIFUNE and restore the launch atom order."""
    from matrix_mifune.cartesian import AnalyticEvaluation

    order = None if atom_order is None else np.asarray(atom_order, dtype=int)
    if order is not None and not np.array_equal(np.sort(order), np.arange(len(order))):
        raise ValueError('recrossing atom order must be a permutation')
    inverse = slice(None) if order is None else np.argsort(order)
    forward = slice(None) if order is None else order

    class Evaluator:
        def energy_gradient(self, xyz):
            angstrom = xyz[inverse]*_BOHR_A
            energy, gradient = potential.cartesian_energy_gradient(angstrom)
            return AnalyticEvaluation(energy, np.asarray(gradient).reshape(xyz.shape)[forward])
    return Evaluator()


def update_persistent_fate(history, intermediate, candidate, persistence):
    """Update the existing first-persistent-outcome record, suitable for restart."""
    if not isinstance(persistence, int) or persistence < 1:
        raise ValueError('positive integer fate persistence required')
    if history is None:
        history = dict(visited=set(), terminal=None, previous_terminal=None, consecutive=0)
    if history['terminal'] is not None:
        return history
    if intermediate is not None:
        history['visited'].add(intermediate)
    history['consecutive'] = (history['consecutive']+1
        if candidate is not None and candidate == history['previous_terminal'] else 1)
    history['previous_terminal'] = candidate
    if candidate is not None and history['consecutive'] >= persistence:
        history['terminal'] = candidate
    return history


def canonical_recrossing(engine, facets, temperature_kelvin, evaluator, *, seed=0,
                         power=9, pairs=128, steps=200, time_step_fs=.25,
                         plateau_fraction=.25, plateau_tolerance=.05,
                         energy_tolerance_hartree=1.e-5, fate_classifier=None,
                         commitment_time_fs=10., propagation='rigid',
                         internal_hessians_hartree_bohr2=None, launch_callback=None, launch_only=False):
    """Estimate kappa(t) using flux-weighted positions and reversed momenta.

    The evaluator is the MIFUNE analytic energy/gradient interface in atomic
    units, on the same potential and energy zero as the positive flux.
    A fate classifier receives fragment-ordered Angstrom coordinates and
    returns an intermediate and terminal label, either of which can be None.
    Flexible propagation releases the constraints after the rigid launch.
    Optional isolated-fragment Hessians add a classical harmonic internal
    positional ensemble and a mass-metric-conditioned Cartesian momentum.
    An optional launch callback receives (pair_index, sign, initial_state)
    before propagation, exposing the same flux-conditioned launch ensemble.
    With launch_only=True, rigid launches are returned through this callback
    without propagation; the result contains sampling diagnostics only.
    """
    from matrix_mifune.rigid import (RigidBodyState, RigidBodyVelocityVerlet,
        quaternion_from_rotation_matrix, quaternion_rotation_matrix)

    facets = tuple(facets)
    if propagation not in ('rigid', 'flexible'):
        raise ValueError('propagation must be rigid or flexible')
    if launch_callback is not None and not callable(launch_callback):
        raise ValueError('launch callback must be callable')
    if launch_only and (launch_callback is None or propagation != 'rigid' or internal_hessians_hartree_bohr2 is not None):
        raise ValueError('launch-only sampling requires a callback and rigid reference fragments')
    thermal = None
    if internal_hessians_hartree_bohr2 is not None:
        if propagation != 'flexible':
            raise ValueError('thermal internal launch requires flexible propagation')
        from .vrc_thermal import ThermalInternalLaunch
        thermal = ThermalInternalLaunch(engine.a, engine.b, internal_hessians_hartree_bohr2)
    if fate_classifier is not None and (not callable(fate_classifier)
            or not np.isfinite(commitment_time_fs) or commitment_time_fs <= 0.):
        raise ValueError('callable fate classifier and positive persistence time required')
    if engine.relaxation is not None:
        raise ValueError('rigid recrossing requires rigid dividing-surface quadrature')
    if (not np.isfinite(temperature_kelvin) or temperature_kelvin <= 0
            or type(seed) is not int or seed < 0 or type(power) is not int or not 1 <= power <= 20
            or type(pairs) is not int or pairs < 2 or type(steps) is not int or steps < 4
            or not np.isfinite(time_step_fs) or time_step_fs <= 0
            or not 0 < plateau_fraction <= .5 or not 0 < plateau_tolerance < 1
            or not np.isfinite(energy_tolerance_hartree) or energy_tolerance_hartree <= 0
            or not facets):
        raise ValueError('positive temperature, bounded sampling and explicit tolerances required')
    sampling, momentum = np.random.SeedSequence(seed).spawn(2)
    sample_seed = int(sampling.generate_state(1)[0])
    rng = np.random.default_rng(momentum)
    kt = Boltzmann*temperature_kelvin/HARTREE_J
    u = qmc.Sobol(5, scramble=True, seed=sample_seed).random_base2(power)
    rows, log_weights, sampled_energies = [], [], []
    for index, facet in enumerate(facets):
        energy, metric, exposed = engine._samples(facets, sample_seed, index, power)
        sampled_energies.append(energy)
        log_weights.append(np.where(exposed,
            -energy/kt + .5*np.log(metric) + 2*np.log(facet.radius_angstrom), -np.inf))
    weights = np.concatenate(log_weights)
    if not np.any(np.isfinite(weights)):
        raise ValueError('no exposed positive flux for recrossing')
    probabilities = softmax(weights)
    chosen = rng.choice(len(weights), size=pairs, p=probabilities)
    for index in range(len(facets)):
        selection = np.flatnonzero(chosen//len(u) == index)
        if len(selection):
            geometry = engine.surface_geometry(facets, index, u[chosen[selection] % len(u)], kinematics=True)
            centers, rotations, _, _, _, normals, torque_a, torque_b = geometry
            energies = sampled_energies[index][chosen[selection] % len(u)]
            rows.extend(zip(centers, rotations, normals, torque_a, torque_b, energies))
    topology, frames = _topology(engine)
    ma, mb = topology.body_masses_electron
    mu = ma*mb/(ma+mb)
    inertia = topology.body_inertia_electron_bohr2
    sqrt_inertia = np.sqrt(inertia)
    inv_sqrt_inertia = np.divide(1., sqrt_inertia, out=np.zeros_like(inertia), where=inertia>0.)
    integrator = RigidBodyVelocityVerlet.from_femtoseconds(time_step_fs)
    flexible = propagation == 'flexible'
    if flexible:
        from matrix_mifune.cartesian import CartesianState, VelocityVerlet
        integrator = VelocityVerlet.from_femtoseconds(time_step_fs)
    partition = engine.domain_partition
    names = () if partition is None else partition.channels
    channel_index = {name: i+1 for i, name in enumerate(names)}
    trace = np.zeros((len(names)+1, steps), dtype=np.int8)
    sums = np.zeros(trace.shape)
    squares = np.zeros_like(sums)
    tail_sums = np.zeros(len(sums))
    tail_squares = np.zeros_like(tail_sums)
    change_sums = np.zeros_like(tail_sums)
    change_squares = np.zeros_like(tail_sums)
    count = max(2, int(np.ceil(steps*plateau_fraction)))
    middle = steps//2
    earlier = slice(max(0, middle-count), middle)
    maximum_drift = 0.
    combine = np.min if engine.surface_region == 'union' else np.max
    fate_counts = {sign: Counter() for sign in (1, -1)}
    persistence = int(np.ceil(commitment_time_fs/time_step_fs)) if fate_classifier is not None else 0
    n_a = len(engine.a.masses_amu)
    sampled_internal_energies = []
    from .vrc_thermal import aligned_fragment_pose

    def relative_pose(state):
        if not flexible:
            a, b = (quaternion_rotation_matrix(q)@f.T for q, f in zip(state.quaternions, frames))
            return a.T@(state.centers_bohr[1]-state.centers_bohr[0])*_BOHR_A, a.T@b
        xa, xb = np.split(state.coordinates_bohr*_BOHR_A, [n_a])
        ca, a = aligned_fragment_pose(xa, engine.a)
        cb, b = aligned_fragment_pose(xb, engine.b)
        return a.T@(cb-ca), a.T@b

    for pair_index, (center, rotation, normal, torque_a, torque_b, sampled_energy) in enumerate(rows):
        trace.fill(0)
        axes = np.stack((frames[0], rotation@frames[1]))
        torque = np.stack((torque_a, torque_b))/_BOHR_A
        direction = np.r_[normal/np.sqrt(mu),
            (np.einsum('nij,ni->nj', axes, torque)*inv_sqrt_inertia).ravel()]
        direction /= np.linalg.norm(direction)
        gaussian = rng.normal(size=9)
        rayleigh = np.sqrt(2*rng.exponential())
        y = (gaussian - (gaussian@direction + rayleigh)*direction)*np.sqrt(kt)
        relative_velocity = y[:3]/np.sqrt(mu)
        velocity = np.array([-mb, ma])[:, None]*relative_velocity/(ma+mb)
        body_momenta = y[3:].reshape(2, 3)*sqrt_inertia
        angular = np.einsum('nij,nj->ni', axes, body_momenta)
        initial = RigidBodyState(topology, np.stack((np.zeros(3), center/_BOHR_A)),
            np.array([quaternion_from_rotation_matrix(frame) for frame in axes]),
            velocity, angular, np.ones(2, dtype=bool))
        evaluation = evaluator.energy_gradient(initial.atomic_coordinates_bohr())
        initial = replace(initial, energy_hartree=evaluation.energy_hartree,
                          atomic_gradient_hartree_per_bohr=evaluation.gradient_hartree_per_bohr)
        if not np.isclose(evaluation.energy_hartree, sampled_energy, rtol=0., atol=1.e-8):
            raise ValueError('trajectory and surface evaluators disagree at the launch configuration')
        total = evaluation.energy_hartree + .5*(mu*np.dot(relative_velocity, relative_velocity)
                    + np.sum((body_momenta*inv_sqrt_inertia)**2))
        if thermal is not None:
            thermal_xyz, thermal_velocity, internal_energy = thermal.sample(
                center, rotation, normal, torque_a, torque_b, kt, rng)
            thermal_evaluation = evaluator.energy_gradient(thermal_xyz)
            total = thermal_evaluation.energy_hartree + .5*np.sum(thermal.mass[:, None]*thermal_velocity**2)
            sampled_internal_energies.append(internal_energy)
        for sign in (1, -1):
            state = initial if sign == 1 else replace(initial,
                linear_velocities_bohr_per_atomic_time=-velocity, angular_momenta_atomic=-angular)
            if thermal is not None:
                state = CartesianState(thermal_xyz, sign*thermal_velocity, thermal.mass,
                    np.ones(len(thermal_xyz), dtype=bool), energy_hartree=thermal_evaluation.energy_hartree,
                    gradient_hartree_per_bohr=thermal_evaluation.gradient_hartree_per_bohr)
            elif flexible:
                xyz = initial.atomic_coordinates_bohr()
                parts = np.split(xyz-initial.centers_bohr[np.repeat(np.arange(2), (n_a, len(xyz)-n_a))], [n_a])
                omega = np.einsum('nij,nj->ni', axes, body_momenta*inv_sqrt_inertia**2)
                velocities = np.concatenate([v+np.cross(w, x) for v, w, x in zip(velocity, omega, parts)])
                state = CartesianState(xyz, sign*velocities, np.concatenate(topology.body_atom_masses_electron),
                    np.ones(len(xyz), dtype=bool), energy_hartree=evaluation.energy_hartree,
                    gradient_hartree_per_bohr=evaluation.gradient_hartree_per_bohr)
            if launch_callback is not None:
                launch_callback(pair_index, sign, state)
            if launch_only:
                continue
            fate = dict(visited=set(), terminal=None, previous_terminal=None, consecutive=0)
            for step in range(steps):
                state, diagnostic = integrator.step(state, evaluator)
                maximum_drift = max(maximum_drift, abs(diagnostic.total_energy_hartree-total))
                displacement, rotation_ab = relative_pose(state)
                score = surface_signed_scores(facets, displacement[None], rotation_ab[None])
                if fate_classifier is not None and fate['terminal'] is None:
                    xyz = state.coordinates_bohr if flexible else state.atomic_coordinates_bohr()
                    intermediate, candidate = fate_classifier(xyz*_BOHR_A)
                    fate = update_persistent_fate(fate, intermediate, candidate, persistence)
                if combine(score) < 0.:
                    trace[0, step] += sign
                    if partition is not None:
                        owner = partition.minimum_scores(
                            score if engine.surface_region == 'union' else -score)[0]
                        trace[channel_index[partition.channel_ids[owner]], step] += sign
            if fate_classifier is not None:
                fate_counts[sign][(fate['terminal'] or 'unresolved', tuple(sorted(fate['visited'])))] += 1
        if launch_only:
            continue
        sums += trace
        squares += trace**2
        tail = trace[:, -count:].mean(axis=1)
        tail_sums += tail
        tail_squares += tail**2
        change = tail - trace[:, earlier].mean(axis=1)
        change_sums += change
        change_squares += change**2

    if launch_only:
        return CanonicalFluxLaunchSample(float(temperature_kelvin), pairs, seed, power,
            float(1./np.dot(probabilities, probabilities)), len(np.unique(chosen)))

    def statistics(first, second):
        average = first/pairs
        error = np.sqrt(np.maximum(second/pairs-average**2, 0.)/(pairs-1))
        return average, error

    means, errors = statistics(sums, squares)
    plateaus, plateau_errors = statistics(tail_sums, tail_squares)
    changes, change_errors = statistics(change_sums, change_squares)
    plateau, error = float(plateaus[0]), float(plateau_errors[0])
    stable = ((2*plateau_errors <= plateau_tolerance)
              & (np.ptp(means[:, -count:], axis=1) <= plateau_tolerance)
              & (np.abs(changes) + 2*change_errors <= plateau_tolerance))
    converged = bool(stable[0] and maximum_drift <= energy_tolerance_hartree and 0. <= plateau <= 1.)
    channels = {name: dict(transmission=tuple(means[i]), standard_error=tuple(errors[i]),
        plateau=float(plateaus[i]), plateau_standard_error=float(plateau_errors[i]),
        plateau_change=float(changes[i]), plateau_change_standard_error=float(change_errors[i]),
        converged=bool(converged and stable[i]))
        for name, i in channel_index.items()}
    times = time_step_fs*np.arange(1, steps+1)
    fates = {} if fate_classifier is None else {label: [
        dict(terminal=terminal, visited_intermediates=visited, count=number)
        for (terminal, visited), number in sorted(fate_counts[sign].items())]
        for label, sign in (('inward', 1), ('outward', -1))}
    internal = dict(model='rigid-reference') if thermal is None else dict(
        model='factorized-classical-harmonic', mode_counts=thermal.mode_counts,
        mean_harmonic_internal_potential_hartree=float(np.mean(sampled_internal_energies)),
        external_weights='rigid canonical positive flux', qualifies_absolute_flexible_rate=False)
    return RecrossingEstimate(float(temperature_kelvin), tuple(times),
        tuple(means[0]), tuple(errors[0]), plateau, error, converged, float(maximum_drift), pairs,
        seed, channels, power, (float(times[-count]), float(times[-1])),
        plateau-float(changes[0]), float(changes[0]), float(change_errors[0]),
        float(1./np.dot(probabilities, probabilities)), len(np.unique(chosen)), propagation, fates, internal)
