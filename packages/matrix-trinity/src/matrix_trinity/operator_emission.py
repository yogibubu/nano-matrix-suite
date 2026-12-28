"""Emission kernels and renewal cascades from operator actions.

No final eigenvectors or transition inventory is constructed. The Hamiltonian
and effective dipoles must describe the same finite, qualified model. Spectral
quadrature convergence and redistribution within energy cells are distinct.
"""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.linalg import eigh_tridiagonal
from scipy.special import ndtr
from scipy.sparse.linalg import LinearOperator

from .quantum_dynamics import _operator, _positive_integer, EINSTEIN_PER_CM3_AU2


def _edges(values, name):
    values = np.asarray(values, float)
    if (values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values))
            or np.any(np.diff(values) <= 0)):
        raise ValueError(f'finite increasing {name} required')
    return values


def _measure(nodes, weights, source_energy, frequency_edges, destination_edges, sigma):
    gaps = source_energy-nodes
    # Ritz roundoff can put an elastic line infinitesimally below its source.
    # Keeping its cubic weight makes a dark terminal radiate forever. Resolve
    # zero at floating-point precision of the Hamiltonian energies, independently
    # of the instrumental resolution or a physical intensity cutoff.
    zero_resolution = 64*np.finfo(float).eps*max(
        1., abs(source_energy), float(np.max(abs(nodes), initial=0.)))
    selected = gaps > zero_resolution
    gaps, nodes, weights = gaps[selected], nodes[selected], weights[selected]
    rates = EINSTEIN_PER_CM3_AU2*gaps**3*weights
    energy_rates = gaps*rates
    # Einstein weights precede instrumental broadening; smoothing never
    # changes the physical total rate or energy loss.
    cdf = ndtr((frequency_edges[:, None]-gaps[None, :])/sigma)
    fractions = np.diff(cdf, axis=0)
    spectrum = fractions@rates
    energy_spectrum = fractions@energy_rates
    destinations = np.histogram(nodes, bins=destination_edges, weights=rates)[0]
    return np.r_[rates.sum(), energy_rates.sum(), spectrum, energy_spectrum, destinations]


def _lanczos_measure(operator, packet, evaluate, *, maximum_steps, minimum_steps,
                     check_every, relative_tolerance, absolute_tolerance, workspace_bytes,
                     reorthogonalization):
    size = len(packet); norm = float(np.linalg.norm(packet))
    initial = evaluate(np.zeros(1), np.zeros(1))
    if norm == 0:
        return initial, dict(steps=0, converged=True, invariant_subspace=True, change=0.)
    steps = min(maximum_steps, size)
    # Basis, two reorthogonalization panels, recurrence vectors and the small
    # tridiagonal eigenproblem. The cap raises rather than truncating physics.
    required = (3*size*steps*16 if reorthogonalization == 'full' else 0)+8*size*16+8*steps*steps*4
    if required > workspace_bytes:
        raise MemoryError('Lanczos emission workspace exceeds budget')
    basis = np.empty((size, steps), complex) if reorthogonalization == 'full' else None
    q = packet/norm; previous = np.zeros(size, complex)
    diagonal, off_diagonal = [], []
    last = None; stable = 0; change = None
    for k in range(steps):
        if basis is not None:
            basis[:, k] = q
        work = np.array(operator.matvec(q), dtype=complex, copy=True).reshape(size)
        if not np.all(np.isfinite(work)):
            raise ValueError('Nonfinite Hamiltonian action')
        value = np.vdot(q, work)
        if abs(value.imag) > 1e-10*max(1., np.linalg.norm(work)):
            raise ValueError('Hermitian Hamiltonian required')
        diagonal.append(float(value.real))
        work -= diagonal[-1]*q
        if k:
            work -= off_diagonal[-1]*previous
        # Full mode provides the strict small-model control. Local mode uses
        # the short recurrence with two-pass cleanup of the adjacent vectors;
        # its broadened spectral measure needs an independent full-mode check.
        for _ in range(2):
            if basis is not None:
                panel = basis[:, :k+1]
                work -= panel@(panel.conj().T@work)
            else:
                work -= q*np.vdot(q,work)
                if k:
                    work -= previous*np.vdot(previous,work)
        beta = float(np.linalg.norm(work))
        invariant = bool(beta <= 64*np.finfo(float).eps*max(1., abs(diagonal[-1]),
                                                          abs(off_diagonal[-1]) if k else 0.))
        check = invariant or k+1 == steps or (k+1 >= minimum_steps and (k+1) % check_every == 0)
        if check:
            if k == 0:
                nodes, weights = np.array(diagonal), np.array([norm**2])
            else:
                nodes, vectors = eigh_tridiagonal(np.asarray(diagonal), np.asarray(off_diagonal))
                weights = norm**2*abs(vectors[0])**2
            result = evaluate(nodes, weights)
            if last is not None:
                # Separate totals, frequency rewards and destination rewards
                # are scaled by their own norms by the caller's evaluator.
                delta, scale = evaluate.compare(result, last)
                change = float(np.max(delta/np.maximum(scale, np.finfo(float).tiny)))
                stable = stable+1 if np.all(delta <= absolute_tolerance+relative_tolerance*scale) else 0
            if invariant or stable >= 2:
                return result, dict(steps=k+1, converged=True, invariant_subspace=invariant, change=change)
            last = result
        if k+1 < steps:
            off_diagonal.append(beta)
            previous, q = q, work/beta
    return result, dict(steps=steps, converged=False, invariant_subspace=False, change=change)


def operator_emission_kernel(hamiltonian, dipoles, source_state, source_energy_cm, *,
                             frequency_edges_cm, destination_edges_cm, gaussian_sigma_cm,
                             coordinate_id, maximum_steps=256, minimum_steps=16, check_every=8,
                             relative_tolerance=1e-5, absolute_tolerance=1e-14,
                             source_residual_tolerance_cm=1e-8,
                             maximum_workspace_bytes=512*1024**2, require_converged=True,
                             reorthogonalization='full'):
    """Evaluate a stationary source's emission by positive spectral quadrature.

    Each consecutive group of three dipoles defines one physical description.
    Sum perturbative property orders before supplying each dipole action.
    The callback owner must qualify external support, masks and remainders.
    Quadrature convergence is empirical successive-order convergence, not a
    bound on electronic accuracy, support completeness or statistical mixing.
    """
    h = _operator(hamiltonian); ops = tuple(map(_operator, dipoles))
    if not ops or len(ops) % 3 or any(op.shape != h.shape for op in ops):
        raise ValueError('Compatible dipoles in groups of three required')
    if not isinstance(coordinate_id, str) or not coordinate_id.strip():
        raise ValueError('Explicit coordinate identity required')
    for op in (h, *ops):
        if getattr(op, 'coordinate_id', coordinate_id) != coordinate_id:
            raise ValueError('Operator coordinate identities differ')
    maximum_steps = _positive_integer(maximum_steps, 'maximum_steps')
    minimum_steps = _positive_integer(minimum_steps, 'minimum_steps')
    check_every = _positive_integer(check_every, 'check_every')
    maximum_workspace_bytes = _positive_integer(maximum_workspace_bytes, 'maximum_workspace_bytes')
    if reorthogonalization not in ('full','local'):
        raise ValueError('Full or local Lanczos reorthogonalization required')
    if (not np.all(np.isfinite([source_energy_cm, gaussian_sigma_cm, relative_tolerance,
                               absolute_tolerance, source_residual_tolerance_cm]))
            or gaussian_sigma_cm <= 0 or relative_tolerance <= 0 or absolute_tolerance < 0
            or source_residual_tolerance_cm <= 0):
        raise ValueError('Finite energy and positive resolution/tolerances required')
    f = _edges(frequency_edges_cm, 'frequency edges')
    d = _edges(destination_edges_cm, 'destination edges')
    if f[0] < 0:
        raise ValueError('Nonnegative emission frequencies required')
    source = np.asarray(source_state, complex)
    if source.shape != (h.shape[0],) or not np.all(np.isfinite(source)):
        raise ValueError('Finite source vector matching the Hamiltonian required')
    if not np.isclose(np.vdot(source, source).real, 1., atol=1e-12, rtol=1e-12):
        raise ValueError('Normalized source state required')
    residual = float(np.linalg.norm(h.matvec(source)-source_energy_cm*source))
    if residual > source_residual_tolerance_cm:
        raise ValueError('Source is not stationary at the supplied energy')
    nf, nd = len(f)-1, len(d)-1
    fixed_workspace = 8*(2*len(f)*(min(maximum_steps, len(source))+1)
                         +6*len(ops)*(2+2*nf+nd))
    if fixed_workspace >= maximum_workspace_bytes:
        raise MemoryError('Emission quadrature workspace exceeds budget')
    groups = (slice(0, 1), slice(1, 2), slice(2, 2+nf),
              slice(2+nf, 2+2*nf), slice(2+2*nf, 2+2*nf+nd))
    def evaluate(nodes, weights):
        return _measure(nodes, weights, source_energy_cm, f, d, gaussian_sigma_cm)
    def compare(a, b):
        delta = np.array([np.sum(abs(a[s]-b[s])) for s in groups])
        scale = np.array([max(np.sum(abs(a[s])), np.sum(abs(b[s]))) for s in groups])
        return delta, scale
    evaluate.compare = compare
    measurements, records = [], []
    for op in ops:
        packet = np.asarray(op.matvec(source), complex).reshape(len(source))
        if not np.all(np.isfinite(packet)):
            raise ValueError('Nonfinite dipole action')
        value, record = _lanczos_measure(h, packet, evaluate,
            maximum_steps=maximum_steps, minimum_steps=minimum_steps, check_every=check_every,
            relative_tolerance=relative_tolerance, absolute_tolerance=absolute_tolerance,
            workspace_bytes=maximum_workspace_bytes-fixed_workspace,
            reorthogonalization=reorthogonalization)
        measurements.append(value); records.append(record)
    converged = all(row['converged'] for row in records)
    if require_converged and not converged:
        raise RuntimeError('Emission response not converged; increase the Krylov budget or refine the model')
    measured = np.asarray(measurements).reshape(-1, 3, 2+2*nf+nd).sum(axis=1)
    total, power = measured[:, 0], measured[:, 1]
    spectrum, energy_spectrum = measured[:, 2:2+nf], measured[:, 2+nf:2+2*nf]
    destinations = measured[:, 2+2*nf:]
    return dict(total_rates_s_inverse=total, energy_loss_rates_cm_s=power,
        spectral_rates_s_inverse=spectrum, spectral_energy_rates_cm_s=energy_spectrum,
        destination_rates_s_inverse=destinations, frequency_edges_cm=f.copy(),
        destination_edges_cm=d.copy(), source_energy_cm=float(source_energy_cm),
        gaussian_sigma_cm=float(gaussian_sigma_cm),
        out_of_frequency_window_rates_s_inverse=total-spectrum.sum(axis=1),
        uncovered_destination_rates_s_inverse=total-destinations.sum(axis=1),
        diagnostics=dict(converged=converged, components=records, source_residual_cm=residual,
            coordinate_id=coordinate_id, dipole_action_calls=len(ops),
            reorthogonalization=reorthogonalization,
            hamiltonian_action_calls=1+sum(row['steps'] for row in records),
            final_eigenvectors_constructed=False, pair_table_constructed_by_response=False,
            input_operator_cost_not_inferred=True, redistribution_validated=False,
            elastic_zero_resolution='64 machine eps times max(1, absolute source and Ritz energies)',
            error_control='successive quadrature changes; no rigorous spectral error bound'))


def renewal_emission_cell(responses, arrival_weights=None):
    """Average jump rewards and holding times, never normalized mean rates.

    Donors must belong to the caller's same physical cell. Dark sources need a
    separate cell. This constructs a candidate closure, not its validation.
    """
    responses = tuple(responses)
    if not responses or not all(r['diagnostics']['converged'] for r in responses):
        raise ValueError('Nonempty converged response donors required')
    first = responses[0]
    for r in responses[1:]:
        for key in ('frequency_edges_cm', 'destination_edges_cm'):
            if not np.array_equal(r[key], first[key]):
                raise ValueError('Common emission and destination grids required')
        if (r['diagnostics']['coordinate_id'] != first['diagnostics']['coordinate_id']
                or r['gaussian_sigma_cm'] != first['gaussian_sigma_cm']):
            raise ValueError('Common coordinates and spectral resolution required')
    weights = np.ones(len(responses)) if arrival_weights is None else np.asarray(arrival_weights, float)
    if (weights.shape != (len(responses),) or not np.all(np.isfinite(weights))
            or np.any(weights < 0) or not np.any(weights > 0)):
        raise ValueError('Finite nonnegative arrival weights required')
    weights = weights/weights.sum()
    rates = np.stack([r['total_rates_s_inverse'] for r in responses])
    if np.any(~np.isfinite(rates)) or np.any(rates <= 0):
        raise ValueError('Dark and decaying sources require separate cells')
    lifetime = np.sum(weights[:, None]/rates, axis=0)
    result = dict(total_rates_s_inverse=1/lifetime, mean_holding_times_s=lifetime)
    for key in ('spectral_rates_s_inverse', 'spectral_energy_rates_cm_s',
                'destination_rates_s_inverse', 'energy_loss_rates_cm_s',
                'out_of_frequency_window_rates_s_inverse', 'uncovered_destination_rates_s_inverse'):
        values = np.stack([r[key] for r in responses])
        scale = rates.reshape(rates.shape+(1,)*(values.ndim-2))
        w = weights.reshape((len(weights),)+(1,)*(values.ndim-1))
        reward = np.sum(w*values/scale, axis=0)
        result[key] = reward/lifetime.reshape(lifetime.shape+(1,)*(reward.ndim-1))
    result.update(frequency_edges_cm=first['frequency_edges_cm'].copy(),
        destination_edges_cm=first['destination_edges_cm'].copy(),
        diagnostics=dict(converged=True, donor_count=len(responses),
            coordinate_id=first['diagnostics']['coordinate_id'], redistribution_validated=False,
            branching_and_holding_averaged_separately=True))
    return result


def propagate_operator_cells(cells, initial_population, cell_energies_cm):
    """Propagate downward energy cells with self events and explicit frontiers.

    None denotes an unknown cell; an all-zero kernel is a known dark terminal.
    Spectral quadrature does not qualify statistical redistribution. Mean time
    is the first-hit time to known dark or unknown cells, not necessarily a
    complete cooling time. Physical transfer energies expose binning defects.
    """
    cells = tuple(cells); n = len(cells)
    initial = np.asarray(initial_population, float); energies = np.asarray(cell_energies_cm, float)
    if (initial.shape != (n,) or energies.shape != (n,) or n == 0
            or not np.all(np.isfinite(initial)) or np.any(initial < 0)
            or not np.isclose(initial.sum(), 1., atol=1e-12, rtol=1e-12)
            or not np.all(np.isfinite(energies)) or np.any(np.diff(energies) <= 0)):
        raise ValueError('Normalized cell populations and increasing energies required')
    known = [x for x in cells if x is not None]
    if not known:
        raise ValueError('At least one qualified cell kernel required')
    first = known[0]; shape = np.shape(first['total_rates_s_inverse'])
    if len(shape) != 1:
        raise ValueError('One total rate per physical description required')
    models = shape[0]; nf = len(first['frequency_edges_cm'])-1
    bounds = _edges(first['destination_edges_cm'], 'destination edges')
    if (len(bounds) != n+1 or np.any(energies < bounds[:-1])
            or np.any(energies >= bounds[1:])):
        raise ValueError('Cell energies must lie inside their destination intervals')
    arrivals = np.repeat(initial[None, :], models, axis=0)
    terminal = np.zeros_like(arrivals); unresolved = np.zeros_like(arrivals)
    photons = np.zeros((models, nf)); energy_spectrum = np.zeros_like(photons)
    total_photons = np.zeros(models); emitted_energy = np.zeros(models); time = np.zeros(models)
    for i in range(n-1, -1, -1):
        cell = cells[i]; incoming = arrivals[:, i].copy()
        if cell is None:
            unresolved[:, i] += incoming
            continue
        if not cell['diagnostics']['converged']:
            raise ValueError('Unconverged cell kernel')
        if (not np.array_equal(cell['frequency_edges_cm'], first['frequency_edges_cm'])
                or not np.array_equal(cell['destination_edges_cm'], first['destination_edges_cm'])):
            raise ValueError('Cell grids differ')
        if cell['diagnostics']['coordinate_id'] != first['diagnostics']['coordinate_id']:
            raise ValueError('Cell coordinate identities differ')
        for key in ('spectral_rates_s_inverse', 'spectral_energy_rates_cm_s', 'energy_loss_rates_cm_s'):
            if not np.all(np.isfinite(cell[key])) or np.any(np.asarray(cell[key]) < 0):
                raise ValueError('Finite nonnegative cell rewards required')
        gamma = np.asarray(cell['total_rates_s_inverse']); dest = np.asarray(cell['destination_rates_s_inverse'])
        if (gamma.shape != shape or dest.shape != (models, n)
                or not np.all(np.isfinite(dest)) or np.any(dest < 0)
                or not np.all(np.isfinite(gamma)) or np.any(gamma < 0)
                or np.any(dest[:, i+1:] != 0)):
            raise ValueError('Finite nonnegative downward cell rates required')
        if not np.allclose(dest.sum(axis=1), gamma, atol=1e-14, rtol=1e-10):
            raise ValueError('Destination coverage is incomplete')
        dark = gamma == 0
        terminal[dark, i] += incoming[dark]
        # Sum external rates directly, avoiding gamma-self cancellation for
        # cells dominated by same-cell photon emission.
        escape = dest[:, :i].sum(axis=1)
        trapped = (~dark) & (escape <= 0) & (incoming > 0)
        if np.any(trapped):
            raise ValueError('Radiating cell cannot escape; refine the cell partition')
        factor = np.divide(incoming, escape, out=np.zeros(models), where=escape > 0)
        arrivals[:, :i] += factor[:, None]*dest[:, :i]
        time += factor
        photons += factor[:, None]*cell['spectral_rates_s_inverse']
        energy_spectrum += factor[:, None]*cell['spectral_energy_rates_cm_s']
        emitted_energy += factor*cell['energy_loss_rates_cm_s']
        total_photons += factor*gamma
    balance = initial@energies-emitted_energy-(terminal+unresolved)@energies
    np.testing.assert_allclose((terminal+unresolved).sum(axis=1), 1., atol=1e-10, rtol=1e-10)
    return dict(photon_yields=photons, emitted_energy_histogram_cm=energy_spectrum,
        total_photon_yields=total_photons, emitted_energy_cm=emitted_energy,
        mean_first_hit_times_s=time, terminal=terminal, unresolved=unresolved,
        unresolved_probability=unresolved.sum(axis=1), energy_balance_defect_cm=balance,
        diagnostics=dict(state_to_state_rates_constructed=False,
            redistribution_validated=False, self_emission_events_retained=True,
            no_unknown_cells_reached=bool(np.all(unresolved == 0))))


def operator_emission_kernels(hamiltonian, dipoles, source_states, source_energies_cm, *,
                              maximum_batch_sources=None, spectral_workers=1, **controls):
    """Share each factored dipole action across a bounded source packet.

    Scalar wave contractions are reused across sources and Cartesian axes;
    the subsequent spectral recursions never call the property evaluator.
    Parallel recursions require a thread-safe Hamiltonian action. Their
    combined workspace is bounded, rather than one full budget per worker.
    """
    h = _operator(hamiltonian); ops = tuple(map(_operator,dipoles))
    sources = np.asarray(source_states,complex); energies = np.asarray(source_energies_cm,float)
    spectral_workers = _positive_integer(spectral_workers,'spectral_workers')
    if (sources.ndim != 2 or sources.shape[0] != h.shape[0] or not sources.shape[1]
            or energies.shape != (sources.shape[1],) or not np.all(np.isfinite(sources))
            or not np.all(np.isfinite(energies)) or not ops or len(ops)%3
            or any(op.shape != h.shape for op in ops)):
        raise ValueError('Compatible source packets, energies and Cartesian dipoles required')
    coordinate = controls.get('coordinate_id')
    for op in (h,*ops):
        if getattr(op,'coordinate_id',coordinate) != coordinate:
            raise ValueError('Operator coordinate identities differ')
    budget = _positive_integer(controls.get('maximum_workspace_bytes',512*1024**2),'maximum_workspace_bytes')
    if maximum_batch_sources is None:
        # Reserve most of the response workspace for spectral recursions and
        # respect the native action's separately declared augmented workspace.
        packet_capacity = max(1,budget//(8*len(ops)*h.shape[0]*16))
        capacities = [getattr(op,'emission_batch_capacity',len(energies)) for op in ops]
        if min(capacities) < 1:
            raise MemoryError('No source packet fits the declared operator workspace')
        maximum_batch_sources = min(len(energies),packet_capacity,*capacities)
    maximum_batch_sources = _positive_integer(maximum_batch_sources,'maximum_batch_sources')
    result = []
    def fixed_packet_operator(packet, source):
        def action(x):
            if not np.array_equal(np.asarray(x).reshape(-1),source):
                raise ValueError('Prepared dipole packet belongs to another source')
            return packet
        op = LinearOperator(h.shape,matvec=action,dtype=complex)
        op.coordinate_id = coordinate
        return op
    for first in range(0,len(energies),maximum_batch_sources):
        stop = min(first+maximum_batch_sources,len(energies)); batch = sources[:,first:stop]
        packet_bytes = len(ops)*batch.nbytes
        if 2*packet_bytes >= budget:
            raise MemoryError('Shared emission packets exceed workspace budget')
        packets = [op.matmat(batch) for op in ops]
        workers = min(spectral_workers,stop-first)
        def evaluate(column):
            source = batch[:,column]
            fixed = [fixed_packet_operator(np.asarray(packet)[:,column],source) for packet in packets]
            options = dict(controls,maximum_workspace_bytes=(budget-2*packet_bytes)//workers)
            response = operator_emission_kernel(h,fixed,source,energies[first+column],**options)
            response['diagnostics'].update(shared_dipole_packet_sources=stop-first,
                input_dipole_packet_calls_per_batch=len(ops),spectral_workers=workers,
                maximum_batch_sources=maximum_batch_sources)
            return response
        if workers == 1:
            result.extend(evaluate(column) for column in range(stop-first))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                result.extend(pool.map(evaluate,range(stop-first)))
    return tuple(result)


def operator_cascade_from_donors(hamiltonian, dipoles, cell_donors, initial_population,
                                 cell_energies_cm, *, destination_edges_cm, **response_controls):
    """Build response cells and propagate them without a transition inventory.

    A donor contains state, energy_cm and optional arrival_weight. None marks
    an unknown cell. The caller supplies a physically motivated partition;
    this routine does not infer redistribution from an energy threshold.
    """
    bounds = _edges(destination_edges_cm, 'destination edges')
    donors = tuple(cell_donors)
    if len(donors) != len(bounds)-1:
        raise ValueError('One donor group per destination interval required')
    dipoles = tuple(dipoles); cells = []; response_count = 0
    for index, group in enumerate(donors):
        if group is None:
            cells.append(None)
            continue
        group = tuple(group)
        if not group:
            raise ValueError('Empty donors are unknown, not dark; use None')
        arrivals = []
        for donor in group:
            energy = float(donor['energy_cm'])
            if not bounds[index] <= energy < bounds[index+1]:
                raise ValueError('Donor energy lies outside its source cell')
            arrivals.append(donor.get('arrival_weight',1.))
        responses = operator_emission_kernels(hamiltonian,dipoles,
            np.column_stack([donor['state'] for donor in group]),
            [donor['energy_cm'] for donor in group],destination_edges_cm=bounds,**response_controls)
        response_count += len(responses)
        weights = np.asarray(arrivals,float)
        if not np.all(np.isfinite(weights)) or np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError('Finite nonnegative donor arrival weights required')
        if len(responses) == 1 or all(np.all(r['total_rates_s_inverse'] == 0) for r in responses):
            cell = responses[0]
        else:
            cell = renewal_emission_cell(responses,weights)
        cells.append(cell)
    result = propagate_operator_cells(cells, initial_population, cell_energies_cm)
    result['cells'] = cells
    result['diagnostics'].update(response_evaluations=response_count,
        automatic_response_to_renewal_propagation=True,
        cell_partition_supplied_by_caller=True)
    return result
