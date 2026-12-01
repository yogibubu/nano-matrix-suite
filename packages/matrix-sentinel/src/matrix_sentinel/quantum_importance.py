"""Independent importance sampling of sums over finite occupation domains."""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from .quantum_thermal import _positive_integer, _thermal_inputs
from .quantum_wang_landau import _certified_polynomial_cutoff, _cubic_terms, _cubic_energy


def sample_integer_occupation_importance(
    fundamentals_cm, x_matrix_cm, *, proposal_means, observables,
    max_total_quanta, energy_max_cm, samples_per_replica=10000, replicas=8,
    batch_size=256, poisson_fraction=0.5, mean_floor=0.02, seed=61453,
    y_tensor_cm=None, defensive_means=None, defensive_fraction=0.1, min_total_quanta=0,
):
    """Estimate unnormalized observable sums using a normalized proposal.

    Each independent draw uses a mixture of product Poisson and product
    geometric distributions. Every retained observable is divided by the full
    mixture probability, including when only one component generated the draw.
    States outside the declared occupation/energy domain contribute zero;
    they remain in the denominator. No DOS, Markov burn-in, or normalization
    estimate is needed. Uncertainty is measured between independent replicas.
    """
    nu, x, _, y = _thermal_inputs(fundamentals_cm, x_matrix_cm, (1.0,), y_tensor_cm)
    cap = _positive_integer(max_total_quanta, "max_total_quanta")
    lower = _positive_integer(min_total_quanta, 'min_total_quanta', 0)
    if lower > cap:
        raise ValueError('minimum occupation exceeds maximum occupation')
    count = _positive_integer(samples_per_replica, "samples_per_replica", 2)
    groups = _positive_integer(replicas, "replicas", 2)
    batch = _positive_integer(batch_size, "batch_size")
    seed = _positive_integer(seed, "seed", 0)
    means = np.asarray(proposal_means, float)
    if means.shape != nu.shape or not np.all(np.isfinite(means)) or np.any(means < 0):
        raise ValueError("finite nonnegative proposal means matching the modes required")
    if not np.isfinite(mean_floor) or mean_floor <= 0:
        raise ValueError("positive finite proposal mean floor required")
    if not np.isfinite(poisson_fraction) or not 0 < poisson_fraction < 1:
        raise ValueError("poisson_fraction must be strictly between zero and one")
    means = np.maximum(means, mean_floor)
    if not np.isfinite(defensive_fraction) or not 0 < defensive_fraction < 1:
        raise ValueError("defensive_fraction must be strictly between zero and one")
    if defensive_means is not None:
        defensive_means = np.asarray(defensive_means, float)
        if (defensive_means.shape != means.shape or not np.all(np.isfinite(defensive_means))
                or np.any(defensive_means < 0)):
            raise ValueError("finite nonnegative defensive means matching the modes required")
        defensive_means = np.maximum(defensive_means, mean_floor)
    cutoff, upper = _certified_polynomial_cutoff(nu, x, y, cap)
    edge = float(energy_max_cm)
    if not np.isfinite(edge) or not 0 < edge <= upper * (1 + 1e-10):
        raise ValueError("energy_max_cm must lie within the certified occupation domain")
    callbacks = dict(observables)
    if not callbacks or not all(isinstance(k, str) and callable(v) for k, v in callbacks.items()):
        raise ValueError("named observable callbacks required")
    sums = {k: np.zeros(groups) for k in callbacks}
    squares = {k: np.zeros(groups) for k in callbacks}
    occupation_sums = {k: np.zeros(len(nu)) for k in callbacks}
    maxima = {k: 0.0 for k in callbacks}
    retained = np.zeros(groups, np.int64)
    terms = _cubic_terms(y)
    diagonal = np.diag(x)
    off_diagonal = x - np.diag(diagonal)
    log_means = np.log(means)
    log_geometric_p = -np.log1p(means)
    log_geometric_ratio = np.log(means) - np.log1p(means)
    for g, sequence in enumerate(np.random.SeedSequence(seed).spawn(groups)):
        rng = np.random.default_rng(sequence)
        for start in range(0, count, batch):
            size = min(batch, count - start)
            use_poisson = rng.random(size) < poisson_fraction
            row_means = np.broadcast_to(means, (size, len(nu)))
            if defensive_means is not None:
                use_defensive = rng.random(size) < defensive_fraction
                row_means = np.where(use_defensive[:, None], defensive_means, means)
            states = np.empty((size, len(nu)), np.int64)
            states[use_poisson] = rng.poisson(row_means[use_poisson])
            states[~use_poisson] = rng.geometric(1 / (1 + row_means[~use_poisson])) - 1
            totals = states.sum(axis=1)
            valid = (totals >= lower) & (totals <= cutoff)
            states = states[valid]
            energies = states @ nu + (states * (states - 1)) @ diagonal
            energies += 0.5 * np.einsum("bi,ij,bj->b", states, off_diagonal, states)
            if terms:
                energies += np.array([_cubic_energy(row, terms) for row in states])
            states = states[(energies >= 0) & (energies < edge)]
            retained[g] += len(states)
            if not len(states):
                continue
            log_poisson = np.sum(states * log_means - means - gammaln(states + 1), axis=1)
            log_geometric = np.sum(log_geometric_p + states * log_geometric_ratio, axis=1)
            log_proposal = np.logaddexp(np.log(poisson_fraction) + log_poisson,
                                       np.log1p(-poisson_fraction) + log_geometric)
            if defensive_means is not None:
                log_def_poisson = np.sum(states * np.log(defensive_means) - defensive_means - gammaln(states + 1), axis=1)
                log_def_geometric = np.sum(-np.log1p(defensive_means)
                                          + states * (np.log(defensive_means) - np.log1p(defensive_means)), axis=1)
                log_defensive = np.logaddexp(np.log(poisson_fraction) + log_def_poisson,
                                            np.log1p(-poisson_fraction) + log_def_geometric)
                log_proposal = np.logaddexp(np.log1p(-defensive_fraction) + log_proposal,
                                           np.log(defensive_fraction) + log_defensive)
            for name, callback in callbacks.items():
                values = np.asarray(callback(states.copy()))
                if np.iscomplexobj(values) and np.any(values.imag != 0):
                    raise ValueError("importance observables must be real")
                values = np.asarray(values.real, float)
                if values.shape != (len(states),) or not np.all(np.isfinite(values)) or np.any(values < 0):
                    raise ValueError("importance observables must return finite nonnegative scalar values")
                positive = values > 0
                weights = np.exp(np.log(values[positive]) - log_proposal[positive])
                if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(weights * weights)):
                    raise FloatingPointError("importance weight or its variance overflowed; change the proposal")
                sums[name][g] += weights.sum()
                squares[name][g] += weights @ weights
                occupation_sums[name] += weights @ states[positive]
                maxima[name] = max(maxima[name], float(weights.max(initial=0)))
    estimates = {}
    total = groups * count
    for name in callbacks:
        replica_means = sums[name] / count
        summed = float(sums[name].sum())
        sum_squares = float(squares[name].sum())
        mean = summed / total
        iid_variance = max(0.0, sum_squares - summed * (summed / total)) / (total - 1)
        estimates[name] = dict(
            mean=mean, standard_error=float(replica_means.std(ddof=1) / np.sqrt(groups)),
            iid_standard_error=float(np.sqrt(iid_variance / total)),
            replica_estimates=replica_means,
            effective_sample_size=float(summed * (summed / sum_squares)) if sum_squares > 0 else 0.0,
            maximum_weight_fraction=maxima[name] / summed if summed > 0 else 0.0,
            weighted_occupation_means=occupation_sums[name] / summed if summed > 0 else None,
        )
    return dict(
        schema="matrix.sentinel.occupation_importance.v1", estimates=estimates,
        diagnostics=dict(independent_samples=True, replicas=groups, samples_per_replica=count,
                         total_proposals=total, retained_by_replica=retained,
                         domain_rejection_fraction=1 - float(retained.sum()) / total,
                         proposal_means=means, poisson_fraction=float(poisson_fraction),
                         defensive_means=defensive_means,
                         defensive_fraction=float(defensive_fraction) if defensive_means is not None else 0.0,
                         physical_max_total_quanta=cutoff, physical_min_total_quanta=lower, energy_max_cm=edge, seed=seed,
                         domain_scope="finite certified occupation and energy domain only"),
    )


def sample_integer_occupation_paired_difference(
    fundamentals_cm, x_matrix_cm, *, reference_observable, expanded_observable,
    known_states=None, known_reference_values=None, known_expanded_values=None, **controls,
):
    """Estimate two nonnegative sums and their signed difference on common draws.

    The difference is split into disjoint positive/negative parts. Their
    per-draw product is zero, so the signed second moment is their summed
    second moment, not a sum of separately estimated mean variances.
    Absolute-change weighted occupations are supplied for independent pilots.
    Optional frozen known support is summed deterministically in both models;
    only its complement contributes to the signed sampling variance. The known
    set and its values must be fixed independently of production draws.
    """
    if not callable(reference_observable) or not callable(expanded_observable):
        raise TypeError('two observable callbacks required')
    cached_rows, cached_values = None, None
    def values(rows):
        nonlocal cached_rows, cached_values
        if cached_rows is None or not np.array_equal(rows, cached_rows):
            left = np.asarray(reference_observable(rows.copy()))
            right = np.asarray(expanded_observable(rows.copy()))
            if any(np.iscomplexobj(a) or a.shape != (len(rows),)
                   or not np.all(np.isfinite(a)) or np.any(a < 0) for a in (left, right)):
                raise ValueError('finite nonnegative paired observable vectors required')
            cached_rows, cached_values = rows.copy(), (np.asarray(left, float), np.asarray(right, float))
        return cached_values
    def difference(rows):
        left, right = values(rows)
        return right-left
    callbacks = dict(reference=lambda rows: values(rows)[0],
                     expanded=lambda rows: values(rows)[1],
                     positive_change=lambda rows: np.maximum(difference(rows), 0),
                     negative_change=lambda rows: np.maximum(-difference(rows), 0),
                     absolute_change=lambda rows: abs(difference(rows)))
    supplied = (known_states is not None,known_reference_values is not None,known_expanded_values is not None)
    if any(supplied) and not all(supplied):
        raise ValueError('known occupations and both paired known-value vectors required')
    if all(supplied):
        left,right = np.asarray(known_reference_values),np.asarray(known_expanded_values)
        if (any(np.iscomplexobj(v) or v.shape!=(len(known_states),) or not np.all(np.isfinite(v))
                or np.any(v<0) for v in (left,right))):
            raise ValueError('finite nonnegative paired known values required')
        left,right = np.asarray(left,float),np.asarray(right,float)
        change = right-left
        sample = sample_integer_occupation_residual_importance(
            fundamentals_cm,x_matrix_cm,known_states=known_states,
            known_values=dict(reference=left,expanded=right,positive_change=np.maximum(change,0),
                              negative_change=np.maximum(-change,0),absolute_change=abs(change)),
            observables=callbacks,**controls)
    else:
        sample = sample_integer_occupation_importance(
            fundamentals_cm,x_matrix_cm,observables=callbacks,**controls)
    total = sample['diagnostics']['total_proposals']
    plus, minus = [sample['estimates'][name] for name in ('positive_change', 'negative_change')]
    mean_key = 'residual_mean' if all(supplied) else 'mean'
    ess_key = 'residual_effective_sample_size' if all(supplied) else 'effective_sample_size'
    sums = [e[mean_key]*total for e in (plus, minus)]
    second = sum(s*s/e[ess_key] if e[ess_key]>0 else 0 for s,e in zip(sums,(plus,minus)))
    signed = sums[0]-sums[1]
    known_change = plus.get('known_support_sum',0.)-minus.get('known_support_sum',0.)
    replicas = plus['replica_estimates']-minus['replica_estimates']
    sample['difference'] = dict(
        mean=known_change+signed/total, replica_estimates=replicas,
        standard_error=float(replicas.std(ddof=1)/np.sqrt(len(replicas))),
        iid_standard_error=float(np.sqrt(max(0.,second-signed*signed/total)/(total*(total-1)))),
        absolute_change_effective_sample_size=sample['estimates']['absolute_change'][ess_key],
        maximum_absolute_change_fraction=sample['estimates']['absolute_change']['residual_maximum_weight_fraction' if all(supplied) else 'maximum_weight_fraction'],
        known_support_change=known_change,residual_change=signed/total,
        absolute_change_diagnostics_scope='residual' if all(supplied) else 'full observable',
        signed_second_moment_from_disjoint_parts=True)
    sample['schema'] = ('matrix.sentinel.occupation_paired_residual_difference.v1' if all(supplied)
                        else 'matrix.sentinel.occupation_paired_difference.v1')
    return sample


def sample_integer_occupation_residual_importance(
    fundamentals_cm, x_matrix_cm, *, known_states, known_values, observables, **controls,
):
    """Add an exact finite support sum and sample its complement without rejection.

    Support and supplied values must be frozen independently of production.
    Known states still consume draws in the normalized proposal; their residual
    is zero. No conditional-proposal normalization or resampling is used.
    """
    nu, x, _, y = _thermal_inputs(fundamentals_cm, x_matrix_cm, (1.0,), controls.get('y_tensor_cm'))
    states = np.asarray(known_states)
    callbacks, values = dict(observables), dict(known_values)
    if not callbacks or not all(isinstance(k, str) and callable(v) for k, v in callbacks.items()):
        raise ValueError('named observable callbacks required')
    if (states.ndim != 2 or states.shape[1] != len(nu) or not len(states)
            or states.dtype.kind not in 'iu' or np.any(states < 0)
            or np.any(states > np.iinfo(np.int32).max)
            or len(np.unique(states, axis=0)) != len(states) or set(values) != set(callbacks)):
        raise ValueError('unique nonnegative known occupations and matching observable values required')
    cap = _positive_integer(controls['max_total_quanta'], 'max_total_quanta')
    cutoff, _ = _certified_polynomial_cutoff(nu, x, y, cap)
    energy = states @ nu + (states*(states-1)) @ np.diag(x)
    energy += .5*np.einsum('bi,ij,bj->b', states, x-np.diag(np.diag(x)), states)
    terms = _cubic_terms(y)
    if terms:
        energy += np.array([_cubic_energy(row, terms) for row in states])
    if (np.any(states.sum(axis=1)>cutoff) or np.any(states.sum(axis=1)<controls.get('min_total_quanta',0))
            or np.any(energy<0) or np.any(energy>=controls['energy_max_cm'])):
        raise ValueError('known support must be entirely inside the declared finite domain')
    support = {tuple(row) for row in states}
    exact, moments = {}, {}
    residual_callbacks = {}
    for name, callback in callbacks.items():
        vector = np.asarray(values[name])
        if (np.iscomplexobj(vector) or vector.shape!=(len(states),)
                or not np.all(np.isfinite(vector)) or np.any(vector<0)):
            raise ValueError('finite nonnegative values required for every known support state')
        vector = np.asarray(vector, float)
        exact[name] = float(vector.sum())
        moments[name] = vector @ states
        if not np.isfinite(exact[name]) or not np.all(np.isfinite(moments[name])):
            raise FloatingPointError('known support sum or occupation moments overflow')
        def residual(rows, function=callback):
            unknown = np.array([tuple(row) not in support for row in rows])
            result = np.zeros(len(rows))
            if np.any(unknown):
                computed = np.asarray(function(rows[unknown].copy()))
                if (np.iscomplexobj(computed) or computed.shape!=(int(unknown.sum()),)
                        or not np.all(np.isfinite(computed)) or np.any(computed<0)):
                    raise ValueError('finite nonnegative residual observable rows required')
                result[unknown] = computed
            return result
        residual_callbacks[name] = residual
    sampled = sample_integer_occupation_importance(
        nu, x, observables=residual_callbacks, **controls)
    total = sampled['diagnostics']['total_proposals']
    for name, estimate in sampled['estimates'].items():
        constant, tail = exact[name], estimate['mean']
        tail_sum = tail*total
        tail_squares = tail_sum**2/estimate['effective_sample_size'] if estimate['effective_sample_size']>0 else 0.0
        adjusted_sum = total*constant+tail_sum
        adjusted_squares = total*constant**2+2*constant*tail_sum+tail_squares
        old_means = estimate['weighted_occupation_means']
        weighted = moments[name] + (0 if old_means is None else tail*old_means)
        estimate.update(
            known_support_sum=constant, residual_mean=tail,
            known_fraction_of_estimate=constant/(constant+tail) if constant+tail>0 else None,
            residual_effective_sample_size=estimate['effective_sample_size'],
            residual_weighted_occupation_means=old_means,
            residual_maximum_weight_fraction=estimate['maximum_weight_fraction'],
            mean=constant+tail,
            replica_estimates=estimate['replica_estimates']+constant,
            effective_sample_size=adjusted_sum**2/adjusted_squares if adjusted_squares>0 else 0.0,
            maximum_weight_fraction=(constant+estimate['maximum_weight_fraction']*tail_sum)/adjusted_sum
                if adjusted_sum>0 else 0.0,
            weighted_occupation_means=weighted/(constant+tail) if constant+tail>0 else None,
        )
    sampled['schema'] = 'matrix.sentinel.occupation_residual_importance.v1'
    sampled['diagnostics'].update(known_support_size=len(states),
        known_support_frozen_before_production=True,
        effective_sample_size_note='adjusted draws include the deterministic constant; residual ESS is separate',
        known_states_resampled_until_unknown=False)
    return sampled
