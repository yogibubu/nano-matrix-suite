"""Plan bounded native-PES acquisition without consuming candidate QM values.

Rows are analytic, physically weighted E/G response functions supplied by the
existing coordinate/force-field owners. Groups are complete signed pairs or
symmetry orbits. This module plans work; only KeyMaker launches it.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AcquisitionPolicy:
    maximum_new_points: int
    batch_points: int = 4
    rank_tolerance: float = 1e-8
    maximum_condition: float = 1e6
    regularization: float = 1e-10
    minimum_information_gain_per_cost: float = 1e-8
    required_stable_batches: int = 2

    def __post_init__(self):
        for value in (self.maximum_new_points, self.batch_points):
            if type(value) is not int or value < 1:
                raise ValueError('Positive integer acquisition budgets required')
        if type(self.required_stable_batches) is not int or self.required_stable_batches < 1:
            raise ValueError('Positive confirmation count required')
        if not 0 < self.rank_tolerance < 1:
            raise ValueError('Rank tolerance must lie between zero and one')
        if any(not np.isfinite(v) or v <= 0 for v in (
                self.maximum_condition, self.regularization,
                self.minimum_information_gain_per_cost)):
            raise ValueError('Finite positive information criteria required')


def plan_pes_increment(observed_rows, candidate_groups, *, policy,
        already_acquired=(), reserved_ids=(), spent_new_points=0,
        diagnostics=None):
    """Return the next bounded E/G batch or an explicit stopping reason.

    Each candidate has ``id``, ``rows``, ``points`` and measured/estimated
    ``cost``. No target values are accepted. All groups, including those
    already acquired, must remain in the fixed candidate catalogue so the
    response metric does not change between batches. Reserved controls must
    never be present in that catalogue. Diagnostics are aggregate *development*
    checks, not independent final-test values. Error thresholds and the model
    jet stability test belong to the caller's saved protocol.
    """
    a = np.asarray(observed_rows, float)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('Finite weighted observed response rows required')
    groups = list(candidate_groups)
    if not groups:
        raise ValueError('A fixed model-only candidate catalogue is required')
    names = [g['id'] for g in groups]
    if len(set(names)) != len(names) or set(names) & set(reserved_ids):
        raise ValueError('Duplicate candidates or independent-control leakage')
    acquired = set(already_acquired)
    if not acquired <= set(names):
        raise ValueError('Acquired groups missing from the fixed catalogue')
    if type(spent_new_points) is not int or spent_new_points < 0:
        raise ValueError('Invalid previously spent point budget')
    blocks = []
    for group in groups:
        block = np.asarray(group['rows'], float)
        if block.ndim != 2 or not len(block) or block.shape[1] != a.shape[1] or not np.isfinite(block).all():
            raise ValueError('Aligned finite candidate response rows required')
        if type(group['points']) is not int or group['points'] < 1:
            raise ValueError('Indivisible group point count required')
        if not np.isfinite(group['cost']) or group['cost'] <= 0:
            raise ValueError('Positive E/G group cost required')
        if group.get('kind', 'EG') != 'EG':
            raise ValueError('Hessians require a separately authorized upgrade plan')
        blocks.append(block)
    # Fix the quotient of redundant coefficient gauges from the full catalogue.
    # This changes no physical coordinate or native potential function.
    catalogue = np.vstack(blocks)
    norms = np.linalg.norm(catalogue, axis=0)
    norms[norms == 0] = 1.
    _, singular, vt = np.linalg.svd(catalogue/norms, full_matrices=False)
    rank = int(np.count_nonzero(singular > singular[0]*policy.rank_tolerance)) if len(singular) else 0
    if not rank:
        raise ValueError('Candidate catalogue contains no observable response')
    mapping = vt[:rank].T/singular[:rank]
    observed = a/norms@mapping
    values = np.linalg.svd(observed, compute_uv=False)
    observed_rank = int(np.count_nonzero(values > policy.rank_tolerance))
    condition = float(values[0]/values[-1]) if len(values) == rank and values[-1] > policy.rank_tolerance else None
    info = observed.T@observed + np.eye(rank)*policy.regularization
    base = dict(schema='matrix.architect.pes_acquisition.v1',
                observable_rank=rank, observed_rank=observed_rank,
                condition=condition, spent_new_points=spent_new_points,
                maximum_new_points=policy.maximum_new_points,
                selected=[], new_points=0, automatic_launch=False,
                frequencies_used_as_targets=False,
                independent_controls_used=False)
    def stop(status, reason):
        return dict(base, status=status, reason=reason)
    d = diagnostics or {}
    # Missing information and a deficient functional family are different
    # failures. More points cannot repair an established model mismatch.
    if d.get('model_inadequate') is True:
        return stop('revise_model', 'Declared native model fails development checks; no automatic acquisition')
    information_ok = observed_rank == rank and condition is not None and condition <= policy.maximum_condition
    if (information_ok and d.get('development_errors_passed') is True
            and d.get('stable_batches', 0) >= policy.required_stable_batches):
        return stop('ready_for_independent_test', 'Information, E/G errors and successive model-jet checks passed')
    remaining = policy.maximum_new_points-spent_new_points
    if remaining <= 0:
        return stop('budget_exhausted', 'No additional points may be launched under this budget')
    candidates = [(g, b/norms@mapping) for g,b in zip(groups,blocks) if g['id'] not in acquired]
    capacity = min(remaining, policy.batch_points)
    selected = []
    while candidates:
        inverse = np.linalg.inv(info)
        scored = []
        eigenvalues, vectors = np.linalg.eigh(inverse)
        root = vectors*np.sqrt(np.maximum(eigenvalues, 0.))
        for group,b in candidates:
            if group['points'] > capacity:
                continue
            # Matrix determinant lemma: stable rank-sized log determinant.
            weighted = b@root
            gain = float(np.linalg.slogdet(np.eye(rank)+weighted.T@weighted)[1])
            scored.append((gain/group['cost'], group['id'], gain, group,b))
        if not scored:
            break
        score,_,gain,group,b = max(scored, key=lambda row:(row[0],row[1]))
        if score < policy.minimum_information_gain_per_cost:
            break
        selected.append(dict(id=group['id'], points=group['points'],
                             cost=float(group['cost']), information_gain=gain))
        info += b.T@b
        capacity -= group['points']
        candidates = [(g,r) for g,r in candidates if g['id'] != group['id']]
    if not selected:
        return stop('no_admissible_increment', 'No informative complete group fits this batch and remaining budget')
    return dict(base, status='propose_EG_batch', reason='Largest log-determinant information gain per E/G cost',
                selected=selected, new_points=sum(g['points'] for g in selected))


def assess_pes_progress(history, *, error_limits, maximum_jet_change,
        stagnation_batches=2, minimum_relative_improvement=.05):
    """Assess completed development batches using fixed physical tolerances.

    Each record supplies training/calibration E/G errors, ``rank_resolved``
    and the maximum relative model-jet change from the preceding batch.
    Independent final controls are deliberately absent from this interface.
    Plateau after information completion requests revision, never more QM.
    """
    if (type(stagnation_batches) is not int or stagnation_batches < 1
            or not 0 < minimum_relative_improvement < 1
            or not np.isfinite(maximum_jet_change) or maximum_jet_change <= 0):
        raise ValueError('Finite positive convergence criteria required')
    if set(error_limits) != {'energy','gradient'}:
        raise ValueError('Both energy and gradient development tolerances required')
    for bounds in error_limits.values():
        if set(bounds) != {'rms','maximum'} or any(not np.isfinite(v) or v <= 0 for v in bounds.values()):
            raise ValueError('Positive RMS and maximum bounds required')
    def normalized(row, partition):
        values = [row[partition][kind][metric]/limit
                  for kind,bounds in error_limits.items() for metric,limit in bounds.items()]
        if any(not np.isfinite(v) or v < 0 for v in values):
            raise ValueError('Finite nonnegative development errors required')
        return max(values)
    scores = [max(normalized(row,'training'),normalized(row,'calibration')) for row in history]
    stable = 0
    for row in reversed(history):
        change = row.get('relative_jet_change')
        if change is None or not np.isfinite(change) or change < 0 or change > maximum_jet_change:
            break
        stable += 1
    inadequate = False
    if len(scores) > stagnation_batches and scores[-1] > 1:
        recent = history[-stagnation_batches-1:]
        # Every recent batch must resolve the declared model information.
        if all(row.get('rank_resolved') is True for row in recent):
            improvements = [(scores[i-1]-scores[i])/max(scores[i-1],1e-15)
                            for i in range(len(scores)-stagnation_batches,len(scores))]
            inadequate = all(v < minimum_relative_improvement for v in improvements)
    return dict(development_errors_passed=bool(scores and scores[-1] <= 1),
                stable_batches=stable, model_inadequate=inadequate,
                error_in_tolerance_units=scores[-1] if scores else None)
