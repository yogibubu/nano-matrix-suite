"""Positive residence weights for statistical cascade cells.

For a prescribed arrival distribution, average branching probabilities and
holding times separately. The resulting rate closure uses residence weights
proportional to arrival probability divided by total decay rate. Uniform
arrivals are a model assumption to validate in an explicit overlap window.
"""
import numpy as np


def renewal_weights(labels, decay_rates, selected=None, arrival_weights=None):
    """Return node weights for a positive lifting from cells to source states.

    Selected donors must cover every cell containing a decaying state. Dark
    states receive zero residence weight and must remain separate from decaying
    states. Unknown sources must likewise be retained as distinct frontier nodes
    by the caller. No decay rate is invented for either kind of absorbing state.
    """
    labels = np.asarray(labels)
    rates = np.asarray(decay_rates, dtype=float)
    if (labels.ndim != 1 or labels.dtype.kind not in 'iu' or np.any(labels < 0)
            or rates.shape != labels.shape or not np.all(np.isfinite(rates))
            or np.any(rates < 0)):
        raise ValueError('Nonnegative integer labels and finite decay rates required')
    selected = np.ones(len(labels), bool) if selected is None else np.asarray(selected, dtype=bool)
    arrivals = np.ones(len(labels)) if arrival_weights is None else np.asarray(arrival_weights, dtype=float)
    if (selected.shape != labels.shape or arrivals.shape != labels.shape
            or not np.all(np.isfinite(arrivals)) or np.any(arrivals < 0)):
        raise ValueError('Matching selection and nonnegative finite arrivals required')
    result = np.zeros(len(labels))
    for cell in np.unique(labels):
        members = np.flatnonzero(labels == cell)
        decaying = rates[members] > 0
        if np.any(decaying) and not np.all(decaying):
            raise ValueError('Dark and decaying states require separate cells')
        if not np.any(decaying):
            continue
        donors = members[selected[members] & (arrivals[members] > 0)]
        if not len(donors):
            raise ValueError('Every decaying cell requires a positive-arrival donor')
        # Log scaling avoids overflow for metastable states with tiny rates.
        log_weight = np.log(arrivals[donors])-np.log(rates[donors])
        weight = np.exp(log_weight-log_weight.max())
        result[donors] = weight/weight.sum()
    return result
