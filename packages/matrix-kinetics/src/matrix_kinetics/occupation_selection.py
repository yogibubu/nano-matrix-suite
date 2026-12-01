"""Explicit occupation-channel selection shared by SCTST continuation models.

This policy concerns dE_n/dI at the saddle I=0, not a transverse frequency,
mode deletion, or a certificate for a finite action interval. Reactant
statistics and the normalization of the full occupation measure are retained.
"""
import numpy as np


def select_saddle_occupation_channels(occupations, saddle_slopes_cm, *, invalid_channel_policy):
    """Reject invalid channels, or omit them only under an explicit policy.

    A matched harmonic occupation cone inherits its anchor's selection when
    its positive tail spacings are independent of reactive action. No
    coefficient is reflected, clipped or replaced. Channel weights must not
    be renormalized after selection.
    """
    if invalid_channel_policy not in {'reject', 'omit_nonpositive_saddle_slope'}:
        raise ValueError('explicit reject/omit_nonpositive_saddle_slope policy required')
    states = np.asarray(occupations)
    slopes = np.asarray(saddle_slopes_cm)
    if (states.ndim != 2 or not len(states) or states.dtype.kind not in 'iu'
            or np.any(states < 0) or len(np.unique(states, axis=0)) != len(states)
            or slopes.shape != (len(states),) or np.iscomplexobj(slopes)
            or not np.all(np.isfinite(slopes))):
        raise ValueError('distinct nonnegative occupation rows and matching finite real slopes required')
    omitted = slopes <= 0
    if omitted.any() and invalid_channel_policy == 'reject':
        raise ValueError('nonpositive saddle action slope; explicit omission policy is required')
    if np.all(omitted):
        raise ValueError('no admissible occupation channel remains')
    return dict(schema='matrix.kinetics.occupation_channel_selection.v1',
        policy=invalid_channel_policy, retained_mask=~omitted, omitted_mask=omitted,
        retained_occupations=states[~omitted].copy(), omitted_occupations=states[omitted].copy(),
        omitted_saddle_slopes_cm=slopes[omitted].copy(),
        minimum_retained_saddle_slope_cm=float(min(slopes[~omitted])),
        number_of_transverse_modes=states.shape[1],
        finite_action_monotonicity_certified=False, weights_renormalized=False,
        transverse_modes_removed=False)
