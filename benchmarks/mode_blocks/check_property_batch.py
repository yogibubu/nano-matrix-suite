"""Exhaustive guarded comparisons in native batches with scalar error recovery."""
import numpy as np


def check_property_batch(provider,states,pairs,expected,lookup,*,atol=2e-10,rtol=2e-10,selection=None):
    pairs=np.asarray(pairs);expected=np.asarray(expected)
    if selection is not None:
        zero=selection.zeros(pairs)
        if np.any(zero):
            bad=np.flatnonzero(zero & np.any(expected!=0,axis=tuple(range(1,expected.ndim))))
            failures=[dict(passed=False,pair=list(map(int,pairs[k])),maximum_error_au=float(np.max(abs(expected[k]))),
                reason='saved orders contradict exact property selection') for k in bad]
            remaining=~zero
            parts=[dict(checked=int(zero.sum()),maximum_error_au=max((r['maximum_error_au'] for r in failures),default=0.),failures=failures)]
            if np.any(remaining):parts.append(check_property_batch(provider,states,pairs[remaining],expected[remaining],lookup,atol=atol,rtol=rtol))
            return merge_checks(parts)
    try:
        actual=provider.moments(states[pairs[:,0]],states[pairs[:,1]])
    except ValueError as error:
        if not error.args or error.args[0]!='resonant support required':raise
        # A compiled batch stops at its first missing parent. Recover each
        # scalar request in that batch; no passing row or later request is lost.
        if len(pairs)==1:
            _,n,shift,real,imag,gap=error.args;target=n+shift
            return dict(checked=1,maximum_error_au=0.,failures=[dict(passed=False,
                pair=list(map(int,pairs[0])),reason='resonant support required',
                occupations=[n.tolist(),target.tolist()],catalog_indices=[lookup.get(tuple(n)),lookup.get(tuple(target))],
                numerator_cm=[real,imag],gap_cm=gap)])
        parts=[check_property_batch(provider,states,pairs[k:k+1],expected[k:k+1],lookup,atol=atol,rtol=rtol) for k in range(len(pairs))]
        return merge_checks(parts)
    if actual.shape!=expected.shape:raise ValueError('Fresh batch shape differs from saved orders')
    axes=tuple(range(1,actual.ndim))
    errors=np.max(abs(actual-expected),axis=axes)
    passed=np.all(np.isfinite(actual)&np.isclose(actual,expected,atol=atol,rtol=rtol),axis=axes)
    failures=[dict(passed=False,pair=list(map(int,pairs[k])),maximum_error_au=float(errors[k]),
        reason='saved orders disagree with fresh contraction') for k in np.flatnonzero(~passed)]
    return dict(checked=len(pairs),maximum_error_au=float(np.max(errors,initial=0)),failures=failures)


def merge_checks(parts):
    return dict(checked=sum(p['checked'] for p in parts),maximum_error_au=max((p['maximum_error_au'] for p in parts),default=0.),
        failures=[r for p in parts for r in p['failures']])
