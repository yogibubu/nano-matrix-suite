"""Exact supplied-field DD elements using an existing full native field table."""
import numpy as np
from matrix_trinity.native_resonant_property import _field_value



def supplied_dd_coupling(operator, field_provider, a, b, kind):
    """Same DD conventions as GVPT2EffectiveOperator without a quartic expansion.

    Both arguments must have been prepared from the same modalized field.
    The full native table supplies the direct potential/metric term; the
    Hamiltonian operator supplies its unchanged virtual-path partition and
    finite GDV remainders. No screening floor is imposed by this function.
    """
    np.testing.assert_allclose(operator.frequencies, field_provider.data.omega,
                               atol=1e-9, rtol=1e-12)
    return _supplied_dd_coupling(operator,field_provider,a,b,kind)


def _supplied_dd_coupling(operator,field_provider,a,b,kind):
    a = tuple(a); b = tuple(b)
    if kind not in {'1-1','2-2','1-3'} or a == b:
        raise ValueError('Distinct DD endpoints and their resonance kind required')
    n = np.asarray(a, np.int64); shift = np.subtract(b, a)
    direct = _field_value(1, n, shift, field_provider.data, np.zeros(1,np.int64),
                          1000000000, field_provider._field_cache())
    value = direct+operator.second_order(a,b)
    if abs(value.imag)>1e-6:
        raise ValueError('Supplied DD coupling is not real')
    value = value.real
    return float(value)


def supplied_coupling_batch(operator,field_provider,states,pairs,kinds,*,executor):
    """Validate the common modal frame once per packet, keeping scalar physics."""
    np.testing.assert_allclose(operator.frequencies,field_provider.data.omega,atol=1e-9,rtol=1e-12)
    states=np.asarray(states);pairs=np.asarray(pairs)
    if pairs.shape!=(len(kinds),2) or np.any(pairs<0) or np.any(pairs>=len(states)):
        raise ValueError('Matching coupling pairs and kinds required')
    def element(row):
        pair,kind=row;a,b=states[pair]
        if kind=='1-2':
            return float(_field_value(0,a,b-a,field_provider.data,np.zeros(1,np.int64),1000000000,field_provider._field_cache()).real)
        return _supplied_dd_coupling(operator,field_provider,tuple(a),tuple(b),kind)
    return np.asarray(list(executor.map(element,zip(pairs,kinds))))
