"""Restore the existing pole-first remainder without repacking a zero-metric field.

This helper accepts already modal tensors and the immutable prepared provider.
It reproduces NativeResonantProperty.from_gvpt2's zero-G1/G2 branch. Other
metrics require the complete upstream constructor, rather than a fallback.
"""
import numpy as np
from matrix_trinity.gvpt2_spectroscopy import _rectilinear_dvpt2_fundamental_mechanical
from matrix_trinity.native_resonant_property import _orders


def bind_prepared_cold(provider, modal, derivatives):
    omega,_,f3,f4,g1,g2=modal
    if np.any(g1) or np.any(g2):
        raise ValueError('Prepared cold restoration requires explicitly zero metric derivatives')
    np.testing.assert_allclose(omega,provider.data.omega,atol=1e-6,rtol=1e-9)
    arrays=(derivatives.first,derivatives.second,derivatives.third)
    if any(a.shape!=(provider.components,)+(len(omega),)*rank or not np.all(np.isfinite(a)) for rank,a in enumerate(arrays,1)):
        raise ValueError('Finite modal derivatives matching the prepared operator required')
    electrical_free=[j for j in range(provider.components) if not np.any(arrays[1][j]) and not np.any(arrays[2][j])]
    mechanical_rows=[next((j for j in electrical_free if np.array_equal(row,arrays[0][j])), -2 if not np.any(row) else -1) for row in arrays[0]]
    # Packed masks omit the self partner; the pole-first formula includes it.
    exclusions={}
    for i in np.flatnonzero(provider.data.mask_states.sum(axis=1)==1):
        n=tuple(map(int,provider.data.mask_states[i]))
        partners=provider.data.mask_targets[provider.data.mask_offsets[i]:provider.data.mask_offsets[i+1]]
        exclusions[n]=frozenset((n,*map(tuple,partners)))
    corrections={}
    def cold(initial,final,values):
        for i,(n,f) in enumerate(zip(initial,final)):
            if np.sum(n) or np.sum(f)!=1 or len(exclusions.get(tuple(f),()))<=1:continue
            mode=int(np.argmax(f))
            if mode not in corrections:
                if -1 not in mechanical_rows:
                    generic=np.array([0j if j==-2 else values[i,2,j] for j in mechanical_rows])
                else:
                    generic_values,calls=_orders(n[None,:],f[None,:],provider.data._replace(include_electrical=False),provider.maximum_work,provider._field_cache())
                    generic=generic_values[0,2];provider.last_work[i]+=int(calls[0])
                if provider.last_work[i]>provider.maximum_work:
                    raise MemoryError('Native work budget exceeded including the cold remainder')
                collected=_rectilinear_dvpt2_fundamental_mechanical(omega,f3,f4,arrays[0],mode,exclusions)
                corrections[mode]=collected-generic
            values[i,2]+=corrections[mode]
    provider._cold_correction=cold
    return dict(resonant_fundamentals=len(exclusions),metric_first_zero=True,metric_second_zero=True)
