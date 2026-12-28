"""Check the factored action with masked W1 and without a virtual cutoff."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from factor_fixed_first_order import first_order_action
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.reduced_resonant_transitions import PairReducedField


def test_factored_first_order_matches_independent_moments_with_fermi_masks():
    n=3
    w=np.array([209.,461.,677.])
    rng=np.random.default_rng(8)
    c=np.ones((n,)*3)*3.
    field=PairReducedField(w,c,np.zeros((n,)*4),np.zeros((n,)*3),np.zeros((n,)*4),{},
                           fermi_shifts=((-2,1,0),))
    prop=tuple(rng.normal(size=(2,)+(n,)*k) for k in (1,2,3))
    provider=NativeResonantProperty(field,*prop)
    initial=np.array([[0,0,0],[2,0,0],[1,0,2],[0,1,2]])
    final=np.array([s for s in product(range(4),repeat=3) if sum(s)<=4])
    ket=rng.normal(size=len(initial))+1j*rng.normal(size=len(initial))
    expected=sum(c*provider.lower_order_moments(np.repeat(row[None,:],len(final),axis=0),final)[:,1]
                 for row,c in zip(initial,ket))
    actual,meta=first_order_action(provider,initial,ket,final,workers=2)
    np.testing.assert_allclose(actual,expected,atol=2e-13,rtol=2e-12)
    assert meta['before']>len(final)
