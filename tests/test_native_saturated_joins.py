"""Exact rank-saturated joins against an independent full-table enumeration."""
import numpy as np
from matrix_trinity.native_resonant_property import NativeResonantProperty,_saturated_product_groups,_DEGREES
from matrix_trinity.reduced_resonant_transitions import PairReducedField
from tests.test_trinity_reduced_transition_polynomials import _case


def test_saturated_joins_keep_every_signed_split_and_original_order():
    rng,tensors,_,_=_case(3,True)
    arrays=tuple(rng.normal(size=(2,)+(3,)*r) for r in (1,2,3))
    native=NativeResonantProperty(PairReducedField(*tensors,{},prepare_codes=False),*arrays)
    data=native.data
    for support,other in ((0,0),(0,2),(2,0),(0,3),(3,0),(1,2),(4,0)):
        left=data.shifts[data.offsets[support]:data.offsets[support+1]].astype(np.int64)
        right=data.shifts[data.offsets[other]:data.offsets[other+1]].astype(np.int64)
        targets=np.unique((left[:,None,:]+right[None,:,:]).reshape(-1,3),axis=0)
        targets=targets[np.abs(targets).sum(axis=1)==_DEGREES[support]+_DEGREES[other]]
        selected=targets[np.linspace(0,len(targets)-1,min(12,len(targets)),dtype=int)]
        other_shifts=set(map(tuple,right))
        for target in selected:
            expected=np.array([data.offsets[support]+i for i,s in enumerate(left) if tuple(target-s) in other_shifts],np.int64)
            np.testing.assert_array_equal(_saturated_product_groups(support,other,target,data),expected)
            # Force all hashes to collide: full-vector equality stays decisive.
            collided=data._replace(weights=np.zeros_like(data.weights),hashes=np.zeros_like(data.hashes))
            np.testing.assert_array_equal(_saturated_product_groups(support,other,target,collided),expected)
