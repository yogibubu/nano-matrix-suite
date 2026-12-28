"""Exact degree-bounded joins of two cubic oscillator supports."""
import numpy as np
from numba import njit
from matrix_trinity.native_resonant_property import _find,_product_groups


@njit
def _add_cubic_candidate(candidate,shift,data,found):
    left=0;right=0
    for mode in range(len(shift)):
        left+=abs(candidate[mode]);right+=abs(candidate[mode]-shift[mode])
        if left>3 or right>3:return
    if left%2!=1 or right%2!=1:return
    group=_find(0,candidate,data)
    if group>=0 and _find(0,shift-candidate,data)>=0:found.add(group)


@njit(nogil=True)
def cubic_product_groups(shift,data,memo):
    """Enumerate final-quanta splits plus at most (6-|shift|)/2 cancellations.

    No primitive cubic group is omitted. Sorting the resulting group indices
    retains the traversal/summation order of the original support scan.
    """
    degree=np.abs(shift).sum()
    if degree not in (2,4,6):return _product_groups(0,0,shift,data,memo)
    active=np.flatnonzero(shift);radices=np.abs(shift[active])+1
    count=1
    for value in radices:count*=value
    found=set([np.int64(-1)]);found.remove(np.int64(-1))
    for code in range(count):
        base=np.zeros(len(shift),np.int64);value=code;left=0
        for k in range(len(active)):
            amount=value%radices[k];value//=radices[k]
            base[active[k]]=amount if shift[active[k]]>0 else -amount;left+=amount
        right=degree-left
        if left>3 or right>3:continue
        spare=min(3-left,3-right)
        _add_cubic_candidate(base,shift,data,found)
        if spare>=1:
            for i in range(len(shift)):
                for sign_i in (-1,1):
                    base[i]+=sign_i;_add_cubic_candidate(base,shift,data,found);base[i]-=sign_i
        if spare>=2:
            for i in range(len(shift)):
                for j in range(i,len(shift)):
                    for sign_i in (-1,1):
                        for sign_j in (-1,1):
                            base[i]+=sign_i;base[j]+=sign_j
                            _add_cubic_candidate(base,shift,data,found)
                            base[i]-=sign_i;base[j]-=sign_j
    answer=np.empty(len(found),np.int64)
    for k,value in enumerate(found):answer[k]=value
    return np.sort(answer)
