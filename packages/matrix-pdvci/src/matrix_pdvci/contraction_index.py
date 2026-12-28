"""Exact incidence indexing for nonzero commutator contractions."""


def contraction_pairs(left_keys,right_keys,*,finite_support=False):
    """Yield candidate pairs in original order, without numerical screening.

    Scalar boson coefficients need an annihilator/creator overlap. Finite
    matrix coefficients additionally require pairs sharing a local axis,
    including zero boson contractions because those matrices may not commute.
    """
    right_keys=tuple(right_keys);creators={};annihilators={};locals_={}
    for j,key in enumerate(right_keys):
        a,b=key[:2]
        for axis,n in enumerate(a):
            if n:creators.setdefault(axis,[]).append(j)
        for axis,n in enumerate(b):
            if n:annihilators.setdefault(axis,[]).append(j)
        if finite_support:
            for axis in key[2]:locals_.setdefault(axis,[]).append(j)
    for i,key in enumerate(left_keys):
        a,b=key[:2];candidates=set()
        for axis,n in enumerate(b):
            if n:candidates.update(creators.get(axis,()))
        for axis,n in enumerate(a):
            if n:candidates.update(annihilators.get(axis,()))
        if finite_support:
            for axis in key[2]:candidates.update(locals_.get(axis,()))
        for j in sorted(candidates):yield i,j
