"""Diagonal dressing from a saved number-operator polynomial.

Only promoted diagonal terms are subtracted. Off-diagonal entries of the
commutator are not part of the saved anharmonicity matrix and cannot be
introduced by subtracting it. This module enumerates no vibrational states.
"""
from math import isfinite
from numbers import Integral


def subtract_promoted_diagonal(saved_x, promoted_correction, *, audit=None,
                               tolerance_cm=1e-7):
    """Return saved X minus diag([W,S_A]/2), modulo a constant.

    Keys are (creation occupations, annihilation occupations). ``audit`` may
    supply the full commutator for an independent check of the saved diagonal.
    Reference and promoted dictionaries are never modified.
    """
    if not isfinite(tolerance_cm) or tolerance_cm <= 0:
        raise ValueError('A positive finite dressing tolerance is required')
    dimensions=set()
    for polynomial in (saved_x,promoted_correction,*(() if audit is None else (audit,))):
        for key,value in polynomial.items():
            if (len(key)!=2 or not len(key[0]) or len(key[0])!=len(key[1])
                    or any(not isinstance(n,Integral) or isinstance(n,bool) or n<0 for row in key for n in row)
                    or not isfinite(complex(value).real) or not isfinite(complex(value).imag)):
                raise ValueError('Invalid normally ordered dressing coefficient')
            dimensions.add(len(key[0]))
    if len(dimensions)>1:raise ValueError('Dressing operators use different mode counts')
    if any(a!=b for a,b in saved_x):
        raise ValueError('The saved anharmonicity operator must be diagonal')
    if audit is not None:
        keys=set(saved_x)|{key for key in audit if key[0]==key[1]}
        error=max((abs(saved_x.get(k,0)-audit.get(k,0)) for k in keys if any(k[0])),default=0.)
        if error>tolerance_cm:
            raise ValueError(f'Contact operator disagrees with saved X ({error:.6g} cm^-1)')
    diagonal={key:value for key,value in promoted_correction.items() if key[0]==key[1]}
    out={}
    for key in set(saved_x)|set(diagonal):
        if not any(key[0]):continue
        value=complex(saved_x.get(key,0)-diagonal.get(key,0))
        if abs(value.imag)>tolerance_cm:raise ValueError('Diagonal dressing is not real')
        if value.real:out[key]=value.real
    return out
