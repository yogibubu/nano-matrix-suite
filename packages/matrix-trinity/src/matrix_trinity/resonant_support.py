"""Occupation support for explicit resonant partners outside a root catalog.

Candidate generation is independent of molecule and does not select a coupling.
The caller evaluates its supplied operator and applies its declared criteria.
Existing occupation indices are preserved when support is enlarged.
"""
from itertools import combinations, combinations_with_replacement
import numpy as np


def resonance_replacements(frequencies, *, even_window_cm=100., cubic_shifts=()):
    """Index exact 1:1, 1:3, 2:2 and declared cubic changes by removals."""
    w=np.asarray(frequencies,float)
    if w.ndim!=1 or not len(w) or np.any(~np.isfinite(w)) or np.any(w<=0) or not np.isfinite(even_window_cm) or even_window_cm<0:
        raise ValueError('Positive finite frequencies and nonnegative finite window required')
    patterns={}
    def add(left,right,kind):
        left,right=tuple(sorted(left)),tuple(sorted(right))
        if set(left)&set(right):return
        patterns.setdefault(left,set()).add((right,kind))
        patterns.setdefault(right,set()).add((left,kind))
    for i,j in combinations(range(len(w)),2):
        if abs(w[i]-w[j])<=even_window_cm:add((i,),(j,),'1-1')
    triples=list(combinations_with_replacement(range(len(w)),3))
    energies=np.array([sum(w[list(ix)]) for ix in triples]);order=np.argsort(energies,kind='stable');energies=energies[order]
    for i in range(len(w)):
        lo,hi=np.searchsorted(energies,[w[i]-even_window_cm,w[i]+even_window_cm],side='left')
        hi=np.searchsorted(energies,w[i]+even_window_cm,side='right')
        for k in order[lo:hi]:add((i,),triples[k],'1-3')
    pairs=list(combinations_with_replacement(range(len(w)),2))
    energies=np.array([sum(w[list(ix)]) for ix in pairs]);order=np.argsort(energies,kind='stable');energies=energies[order]
    for pos,k in enumerate(order):
        stop=np.searchsorted(energies,energies[pos]+even_window_cm,side='right')
        for other in order[pos+1:stop]:add(pairs[k],pairs[other],'2-2')
    for shift in np.asarray(cubic_shifts,dtype=int).reshape(-1,len(w)):
        if np.abs(shift).sum()!=3 or set((int(np.maximum(shift,0).sum()),int(np.maximum(-shift,0).sum())))!={1,2}:
            raise ValueError('Declared cubic changes must be 1:2 patterns')
        add(tuple(np.repeat(np.flatnonzero(shift<0),-shift[shift<0])),
            tuple(np.repeat(np.flatnonzero(shift>0),shift[shift>0])),'1-2')
    return {key:tuple(sorted(value)) for key,value in patterns.items()}


def support_candidates(states, replacements, *, sources=None, external_only=False):
    """Return temporary occupations, pairs and kinds, without admitting states.

    Every valid changed-mode pattern is applied with the full occupied
    spectator. Temporary outside occupations are not part of the reference
    until an independently evaluated coupling selects them.
    """
    states=np.asarray(states)
    if states.ndim!=2 or np.any(states<0) or np.any(states!=np.floor(states)):
        raise ValueError('Nonnegative integer occupation catalog required')
    rows=[tuple(map(int,s)) for s in states];lookup={s:i for i,s in enumerate(rows)}
    if len(lookup)!=len(rows):raise ValueError('Duplicate occupation states')
    source_ids=range(len(rows)) if sources is None else list(sources)
    found={}
    for i in source_ids:
        if not 0<=i<len(states):raise ValueError('Invalid source occupation')
        state=rows[i];occupied=tuple(np.repeat(np.flatnonzero(state),np.asarray(state)[np.asarray(state)!=0]))
        for degree in (1,2,3):
            for removed in sorted(set(combinations(occupied,degree))):
                for added,kind in replacements.get(removed,()):
                    target=list(state)
                    for mode in removed:target[mode]-=1
                    for mode in added:target[mode]+=1
                    target=tuple(target);j=lookup.get(target)
                    if j is None:j=len(rows);lookup[target]=j;rows.append(target)
                    if external_only and j<len(states):continue
                    key=(min(i,j),max(i,j));previous=found.setdefault(key,kind)
                    if previous!=kind:raise ValueError('Ambiguous resonance pattern')
    keys=sorted(found)
    return np.asarray(rows,np.int64),np.asarray(keys,np.int64).reshape(-1,2),tuple(found[k] for k in keys)


def lower_closed_extension(states, additions, *, maximum_states=100000):
    """Append selected parents and all D1 lowering partners, preserving indices."""
    base=np.asarray(states,np.int64);rows=[tuple(map(int,s)) for s in base];seen=set(rows)
    if len(seen)!=len(rows) or np.any(base<0):raise ValueError('Distinct nonnegative occupations required')
    pending=[tuple(map(int,s)) for s in additions];extra=set()
    while pending:
        state=pending.pop()
        if len(state)!=base.shape[1] or min(state)<0:raise ValueError('Matching nonnegative occupation required')
        if state in seen:continue
        seen.add(state);extra.add(state)
        if len(seen)>maximum_states:raise MemoryError('Resonant support exceeds declared resource guard; no state was truncated')
        for mode in np.flatnonzero(state):
            lower=list(state);lower[mode]-=1;pending.append(tuple(lower))
    rows.extend(sorted(extra,key=lambda s:(sum(s),s)))
    return np.asarray(rows,np.int64)


def append_reference_states(reference, states, diagonal_cm):
    """Append unmixed diagonals; existing blocks, roots and indices stay intact."""
    states=np.asarray(states,np.int64);old=np.asarray(reference['states']);n=len(old)
    if states.shape[1:]!=old.shape[1:] or not np.array_equal(states[:n],old):
        raise ValueError('Existing occupations must be an unchanged prefix')
    diagonal=np.asarray(diagonal_cm,float)
    if diagonal.shape!=(len(states)-n,) or np.any(~np.isfinite(diagonal)):
        raise ValueError('Finite new deperturbed excitation diagonals required')
    out={key:np.array(reference[key],copy=True) for key in reference}
    out['states']=states.copy()
    for key in ('deperturbed_cm','energies_cm'):out[key]=np.r_[reference[key],diagonal]
    return out
