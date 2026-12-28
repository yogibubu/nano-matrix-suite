"""Common translated correlation baths for fundamental/overtone targets.

This balances spectator correlation through the declared bath degree. It is
not an exact selection rule for anharmonic DVR modal functions; connected
spaces and physical convergence still require independent enlargement.
"""
import numpy as np


def translated_correlation_space(block_parents,groups,targets,bath_degree,*,maximum_states=100000):
    parents=tuple(np.asarray(p,int) for p in block_parents);groups=tuple(tuple(g) for g in groups)
    dimension=sum(map(len,groups))
    if sorted(sum(groups,()))!=list(range(dimension)):raise ValueError('parent groups must partition the normal modes')
    if any(p.ndim!=2 or p.shape[1]!=len(g) or np.any(p<0) for p,g in zip(parents,groups)):
        raise ValueError('nonnegative block harmonic-parent labels required')
    if bath_degree<0:raise ValueError('nonnegative correlation degree required')
    states=set()
    for target in targets:
        target=np.asarray(target,int)
        if target.shape!=(dimension,) or np.any(target<0):raise ValueError('invalid target parent')
        candidates=[]
        for p,g in zip(parents,groups):
            delta=p-target[list(g)][None,:]
            candidates.append([(level,int(np.sum(row))) for level,row in enumerate(delta) if np.all(row>=0)])
        def visit(prefix,remaining):
            b=len(prefix)
            if b==len(parents):
                states.add(tuple(prefix))
                if len(states)>maximum_states:raise MemoryError('translated bath exceeds its explicit candidate ceiling')
                return
            for level,weight in candidates[b]:
                if weight<=remaining:visit(prefix+[level],remaining-weight)
        visit([],bath_degree)
    return states
