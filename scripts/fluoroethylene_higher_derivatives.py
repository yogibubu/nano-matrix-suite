"""Higher jets identifiable from the EXISTING two-step single-axis stencil.

This is not a complete sextic force field. It determines F5 with at least
three repeated indices, F6 with four, D4 with three and D5 with four.
"""
from itertools import permutations
import json
import numpy as np


def extract_higher(root):
    values=json.loads((root/'acquired_derivatives.json').read_text())
    ref=json.loads((root/'reference.json').read_text());chars=np.array(ref['mode_reflection_characters'])
    center=values['vinyl_freq'];delta=.16**2-.08**2
    estimates={key:{} for key in ('F5','F6','D4','D5')}
    for k in range(12):
        responses={}
        for label,h in [('coarse',.16),('fine',.08)]:
            vm=values[f'{label}_q{k:02d}_m'];vp=values[f'{label}_q{k:02d}_p']
            for source,stem in [('hessian_cm','H'),('dipole_jacobian_debye','J')]:
                m,p,z=np.array(vm[source]),np.array(vp[source]),np.array(center[source])
                responses[label+stem+'odd']=(p-m)/(2*h)
                responses[label+stem+'even']=(p+m-2*z)/h**2
        f5=6*(responses['coarseHodd']-responses['fineHodd'])/delta
        f6=12*(responses['coarseHeven']-responses['fineHeven'])/delta
        d4=6*(responses['coarseJodd']-responses['fineJodd'])/delta
        d5=12*(responses['coarseJeven']-responses['fineJeven'])/delta
        for i in range(12):
            for j in range(12):
                for key,array,repeats in [('F5',f5,3),('F6',f6,4)]:
                    ids=tuple(sorted((i,j)+(k,)*repeats))
                    estimates[key].setdefault(ids,[]).append(array[i,j])
            for key,array,repeats in [('D4',d4,3),('D5',d5,4)]:
                ids=tuple(sorted((i,)+(k,)*repeats))
                estimates[key].setdefault(ids,[]).append(array[:,i])
    result={};record={}
    for key,degree,vector in [('F5',5,False),('F6',6,False),('D4',4,True),('D5',5,True)]:
        array=np.zeros(((3,) if vector else ())+(12,)*degree)
        for ids,items in estimates[key].items():
            mean=np.mean(items,axis=0);character=np.prod(chars[list(ids)])
            if vector:mean=mean*(np.array([1,1,-1])*character==1)
            elif character!=1:mean=0.
            for perm in set(permutations(ids)):array[(Ellipsis,)+perm]=mean
        result[key]=array
        record[key]=dict(identified_symmetric_modal_tuples=len(estimates[key]),
            coverage='at least '+str(3 if key in ('F5','D4') else 4)+' identical modal indices',
            other_terms='unacquired, not measured zero',maximum_absolute_derivative=float(abs(array).max()))
    return result,record
