"""Class-limited harmonic FC/HT sum over states with exact Gaussian recurrences."""
from __future__ import annotations
from functools import lru_cache
from itertools import combinations
import numpy as np
from .vibronic_harmonic import (orient_harmonic_model,harmonic_gaussian_generator,
    harmonic_strength_sum_rule,harmonic_thermal_factors)


def harmonic_vibronic_occupations(modes,maximum_quanta,maximum_class,*,maximum_states=100000):
    for value in (modes,maximum_quanta,maximum_class,maximum_states):
        if isinstance(value,bool) or not isinstance(value,int) or value<0:raise ValueError('integer occupation budgets required')
    if modes<1 or maximum_states<1:raise ValueError('positive mode count and state budget required')
    states=[(0,)*modes]
    def positive_partitions(total,count):
        if count==1:
            yield (total,);return
        for first in range(1,total-count+2):
            for rest in positive_partitions(total-first,count-1):yield (first,)+rest
    for total in range(1,maximum_quanta+1):
        for count in range(1,min(maximum_class,total,modes)+1):
            for active in combinations(range(modes),count):
                for values in positive_partitions(total,count):
                    if len(states)>=maximum_states:raise MemoryError('TI state budget exceeded; narrow classes/quanta or use TD')
                    row=[0]*modes
                    for mode,value in zip(active,values,strict=True):row[mode]=value
                    states.append(tuple(row))
    return states


def harmonic_vibronic_ti(model,*,temperature_K=0.,kind='absorption',operator='FCHT',
        maximum_initial_quanta=2,maximum_final_quanta=8,maximum_class=2,
        maximum_states=100000,maximum_transitions=100000,maximum_integrals=500000,
        minimum_strength_au2=0.,target_fraction=.999):
    """Compute a finite, explicitly qualified TI progression without renormalizing it."""
    source=model;model,direction=orient_harmonic_model(model,kind)
    rule=harmonic_strength_sum_rule(source,temperature_K,kind=kind,operator=operator)
    if not np.isfinite(minimum_strength_au2) or minimum_strength_au2<0 or not 0<target_fraction<=1:
        raise ValueError('nonnegative strength floor and target fraction in (0,1] required')
    for budget in (maximum_transitions,maximum_integrals):
        if isinstance(budget,bool) or not isinstance(budget,int) or budget<1:raise ValueError('positive TI transition/integral budgets required')
    for limit in (maximum_initial_quanta,maximum_final_quanta,maximum_class):
        if isinstance(limit,bool) or not isinstance(limit,int) or limit<0:raise ValueError('nonnegative integer quanta/class limits required')
    wi=model.initial_frequencies_cm;wf=model.final_frequencies_cm;n=len(wi)
    q=harmonic_thermal_factors(wi,temperature_K)
    initial=harmonic_vibronic_occupations(n,0 if temperature_K==0 else maximum_initial_quanta,maximum_class,maximum_states=maximum_states)
    final=harmonic_vibronic_occupations(n,maximum_final_quanta,maximum_class,maximum_states=maximum_states)
    initial.sort(key=lambda s:float(wi@np.asarray(s)));final.sort(key=lambda s:float(wf@np.asarray(s)))
    gaussian=harmonic_gaussian_generator(model);r=gaussian['linear'];matrix=gaussian['matrix']
    if gaussian['log_ground']<np.log(np.finfo(float).tiny)+4:
        raise FloatingPointError('TI ground overlap underflows; use the analytic TD formulation')
    ground=np.exp(gaussian['log_ground']);calls=0
    @lru_cache(maxsize=None)
    def integral(state):
        nonlocal calls
        calls+=1
        if calls>maximum_integrals:raise MemoryError('TI recurrence cache budget exceeded; reduce the requested state space')
        nonzero=[i for i,v in enumerate(state) if v]
        if not nonzero:return ground
        j=nonzero[0];previous=list(state);previous[j]-=1;previous=tuple(previous)
        value=r[j]*integral(previous)
        for k in nonzero:
            if not previous[k]:continue
            lower=list(previous);lower[k]-=1
            value+=matrix[j,k]*np.sqrt(previous[k])*integral(tuple(lower))
        return value/np.sqrt(state[j])
    populations=[float(np.prod(1-q)*np.prod([q[i]**v for i,v in enumerate(state)])) for state in initial]
    rows=[];totals=dict(FC=0.,HT=0.,interference=0.);evaluated=0;budget_exhausted=False;discarded=0.;computed_strength=0.
    for ni,population in zip(initial,populations,strict=True):
        if population==0:continue
        for nf in final:
            if evaluated>=maximum_transitions:budget_exhausted=True;break
            evaluated+=1;state=ni+nf;overlap=integral(state)
            fc=model.transition_dipole_au*overlap;ht=gaussian['ht_constant']*overlap
            for k,value in enumerate(state):
                if value:
                    lower=list(state);lower[k]-=1
                    ht=ht+gaussian['ht_linear'][:,k]*np.sqrt(value)*integral(tuple(lower))
            fcs=float(np.vdot(fc,fc).real);hts=float(np.vdot(ht,ht).real);cross=float(2*np.vdot(fc,ht).real)
            for name,value in [('FC',fcs),('HT',hts),('interference',cross)]:totals[name]+=population*value
            strength=fcs if operator=='FC' else hts if operator=='HT' else float(np.vdot(fc+ht,fc+ht).real)
            weighted=population*strength;computed_strength+=weighted
            if weighted<=minimum_strength_au2:discarded+=weighted;continue
            rows.append(dict(initial_quanta=list(ni),final_quanta=list(nf),
                wavenumber_cm=float(direction*(model.origin_cm+wf@np.array(nf)-wi@np.array(ni))),
                population=population,FC_overlap=float(overlap),FC_strength_au2=fcs,HT_strength_au2=hts,
                interference_au2=cross,strength_au2=strength,weighted_strength_au2=weighted))
        if budget_exhausted:break
    strength=computed_strength
    fraction=1. if rule['total']==0 and strength==0 else strength/rule['total']
    if fraction>1+1.e-7:raise RuntimeError('TI progression violates the exact harmonic total-strength sum rule')
    return dict(schema='matrix.trinity.harmonic_vibronic_ti.v1',kind=kind,operator=operator,
        origin_cm=float(direction*model.origin_cm),temperature_K=float(temperature_K),lines=rows,
        diagnostics=dict(initial_population_retained=float(sum(populations)),strength_sum_rule=rule,
            computed_strength_au2=float(strength),reported_strength_au2=float(strength-discarded),
            component_totals_au2=totals,captured_fraction=float(fraction),target_fraction=target_fraction,
            converged=bool(fraction>=target_fraction and not budget_exhausted),
            transition_budget_exhausted=budget_exhausted,evaluated_transitions=evaluated,
            cached_integrals=integral.cache_info().currsize,initial_states=len(initial),final_states=len(final),
            maximum_class=maximum_class,maximum_initial_quanta=maximum_initial_quanta,maximum_final_quanta=maximum_final_quanta),
        provenance=model.provenance,scope='harmonic two-state dipole strengths, not absolute cross sections; retained thermal populations and progression strengths are never renormalized')


__all__=['harmonic_vibronic_ti','harmonic_vibronic_occupations']
