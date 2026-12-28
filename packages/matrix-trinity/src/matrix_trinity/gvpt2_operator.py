"""Occupation-indexed GVPT2 operator with one fixed perturbative partition.

Diagonal and pair elements never depend on the currently selected support.
The legacy solver and target-directed refinement share these contractions.
"""
from __future__ import annotations

from itertools import combinations, combinations_with_replacement

import numpy as np

from .curvilinear_vpt2 import (
    _canonical_cubic_terms, _canonical_quartic_terms, _compiled_operator_couplings,
    _compiled_operator_matrix_element, _fermi_reduced_coupling,
    _modalize_sonic_field,
    _operator_terms_by_changed_modes, _quartic_expectation, _resonance_kind,
    _semidiagonal_quartic_edge_available,
)
from .resonance_screening import (
    COEFFICIENT_POLICIES, AUTOMATIC_GVPT2, IntensityResonanceCriteria, automatic_dd_selected,
    directed_cubic_numerators, martin_selected, pair_decision,
)


def property_fermi_partition(result, field, *, modalized=None):
    """Carry the declared fixed GDV partition into virtual property states.

    Explicit saved shifts take precedence. A solver result supplies its actual
    Hamiltonian profile; no profile is guessed from finite polyad membership.
    Occupation-dependent policies retain their existing explicit projectors.
    """
    explicit=getattr(result,'virtual_fermi_shifts',None)
    if explicit is not None:
        return dict(fermi_shifts=explicit,
                    fermi_numerical_zero_cm=getattr(result,'virtual_fermi_zero_cm',.01))
    profile=getattr(result,'diagnostics',{}).get('effective_operator_profile',{})
    if profile.get('resonance_policy')!='gdv':
        return {}
    workspace={} if modalized is None else {'modalized':modalized}
    operator=GVPT2EffectiveOperator(field,workspace=workspace,**profile)
    n=len(operator.frequencies);shifts=[];unit=np.eye(n,dtype=np.int64)
    # Every 1:2 pattern has disjoint added and removed modes. The reduced
    # coefficient fixes GDV selection; the actual matrix-element zero screen
    # is retained by PairReducedField at each queried occupation.
    for added in range(n):
        for left,right in combinations_with_replacement(range(n),2):
            if added in (left,right):continue
            gap=abs(operator.frequencies[added]-operator.frequencies[left]-operator.frequencies[right])
            if gap>operator.fermi_window:continue
            a=tuple(unit[left]+unit[right]);b=tuple(unit[added])
            if operator.resonant_fermi(a,b,1.):
                shift=tuple(np.subtract(b,a));shifts.extend((shift,tuple(-np.asarray(shift))))
    return dict(fermi_shifts=tuple(sorted(set(shifts))),fermi_numerical_zero_cm=operator.zero)


class GVPT2EffectiveOperator:
    def __init__(self, field, *, workspace=None, resonance_policy='gdv',
            fermi_window_cm=200.,dd_window_cm=100.,martin_threshold_cm=1.,
            dd_coupling_threshold_cm=None,allow_missing_quartic_dd=False,
            numerical_zero_cm=.01,denominator_tolerance_cm=1e-6,
            polyad_excluded_modes=(),resonance_criteria=None):
        if dd_coupling_threshold_cm is None:
            dd_coupling_threshold_cm=10. if resonance_policy=='yang_bloino' else 3.
        if resonance_policy not in {'auto','all','fermi','fermi_auto','gdv','gdv_legacy','intensity','yang_bloino','none'}:
            raise ValueError('unsupported GVPT2 operator resonance policy')
        if resonance_criteria is not None and resonance_policy not in COEFFICIENT_POLICIES:
            raise ValueError('resonance_criteria requires the intensity resonance policy')
        if allow_missing_quartic_dd and resonance_policy not in AUTOMATIC_GVPT2:
            raise ValueError('allow_missing_quartic_dd requires an automatic GVPT2 policy')
        limits=(fermi_window_cm,dd_window_cm,martin_threshold_cm,numerical_zero_cm,
                denominator_tolerance_cm,dd_coupling_threshold_cm)
        if any(not np.isfinite(v) or v<0 for v in limits) or denominator_tolerance_cm==0:
            raise ValueError('GVPT2 operator thresholds must be finite and nonnegative')
        self.field=field
        self.workspace={} if workspace is None else workspace
        self.policy=resonance_policy
        self.fermi_window=float(fermi_window_cm)
        self.dd_window=float(dd_window_cm)
        self.martin=float(martin_threshold_cm)
        self.dd_coupling_threshold=float(dd_coupling_threshold_cm)
        self.allow_missing_quartic_dd=allow_missing_quartic_dd
        self.dd_threshold=self.dd_coupling_threshold
        self.zero=float(numerical_zero_cm)
        self.denominator_tolerance=float(denominator_tolerance_cm)
        self.excluded=tuple(polyad_excluded_modes)
        self.criteria=IntensityResonanceCriteria.from_options(resonance_criteria)
        profile=(resonance_policy,self.fermi_window,self.dd_window,self.martin,self.zero,
                 self.dd_coupling_threshold,self.allow_missing_quartic_dd,
                 self.denominator_tolerance,self.excluded,tuple(sorted((resonance_criteria or {}).items())))
        if self.workspace.get('effective_operator_profile',profile)!=profile:
            raise ValueError('GVPT2 workspace cannot mix different operator profiles')
        self.workspace['effective_operator_profile']=profile
        if 'modalized' not in self.workspace:
            self.workspace['modalized']=_modalize_sonic_field(field)
        self.frequencies,_,self.f3,self.f4,self.g1,self.g2=self.workspace['modalized']
        if 'cubic_terms' not in self.workspace:
            self.workspace['cubic_terms']=_canonical_cubic_terms(self.f3,self.g1,0.)
        self.terms3=self.workspace['cubic_terms']
        self.cubic_cache=self.workspace.setdefault('cubic_couplings',{})
        self.energy_cache=self.workspace.setdefault('occupation_harmonic_energies',{})
        self.screen_cache=self.workspace.setdefault('fermi_operator_patterns',{})
        self.dd_cache=self.workspace.setdefault('effective_dd_elements',{})
        self.diagonal_cache=self.workspace.setdefault('effective_diagonal_elements',{})
        self.pool={}

    def harmonic(self,state):
        if state not in self.energy_cache:
            self.energy_cache[state]=float(np.dot(self.frequencies,state))
        return self.energy_cache[state]

    def cubic(self,state,*,retain=True):
        if state in self.cubic_cache:
            return self.cubic_cache[state]
        value=_compiled_operator_couplings(state,self.terms3)
        if retain:
            self.cubic_cache[state]=value
        return value

    def resonant_fermi(self,a,b,coupling):
        if abs(coupling)<self.zero:
            return False
        pattern=tuple((i,x-y) for i,(x,y) in enumerate(zip(a,b)) if x!=y)
        left=sum(max(v,0) for _,v in pattern)
        right=sum(max(-v,0) for _,v in pattern)
        if {left,right}!={1,2}:
            return False
        if self.policy in {'all','fermi'}:
            return True
        if self.policy=='none':
            return False
        if self.policy in COEFFICIENT_POLICIES:
            if any(a[i] or b[i] for i in self.excluded):
                return False
            gap=abs(self.harmonic(a)-self.harmonic(b))
            return gap<=self.fermi_window and pair_decision(kind='1-2',gap_cm=gap,
                coupling_cm=abs(coupling),numerators_cm=None,criteria=self.criteria,
                denominator_tolerance_cm=self.denominator_tolerance,numerical_zero_cm=self.zero,
                policy=self.policy,martin_threshold_cm=self.martin)['decision']=='accepted'
        if left!=1:
            pattern=tuple((i,-v) for i,v in pattern)
        if pattern not in self.screen_cache:
            gap=abs(sum(self.frequencies[i]*v for i,v in pattern))
            reduced=abs(_fermi_reduced_coupling(a,b,self.f3,self.g1))
            accepted = martin_selected(
                gap, reduced, window_cm=self.fermi_window, threshold_cm=self.martin)
            if self.policy == "gdv_legacy":
                mixing = reduced / max(gap, self.denominator_tolerance)
                accepted = accepted or (gap <= self.fermi_window and mixing >= 0.1)
            self.screen_cache[pattern]=bool(accepted)
        return self.screen_cache[pattern]

    def directed_second(self,a,b):
        cache=self.workspace.setdefault('directed_second_order',{})
        if (a,b) not in cache:
            cache[(a,b)]=directed_cubic_numerators(a,b,self.frequencies,
                self.cubic(a,retain=False),self.cubic(b,retain=False),self.resonant_fermi,
                denominator_tolerance_cm=self.denominator_tolerance,
                regularize_fermi=self.policy=="yang_bloino" and a!=b)
        return cache[(a,b)]

    def second_order(self,a,b):
        if self.policy in COEFFICIENT_POLICIES:
            forward,reverse=self.directed_second(a,b)
            return (np.conjugate(forward)+reverse)/2
        cache=self.workspace.setdefault('second_order',{})
        if (a,b) in cache:
            return cache[(a,b)]
        if (b,a) in cache:
            return np.conjugate(cache[(b,a)])
        ca=self.cubic(a,retain=False)
        cb=ca if a==b else self.cubic(b,retain=False)
        value=0j
        for intermediate in ca.keys() & cb.keys():
            va,vb=ca[intermediate],cb[intermediate]
            er = self.harmonic(intermediate)
            inverse_sum = 0.0
            # A selected Fermi leg has no perturbative denominator.
            # The other leg can still contribute to the symmetric element.
            for state, coupling in ((a, va), (b, vb)):
                if self.resonant_fermi(state, intermediate, coupling):
                    continue
                gap = self.harmonic(state) - er
                if abs(gap) <= self.denominator_tolerance:
                    if abs(va * vb) > self.zero**2:
                        raise ValueError(f'unresolved SONIC GVPT2 denominator for {a}, {b}, {intermediate}')
                    continue
                inverse_sum += 1.0 / gap
            value += 0.5 * np.conjugate(va) * vb * inverse_sum
        cache[(a,b)]=value
        return value

    def diagonal(self,state):
        if state not in self.diagonal_cache:
            quartic=self.workspace.setdefault('quartic_diagonal',{})
            if state not in quartic:
                quartic[state]=_quartic_expectation(state,self.f4,self.g2,self.field.pseudopotential_cm,0.)
            self.diagonal_cache[state]=self.harmonic(state)+quartic[state]+self.second_order(state,state).real
        return self.diagonal_cache[state]

    def dd_coupling(self,a,b,kind):
        key=(a,b,kind)
        if key in self.dd_cache:
            return self.dd_cache[key]
        if 'quartic_terms' not in self.workspace:
            self.workspace['quartic_terms']=_canonical_quartic_terms(self.f4,self.g2)
        if 'quartic_term_index' not in self.workspace:
            self.workspace['quartic_term_index']=_operator_terms_by_changed_modes(self.workspace['quartic_terms'])
        value=_compiled_operator_matrix_element(b,a,self.workspace['quartic_terms'],
            self.workspace['quartic_term_index'])+self.second_order(a,b)
        if abs(value.imag)>1e-6:
            raise ValueError('SONIC GVPT2 effective Hamiltonian is not real')
        coupling=value.real
        self.dd_cache[key]=float(coupling)
        self.dd_cache[(b,a,kind)]=float(coupling)
        return float(coupling)

    def dd_decision(self, a, b, kind, coupling):
        """Use the same pair decision in full and target-directed polyads."""
        forward, reverse = self.directed_second(a, b)
        difference = (forward - np.conjugate(reverse)) / 2
        numerators = (coupling + difference, coupling - np.conjugate(difference))
        decision = pair_decision(
            kind=kind, gap_cm=abs(self.harmonic(a) - self.harmonic(b)),
            coupling_cm=coupling, numerators_cm=numerators, criteria=self.criteria,
            denominator_tolerance_cm=self.denominator_tolerance, numerical_zero_cm=self.zero,
            policy=self.policy, dd_coupling_threshold_cm=self.dd_threshold,
        )
        decision["numerator_forward_cm"] = float(np.real(numerators[0]))
        decision["numerator_reverse_cm"] = float(np.real(numerators[1]))
        return decision

    def coupling(self,a,b,*,reduced_polynomial=False):
        if a==b:
            return self.diagonal(a)
        if any(a[i] or b[i] for i in self.excluded):
            return 0.
        kind=_resonance_kind(a,b)
        if kind=='1-2':
            value=self.cubic(a,retain=False).get(b,0j)
            return value.conjugate() if self.resonant_fermi(a,b,value) else 0.
        if self.policy in {'none','fermi','fermi_auto'} or kind not in {'1-1','2-2','1-3'}:
            return 0.
        gap=abs(self.harmonic(a)-self.harmonic(b))
        if gap>self.dd_window or self.policy in AUTOMATIC_GVPT2 and gap==self.dd_window:
            return 0.
        if (self.field.quartic_coverage!='complete'
                and not (reduced_polynomial or self.allow_missing_quartic_dd)
                and not _semidiagonal_quartic_edge_available(a,b,kind)):
            return 0.
        value=self.dd_coupling(a,b,kind)
        if self.policy in AUTOMATIC_GVPT2 and not automatic_dd_selected(
            gap, value, window_cm=self.dd_window, threshold_cm=self.dd_coupling_threshold
        ):
            return 0.
        if self.policy == "yang_bloino" and self.dd_decision(a, b, kind, value)["decision"] != "accepted":
            return 0.
        return value if abs(value)>=self.zero else 0.

    def _pool(self,order):
        if order not in self.pool:
            indices=list(combinations_with_replacement(range(len(self.frequencies)),order))
            energies=np.array([sum(self.frequencies[i] for i in item) for item in indices])
            sort=np.argsort(energies,kind='stable')
            self.pool[order]=(energies[sort],[indices[i] for i in sort])
        return self.pool[order]

    def neighbors(self,state):
        result=set()
        for target,value in self.cubic(state).items():
            if self.resonant_fermi(state,target,value):
                result.add(target)
        if self.policy in {'none','fermi','fermi_auto'}:
            return result
        occupied=tuple(i for i,count in enumerate(state) for _ in range(count))
        for removed_count,added_count in ((1,1),(2,2),(1,3),(3,1)):
            energies,additions=self._pool(added_count)
            for removed in sorted(set(combinations(occupied,removed_count))):
                energy=sum(self.frequencies[i] for i in removed)
                first=np.searchsorted(energies,energy-self.dd_window,side='left')
                stop=np.searchsorted(energies,energy+self.dd_window,side='right')
                for added in additions[first:stop]:
                    trial=list(state)
                    for i in removed: trial[i]-=1
                    for i in added: trial[i]+=1
                    target=tuple(trial)
                    if target!=state and _resonance_kind(state,target) in {'1-1','2-2','1-3'}:
                        result.add(target)
        return result
