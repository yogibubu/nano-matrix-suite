"""Observable-based three-tier selection in the finite H2CO TS model.

This is a TS-only demonstration, not independent IRC validation or full rates.
The previous derivative references remain immutable historical records.
"""
import json,time
import numpy as np
from validate_energy_quartics import (REPORT,MASSES,FormaldehydeSurface,modes,
    saddle_definition,FieldProvider,metric_jet,observables,serial)
from matrix_gf import classify_anharmonic_modes



def independent_gradient_quartic_check(provider,Q):
    # Four-gradient third derivative avoids subtracting an approximate H0.
    estimates=[]
    for h in [.06,.12]:
        values=[]
        for a in range(1,6):
            direction=np.eye(6)[a]*h
            derivative=(provider.gradient(2*direction)-2*provider.gradient(direction)
                        +2*provider.gradient(-direction)-provider.gradient(-2*direction))/(2*h**3)
            values.extend(derivative[i] for i in range(1,6) if i!=a)
        estimates.append(np.array(values))
    refined=(4*estimates[0]-estimates[1])/3
    reference=np.array([Q[i,a,a,a] for a in range(1,6) for i in range(1,6) if i!=a])
    return dict(maximum_error_cm=float(max(abs(refined-reference))),
                stencil='4 gradients per axis at one step; 6 unique gradients per axis for two-step refinement',
                steps=[.06,.12],reference_hessian_subtracted=False)


def run():
    start=time.perf_counter();pes=FormaldehydeSurface()
    source=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    xyz=np.array(source['saddle']['xyz_A']);freq,vectors=modes(pes,xyz,MASSES)
    definition=saddle_definition(xyz);fields=np.load(REPORT/'tiered_irc_fields.npz')
    out=dict(schema='matrix.anharmonic_mode_classes.validation.v1',machine='local laptop',
             hierarchy_reference='Barone, Lazzari, Mendolicchio, JCTC 2026, 22, 2453-2466; doi:10.1021/acs.jctc.5c02123',
             trial_definition='strict harmonic spectator projection; not the complete perturbative spectator convention of the source paper',
             criterion='two a priori budgets: 1%/1 cm^-1 and 0.1%/0.1 cm^-1; log-flux and ground diagonals',
             scope='TS finite six-state/action model only; independent IRC holdout required',charts={})
    for kind in ['cartesian','internal']:
        provider=FieldProvider(pes,xyz,freq,vectors,kind,definition)
        metric=metric_jet(provider.geometry,MASSES,6)
        full=provider.acquire(np.zeros(6),.04,primary=range(1,6))
        C=fields[f'{kind}_0_reference_C'];Q=fields[f'{kind}_0_reference_Q']
        cache={}
        def evaluate(index,c,q,tiers):
            key=(c.tobytes(),q.tobytes(),tuple(tiers['spectator_modes']) if tiers else ())
            if key in cache:return cache[key]
            trial_metric=metric
            if tiers is not None and tiers['spectator_modes']:
                spectator=set(tiers['spectator_modes']);G,G1,G2,scalar=metric
                jets=[]
                for source in [G1,G2]:
                    jet=source.copy()
                    for key in np.ndindex(jet.shape):
                        if sum(i!=0 for i in key)>=3 and set(key)&spectator:jet[key]=0.
                    jets.append(jet)
                trial_metric=(G,jets[0],jets[1],scalar)
            result=observables(provider,full,c,q,trial_metric)
            cache[key]=np.r_[result['log_finite_canonical_flux'],result['ground_diagonal_at_actions_cm']]
            return cache[key]
        plans={}
        for label,fraction,energy_tol in [('one_percent',.01,1.),('tenth_percent',.001,.1)]:
            tolerances=np.r_[np.full(4,np.log(1+fraction)),np.full(3,energy_tol)]
            plan=classify_anharmonic_modes([(C,Q)],evaluate,reaction_mode=0,absolute_tolerance=tolerances)
            plans[label]=plan
            print(kind,label,plan['primary_modes'],plan['auxiliary_modes'],plan['spectator_modes'],flush=True)
        scans=[provider.acquire(np.zeros(6),h,intermediate=range(1,6)) for h in [.06,.09]]
        mask=scans[0]['quartic_observed'].copy()
        for key in np.ndindex(mask.shape):
            mask[key]=bool(mask[key] and 0 not in key and len(set(key))==2)
        extrap=(.09**2*scans[0]['quartic']-.06**2*scans[1]['quartic'])/(.09**2-.06**2)
        plans['gradient_three_one_quartics_maximum_error_cm']=float(np.max(abs(extrap[mask]-Q[mask])))
        plans['independent_gradient_quartic_check']=independent_gradient_quartic_check(provider,Q)
        out['charts'][kind]=plans
    out['elapsed_s']=time.perf_counter()-start
    (REPORT/'three_tier_mode_classification.json').write_text(json.dumps(serial(out),indent=2)+'\n')
    return out

if __name__=='__main__':run()
