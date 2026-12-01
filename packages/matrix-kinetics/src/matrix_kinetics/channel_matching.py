"""Grouped channel-dependent local-core planning without state removal.

A nonpositive local action slope diagnoses a failed saddle representation,
not a physically absent reactive channel. Such states require an independently
supplied SCT path. The action-domain test is a quadratic-term control, not a
proof that all higher perturbative orders converge.
"""
import numpy as np


def plan_channel_matching(occupations, energies_cm, slopes_cm, action_quadratic_cm,
        *, reference_slope_cm, path_available, energy_bin_cm=1000.,
        coupling_bin_width=.25, maximum_quadratic_ratio=.25,
        inner_action_fraction=.2):
    arrays=[occupations,energies_cm,slopes_cm,action_quadratic_cm]
    if any(np.iscomplexobj(x) for x in arrays):raise ValueError('real occupation and channel data required')
    n=np.asarray(occupations);a,b,c=[np.asarray(x,float) for x in arrays[1:]]
    available=np.asarray(path_available)
    if (n.ndim!=2 or n.dtype.kind not in 'iu' or np.any(n<0) or len(np.unique(n,axis=0))!=len(n)
            or any(x.shape!=(len(n),) or not np.all(np.isfinite(x)) for x in [a,b,c])
            or available.dtype.kind!='b' or available.shape!=(len(n),)):
        raise ValueError('distinct integer occupations and finite matching channel arrays required')
    scalars=[reference_slope_cm,energy_bin_cm,coupling_bin_width,maximum_quadratic_ratio,inner_action_fraction]
    if (not all(np.isfinite(x) and x>0 for x in scalars)
            or maximum_quadratic_ratio>=.5 or inner_action_fraction>=1):
        raise ValueError('positive controls, quadratic ratio below one half and inner fraction below one required')
    ground=np.flatnonzero(np.all(n==0,axis=1))
    if len(ground)!=1:raise ValueError('one vacuum occupation required')
    excitation=a-a[ground[0]]
    if np.any(excitation<-1e-7):raise ValueError('occupation energies must not lie below the declared vacuum')
    coupling=abs(b-reference_slope_cm)/reference_slope_cm
    bins=np.column_stack([np.floor(np.maximum(excitation,0)/energy_bin_cm).astype(int),
        np.floor(coupling/coupling_bin_width).astype(int)])
    local=(b>0)&(c>0)&available
    route=np.full(len(n),'unresolved_no_path',dtype='<U32')
    route[available]='sct_path_only';route[local]='sctst_sct'
    inner=np.full(len(n),np.nan);outer=inner.copy();radius=inner.copy();groups=[]
    # Group planning shares the smallest admissible action radius. Energies
    # and transmission probabilities remain individual, never averaged.
    for key in sorted(set(map(tuple,bins[local]))):
        ids=np.flatnonzero(local&np.all(bins==key,axis=1))
        action=float(np.min(maximum_quadratic_ratio*b[ids]/c[ids]))
        r=c[ids]*action/b[ids]
        outer[ids]=4*r*(1-r)
        ri=inner_action_fraction*r
        inner[ids]=4*ri*(1-ri);radius[ids]=action
        groups.append(dict(energy_bin=int(key[0]),coupling_bin=int(key[1]),indices=ids,
            shared_negative_action_radius=action,minimum_endpoint_slope_cm=float(min(b[ids]-2*c[ids]*action))))
    return dict(schema='matrix.kinetics.channel_matching_plan.v1',routes=route,
        inner_drop_fraction=inner,outer_drop_fraction=outer,
        negative_action_radius=radius,relative_reactive_coupling=coupling,bins=bins,groups=groups,
        local_core_mask=local,nonpositive_slope_mask=b<=0,
        recovered_by_path_mask=available&~local,unresolved_mask=~available,
        states_removed=False,slopes_modified=False,physical_absence_inferred=False,
        group_representative_transmission_used=False,
        criterion='|C I|/B <= eta and B+2CI>0 on the local core; finite supplied path outside',
        controls=dict(energy_bin_cm=energy_bin_cm,coupling_bin_width=coupling_bin_width,
            maximum_quadratic_ratio=maximum_quadratic_ratio,inner_action_fraction=inner_action_fraction))
