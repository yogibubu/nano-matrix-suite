"""Independent-pilot second-moment allocation with a defensive component."""
import numpy as np


def pilot_scores(group_mass,pilot_groups,ratios,intensity,defensive=.2,target_weights=None):
    mass=np.asarray(group_mass,float);groups=np.asarray(pilot_groups,int)
    values=np.asarray(ratios)*np.asarray(intensity)
    if not 0<defensive<1 or np.any(mass<0) or mass.sum()<=0 or not np.all(np.isfinite(values)):
        raise ValueError('finite pilot values and positive defensive mass required')
    fallback=float(np.sqrt(np.mean(values**2)));scores=np.zeros_like(mass)
    for g in range(len(mass)):
        selected=groups==g
        if target_weights is not None and selected.any():
            target_second=np.sum(np.asarray(target_weights)[selected]*np.asarray(ratios)[selected]*np.asarray(intensity)[selected]**2)/len(groups)
            scores[g]=np.sqrt(mass[g]*target_second)
        else:
            rms=float(np.sqrt(np.mean(values[selected]**2))) if selected.any() else fallback
            scores[g]=mass[g]*rms
    if not np.any(scores>0):scores=mass.copy()
    scores=(1-defensive)*scores/scores.sum()+defensive*mass/mass.sum()
    return scores
