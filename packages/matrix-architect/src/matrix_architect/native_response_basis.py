"""Model-only local-jet basis compression in a supplied ESALC-I geometry map."""
import numpy as np
from scipy.linalg import qr,svd

def select_native_local_jet_columns(response,geometry_at_displacement,transform,*,directions=16,step=.2,rank_tolerance=1e-5,seed=417,return_control_design=False):
    """Keep original supported functions spanning the local cubic/quartic jet.

    No QM targets, frequencies or Hessians are accepted. The caller provides
    the existing ESALC-I realization and coordinate map. Richardson differences
    apply only to cheap model gradients. No Cartesian polynomial is fitted.
    The complete chosen functions retain their periodicity and bond supports.
    """
    t=np.asarray(transform,float);rng=np.random.default_rng(seed)
    if t.ndim!=2 or not np.isfinite(t).all() or directions<1 or step<=0 or not 0<rank_tolerance<1:raise ValueError('Invalid model-jet design')
    _,g0,_=response.evaluate(geometry_at_displacement(np.zeros(t.shape[0])))
    rows=[]
    for _ in range(directions):
        d=rng.normal(size=t.shape[1]);d/=np.linalg.norm(d);even=[];odd=[]
        for scale in (1.,.5,.25):
            gp=response.evaluate(geometry_at_displacement(t@(step*scale*d)))[1]
            gm=response.evaluate(geometry_at_displacement(t@(-step*scale*d)))[1]
            even.append((gp+gm)/2-g0);odd.append((gp-gm)/2)
        rows.append((16*even[1]-even[0])/(3*step**2))
        q1=(odd[0]-2*odd[1])/(.75*step**3);q2=(odd[1]-2*odd[2])/(.75*(step/2)**3)
        rows.append((4*q2-q1)/3)
    a=np.vstack(rows);norm=np.linalg.norm(a,axis=0);selected=[];history=[]
    for order in range(1,5):
        pool=[i for i,t in enumerate(response.terms) if len(set(t[0]))==order and norm[i]>max(norm)*1e-10]
        if not pool:continue
        b=a[:,pool]/norm[pool]
        if selected:
            u,s,_=svd(a[:,selected]/norm[selected],full_matrices=False)
            u=u[:,s>s[0]*rank_tolerance];b-=u@(u.T@b)
        _,s,_=svd(b,full_matrices=False);rank=int(np.count_nonzero(s>rank_tolerance))
        _,_,piv=qr(b,mode='economic',pivoting=True);selected.extend(pool[i] for i in piv[:rank])
        history.append(dict(primitive_order=order,candidates=len(pool),additional_rank=rank))
    result=dict(columns=sorted(selected),history=history,model_only=True,QM_values_consumed=False,
        rank_tolerance=rank_tolerance,step=step,directions=directions,coordinate_space='supplied ESALC-I map')
    if return_control_design:result['control_design']=a
    return result


def select_observed_native_columns(weighted_design, term_supports, *, rank_tolerance=1e-5):
    """Post-fit redundancy reduction on available analytic E/G/H rows.

    Only the weighted design is consumed, never targets or frequencies.
    Lower primitive orders receive priority; selected columns remain native
    functions. The returned reduction requires refitting and consumer checks.
    It is not the model-only quotient used to select new electronic points.
    """
    a=np.asarray(weighted_design,float)
    if a.ndim!=2 or not all(a.shape) or not np.isfinite(a).all() or not 0<rank_tolerance<1:
        raise ValueError('Finite nonempty weighted response and rank tolerance required')
    supports=[frozenset(s) for s in term_supports]
    if len(supports)!=a.shape[1] or any(not s or len(s)>4 for s in supports):
        raise ValueError('Aligned one- to four-primitive supports required')
    norm=np.linalg.norm(a,axis=0);selected=[];history=[]
    for order in range(1,5):
        pool=[j for j,s in enumerate(supports) if len(s)==order and norm[j]>max(norm)*1e-12]
        if not pool:
            history.append(dict(primitive_order=order,candidate_terms=0,retained_terms=0));continue
        block=a[:,pool]/norm[pool]
        if selected:
            u,s,_=svd(a[:,selected]/norm[selected],full_matrices=False)
            u=u[:,s>s[0]*rank_tolerance]
            block-=u@(u.T@block)
        _,s,_=svd(block,full_matrices=False)
        rank=int(np.count_nonzero(s>rank_tolerance))
        _,_,piv=qr(block,mode='economic',pivoting=True)
        selected.extend(pool[j] for j in piv[:rank])
        history.append(dict(primitive_order=order,candidate_terms=len(pool),retained_terms=rank))
    return dict(columns=sorted(selected),history=history,targets_used=False,
                frequencies_used=False,requires_refit_and_validation=True)
