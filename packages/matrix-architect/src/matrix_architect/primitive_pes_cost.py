"""Cost-aware cached PES selection. Final independent values are never accepted.

Kernels, reference compensation and constrained fits retain their owners.
Candidate ranking sees analytic columns, never electronic target values.
"""
from dataclasses import dataclass
import numpy as np
from .primitive_pes_fit import fit_primitive_pes_hierarchy, PrimitivePESFit

@dataclass(frozen=True)
class PESCostPolicy:
    energy_scale: float = 1e-5
    gradient_scale: float = 1e-4
    hessian_scale: float = 1e-3
    eg_cost: float = 1.
    hessian_upgrade_cost: float = 10.
    rcond: float = 1e-5
    batch_size: int = 4
    minimum_points: int = 4
    confirmation_batches: int = 1
    maximum_hessian_upgrades: int = 0
    coefficient_prior_scale: float | None = None

    def __post_init__(self):
        if any(not np.isfinite(v) or v<=0 for v in (self.energy_scale,self.gradient_scale,
                self.hessian_scale,self.eg_cost,self.hessian_upgrade_cost,self.rcond)):
            raise ValueError('Positive finite scales, costs and rank tolerance required')
        if self.coefficient_prior_scale is not None and (not np.isfinite(self.coefficient_prior_scale) or self.coefficient_prior_scale<=0):raise ValueError('Invalid coefficient prior')
        if self.rcond>=1 or any(type(v)!=int or v<1 for v in (self.batch_size,self.minimum_points)) or type(self.confirmation_batches)!=int or self.confirmation_batches<0:
            raise ValueError('Invalid selection policy')
        if type(self.maximum_hessian_upgrades)!=int or self.maximum_hessian_upgrades<0:raise ValueError('Invalid Hessian upgrade budget')

def minimize_primitive_pes_cost(e,g,h,y,dy,ddy,supports, *, candidates, calibration,
        error_limits, policy=PESCostPolicy(), protected_groups=(), checkpoint=None, compression_control_design=None, maximum_relative_jet_change=.001):
    """Greedy information/cost acquisition followed by cumulative grouped refits.

    H upgrades require EG at that geometry. Cost units are declared estimates,
    not timings. Calibration is paid separately. A confirmation batch follows
    the first passing fit. Quotienting the model-only candidate response avoids
    fake information demand from redundant coefficient gauges. Only groups of
    three/four primitives are pruned. Functions must already contain complete
    symmetry orbits. No global optimum or new independent validation is claimed.
    """
    e,g,h,y,dy,ddy=map(lambda a:np.asarray(a,float),(e,g,h,y,dy,ddy))
    n,c=e.shape;pool=tuple(int(i) for i in candidates);cal=tuple(int(i) for i in calibration)
    if not pool or not cal or set(pool)&set(cal) or len(set(pool))!=len(pool) or len(set(cal))!=len(cal) or any(i<0 or i>=n for i in (*pool,*cal)):
        raise ValueError('Disjoint nonempty unique candidate/calibration partitions required')
    groups=tuple(tuple(sorted(set(s))) for s in supports)
    if len(groups)!=c:raise ValueError('Aligned primitive groups required')
    if not {'energy','gradient'}<=set(error_limits) or not set(error_limits)<={'energy','gradient','hessian'}:raise ValueError('Energy/gradient calibration limits required')
    for kind in error_limits:
        if any(not np.isfinite(error_limits[kind][v]) or error_limits[kind][v]<=0 for v in ('rms','maximum')):
            raise ValueError('Explicit finite physical calibration limits required')
    if 'hessian' not in error_limits:
        ddy=ddy.copy();ddy[list(cal)]=np.nan
    tri=np.triu_indices(g.shape[1]);blocks={}
    for i in pool:
        for kind in ('EG','H'):
            pieces=[]
            records=([(e[i][None,:],y[i:i+1],policy.energy_scale),(g[i],dy[i],policy.gradient_scale)] if kind=='EG' else [(h[i][tri],ddy[i][tri],policy.hessian_scale)])
            for a,b,scale in records:
                mask=np.isfinite(b)
                if mask.any():pieces.append(a[mask]/(scale*np.sqrt(mask.sum())))
            if pieces:blocks[i,kind]=np.vstack(pieces)
    allrows=np.vstack(list(blocks.values()));norm=np.linalg.norm(allrows,axis=0);norm[norm==0]=1.
    _,s,vt=np.linalg.svd(allrows/norm,full_matrices=False);rank=int(np.count_nonzero(s>s[0]*policy.rcond))
    if not rank:raise ValueError('No observable candidate response')
    basis=vt[:rank].T/s[:rank]
    grams={k:(a/norm@basis).T@(a/norm@basis) for k,a in blocks.items()}
    info=np.eye(rank)*1e-6;chosen=set();history=[];trials=[];active=np.arange(c);confirm=0
    controls=None if compression_control_design is None else np.asarray(compression_control_design,float)
    if controls is not None and (controls.ndim!=2 or controls.shape[1]!=c or not np.isfinite(controls).all()):raise ValueError('Aligned finite model-only control design required')
    if not np.isfinite(maximum_relative_jet_change) or maximum_relative_jet_change<=0:raise ValueError('Positive model-jet tolerance required')
    def control_change(proposal,baseline):
        if controls is None:return 0.
        return max(float(np.max(abs(controls@(f.coefficients-base.coefficients))))/max(float(np.max(abs(controls@base.coefficients)))*maximum_relative_jet_change,1e-15) for f,base in zip(proposal,baseline))
    def solve(columns):
        yy=y.copy();gg=dy.copy();hh=ddy.copy()
        for i in pool:
            if (i,'EG') not in chosen:yy[i]=np.nan;gg[i]=np.nan
            if (i,'H') not in chosen:hh[i]=np.nan
        hhdesign=(h[:,:,:,columns] if np.isfinite(hh).any() else np.broadcast_to(np.zeros((1,1,1,len(columns))),(*h.shape[:3],len(columns))))
        fits=fit_primitive_pes_hierarchy(e[:,columns],g[:,:,columns],hhdesign,yy,gg,hh,
            [groups[j] for j in columns],training_indices=sorted({i for i,k in chosen}),validation_indices=cal,
            energy_scale=policy.energy_scale,gradient_scale=policy.gradient_scale,
            hessian_scale=policy.hessian_scale,rcond=policy.rcond,coefficient_prior_scale=policy.coefficient_prior_scale)
        expanded=[]
        for fit in fits:
            coeff=np.zeros(c);coeff[columns]=fit.coefficients
            expanded.append(PrimitivePESFit(fit.level,coeff,fit.report))
        return tuple(expanded)
    def passes(fits):
        return all(kind in f.report['errors']['validation'] and all(
            f.report['errors']['validation'][kind][metric]<=limit for metric,limit in limits.items())
            for f in fits for kind,limits in error_limits.items())
    def save():
        if checkpoint:checkpoint(dict(acquisition=list(history),compression=list(trials)))
    fits=None;previous_batch=None
    while True:
        eligible=[k for k in blocks if k not in chosen and (k[1]=='EG' or (k[0],'EG') in chosen)]
        eligible=[k for k in eligible if k[1]!='H' or sum(t=='H' for _,t in chosen)<policy.maximum_hessian_upgrades]
        if not eligible:break
        inv=np.linalg.inv(info)
        def score(k):return float(np.einsum('ij,ji->',inv,grams[k]))/(policy.eg_cost if k[1]=='EG' else policy.hessian_upgrade_cost)
        key=max(eligible,key=lambda k:(score(k),-k[0],k[1]));value=score(key);chosen.add(key);info+=grams[key]
        history.append(dict(point=key[0],kind=key[1],information_per_cost=value))
        if len(chosen)%policy.batch_size or sum(k=='EG' for _,k in chosen)<policy.minimum_points:continue
        fits=solve(active);stability=(float('inf') if controls is not None and previous_batch is None else control_change(fits,previous_batch) if previous_batch is not None else 0.)
        ok=passes(fits) and stability<=1.;previous_batch=fits
        history[-1].update(model_jet_stable=stability<=1.,calibration_passed=ok,errors={f.level:f.report['errors']['validation'] for f in fits});save()
        confirm=confirm+1 if ok else 0
        if confirm>policy.confirmation_batches:break
    if fits is None or len(chosen)%policy.batch_size:fits=solve(active)
    if not passes(fits) or (controls is not None and confirm<=policy.confirmation_batches):
        save();return dict(accepted=False,reason='Calibration or model-jet stability bounds not met with available observations',fits=fits,acquisition=history,compression=trials,selected_eg=sorted(i for i,k in chosen if k=='EG'),selected_hessians=sorted(i for i,k in chosen if k=='H'))
    # Costly observation removal with cumulative refitting.
    acquired_fits=fits
    for key in sorted(chosen,key=lambda k:(-(policy.hessian_upgrade_cost if k[1]=='H' else policy.eg_cost),-k[0])):
        if key not in chosen or (key[1]=='EG' and (key[0],'H') in chosen):continue
        if key[1]=='EG' and sum(k=='EG' for _,k in chosen)<=policy.minimum_points:continue
        chosen.remove(key)
        try:proposal=solve(active);ok=passes(proposal) and control_change(proposal,acquired_fits)<=1.
        except ValueError:ok=False
        trials.append(dict(action='remove_observation',point=key[0],kind=key[1],accepted=ok))
        if ok:fits=proposal
        else:chosen.add(key)
        save()
    uncompressed_fits=fits
    jet_scales=None if controls is None else [max(float(np.max(abs(controls@f.coefficients))),1e-15)*maximum_relative_jet_change for f in uncompressed_fits]
    protect={tuple(sorted(set(s))) for s in protected_groups}
    removable={s for s in groups if len(s)>=3 and s not in protect}
    def importance(group):
        cols=[i for i,s in enumerate(groups) if s==group]
        return sum(float(np.linalg.norm(e[np.ix_(cal,cols)]@f.coefficients[cols])/policy.energy_scale+
            np.linalg.norm(np.einsum('ndk,k->nd',g[np.ix_(cal,np.arange(g.shape[1]),cols)],f.coefficients[cols]))/policy.gradient_scale) for f in fits)
    for group in sorted(removable,key=lambda s:(importance(s),s)):
        columns=np.array([j for j in active if groups[j]!=group],int)
        proposal=solve(columns);ok=passes(proposal)
        control_error=0. if controls is None else max(float(np.max(abs(controls@(f.coefficients-base.coefficients))))/scale for f,base,scale in zip(proposal,uncompressed_fits,jet_scales))
        ok=ok and control_error<=1.
        trials.append(dict(action='remove_coupling_group',primitives=list(group),accepted=ok,model_jet_error_in_tolerance_units=control_error))
        if ok:active=columns;fits=proposal
        save()
    return dict(accepted=True,fits=fits,uncompressed_fits=uncompressed_fits,selected_eg=sorted(i for i,k in chosen if k=='EG'),
        selected_hessians=sorted(i for i,k in chosen if k=='H'),retained_columns=active.tolist(),
        acquisition=history,compression=trials,resolved_rank=rank,
        estimated_acquisition_cost=sum(policy.eg_cost if k=='EG' else policy.hessian_upgrade_cost for i,k in chosen),
        calibration_points=len(cal),calibration_cost=len(cal)*(policy.eg_cost+(policy.hessian_upgrade_cost if 'hessian' in error_limits else 0.)),
        calibration_observables=list(error_limits),model_jet_compression_checked=controls is not None,maximum_relative_jet_change=maximum_relative_jet_change,
        global_minimum_proven=False,frequencies_used_as_targets=False,physical_field_adopted=False)
