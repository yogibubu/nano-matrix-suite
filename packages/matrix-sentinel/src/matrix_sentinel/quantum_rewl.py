"""Replica-exchange windowed WL with separate frozen-bias measurement.

Every ladder is statistically independent. Exchanges occur only between
neighboring overlapping windows of the same ladder. All reported observables
come from the frozen stage, not from the adaptive WL trajectory.
"""
from dataclasses import dataclass
import hashlib
import numpy as np

from .quantum_thermal import _thermal_inputs,_positive_integer,_linear_envelope
from .quantum_wang_landau import _certified_polynomial_cutoff,_cubic_terms,_energy_cm,_cubic_energy
from .occupation_regularization import radial_tangent_scalar


def _logsumexp(a,axis=None):
    m=np.max(a,axis=axis,keepdims=True)
    finite=np.isfinite(m)
    shifted=np.full_like(a,-np.inf)
    np.subtract(a,m,out=shifted,where=np.broadcast_to(finite,a.shape))
    with np.errstate(divide='ignore'):
        out=np.where(finite,m+np.log(np.exp(shifted).sum(axis=axis,keepdims=True)),-np.inf)
    return np.squeeze(out,axis=axis)


def _harmonic_log_dos(nu,cutoff,bins,edge):
    """Generic quantized harmonic seed, corrected by the subsequent WL run."""
    count=np.zeros((cutoff+1,bins));count[0,0]=1.
    for frequency in nu:
        shift=max(1,int(np.rint(frequency*bins/edge)))
        if shift>=bins:continue
        for n in range(1,cutoff+1):count[n,shift:]+=count[n-1,:-shift]
    density=count.sum(axis=0)
    # Interpolate empty harmonic cells as a finite seed; never declare support.
    nz=np.flatnonzero(density)
    return np.interp(np.arange(bins),nz,np.log(density[nz]))


def _windows(bins,window_bins,overlap_bins):
    if window_bins>=bins:return np.array([[0,bins]],int)
    ranges=[];lo=0
    while True:
        hi=min(bins,lo+window_bins);ranges.append((lo,hi))
        if hi==bins:break
        lo=hi-overlap_bins
    return np.array(ranges,int)


def _rewl_energy(state,nu,x,levels,terms,eta):
    raw=_energy_cm(state,nu,x,levels)+_cubic_energy(state,terms)
    return radial_tangent_scalar(raw,float(state@(nu-np.diag(x))),eta)


def _seed_windows(nu,x,keys,cutoff,ranges,bins,edge,seed,mode_levels=None,regularization_eta=0.):
    """Bounded general energy-target walk; no molecule-specific state list."""
    rng=np.random.default_rng(seed);states=[];terms=keys
    previous=np.zeros(len(nu),int)
    for low,high in ranges:
        target=(low+high)/2*edge/bins
        state=previous.copy();en=_rewl_energy(state,nu,x,mode_levels,terms,regularization_eta)
        found=False
        for step in range(100000):
            b=min(bins-1,int(en*bins/edge))
            if low<=b<high and en<edge:
                found=True;break
            i=int(rng.integers(len(nu)));sign=int(rng.choice((-1,1)))
            candidate=state.copy();candidate[i]+=sign
            if candidate[i]<0 or candidate.sum()>cutoff:continue
            new=_rewl_energy(candidate,nu,x,mode_levels,terms,regularization_eta)
            scale=max(float(min(nu)),(high-low)*edge/bins/8)
            logratio=(abs(en-target)-abs(new-target))/scale
            if np.log(max(rng.random(),1e-300))<min(0.,logratio):state=candidate;en=new
        if not found:
            raise ValueError('cannot seed an energy window; use broader windows or a justified smaller energy range')
        states.append(state.copy());previous=state
    return np.array(states)


def _wham(histogram,biases,low,high,*,tolerance=1e-10,maximum_iterations=50000,
          normalization_count=None):
    """Frozen WHAM normalized by the isolated ground or full-domain state count."""
    rows,bins=histogram.shape;counts=histogram.sum(axis=1)
    if np.any(counts==0):raise ValueError('empty frozen window')
    active=histogram.sum(axis=0)>0
    if normalization_count is None and not active[0]:raise ValueError('ground bin not measured; enlarge frozen budget')
    if normalization_count is not None and normalization_count <= 0:
        raise ValueError('positive state count required for full-domain normalization')
    for r in range(rows-1):
        a,b=max(low[r],low[r+1]),min(high[r],high[r+1])
        if a<b and not np.any((histogram[r,a:b]>0)&(histogram[r+1,a:b]>0)):
            raise ValueError('frozen windows have no sampled overlap')
    potential=np.full((rows,bins),-np.inf)
    for r in range(rows):potential[r,low[r]:high[r]]=-biases[r,low[r]:high[r]]
    logh=np.full(bins,-np.inf);logh[active]=np.log(histogram[:,active].sum(axis=0))
    f=np.zeros(rows);converged=False
    for iteration in range(maximum_iterations):
        denom=_logsumexp(np.log(counts)[:,None]+f[:,None]+potential,axis=0)
        logg=logh-denom;logg[~active]=-np.inf
        new=-_logsumexp(logg[None,:]+potential,axis=1);new-=new[0]
        residual=max(abs(new-f))
        if residual<tolerance:
            f=new;converged=True;break
        # Damping stabilizes the coupled window-normalization fixed point when
        # coarse bins and uneven overlap make the undamped update oscillate.
        f=.5*new+.5*f
    if not converged:raise ValueError('frozen WHAM iteration did not converge')
    denom=_logsumexp(np.log(counts)[:,None]+f[:,None]+potential,axis=0)
    logg=logh-denom;logg[~active]=-np.inf
    if normalization_count is None:
        logg-=logg[0]
    else:
        from math import log
        logg+=log(normalization_count)-float(_logsumexp(logg))
    return np.exp(logg),dict(iterations=iteration+1,converged=True)


@dataclass(frozen=True)
class WindowedWangLandauResult:
    energy_bin_edges_cm: np.ndarray
    density_of_states: np.ndarray
    partition_sums: np.ndarray
    partition_standard_error: np.ndarray
    first_energy_sums: np.ndarray
    second_energy_sums: np.ndarray
    microcanonical_properties: dict
    window_ranges: np.ndarray
    diagnostics: dict
    checkpoint: dict


def sample_integer_windowed_wang_landau(fundamentals_cm,x_matrix_cm,*,inverse_temperatures,
        max_total_quanta,energy_bins=192,window_bins=None,overlap_fraction=.5,ladders=8,
        energy_max_cm=None,energy_tail_tolerance=1e-5,y_tensor_cm=None,
        adaptation_steps=2000000,measurement_steps=1000000,burn_in_steps=50000,
        block_steps=4096,minimum_visits_per_bin=10,flatness_fraction=.7,
        target_log_modification_factor=1e-4,partition_relative_standard_error=.01,seed=61453,adaptive_work=True,
        observable_stride=512,frozen_energy_weights=None,multi_quantum_move_probability=0.0,
        observables=None,resume=None,initial_log_density=None,mode_levels_cm=None,regularization_eta=None):
    """Parallel REWL with explicit status, resumable adaptation and frozen measure.

    Observable callbacks receive frozen-stage occupations sampled every
    ``observable_stride`` Markov steps. They are never called or accumulated
    during adaptation or burn-in. Ladder-resolved means are retained so
    independent-replica uncertainties can be estimated downstream.
    """
    nu,x,beta,y=_thermal_inputs(fundamentals_cm,x_matrix_cm,inverse_temperatures,y_tensor_cm)
    cap=_positive_integer(max_total_quanta,'max_total_quanta')
    bins=_positive_integer(energy_bins,'energy_bins',2);groups=_positive_integer(ladders,'ladders',2)
    adapt=_positive_integer(adaptation_steps,'adaptation_steps',0);measure=_positive_integer(measurement_steps,'measurement_steps',0)
    burn=_positive_integer(burn_in_steps,'burn_in_steps',0);block=_positive_integer(block_steps,'block_steps')
    observable_stride=_positive_integer(observable_stride,'observable_stride')
    if (isinstance(multi_quantum_move_probability,bool)
            or not np.isfinite(multi_quantum_move_probability)
            or not 0<=multi_quantum_move_probability<1):
        raise ValueError('multi_quantum_move_probability must be finite and in [0, 1)')
    if frozen_energy_weights is None:
        frozen_weights=np.ones(bins)
    else:
        frozen_weights=np.asarray(frozen_energy_weights,float)
        if frozen_weights.shape!=(bins,) or not np.all(np.isfinite(frozen_weights)) or np.any(frozen_weights<=0):
            raise ValueError('frozen_energy_weights must be a positive finite value for every energy bin')
        frozen_weights=frozen_weights/np.exp(np.mean(np.log(frozen_weights)))
    seed=_positive_integer(seed,'seed',0);_positive_integer(minimum_visits_per_bin,'minimum_visits_per_bin')
    if not 0<overlap_fraction<1 or not 0<flatness_fraction<1 or not np.isfinite(target_log_modification_factor) or target_log_modification_factor<=0:
        raise ValueError('valid overlap/flatness fractions and modification target required')
    if not np.isfinite(energy_tail_tolerance) or energy_tail_tolerance<=0:
        raise ValueError('positive energy tail tolerance required')
    if not np.isfinite(partition_relative_standard_error) or partition_relative_standard_error<=0:
        raise ValueError('positive partition sampling tolerance required')
    mode_levels=None if mode_levels_cm is None else np.asarray(mode_levels_cm,float)
    if mode_levels is not None and (
            mode_levels.shape!=(len(nu),cap+1) or not np.all(np.isfinite(mode_levels))
            or not np.allclose(mode_levels[:,0],0.,rtol=0,atol=1e-10)
            or not np.allclose(mode_levels[:,1],nu,rtol=0,atol=1e-8)):
        raise ValueError('mode-level table must preserve the ground/fundamental anchors')
    eta=0. if regularization_eta is None else float(regularization_eta)
    if regularization_eta is not None:
        if not np.isfinite(eta) or not 0<eta<.5 or y is not None or mode_levels is not None:
            raise ValueError('radial regularization requires 0<eta<1/2 and an unmodified quadratic occupation field')
        linear=nu-np.diag(x)
        if np.any(linear<=0):raise ValueError('positive linear occupation part required')
        a=(1-2*eta)*linear
        cutoff=cap
        upper=float(np.nextafter(cap*max(linear)+cap*cap*max(0.,float(np.max(x))),np.inf))
    else:
        cutoff,upper=_certified_polynomial_cutoff(nu,x,y,cap,mode_levels)
        if mode_levels is None:
            a=_linear_envelope(nu,x,y,cutoff)
        else:
            minimum_steps=np.min(np.diff(mode_levels,axis=1)[:,:cutoff],axis=1)
            a=_linear_envelope(minimum_steps,x-np.diag(np.diag(x)),y,cutoff)
    compiled_levels=np.empty((len(nu),0)) if mode_levels is None else mode_levels
    # Chernoff bound on discarded energy, with a deterministic Q>=1 denominator.
    b0=float(min(beta))/2
    logqa=-np.log1p(-np.exp(-b0*a)).sum()
    suggested=(logqa-np.log(energy_tail_tolerance))/(min(beta)-b0)
    edge=min(upper,suggested) if energy_max_cm is None else float(energy_max_cm)
    if not np.isfinite(edge) or edge<=min(nu) or edge>upper*(1+1e-10):
        raise ValueError('energy_max_cm must lie above first excitation and within the certified domain upper bound')
    edge=float(np.nextafter(edge,np.inf))
    if eta and min(a)*(cap+1)<=edge:
        raise ValueError('occupation cap must contain every state below the declared energy ceiling; increase max_total_quanta')
    if edge/bins>min(a if eta else nu):
        raise ValueError('energy grid must isolate the ground state; increase energy_bins')
    width=max(int(np.ceil(2*max(nu)*bins/edge)),8) if window_bins is None else _positive_integer(window_bins,'window_bins',2)
    width=min(width,bins);overlap=max(1,min(width-1,int(np.ceil(width*overlap_fraction))))
    ranges=_windows(bins,width,overlap);windows=len(ranges);replicas=groups*windows
    terms=_cubic_terms(y);keys=np.array([key for key,_ in terms],np.int64).reshape(-1,3);coeff=np.array([v for _,v in terms])
    moves=[tuple(sign if i==j else 0 for i in range(len(nu))) for j in range(len(nu)) for sign in (-1,1)]
    moves.extend(tuple(int(i==j)-int(i==k) for i in range(len(nu))) for k in range(len(nu)) for j in range(len(nu)) if j!=k)
    single_move_count=2*len(nu)
    base_move_count=len(moves)
    if multi_quantum_move_probability>0:
        moves.extend(tuple(2*sign if i==j else 0 for i in range(len(nu)))
                     for j in range(len(nu)) for sign in (-1,1))
        moves.extend(tuple(sign_i if i==j else sign_k if i==k else 0
                           for i in range(len(nu)))
                     for j in range(len(nu)) for k in range(j+1,len(nu))
                     for sign_i in (-1,1) for sign_k in (-1,1))
    moves=np.array(moves,np.int64)
    low=np.tile(ranges[:,0],groups);high=np.tile(ranges[:,1],groups)
    control=np.array([cutoff,bins,width,overlap,groups,edge,flatness_fraction,minimum_visits_per_bin,target_log_modification_factor,seed,block,int(adaptive_work),observable_stride,multi_quantum_move_probability],float)
    if eta:control=np.r_[control,eta]
    sig=hashlib.sha256(b''.join(v.tobytes() for v in [nu,x,beta,control,frozen_weights]+([] if y is None else [y])+([] if mode_levels is None else [mode_levels]))).hexdigest()
    if resume is None:
        base=_seed_windows(nu,x,terms,cutoff,ranges,bins,edge,seed,mode_levels,eta)
        states=np.tile(base,(groups,1));energies=np.array([_rewl_energy(s,nu,x,mode_levels,terms,eta) for s in states])
        initial=_harmonic_log_dos(nu,cutoff,bins,edge) if initial_log_density is None else np.asarray(initial_log_density,float)
        if initial.shape!=(bins,) or not np.all(np.isfinite(initial)):raise ValueError('finite initial log DOS on global bins required')
        biases=np.tile(initial,(replicas,1));factors=np.ones(replicas);refinements=np.zeros(replicas,np.int64);one_t=np.zeros(replicas,np.bool_)
        elapsed=np.zeros(replicas,np.int64);flat=np.zeros((replicas,bins),np.int64);adapt_hist=flat.copy();epoch=0
    else:
        if resume.get('signature')!=sig:raise ValueError('resume model/grid/algorithm signature differs')
        states=np.array(resume['states'],copy=True);energies=np.array(resume['energies'],copy=True);biases=np.array(resume['biases'],copy=True)
        factors=np.array(resume['factors'],copy=True);refinements=np.array(resume['refinements'],copy=True);one_t=np.array(resume['one_t'],copy=True)
        elapsed=np.array(resume['elapsed'],copy=True);flat=np.array(resume['flat_hist'],copy=True);adapt_hist=np.array(resume['adaptive_hist'],copy=True);epoch=int(resume['epoch'])
    prod_hist=np.zeros((replicas,bins),np.int64);moments=np.zeros((replicas,bins,len(beta),3));accepted=np.zeros(replicas,np.int64)
    move_attempts=np.zeros((replicas,2),np.int64);move_accepts=np.zeros((replicas,2),np.int64)
    swap_attempts=np.zeros(max(0,windows-1),np.int64);swap_accepts=swap_attempts.copy()
    from ._quantum_rewl_cpu import advance_replicas
    empty_observation_states=np.zeros((0,replicas,len(nu)),np.int64)
    empty_observation_bins=np.zeros((0,replicas),np.int64)
    def exchange():
        rng=np.random.default_rng(seed+epoch*7919)
        for g in range(groups):
            for w in range(epoch%2,windows-1,2):
                i=g*windows+w;j=i+1
                bi=min(bins-1,int(energies[i]*bins/edge));bj=min(bins-1,int(energies[j]*bins/edge))
                if low[i]<=bj<high[i] and low[j]<=bi<high[j]:
                    swap_attempts[w]+=1
                    logratio=biases[i,bi]+biases[j,bj]-biases[i,bj]-biases[j,bi]
                    if np.log(max(rng.random(),1e-300))<min(0.,logratio):
                        states[[i,j]]=states[[j,i]];energies[[i,j]]=energies[[j,i]];swap_accepts[w]+=1
    history=[];spent=np.zeros(replicas,np.int64)
    while np.any(spent<adapt) and not np.all(factors<=target_log_modification_factor):
        # Slow windows receive more proposals; frozen measurement uses equal work.
        scale=np.clip(factors/max(float(np.median(factors)),1e-300),.5,4.) if adaptive_work else np.ones(replicas)
        work=np.minimum(np.maximum(0,adapt-spent),np.maximum(1,(block*scale).astype(np.int64)))
        advance_replicas(states,energies,biases,low,high,moves,nu,x,keys,coeff,cutoff,edge,work,seed,epoch,True,flatness_fraction,minimum_visits_per_bin,1024,
            factors,refinements,one_t,elapsed,flat,adapt_hist,prod_hist,moments,beta,accepted,
            0,empty_observation_states,empty_observation_bins,single_move_count,base_move_count,
            multi_quantum_move_probability,move_attempts,move_accepts,compiled_levels,eta)
        spent+=work;exchange();epoch+=1
        if epoch%25==0:history.append(dict(epoch=epoch,maximum_factor=float(max(factors)),maximum_steps=int(max(elapsed)),minimum_refinements=int(min(refinements))))
    adapted=bool(np.all(factors<=target_log_modification_factor))
    frozen_energy_weights_applied=bool(resume is not None and resume.get('frozen_energy_weights_applied',False))
    if adapted and measure>0 and not frozen_energy_weights_applied:
        biases-=np.log(frozen_weights)[None,:]
        frozen_energy_weights_applied=True
    checkpoint=dict(signature=sig,states=states.copy(),energies=energies.copy(),biases=biases.copy(),factors=factors.copy(),refinements=refinements.copy(),one_t=one_t.copy(),elapsed=elapsed.copy(),flat_hist=flat.copy(),adaptive_hist=adapt_hist.copy(),epoch=epoch)
    checkpoint['frozen_energy_weights_applied']=frozen_energy_weights_applied
    properties={};property_counts=np.zeros(bins,np.int64)
    property_ladder_counts=np.zeros((groups,bins),np.int64)
    callbacks={} if observables is None else dict(observables)
    if not all(isinstance(k,str) and callable(f) for k,f in callbacks.items()):raise ValueError('named callable observable functions required')
    if callbacks and observable_stride>block:raise ValueError('observable_stride cannot exceed block_steps when observables are requested')
    completed=0
    continuing=resume is not None and resume.get('phase')=='frozen'
    if continuing:
        completed=int(resume['completed_measurement_steps'])
        if measure<completed:raise ValueError('measurement_steps cannot be below completed checkpoint work')
        if set(callbacks)!=set(resume['property_sums']):raise ValueError('resume requires the same named observable callbacks')
        prod_hist[:]=resume['production_hist'];moments[:]=resume['moments']
        property_counts[:]=resume['property_counts']
        properties={name:np.array(value,copy=True) for name,value in resume['property_sums'].items()}
        if 'property_ladder_counts' not in resume or 'property_ladder_sums' not in resume:
            raise ValueError('frozen checkpoint lacks ladder-resolved observables; restart the frozen measurement')
        property_ladder_counts[:]=resume['property_ladder_counts']
        property_ladder_sums={name:np.array(value,copy=True) for name,value in resume['property_ladder_sums'].items()}
    else:
        property_ladder_sums={}
    frozen_hash=hashlib.sha256(biases.tobytes()).hexdigest()
    if adapted and measure>0:
        for remaining,collect in [(0 if continuing else burn,False),(measure-completed,True)]:
            done=0
            while done<remaining:
                work=np.full(replicas,min(block,remaining-done),np.int64)
                observation_stride=observable_stride if collect and callbacks else 0
                observation_count=int(work[0])//observation_stride if observation_stride else 0
                observation_states=np.zeros((observation_count,replicas,len(nu)),np.int64)
                observation_bins=np.zeros((observation_count,replicas),np.int64)
                advance_replicas(states,energies,biases,low,high,moves,nu,x,keys,coeff,cutoff,edge,work,seed,epoch,False,flatness_fraction,minimum_visits_per_bin,1024,
                    factors,refinements,one_t,elapsed,flat,adapt_hist,prod_hist,moments,beta,accepted,
                    observation_stride,observation_states,observation_bins,single_move_count,base_move_count,
                    multi_quantum_move_probability,move_attempts,move_accepts,compiled_levels,eta)
                exchange();epoch+=1;done+=work[0]
                if not collect:
                    prod_hist[:]=0;moments[:]=0
                elif callbacks:
                    states_sampled=observation_states.reshape(-1,len(nu))
                    ib=observation_bins.reshape(-1)
                    replica_ladders=np.tile(np.repeat(np.arange(groups),windows),observation_count)
                    np.add.at(property_counts,ib,1)
                    np.add.at(property_ladder_counts,(replica_ladders,ib),1)
                    for name,fn in callbacks.items():
                        values=np.asarray(fn(states_sampled.copy()))
                        if values.ndim<1 or len(values)!=len(states_sampled) or not np.all(np.isfinite(values)):
                            raise ValueError('observable must return finite sample-first values')
                        if name not in properties:properties[name]=np.zeros((bins,)+values.shape[1:],dtype=np.result_type(values,complex))
                        if name not in property_ladder_sums:
                            property_ladder_sums[name]=np.zeros((groups,bins)+values.shape[1:],dtype=np.result_type(values,complex))
                        if properties[name].shape[1:]!=values.shape[1:]:raise ValueError('observable component shape changed')
                        np.add.at(properties[name],ib,values)
                        np.add.at(property_ladder_sums[name],(replica_ladders,ib),values)
    checkpoint.update(states=states.copy(),energies=energies.copy(),epoch=epoch,elapsed=elapsed.copy(),
        phase='frozen' if adapted and measure>0 else 'adaptive',completed_measurement_steps=measure if adapted else 0,
        production_hist=prod_hist.copy(),moments=moments.copy(),property_counts=property_counts.copy(),
        property_sums={name:value.copy() for name,value in properties.items()},
        property_ladder_counts=property_ladder_counts.copy(),
        property_ladder_sums={name:value.copy() for name,value in property_ladder_sums.items()})
    frozen_unchanged=hashlib.sha256(biases.tobytes()).hexdigest()==frozen_hash
    if not frozen_unchanged:raise ArithmeticError('measurement changed the frozen bias')
    density=np.full(bins,np.nan);part=np.full(len(beta),np.nan);se=part.copy();first=part.copy();second=part.copy();wham=[]
    group_dos_result=None
    measured=adapted and measure>0
    failure=None
    if measured:
        try:
            group_dos=[];group_moments=[]
            for g in range(groups):
                ids=slice(g*windows,(g+1)*windows)
                dos,diag=_wham(prod_hist[ids],biases[ids],low[ids],high[ids]);wham.append(diag)
                count=prod_hist[ids].sum(axis=0)
                sums=moments[ids].sum(axis=0)
                average=np.divide(sums,count[:,None,None],out=np.zeros_like(sums),where=count[:,None,None]>0)
                values=np.sum(dos[:,None,None]*average,axis=0)
                group_dos.append(dos);group_moments.append(values)
            group_dos_result=np.asarray(group_dos)
            group_moments=np.array(group_moments);density=np.mean(group_dos_result,axis=0);values=group_moments.mean(axis=0)
            part,first,second=values[:,0],values[:,1],values[:,2]
            se=group_moments[:,:,0].std(axis=0,ddof=1)/np.sqrt(groups)
        except ValueError as exc:
            measured=False;failure=str(exc)
    for name,values in properties.items():
        shape=(bins,)+(1,)*(values.ndim-1)
        ladder_shape=(groups,bins)+(1,)*(property_ladder_sums[name].ndim-2)
        properties[name]=dict(
            mean=np.divide(values,property_counts.reshape(shape),out=np.full_like(values,np.nan),where=property_counts.reshape(shape)>0),
            sample_count=property_counts.copy(),
            mean_by_ladder=np.divide(property_ladder_sums[name],property_ladder_counts.reshape(ladder_shape),
                out=np.full_like(property_ladder_sums[name],np.nan),where=property_ladder_counts.reshape(ladder_shape)>0),
            sample_count_by_ladder=property_ladder_counts.copy(),
            adaptive_samples_used=False)
    tail=np.exp(np.minimum(700.,logqa-(beta-b0)*edge)) if edge<upper else np.zeros(len(beta))
    range_certified=bool(np.all(tail<=energy_tail_tolerance*(1+1e-10)))
    return WindowedWangLandauResult(np.linspace(0,edge,bins+1),density,part,se,first,second,properties,ranges,dict(
        schema='matrix.sentinel.windowed_wang_landau.v1',regularization_eta=None if eta==0 else eta,coercive_lower_envelope_cm=a if eta else None,diagonal_mode_levels_supplied=mode_levels is not None,adaptation_converged=adapted,measurement_complete=measured,
        converged=bool(adapted and measured and range_certified and np.all(se/part<=partition_relative_standard_error)),
        energy_range_certified=range_certified,
        sampling_converged=bool(measured and np.all(se/part<=partition_relative_standard_error)),
        partition_relative_standard_error_tolerance=partition_relative_standard_error,previous_measurement_steps=completed,failure_reason=failure,ladders=groups,windows=windows,
        independent_errors_from_ladders=True,energy_tail_upper_bound=tail,physical_max_total_quanta=cutoff,
        requested_max_total_quanta=cap,energy_range_truncated=edge<upper,adaptation_steps_per_replica=spent,
        final_log_modification_factors=factors.copy(),refinement_counts=refinements.copy(),one_over_t=one_t.copy(),
        frozen_bias_unchanged=frozen_unchanged,adaptive_observations_used=False,measurement_steps_per_replica=measure if adapted else 0,
        burn_in_steps_per_replica=burn if adapted else 0,exchange_attempts=swap_attempts,exchange_accepts=swap_accepts,
        adaptive_work=bool(adaptive_work),adaptation_history=history,wham=wham,
        density_of_states_by_ladder=group_dos_result,seed=seed,
        frozen_energy_weights=frozen_weights,
        microcanonical_snapshot_stride=observable_stride,microcanonical_block_steps=block,
        initialization='harmonic' if initial_log_density is None else 'supplied',
        move_attempts_by_ladder=move_attempts.reshape(groups,windows,2).sum(axis=1),
        move_accepts_by_ladder=move_accepts.reshape(groups,windows,2).sum(axis=1),
        move_acceptance_by_ladder=np.divide(move_accepts.reshape(groups,windows,2).sum(axis=1),
            move_attempts.reshape(groups,windows,2).sum(axis=1),
            out=np.zeros((groups,2),float),where=move_attempts.reshape(groups,windows,2).sum(axis=1)>0),
        move_categories=['single_quantum_and_transfer','multi_quantum'],
        multi_quantum_move_probability=float(multi_quantum_move_probability)),checkpoint)
