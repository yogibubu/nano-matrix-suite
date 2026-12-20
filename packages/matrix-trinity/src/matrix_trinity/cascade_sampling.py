"""Independent residual packets for coherent statistical emission estimates.

The control packet is deterministic. Two independent unbiased residual packets
are multiplied across replicas, preserving interference without the positive
self-variance bias of squaring a sampled amplitude. Individual estimates may
be negative and are never silently clipped into physical rates.
"""
import numpy as np
from .quantum_dynamics import EINSTEIN_PER_CM3_AU2


def independent_packet_rates(control, first_residual, second_residual, gaps_cm):
    """Return an unbiased rate estimator when the two residual draws are independent.

    Rows are lower eigenstates, six columns are coherent M+E/M Cartesian
    amplitudes, already summed over perturbative orders. This estimator is not
    a complete positive source column and must not be used directly in a cascade.
    """
    arrays=[np.asarray(value,complex) for value in (control,first_residual,second_residual)]
    gaps=np.asarray(gaps_cm,float)
    if (gaps.ndim!=1 or np.any(gaps<=0) or not np.all(np.isfinite(gaps))
            or any(value.shape!=(len(gaps),6) or not np.all(np.isfinite(value)) for value in arrays)):
        raise ValueError('Matching finite six-component packets and positive line gaps required')
    a,b,c=arrays
    cross=np.real((a+b).conjugate()*(a+c)).reshape(-1,2,3).sum(axis=2).T
    return EINSTEIN_PER_CM3_AU2*gaps[None,:]**3*cross


def residual_packet(rows, coefficients, moments, probabilities, size, *, multiplicities=None):
    """Importance-sampled bare packet, with known contributions supplied as zeros.

    Every draw uses its unconditional positive proposal probability. Known
    entries must be zero residuals rather than silently rejected draws. The
    caller supplies the correctly oriented complex moments and source factors.
    """
    rows=np.asarray(rows);coefficients=np.asarray(coefficients,complex)
    moments=np.asarray(moments,complex);probabilities=np.asarray(probabilities,float)
    if (isinstance(size,bool) or not isinstance(size,int) or size<1 or rows.ndim!=1
            or rows.dtype.kind not in 'iu' or np.any(rows<0) or np.any(rows>=size)
            or len(rows)==0 or coefficients.shape!=rows.shape or probabilities.shape!=rows.shape
            or moments.shape!=(len(rows),6) or np.any(probabilities<=0) or np.any(probabilities>1)
            or not all(np.all(np.isfinite(a)) for a in (coefficients,moments,probabilities))):
        raise ValueError('Valid unconditional draws, probabilities and coherent moments required')
    counts=np.ones(len(rows),np.int64) if multiplicities is None else np.asarray(multiplicities)
    if counts.shape!=rows.shape or counts.dtype.kind not in 'iu' or np.any(counts<=0):
        raise ValueError('Positive integer draw multiplicities required')
    weights=counts/np.sum(counts,dtype=float)
    result=np.zeros((size,6),complex)
    np.add.at(result,rows,coefficients[:,None]*moments*weights[:,None]/probabilities[:,None])
    return result


def pooled_independent_packet_rates(control, residual_replicas, gaps_cm):
    """Use every distinct replica pair without squaring a noisy packet.

    Returns the mean estimator and leave-one-replica-out rate estimates for
    uncertainty calculations on any linear spectral observable. Correlations
    between lines must be preserved when aggregating those estimates.
    """
    control=np.asarray(control,complex);draws=np.asarray(residual_replicas,complex)
    gaps=np.asarray(gaps_cm,float)
    if (draws.ndim!=3 or len(draws)<3 or draws.shape[1:]!=(len(gaps),6)
            or control.shape!=draws.shape[1:] or np.any(gaps<=0)
            or not all(np.all(np.isfinite(a)) for a in (control,draws,gaps))):
        raise ValueError('At least three independent finite residual packets required')
    count=len(draws);total=draws.sum(axis=0);squares=np.sum(abs(draws)**2,axis=0)
    def contraction(sum_value,sum_squares,size):
        value=(abs(control)**2+2*np.real(control.conjugate()*sum_value)/size
               +(abs(sum_value)**2-sum_squares)/(size*(size-1)))
        return EINSTEIN_PER_CM3_AU2*gaps[None,:]**3*value.reshape(-1,2,3).sum(axis=2).T
    estimate=contraction(total,squares,count)
    leave_one=np.array([contraction(total-row,squares-abs(row)**2,count-1) for row in draws])
    return estimate,leave_one


def ladder_control_mask(states, first, second, maximum_distance=4):
    """Retain complete low-ladder-distance amplitudes as an exact control.

    Through second perturbative order the zeroth/first-order operators have
    degrees at most one/four. With distance four all their nonzero bare terms
    remain exact; only the longer second-order remainder is sampled.
    """
    states=np.asarray(states);first=np.asarray(first);second=np.asarray(second)
    if (states.ndim!=2 or states.dtype.kind not in 'iu' or np.any(states<0)
            or first.ndim!=1 or second.shape!=first.shape or first.dtype.kind not in 'iu'
            or second.dtype.kind not in 'iu' or np.any(first<0) or np.any(second<0)
            or np.any(first>=len(states)) or np.any(second>=len(states))
            or isinstance(maximum_distance,bool) or not isinstance(maximum_distance,int) or maximum_distance<0):
        raise ValueError('Valid occupations, endpoint indices and ladder distance required')
    states=states.astype(np.int64,copy=False);result=np.empty(len(first),bool)
    for start in range(0,len(first),32768):
        a=first[start:start+32768];b=second[start:start+32768]
        result[start:start+32768]=np.sum(abs(states[a]-states[b]),axis=1)<=maximum_distance
    return result


def _shift_second_order_control(states, first, second, residual, eligible, preferred=None):
    """Fit one native rank-three coefficient per signed occupation change.

    Only deterministic representative moments are inspected. The translated
    coefficient is a numerical control variate, never an assertion that direct
    resonance masks have identical spectator dependence. Independent residual
    samples correct every deviation from the predicted amplitude.
    """
    from scipy.special import gammaln
    states=np.asarray(states);first=np.asarray(first);second=np.asarray(second)
    indices=np.flatnonzero(eligible)
    predicted=np.zeros_like(residual)
    if not len(indices):return predicted,np.empty(0,np.int64)
    delta=(states[second[indices]].astype(np.int64)-states[first[indices]].astype(np.int64)).astype(np.int8)
    codes=np.ascontiguousarray(delta).view(np.dtype((np.void,delta.shape[1]))).ravel()
    _,representatives,groups=np.unique(codes,return_index=True,return_inverse=True)
    if preferred is not None:
        preferred=np.asarray(preferred,bool)
        if preferred.shape!=eligible.shape:raise ValueError('Matching preferred-control mask required')
        available=np.flatnonzero(preferred[indices])
        chosen=np.full(len(representatives),len(indices),np.int64)
        np.minimum.at(chosen,groups[available],available)
        representatives=np.where(chosen<len(indices),chosen,representatives)
    factors=np.empty(len(indices))
    for begin in range(0,len(indices),32768):
        subset=indices[begin:begin+32768]
        a=states[first[subset]];b=states[second[subset]]
        factors[begin:begin+len(subset)]=np.exp(.5*np.sum(gammaln(np.maximum(a,b).astype(float)+1)-gammaln(np.minimum(a,b).astype(float)+1),axis=1))
    calibration=indices[representatives]
    coefficients=residual[calibration]/factors[representatives,None]
    predicted[indices]=coefficients[groups]*factors[:,None]
    return predicted,calibration


def validate_completed_source(columns, energies_cm, source, journal_batches, reference_rates, *,
        seed=20261030, draws_per_replica=8192, replicas=32, control_fraction=.7, tolerance=.01,
        sampling_scheme="iid", estimate_observer=None, control_states=None, control_distance=4,
        sample_second_order=False, second_order_control_distance=0, second_order_shift_control=False):
    """Blindly withhold saved amplitudes and test one complete molecular column.

    The proposal uses only the retained control and known eigenvectors/energies.
    Withheld moments stand in for new native evaluations; timings therefore do
    not measure their acquisition cost. No model replaces a production column.
    """
    from scipy.ndimage import gaussian_filter1d
    if estimate_observer is not None and not callable(estimate_observer):
        raise ValueError("Callable diagnostic estimate observer required")
    for value in (draws_per_replica,replicas):
        if isinstance(value,bool) or not isinstance(value,int) or value<1:
            raise ValueError('Positive integer sampling controls required')
    if replicas<3 or not 0<control_fraction<1 or not 0<tolerance<1:
        raise ValueError('Independent replicas and fractional controls required')
    if sampling_scheme not in ("iid","stratified"):
        raise ValueError("Supported independent-replica sampling scheme required")
    e=np.asarray(energies_cm,float);n=len(e);source=int(source)
    lower=np.flatnonzero(e<e[source]);lower_columns=columns[:,lower]
    gaps=e[source]-e[lower];targets=np.unique(lower_columns.indices)
    ids=columns[:,source].indices;coefficients=columns[:,source].data
    position=np.full(n,-1,np.int64);position[ids]=np.arange(len(ids))
    is_target=np.zeros(n,bool);is_target[targets]=True
    key_parts=[];value_parts=[]
    for pairs,values in journal_batches:
        a,b=pairs.T
        selected=((position[b]>=0)&is_target[a])|((position[a]>=0)&is_target[b])
        if np.any(selected):
            key_parts.append(a[selected].astype(np.int64)*n+b[selected]);value_parts.append(values[selected])
    if not key_parts:
        return dict(qualified=False,reason='no saved moments in this complete source',production_substitution=False)
    keys=np.concatenate(key_parts);values=np.concatenate(value_parts)
    order=np.argsort(keys,kind='stable');keys=keys[order];values=values[order]
    if np.any(np.diff(keys)==0):raise ValueError('Unique canonical journal pairs required')
    a,b=keys//n,keys%n;rng=np.random.default_rng(seed)
    if not isinstance(sample_second_order,bool):raise ValueError('Boolean second-order sampling choice required')
    if sample_second_order:
        if values.shape!=(len(keys),3,6):raise ValueError('Three separate coherent perturbative orders required')
        base_values=values[:,:2].sum(axis=1);residual_values=values[:,2];values=values.sum(axis=1)
        known=np.zeros(len(keys),bool)
        if control_states is not None:
            occupations=np.asarray(control_states)
            if occupations.shape[0]!=n or occupations.ndim!=2 or occupations.dtype.kind not in 'iu' or np.any(occupations<0):
                raise ValueError('Matching integer occupation catalog required')
            quanta=occupations.sum(axis=1)
            even=(quanta[a]+quanta[b])%2==0
            if np.any(residual_values[even]):raise ValueError('Second-order moments contradict exact oscillator parity')
            known|=even
            if (isinstance(second_order_control_distance,bool) or not isinstance(second_order_control_distance,int)
                    or second_order_control_distance<0):raise ValueError('Nonnegative second-order control distance required')
            if second_order_control_distance:
                known|=ladder_control_mask(occupations,a,b,second_order_control_distance)
        elif second_order_control_distance:
            raise ValueError('Occupation catalog required for the second-order control')
    else:
        if values.shape!=(len(keys),6):raise ValueError('Six-component complete bare moments required')
        base_values=None;residual_values=values
        known=(rng.random(len(keys))<control_fraction if control_states is None
               else ladder_control_mask(control_states,a,b,control_distance))
    ground_support=columns[:,int(np.argmin(e))].indices
    known|=np.isin(a,ground_support)|np.isin(b,ground_support)
    shift_calibration=np.empty(0,np.int64)
    if second_order_shift_control:
        if not sample_second_order or control_states is None:
            raise ValueError('Separate second-order moments and occupations required for shift control')
        distance_three=ladder_control_mask(control_states,a,b,3)&~ladder_control_mask(control_states,a,b,1)
        prediction,shift_calibration=_shift_second_order_control(control_states,a,b,residual_values,(~known)&distance_three)
        known[shift_calibration]=True
        base_values=base_values+prediction
        residual_values=residual_values-prediction
    def contract(mask,components=None):
        components=values if components is None else components
        result=np.zeros((n,6),complex)
        for bra,ket,conjugate in ((a,b,True),(b,a,False)):
            use=mask&(position[ket]>=0)&is_target[bra]
            if not conjugate:use&=a!=b
            moment=components[use].conjugate() if conjugate else components[use]
            np.add.at(result,bra[use],coefficients[position[ket[use]],None]*moment)
        return lower_columns.conj().T@result
    all_pairs=np.ones(len(keys),bool)
    full=contract(all_pairs)
    control=(contract(all_pairs,base_values)+contract(known,residual_values) if sample_second_order else contract(known))
    truth=independent_packet_rates(full,np.zeros_like(full),np.zeros_like(full),gaps)
    np.testing.assert_allclose(truth,reference_rates,atol=1e-12,rtol=1e-10)
    row_strength=np.zeros(n);row_count=np.zeros(n)
    column_strength=np.zeros(len(ids));column_count=np.zeros(len(ids))
    strength=np.sum(abs(base_values if sample_second_order else values)**2,axis=1)
    if sample_second_order:
        # Only the already exact order-two control may inform the proposal.
        strength[known]+=np.sum(abs(residual_values[known])**2,axis=1)
    rows=[];positions=[];value_rows=[];conjugates=[]
    for bra,ket,conjugate in ((a,b,True),(b,a,False)):
        eligible=(position[ket]>=0)&is_target[bra]
        if not conjugate:eligible&=a!=b
        observed=eligible&(True if sample_second_order else known)&~np.isin(bra,ground_support)
        np.add.at(row_strength,bra[observed],strength[observed]);np.add.at(row_count,bra[observed],1)
        np.add.at(column_strength,position[ket[observed]],strength[observed]);np.add.at(column_count,position[ket[observed]],1)
        hidden=eligible&~known
        rows.append(bra[hidden]);positions.append(position[ket[hidden]])
        value_rows.append(np.flatnonzero(hidden));conjugates.append(np.full(int(hidden.sum()),conjugate))
    draw_rows=np.concatenate(rows);draw_positions=np.concatenate(positions)
    draw_values=np.concatenate(value_rows);draw_conjugates=np.concatenate(conjugates)
    if not len(draw_rows):
        return dict(qualified=False,reason='no withheld contributions; exact control only',production_substitution=False)
    row_strength=np.sqrt(row_strength/np.maximum(row_count,1))
    column_strength=np.sqrt(column_strength/np.maximum(column_count,1))
    spectral_norm=np.sqrt(np.asarray(abs(lower_columns).power(2)@(gaps**3)).ravel())
    weights=abs(coefficients[draw_positions])*np.hypot(row_strength[draw_rows],column_strength[draw_positions])*spectral_norm[draw_rows]
    probability=(np.full(len(weights),1/len(weights)) if weights.sum()==0
                 else .05/len(weights)+.95*weights/weights.sum())
    cumulative=np.cumsum(probability);cumulative[-1]=1.
    plans=[];sampled=[]
    for replica in range(replicas):
        uniform=rng.random(draws_per_replica)
        if sampling_scheme=="stratified":
            uniform=(np.arange(draws_per_replica)+uniform)/draws_per_replica
        take,counts=np.unique(np.searchsorted(cumulative,uniform),return_counts=True)
        plans.append((take,counts));sampled.append(keys[draw_values[take]])
    queried=np.unique(np.concatenate(sampled))
    exact_completion=len(queried)==int((~known).sum())
    packets=[]
    if exact_completion:
        # Every missing canonical moment has actually been queried. Hermitian
        # reuse now completes this source exactly; do not retain artificial
        # Monte Carlo noise or repeat its projection once per replica.
        packets=None
    else:
        for take,counts in plans:
            moments=residual_values[draw_values[take]].copy()
            moments[draw_conjugates[take]]=moments[draw_conjugates[take]].conjugate()
            bare=residual_packet(draw_rows[take],coefficients[draw_positions[take]],moments,
                probability[take],n,multiplicities=counts)
            packets.append(lower_columns.conj().T@bare)
    if exact_completion:
        estimate=truth.copy();leave_one=np.broadcast_to(truth,(replicas,)+truth.shape).copy()
    else:
        packets=np.array(packets)
        estimate,leave_one=pooled_independent_packet_rates(control,packets,gaps)
    if estimate_observer is not None:
        if exact_completion:positive=truth.copy()
        else:
            mean_packet=packets.mean(axis=0)
            positive=independent_packet_rates(control,mean_packet,mean_packet,gaps)
        # The positive plug-in has a finite-sampling variance bias. Export it
        # alongside the unbiased cross estimator for explicit propagation tests;
        # neither becomes a production column through this diagnostic callback.
        estimate_observer(dict(lower=lower.copy(),gaps_cm=gaps.copy(),
            cross_rates=estimate.copy(),positive_rates=positive,
            cross_leave_one=leave_one.copy()))
    edges=np.arange(0.,max(4005.,float(np.max(gaps,initial=0.))+10),5.)
    grid=(edges[1:]+edges[:-1])/2
    def spectrum(rates):
        return gaussian_filter1d(np.array([np.histogram(gaps,edges,weights=row)[0] for row in rates]),10/np.sqrt(8*np.log(2))/5,axis=-1)
    exact=spectrum(truth);predicted=spectrum(estimate);total=truth.sum(axis=1)
    if np.any(total<=0):
        return dict(qualified=False,reason='dark prescription requires separate treatment',production_substitution=False)
    errors={};bands={'all':np.ones(len(grid),bool),'CH':(grid>=2800)&(grid<=3400),
                   'midIR':(grid>=1e4/12)&(grid<=1e4/6)}
    for band,mask in bands.items():
        denominator=np.maximum(exact[:,mask].sum(axis=1),64*np.finfo(float).eps*exact.sum(axis=1))
        errors[band]=(abs(predicted[:,mask]-exact[:,mask]).sum(axis=1)/denominator).tolist()
    errors['total_rate']=abs(estimate.sum(axis=1)/total-1).tolist()
    errors['energy_rate']=abs((estimate@gaps)/(truth@gaps)-1).tolist()
    negative=np.maximum(-estimate,0).sum(axis=1)/total
    jackknife=(leave_one.sum(axis=2).std(axis=0,ddof=1)*(replicas-1)/np.sqrt(replicas)/total)
    passed=bool(max(max(row) for row in errors.values())<tolerance
                and max(negative)<tolerance and max(2*jackknife)<tolerance)
    return dict(source=source,qualified=passed,tolerance=tolerance,seed=seed,
        replicas=replicas,draws_per_replica=draws_per_replica,sampling_scheme=sampling_scheme,
        control_policy=("perturbative_orders" if sample_second_order else "random" if control_states is None else "ladder_distance"),
        sampled_order=2 if sample_second_order else None,
        shift_control_calibration_pairs=len(shift_calibration),
        explicit_second_order_control_pairs=(int((known&~even).sum()) if sample_second_order and control_states is not None else None),
        second_order_control_distance=second_order_control_distance if sample_second_order else None,
        exact_lower_order_pairs=len(keys) if sample_second_order else None,
        control_distance=None if sample_second_order or control_states is None else control_distance,
        control_pairs=int(known.sum()),withheld_pairs=int((~known).sum()),
        unique_withheld_moments_queried=int(len(queried)),
        exact_completion=exact_completion,
        errors=errors,negative_line_mass_relative=negative.tolist(),
        total_rate_jackknife_standard_error_relative=jackknife.tolist(),
        uncertainty_scope='delete-one-replica jackknife; no finite-sample confidence guarantee',
        validation_scope='one fixed complete source with simulated missing moments; no new native evaluation timing',
        production_substitution=False)


def residual_observable_diagnostics(positive_rates, cross_rates, cross_leave_one,
                                    gaps_cm, *, tolerance=.01, fwhm_cm=10., bin_cm=5.):
    """Truth-free sampling diagnostics for an entire downward source column.

    Propagation uses nonnegative squared-mean rates, while the independent
    cross estimator exposes their positive variance contribution. Jackknife
    replicas are aggregated before normalization to retain line correlations.
    The profile diagnostic is twice the sum of pointwise jackknife standard
    errors of the normalized spectrum. It is a diagnostic, not a simultaneous
    confidence bound or exact acquisition-coverage certificate.
    """
    from scipy.ndimage import gaussian_filter1d
    positive=np.asarray(positive_rates,float);cross=np.asarray(cross_rates,float)
    leave=np.asarray(cross_leave_one,float);gaps=np.asarray(gaps_cm,float)
    if (gaps.ndim!=1 or not len(gaps) or np.any(gaps<=0)
            or positive.ndim!=2 or positive.shape[1]!=len(gaps) or cross.shape!=positive.shape
            or leave.ndim!=3 or len(leave)<3 or leave.shape[1:]!=positive.shape
            or np.any(positive<0) or not 0<tolerance<1 or fwhm_cm<=0 or bin_cm<=0
            or not all(np.all(np.isfinite(x)) for x in (positive,cross,leave,gaps,fwhm_cm,bin_cm))):
        raise ValueError('Finite matching source rates, independent replicas and positive gaps required')
    replicas=len(leave);total=positive.sum(axis=1)
    if np.any(total<=0):
        return dict(qualified=False,reason='Dark sampled model needs separate exact treatment',
                    production_substitution=False)
    def relative_se(values,denominator):
        mean=values.mean(axis=0)
        se=np.sqrt((replicas-1)/replicas*np.sum((values-mean)**2,axis=0))
        return 2*se/denominator
    errors=dict(total_rate_two_se_relative=relative_se(leave.sum(axis=2),total).tolist(),
        energy_rate_two_se_relative=relative_se(leave@gaps,positive@gaps).tolist(),
        positive_variance_relative=((positive-cross).sum(axis=1)/total).tolist(),
        negative_cross_mass_relative=(np.maximum(-cross,0).sum(axis=1)/total).tolist())
    edges=np.arange(0.,max(4005.,float(gaps.max())+2*bin_cm),bin_cm)
    grid=(edges[1:]+edges[:-1])/2
    def spectrum(rates):
        hist=np.array([np.histogram(gaps,edges,weights=row)[0] for row in rates])
        return gaussian_filter1d(hist,fwhm_cm/np.sqrt(8*np.log(2))/bin_cm,axis=-1)
    physical=spectrum(positive);estimated=spectrum(cross)
    replicate_spectra=np.array([spectrum(row) for row in leave])
    bands={'all':np.ones(len(grid),bool),'CH':(grid>=2800)&(grid<=3400),
           'midIR':(grid>=1e4/12)&(grid<=1e4/6)}
    band_results={};passed=True
    for name,mask in bands.items():
        p=physical[:,mask];c=estimated[:,mask];r=replicate_spectra[:,:,mask]
        mass=p.sum(axis=1);cross_mass=c.sum(axis=1);replicate_mass=r.sum(axis=2)
        active=mass>64*np.finfo(float).eps*total
        safe=active&(cross_mass>0)&np.all(replicate_mass>0,axis=0)
        two_se=np.zeros(len(total));profile_se=np.zeros(len(total));bias=np.zeros(len(total))
        if np.any(safe):
            two_se[safe]=relative_se(replicate_mass[:,safe],mass[safe])
            shape=r[:,safe,:]/replicate_mass[:,safe,None]
            profile_se[safe]=relative_se(shape,np.ones_like(shape[0])).sum(axis=1)
            bias[safe]=abs(p[safe]-c[safe]).sum(axis=1)/mass[safe]
        unsafe=active&~safe
        # Inactive bands have no resolved diagnostic information, not a claim
        # of certified zero emission from the unobserved residual.
        band_pass=bool(not np.any(unsafe) and max(np.max(two_se),np.max(profile_se),np.max(bias))<tolerance)
        passed &= band_pass
        band_results[name]=dict(active_models=active.tolist(),unstable_models=unsafe.tolist(),
            yield_two_se_relative=two_se.tolist(),normalized_profile_two_se_L1=profile_se.tolist(),
            positive_cross_profile_L1_relative=bias.tolist(),qualified=band_pass)
    passed &= all(max(row)<tolerance for row in errors.values())
    passed &= min(errors['positive_variance_relative'])>=-1e-10
    return dict(qualified=bool(passed),tolerance=tolerance,replicas=replicas,
        diagnostics=errors,bands=band_results,
        uncertainty_scope='Delete-one-replica diagnostics; no finite-sample confidence guarantee',
        production_substitution=False)
