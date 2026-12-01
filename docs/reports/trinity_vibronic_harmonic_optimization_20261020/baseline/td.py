"""Analytic harmonic FC/HT thermal correlations, independent of TI truncation.

Gaussian contraction is evaluated in Bargmann space. log(det(I-B)) is the
sum log(1-lambda(B)) on the analytic unit-disk branch, avoiding a signed
square root of a wrapped determinant and real-time Mehler caustics.
"""
from __future__ import annotations
import numpy as np
from .vibronic_harmonic import (orient_harmonic_model,harmonic_gaussian_generator,
    harmonic_thermal_factors,harmonic_strength_sum_rule,PHASE_PER_CM_FS)


def harmonic_vibronic_correlation(model,times_fs,*,temperature_K=0.,kind='absorption',
        operator='FCHT',include_origin=True,chunk_size=8,memory_budget_bytes=256*1024**2):
    source=model;model,direction=orient_harmonic_model(model,kind)
    rule=harmonic_strength_sum_rule(source,temperature_K,kind=kind,operator=operator)
    times=np.asarray(times_fs,float);n=len(model.initial_frequencies_cm);d=2*n
    if times.ndim!=1 or not len(times) or not np.all(np.isfinite(times)) or np.any(np.diff(times)<0):
        raise ValueError('finite increasing time samples required')
    for value in (chunk_size,memory_budget_bytes):
        if isinstance(value,bool) or not isinstance(value,int) or value<1:raise ValueError('positive integer TD chunk/memory budgets required')
    # Temporary complex matrices and factorization workspace, conservatively bounded.
    per_point=16*(12*d*d+12*d)
    capacity=memory_budget_bytes//per_point
    if capacity<1:raise MemoryError('TD matrix workspace exceeds the declared memory budget')
    chunk_size=min(chunk_size,capacity)
    g=harmonic_gaussian_generator(model);r=g['linear'];matrix=g['matrix'];conjugate=matrix.conj()
    q=harmonic_thermal_factors(model.initial_frequencies_cm,temperature_K)
    if np.any(q>=1):raise FloatingPointError('thermal partition function is unresolved at this precision')
    log_partition=np.log1p(-q).sum()
    output={name:np.empty(len(times),complex) for name in ('FC','HT','interference')}
    minimum_distance=1.;mu=model.transition_dipole_au;ht0=g['ht_constant'];htlinear=g['ht_linear']
    for start in range(0,len(times),chunk_size):
        stop=min(start+chunk_size,len(times));tau=direction*PHASE_PER_CM_FS*times[start:stop]
        z=np.column_stack([q[None,:]*np.exp(1j*tau[:,None]*model.initial_frequencies_cm),
                           np.exp(-1j*tau[:,None]*model.final_frequencies_cm)])
        product=(z[:,:,None]*conjugate[None,:,:]*z[:,None,:])@matrix
        eigen=np.linalg.eigvals(product);distance=np.min(abs(1-eigen));minimum_distance=min(minimum_distance,float(distance))
        if np.any(abs(eigen)>1+1e-7) or distance<1e-12:
            raise FloatingPointError('ill-conditioned harmonic thermal contraction; refine numerical precision/model')
        logdet=np.log1p(-eigen).sum(axis=1)
        a=np.eye(d)[None,:,:]-product
        rhs=z*r.conj()[None,:]+z*np.einsum('ij,tj->ti',conjugate,z*r[None,:])
        right=np.concatenate([rhs[:,:,None],np.eye(d)[None,:,:]*z[:,:,None]],axis=2)
        solved=np.linalg.solve(a,right);m1=solved[:,:,0];u12=solved[:,:,1:]
        m2=z*r[None,:]+z*np.einsum('ij,tj->ti',matrix,m1)
        exponent=(2*g['log_ground']+log_partition-.5*logdet
            +.5*np.einsum('i,ti->t',r,m1)+.5*np.einsum('i,ti->t',r.conj(),m2))
        if include_origin:exponent-=1j*direction*model.origin_cm*PHASE_PER_CM_FS*times[start:stop]
        base=np.exp(exponent)
        left=ht0[None,:]+np.einsum('ad,td->ta',htlinear,m1)
        right_ht=ht0.conj()[None,:]+np.einsum('ad,td->ta',htlinear.conj(),m2)
        output['FC'][start:stop]=base*np.vdot(mu,mu).real
        output['HT'][start:stop]=base*(np.sum(left*right_ht,axis=1)+np.einsum('ad,tde,ae->t',htlinear,u12,htlinear.conj()))
        output['interference'][start:stop]=base*np.sum(mu[None,:]*right_ht+left*mu.conj()[None,:],axis=1)
    total=output['FC'] if operator=='FC' else output['HT'] if operator=='HT' else sum(output.values())
    zero=np.flatnonzero(times==0.)
    error=None if not len(zero) else float(abs(total[zero[0]]-rule['total']))
    if error is not None and error>1e-7*max(1.,rule['total']):
        raise RuntimeError('analytic TD correlation violates its zero-time thermal sum rule')
    return dict(schema='matrix.trinity.harmonic_vibronic_correlation.v1',times_fs=times,
        correlation=total,components=output,origin_cm=float(direction*model.origin_cm),
        diagnostics=dict(zero_time_sum_rule=rule,zero_time_error=error,
            minimum_contraction_distance=minimum_distance,chunk_size=chunk_size,
            estimated_chunk_workspace_bytes=chunk_size*per_point,finite_state_sum_used=False),provenance=model.provenance)


def harmonic_vibronic_td(model,*,time_step_fs=.25,time_points=2049,temperature_K=0.,kind='absorption',
        operator='FCHT',gaussian_sigma_cm=50.,lorentz_hwhm_cm=0.,tail_tolerance=1e-6,**controls):
    if (not np.isfinite(time_step_fs) or time_step_fs<=0 or isinstance(time_points,bool)
            or not isinstance(time_points,int) or time_points<3 or time_points>131073
            or not np.isfinite(gaussian_sigma_cm+lorentz_hwhm_cm) or gaussian_sigma_cm<0 or lorentz_hwhm_cm<0
            or gaussian_sigma_cm+lorentz_hwhm_cm<=0 or not 0<tail_tolerance<1):
        raise ValueError('finite positive time grid, broadening and valid tail tolerance required')
    times=np.arange(time_points)*time_step_fs
    result=harmonic_vibronic_correlation(model,times,temperature_K=temperature_K,kind=kind,
        operator=operator,include_origin=False,**controls)
    tau=PHASE_PER_CM_FS*times
    damping=np.exp(-lorentz_hwhm_cm*tau-.5*(gaussian_sigma_cm*tau)**2)
    signal=result['correlation']*damping
    full=np.r_[signal,np.conj(signal[-2:0:-1])]
    spacing=PHASE_PER_CM_FS*time_step_fs
    axis=np.fft.fftshift(2*np.pi*np.fft.fftfreq(len(full),d=spacing))+result['origin_cm']
    density=np.fft.fftshift(np.fft.ifft(full).real)*len(full)*spacing/(2*np.pi)
    reference=max(float(abs(signal[0])),np.finfo(float).tiny)
    tail=float(np.max(abs(signal[-min(16,len(signal)):]))/reference)
    frequency_step=float(axis[1]-axis[0]);negative=float(-np.minimum(density,0).sum()*frequency_step)
    carrier=np.exp(-1j*result['origin_cm']*tau)
    return dict(schema='matrix.trinity.harmonic_vibronic_td.v1',kind=kind,operator=operator,
        wavenumbers_cm=axis,density_au2_per_cm=density,times_fs=times,correlation=result['correlation']*carrier,
        components={k:v*carrier for k,v in result['components'].items()},correlation_includes_origin=True,origin_cm=result['origin_cm'],
        diagnostics={**result['diagnostics'],'time_window_tail_ratio':tail,'tail_tolerance':tail_tolerance,
            'time_window_converged':bool(tail<=tail_tolerance),'frequency_step_cm':frequency_step,
            'relative_nyquist_cm':float(np.pi/spacing),'integrated_strength_au2':float(density.sum()*frequency_step),
            'negative_density_area_au2':negative,'clipped_negative_density':False,
            'fft_carrier_demodulated':True,'scope':'time-step/aliasing convergence requires a separate finer-grid comparison'},
        provenance=result['provenance'],scope='analytic harmonic two-state thermal FC/HT dipole-strength density; not absolute cross sections or nonadiabatic dynamics')


__all__=['harmonic_vibronic_correlation','harmonic_vibronic_td']
