"""Finite FC+HT qualification of the S0/S2 common quadratic partition.

Consumes the archived handoff; no electronic acquisition or nuclear eigensolve.
The infinite quadratic reference qualifies response in residual quadratic pairs,
not convergence of a subsequent finite anharmonic VCI calculation.
"""
import hashlib
import json
from pathlib import Path
import resource
import socket
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState
from matrix_trinity.common_quadratic_correlation import (
    common_quadratic_operator_correlation, common_quadratic_dressed_correlation,
    screen_common_quadratic_pairs)
from matrix_trinity.quantum_dynamics import correlation_emission_spectrum, PHASE_PER_CM_FS

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def save(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    if socket.getfqdn()!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required; never execute numerics on laptop')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    start=perf_counter();source=ROOT/'anharmonic-optical-transfer-v1'
    out=ROOT/'quadratic-optical-partition-v1';out.mkdir(exist_ok=True)
    frame_path=source/'optimized-common-frame.npz'
    frame=np.load(frame_path);omega=frame['reference_frequencies_cm']
    identity='sha256:'+hashlib.sha256(frame_path.read_bytes()).hexdigest()
    states=[ESALCHarmonicState(frame['state_force_hartree'][i],
        frame['state_metric_inverse_amu'][i],frame['state_reference'][i],identity,
        frame['state_gradient'][i],label) for i,label in enumerate(('S0','S2'))]
    times=np.arange(2049)*.5;sigma=50.
    damping=np.exp(-.5*(sigma*PHASE_PER_CM_FS*times)**2)
    report=dict(host=socket.getfqdn(),threads=4,new_electronic_points=0,
        new_nuclear_eigensolves=0,source_sha256={str(frame_path):identity[7:]},
        time_step_fs=.5,time_count=len(times),gaussian_sigma_cm=sigma,
        gates=dict(damped_correlation_relative=.01,profile_L1_relative=.01,
            response_half_step_relative=.001),properties={},
        scope='Complete quadratic FC+HT response; not finite anharmonic VCI convergence')
    for kind,name,ordered,ceilings in (
            ('absorption','absorption',states,(0.,12000.)),
            ('emission','reverse-state-resolved',states[::-1],(0.,12000.))):
        path=source/(name+'-model.npz');model=np.load(path)
        report['source_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        gradient=(model['gradient']*np.sqrt(model['wi'])[None,:])@np.linalg.inv(frame['s0_normal_to_common'])
        # Both archived property fields are centered at the relaxed S0 minimum.
        props=dict(transition_dipole_au=model['mu'],transition_gradient_au=gradient,
            transition_reference=frame['s0_minimum_common'])
        gap=float(frame['electronic_reference_gap_cm'])*(1 if kind=='absorption' else -1)
        common=dict(electronic_gap_cm=gap,kind=kind,chunk_size=64)
        exact_path=out/(kind+'-exact.npz')
        if exact_path.exists():
            data=np.load(exact_path)
            exact=dict(correlation=data['FCHT'],components={key:data[key] for key in ('FC','HT','interference')})
        else:
            exact=common_quadratic_operator_correlation(*ordered,omega,times,**props,**common)
            np.savez_compressed(exact_path,times_fs=times,FCHT=exact['correlation'],**exact['components'])
        norm=float(exact['correlation'][0].real)
        if norm<=0:raise ArithmeticError('Positive full optical sum rule required')
        # Both optical owners return exp(-i photon_energy*t). Remove only the
        # electronic carrier, then conjugate for the resident positive-phase FFT.
        carrier=np.exp(1j*abs(gap)*PHASE_PER_CM_FS*times)
        def spectrum(signal):
            return correlation_emission_spectrum(dict(times_fs=times,
                values=(signal*carrier).conj()),gaussian_sigma_cm=sigma)
        full=spectrum(exact['correlation']);density=full['strength_density_au2_per_cm'][:,0]
        grid=full['wavenumbers_cm'];spacing=grid[1]-grid[0]
        denominator=max(float(np.sum(abs(density))*spacing),np.finfo(float).tiny)
        cases=[]
        for tolerance in (1.,.1,.01,0.):
            target=out/(kind+'-tolerance-'+str(tolerance)+'.json')
            if target.exists():
                row=json.loads(target.read_text());cases.append(row)
                if row['passed']:break
                continue
            save(out/'progress.json',dict(kind=kind,frequency_tolerance_cm=tolerance))
            screens=[screen_common_quadratic_pairs(state,omega,excitation_ceiling_cm=ceiling,
                frequency_tolerance_cm=tolerance,mixing_weight_tolerance=.01)
                for state,ceiling in zip(ordered,ceilings)] if tolerance else []
            pairs=[screen['variational_pairs'] for screen in screens] if screens else [
                [(i,j) for i in range(len(omega)) for j in range(i+1,len(omega))]]*2
            responses=[common_quadratic_dressed_correlation(*ordered,omega,times,
                variational_pairs_initial=pairs[0],variational_pairs_final=pairs[1],
                parameter_step=h,optical_properties=props,**common) for h in (1/16,1/32)]
            fine=responses[-1];profile=spectrum(fine['correlation'])['strength_density_au2_per_cm'][:,0]
            error=float(np.max(abs((fine['correlation']-exact['correlation'])*damping))/norm)
            half=float(np.max(abs((fine['correlation']-responses[0]['correlation'])*damping))/norm)
            area=float(np.sum(abs(profile-density))*spacing/denominator)
            row=dict(frequency_tolerance_cm=tolerance,excitation_ceilings_cm=ceilings,
                variational_pairs=pairs,variational_counts=list(map(len,pairs)),
                damped_correlation_relative_error=error,profile_L1_relative_error=area,
                response_half_step_relative_error=half,
                component_errors_relative_to_total={key:float(np.max(abs(
                    (fine['components'][key]-exact['components'][key])*damping))/norm)
                    for key in exact['components']},
                passed=error<=.01 and area<=.01 and half<=.001)
            save(target,row);cases.append(row)
            np.savez_compressed(out/(kind+'-tolerance-'+str(tolerance)+'.npz'),
                times_fs=times,FCHT=fine['correlation'],**fine['components'],
                photon_wavenumbers_cm=grid+abs(gap),strength_density_au2_per_cm=profile)
            if row['passed']:break
        report['properties'][kind]=dict(full_zero_time_strength_au2=norm,cases=cases,
            qualified=bool(cases[-1]['passed']),
            exact_fft_diagnostics=full['diagnostics'])
        save(out/'result.json',report)
    report['wall_seconds']=perf_counter()-start;save(out/'result.json',report)
    save(out/'progress.json',dict(status='completed'))


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
