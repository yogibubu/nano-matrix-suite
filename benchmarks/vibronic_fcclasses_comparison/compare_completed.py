"""Absolute same-model FCclasses3/native correlation and spectral checks."""
import argparse
import json
from pathlib import Path
import socket
from time import perf_counter,process_time
import re
import numpy as np
from scipy import constants
from threadpoolctl import threadpool_limits
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation,harmonic_vibronic_td
from matrix_gf.harmonic import CM_PER_HARTREE

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_fcclasses_20261029')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('case');args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if Path(args.case).name!=args.case:raise ValueError('Named comparison case required')
    start=perf_counter();out=ROOT/args.case;z=np.load(out/'model.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
    operator='FCHT' if args.case.endswith('FCHT') else 'FC'
    log=(out/'fcc.out').read_text()
    if 'FCclasses finished' not in log:raise ValueError('Completed FCclasses calculation required')
    corr=np.loadtxt(out/'corr.dat');ids=np.linspace(0,min(len(corr)-1,np.searchsorted(corr[:,0],1000)),513).astype(int)
    times=corr[ids,0]
    native=harmonic_vibronic_correlation(model,times,temperature_K=0.,operator=operator,workers=4)
    external=corr[ids,1]+1j*corr[ids,2]
    # The diagnostic corr.dat precedes FCclasses' final normalization.
    # Keep the raw record and test the explicit map determinant convention;
    # exported absorption spectra already contain their own normalization.
    jacobian=abs(float(np.linalg.det(model.mode_map)))
    scale=native['diagnostics']['zero_time_sum_rule']['total']
    correlation_errors={name:float(max(abs(native['correlation']-factor*external))/scale)
        for name,factor in [('raw',1.),('inverse_map_determinant',1/jacobian)]}
    td_start=perf_counter();td_cpu_start=process_time()
    # Same positive-time count and spacing as the FCclasses midpoint grid;
    # native includes t=0 and therefore has one extra endpoint sample.
    dt=float(corr[1,0]-corr[0,0])
    td=harmonic_vibronic_td(model,time_step_fs=dt,time_points=len(corr)+1,temperature_K=0.,
        operator=operator,gaussian_sigma_cm=50/np.sqrt(2*np.log(2)),workers=4)
    td_wall=perf_counter()-td_start;td_cpu=process_time()-td_cpu_start
    sp=np.loadtxt(out/'spec_Int_TD.dat');axis=sp[:,0]*8065.544005
    density=np.interp(axis,td['wavenumbers_cm'],td['density_au2_per_cm'])
    oscillator_to_molar_area=constants.Avogadro*constants.e**2/(
        40*constants.epsilon_0*constants.m_e*constants.c**2*np.log(10))
    predicted=oscillator_to_molar_area*(2/3)*axis/CM_PER_HARTREE*density
    errors={}
    for name,factor in [('raw',1.)]:
        reference=sp[:,1]*factor
        errors[name]=dict(max_absolute_over_external_peak=float(max(abs(predicted-reference))/max(reference)),
            L1_over_external_area=float(np.trapezoid(abs(predicted-reference),axis)/np.trapezoid(reference,axis)),
            native_to_external_area=float(np.trapezoid(predicted,axis)/np.trapezoid(reference,axis)))
    np.savez_compressed(out/'comparison.npz',wavenumbers_cm=axis,native_molar=predicted,
        fcclasses_molar=sp[:,1],times_fs=times,
        native_correlation=native['correlation'],fcclasses_correlation=external)
    result=dict(host=socket.getfqdn(),case=args.case,operator=operator,temperature_K=0.,HWHM_cm=50.,
        modes=len(z['wi']),new_electronic_points=0,origin_cm=model.origin_cm,
        normalization='Absolute molar epsilon, physical constants, no energy/area/peak adjustment',
        nonorthogonal_coordinate_Jacobian=jacobian,correlation_errors=correlation_errors,
        raw_correlation_scope='corr.dat is before FCclasses spectrum normalization; not a normalized autocorrelation acceptance test',
        profile_errors=errors,native_TD_diagnostics=td['diagnostics'],
        native_TD_wall_seconds=td_wall,native_TD_cpu_seconds=td_cpu,
        native_TD_positive_samples=len(corr)+1,fcclasses_TD_positive_samples=len(corr),time_step_fs=dt,
        fcclasses_whole_program_reported_cpu_seconds=float(re.findall(r'CPU \(s\)\s+([\d.]+)',log)[-1]),
        timing_scope='One native contraction plus FFT; FCclasses whole program CPU includes preparation/export and default classical spectra; not equal timing scope',
        seconds=perf_counter()-start)
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
