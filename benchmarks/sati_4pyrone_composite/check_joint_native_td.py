#!/usr/bin/env python3
"""Check the existing TD engine on one connected five-mode TI doorway."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import signal
import socket
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('campaign','overlay','joint','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    if a.output.exists():raise FileExistsError(a.output)
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    def expired(*_):raise TimeoutError('120 second selected TD check budget exhausted')
    signal.signal(signal.SIGALRM,expired);signal.alarm(120)
    sys.path[:0]=[str(a.overlay)]+[str(d) for d in (a.campaign/'packages').glob('*/src')]
    from matrix_trinity.vibronic_spectral_cache import PreparedGaussianSpectrum
    from matrix_trinity.vibronic_td_rates import prepared_spectator_filtered_rate
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    from matrix_trinity.quantum_dynamics import PHASE_PER_CM_FS
    from scipy.special import erfcinv
    from matrix_gf.harmonic import CM_PER_HARTREE
    start=time.perf_counter();saved=json.loads((a.joint/'progress.json').read_text())
    target=next(s['maximum_target_cm'] for s in saved['stages'] if s['stage']=='TI doorway preflight')
    sigma=50/(2*np.sqrt(2*np.log(2)))
    path=a.joint/'joint-spectrum.npz';digest=hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as data:e=data['energies_cm'];v=data['eigenvectors']
    spectrum=PreparedGaussianSpectrum(e,v,target+10*sigma,digest,{})
    source=np.load(a.joint/'zero-bath-doorway.npy')*(46.6/CM_PER_HARTREE)
    with threadpool_limits(4):
        ti=spectrum.evaluate(source,np.array([target]),sigma_cm=sigma,tolerance_per_strength=1e-18)
        if not ti['accepted'][0]:raise ArithmeticError('TI spectral window tail not bounded')
        reference=float(GOLDEN_RULE_FACTOR*ti['densities_per_cm'][0]);controls=[]
        allowance=max(1e-3,1e-7*abs(reference))
        # Choose both windows from the full source-norm Gaussian tail bound.
        # A large zero-time norm can require long propagation for a small rate.
        peak=GOLDEN_RULE_FACTOR*float(np.sum(abs(source)**2))/(sigma*np.sqrt(2*np.pi))
        minimum_time=np.sqrt(2)*erfcinv(min(.01*allowance/peak,1.))/(sigma*PHASE_PER_CM_FS)
        short_intervals=4*int(np.ceil(minimum_time))
        times=np.arange(short_intervals+1025)*.25
        result=prepared_spectator_filtered_rate(spectrum,source,times,
            target_energies_cm=np.array([target]),source_coordinate_id=digest,
            gaussian_sigma_cm=sigma,maximum_workspace_bytes=256*1024**2)
        for label,key,end,step in [('fine','rate_s_1',times[-1],.25),
                ('coarse','coarse_grid_rate_s_1',times[-1],.5),
                ('short','shorter_window_rate_s_1',result['diagnostics']['shorter_time_fs'],.25)]:
            value=result[key]
            controls.append(dict(label=label,rate_s_1=value,difference_from_ti_s_1=value-reference,
                final_time_fs=float(end),time_step_fs=step))
    report=dict(completed=True,passed=all(abs(c['difference_from_ti_s_1'])<=allowance for c in controls),
        scope='one zero-harmonic-spectator doorway in the connected finite five-mode model; not the total rate',
        ti_rate_s_1=reference,controls=controls,comparison_allowance_s_1=allowance,
        initial_minus_spectator_energy_cm=target,gaussian_sigma_cm=sigma,
        joint_spectrum_sha256=digest,field_sha256=saved['field_sha256'],
        core_hamiltonian_sha256=saved['core_hamiltonian_sha256'],
        shared_td_engine_reused=True,new_electronic_points=0,new_diagonalization=False,
        positive_gaussian_filter=True,filter_diagnostics=result['diagnostics'],
        five_mode_convergence_certified=False,elapsed_seconds=time.perf_counter()-start)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report),flush=True)
    if not report['passed']:raise ArithmeticError('selected connected TI/TD comparison not qualified')


if __name__=='__main__':main()
