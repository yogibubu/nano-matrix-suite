"""Same finite QNF, independent energy quadrature versus canonical RPF."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
from itertools import permutations
from time import perf_counter
import json
import platform
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit
from matrix_trinity import TransitionStateField, solve_transition_state_normal_form, transition_state_channel_matrix
from matrix_kinetics.canonical_sctst import canonical_sctst_flux
from matrix_kinetics.rates import C_CM_S, HC_OVER_KB_CM_K


def run():
    cases=[]
    for coupled in [False,True]:
        f3=np.zeros((3,)*3); f4=np.zeros((3,)*4); f4[0,0,0,0]=1.
        if coupled:
            for key in set(permutations((1,1,2))): f3[key]=6.
            for key in set(permutations((0,0,1))): f3[key]=2.
        nf=solve_transition_state_normal_form(TransitionStateField([-100.,40.,80.],f3,f4,barrier_energy_cm=150.))
        states=np.array([[n,m] for n in range(4) for m in range(4-n)])
        interval=(-1.2,1.7); temperatures=[80.,300.,1500.]
        def energy_route():
            # Cache exactly the same quadratic matrix representation as RPF.
            a=transition_state_channel_matrix(nf,0.,states)
            plus=transition_state_channel_matrix(nf,1.,states)
            minus=transition_state_channel_matrix(nf,-1.,states)
            b=(plus-minus)/2; c=(plus+minus)/2-a
            def levels(i): return np.linalg.eigvalsh(a+i*b+i*i*c)
            lower,upper=levels(interval[0]),levels(interval[1])
            output=[]
            for t in temperatures:
                beta=HC_OVER_KB_CM_K/t
                flux=0.
                for channel in range(len(states)):
                    def integrand(e):
                        action=brentq(lambda i:levels(i)[channel]-e,*interval,xtol=1e-13)
                        return expit(2*np.pi*action)*np.exp(-beta*e)
                    flux+=C_CM_S*quad(integrand,lower[channel],upper[channel],epsabs=1e-11,epsrel=1e-9)[0]
                output.append(flux)
            return np.array(output)
        def canonical_route():
            return np.exp(canonical_sctst_flux(nf,states,action_interval=interval,
                temperatures_K=temperatures,epsabs=1e-11,epsrel=1e-9)['log_flux'])
        energy_route();canonical_route()
        timings={};results={}
        for name,fn in [('energy',energy_route),('canonical_RPF',canonical_route)]:
            ts=[]
            for _ in range(5):
                start=perf_counter(); results[name]=fn();ts.append(perf_counter()-start)
            timings[name]=dict(samples_s=ts,median_s=float(np.median(ts)))
        cases.append(dict(resonant=coupled,bath_states=len(states),temperatures_K=temperatures,
                          action_interval=interval,flux_energy=results['energy'].tolist(),
                          flux_RPF=results['canonical_RPF'].tolist(),
                          relative_difference=((results['canonical_RPF']-results['energy'])/results['energy']).tolist(),
                          timings=timings,speedup_energy_over_RPF=timings['energy']['median_s']/timings['canonical_RPF']['median_s']))
    out=dict(machine=platform.machine(),python=platform.python_version(),single_thread=True,
             repetitions=5,scope='finite action and bath; integration agreement, not molecular accuracy',cases=cases)
    path=ROOT/'docs/reports/clary_applications_20261024/canonical_integrator_comparison.json'
    path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':run()
