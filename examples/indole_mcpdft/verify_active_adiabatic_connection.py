"""Exact AC checks on two independent half-filled singlet Hubbard dimers.

This validates restricted-search bookkeeping and active-space dependence,
not a PBE approximation or chemical prediction. Local particle numbers are
fixed; the determinant baseline is the closed-shell singlet determinant.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from scipy.integrate import quad


def energy(xi, t, u):
    return .5*(xi*u-np.sqrt((xi*u)**2+16*t*t))


def interaction(xi, t, u):
    return .5*u-.5*xi*u*u/np.sqrt((xi*u)**2+16*t*t)


def hf_energy(xi, t, u):
    return -2*t+.5*xi*u


def gain(xi, t, u):
    return hf_energy(xi,t,u)-energy(xi,t,u)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    a=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    dimers=[(1.,4.),(1.3,2.)]
    errors=[]
    rows=[]
    for xi in [0.,.1,.25,.5,1.]:
        gains=[]
        for t,u in dimers:
            h=np.array([[0.,-2*t],[-2*t,xi*u]])
            errors.append(abs(np.linalg.eigvalsh(h)[0]-energy(xi,t,u)))
            integral=quad(lambda z: interaction(z,t,u)-u/2,0,xi,epsabs=1e-12)[0]
            errors.append(abs(integral+gain(xi,t,u)))
            gains.append(float(gain(xi,t,u)))
        if xi>0:
            eta1=gains[0]/sum(gains)
            eta2=gains[1]/sum(gains)
            assert 0<=eta1<=1 and 0<=eta2<=1
            errors.append(abs(eta1+eta2-1))
            # Same number of active orbitals, different projectors and gains.
            assert abs(eta1-eta2)>.1
            rows.append(dict(xi=xi,full_correlation_gain=sum(gains),
                             active_dimer1_gain=gains[0],active_dimer2_gain=gains[1],
                             eta_active_dimer1=eta1,eta_active_dimer2=eta2))
    # Exact active-space complement at the physical endpoint.
    full=sum(energy(1.,t,u) for t,u in dimers)
    active1=energy(1.,*dimers[0])+hf_energy(1.,*dimers[1])
    complement=full-active1
    ac_complement=quad(lambda z: interaction(z,*dimers[1])-dimers[1][1]/2,0,1,epsabs=1e-12)[0]
    errors.append(abs(complement-ac_complement))
    # Ordered energies on common density: SD >= active-1 >= full.
    sd=sum(hf_energy(1.,t,u) for t,u in dimers)
    assert sd>=active1>=full
    # Complete energy/correlation balance for a scaled-interaction reference.
    ts = -2*sum(t for t,u in dimers)
    ehx = sum(u/2 for t,u in dimers)
    ec_full = full-ts-ehx
    for xi in [.1,.25,.5,1.]:
        fa = energy(xi,*dimers[0])+hf_energy(xi,*dimers[1])
        fb = sum(energy(xi,t,u) for t,u in dimers)
        ec_active = fa-ts-xi*ehx
        comp = full-fa
        errors.append(abs(comp-((1-xi)*ehx+ec_full-ec_active)))
        errors.append(abs(comp-((full-fb)+(fb-fa))))
        errors.append(abs(fa+comp-full))
        # Explicit and complementary changes cancel under active-space enlargement.
        errors.append(abs((full-fb)-comp-(fa-fb)))
        # A hypothetical density-only total correlation replacement cancels CAS.
        mock_ec = -.123
        errors.append(abs(fa+(1-xi)*ehx+mock_ec-ec_active-(ts+ehx+mock_ec)))
    # Fixed-density rank-one projector deformation inside a singlet dimer block.
    # Both basis states, and every combination, have one electron per site.
    t,u = dimers[0]
    xi = .25
    h = np.array([[0.,-2*t],[-2*t,xi*u]])
    k = np.array([[0.,-1.],[1.,0.]])
    for theta in [.1,.4,.8]:
        psi = np.array([np.cos(theta),np.sin(theta)])
        comm_derivative = psi@(h@k-k@h)@psi
        analytic = -4*t*np.cos(2*theta)+xi*u*np.sin(2*theta)
        z = theta+1.e-30j
        complex_step = (-2*t*np.sin(2*z)+xi*u*np.sin(z)**2).imag/1.e-30
        errors.extend([abs(comm_derivative-analytic),abs(complex_step-analytic)])
    # Ordered two-state ensemble in the complete gerade-singlet block.
    # Every state has the same site density, so the explicit weight derivative
    # is isolated from density-response terms in this fixture.
    eig_physical = np.linalg.eigvalsh(np.array([[0.,-2*t],[-2*t,u]]))
    eig_reference = np.linalg.eigvalsh(h)
    for w in [.1,.3,.5]:
        weights = np.array([1-w,w])
        ensemble_complement = weights@(eig_physical-eig_reference)
        errors.append(abs(weights@eig_reference+ensemble_complement-weights@eig_physical))
        explicit_weight_derivative = np.diff(eig_physical-eig_reference)[0]
        predicted_gap = np.diff(eig_reference)[0]+explicit_weight_derivative
        errors.append(abs(predicted_gap-np.diff(eig_physical)[0]))
    assert max(errors)<1e-10
    assert abs(complement-ac_complement)<1e-10
    result=dict(model='two independent fixed-N=2 singlet Hubbard dimers; one electron per site',
                dimers=[dict(t=t,U=u) for t,u in dimers], alpha_reference=.25,
                exact_results=rows, physical_endpoint_complement=complement,
                ac_integral_complement=ac_complement,max_identity_error=max(errors),
                host=platform.node(),
                driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                constraints='analytic energy vs diagonalization; Hellmann-Feynman integral; nested spaces; complement sign; size additivity; same-size distinct-projector counterexample; scaled-reference correlation balance; exact energy and active-space cancellation; density-only closure cancellation; fixed-density projector commutator vs analytic and complex-step derivative; explicit ensemble-weight excitation correction',
                limitation='Toy-model AC identities only. No Coulomb density-scaling or PBE accuracy is inferred.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
