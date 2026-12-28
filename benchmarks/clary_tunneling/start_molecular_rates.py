"""Laptop CBE2009 H+CH4 RRHO baseline and physical mass-weighted IRC.

Baseline rates are harmonic saddle TST, not qualified SCT/SCTST rates.
The rotational symmetry ratio (12/3) includes the four equivalent H sites.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize_scalar
from scipy.constants import h, k, atomic_mass
from h_ch4_internal_path import adaptive_irc, valence_transverse_modes
from qualify_public_pes import Surface, methane_xyz, hessian, EH_KCAL, BOHR_ANG, MASS_H

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT/'docs/reports/clary_applications_20261024'
CM_K = 1.4387768775039338
CM_KCAL = 349.755088066


def rigid_basis(xyz, masses):
    r = xyz-np.average(xyz,axis=0,weights=masses)
    vectors = [np.tile(a,(len(r),1))*np.sqrt(masses[:,None]) for a in np.eye(3)]
    vectors += [np.cross(a,r)*np.sqrt(masses[:,None]) for a in np.eye(3)]
    return np.column_stack([v.ravel() for v in vectors])


def modes(pes, xyz, masses, tangent=None, step=1e-4):
    roots = np.repeat(np.sqrt(masses),3)
    hm = hessian(pes,xyz,step)/np.outer(roots,roots)/EH_KCAL*BOHR_ANG**2
    rigid = rigid_basis(xyz,masses)
    if tangent is not None: rigid = np.column_stack((rigid,tangent))
    frame = null_space(rigid.T)
    eig, vec = np.linalg.eigh(frame.T@hm@frame)
    return np.sign(eig)*np.sqrt(abs(eig))*5140.4871437158, frame@vec


def logrot(xyz,masses,sigma,t):
    r = xyz-np.average(xyz,axis=0,weights=masses)
    inertia = sum(m*((v@v)*np.eye(3)-np.outer(v,v)) for m,v in zip(masses,r))
    moments = np.linalg.eigvalsh(inertia)*atomic_mass*1e-20
    return .5*np.log(np.pi)-np.log(sigma)+1.5*np.log(8*np.pi**2*k*t/h**2)+.5*np.log(moments).sum()


def logvib(freq,t):
    u = CM_K*freq/t
    return float(np.sum(-u/2-np.log(-np.expm1(-u))))


def run(steps=160, ds=.025):
    pes = Surface('ch52008')
    stationary = json.loads((REPORT/'public_pes_stationary_checks.json').read_text())['models']['H_CH4']
    xyz = np.array(stationary['xyz_A'])
    masses = np.array([MASS_H,12.,MASS_H,MASS_H,MASS_H,MASS_H])
    f = lambda radius: pes(methane_xyz([radius,15.,radius,np.arccos(-1/3)]))
    opt = minimize_scalar(f,bounds=(1.02,1.17),method='bounded',options={'xatol':1e-12})
    react6 = methane_xyz([opt.x,15.,opt.x,np.arccos(-1/3)])
    react, rm = react6[:5], masses[:5]
    # Embed the fragment at a fixed distant H for the archived six-atom PES.
    def fragment(x):
        geometry = react6.copy(); geometry[:5] = x
        return pes(geometry)
    rf,_ = modes(fragment,react,rm)
    tf, tv = modes(pes,xyz,masses)
    if len(rf)!=9 or min(rf)<=0 or len(tf)!=12 or sum(tf<0)!=1:
        raise RuntimeError('reactant/TS vibrational signature failed')
    barrier = pes(xyz)-pes(react6)
    rows=[]
    for t in [200.,250.,300.,400.,500.,600.,800.,1000.,1500.]:
        mu = masses[-1]*rm.sum()/masses.sum()*atomic_mass
        logvolume = 1.5*np.log(h*h/(2*np.pi*mu*k*t))+np.log(1e6)
        lograte = (np.log(k*t/h)+logvolume+logrot(xyz,masses,3,t)-logrot(react,rm,12,t)
                   +logvib(tf[1:],t)-logvib(rf,t)-barrier*CM_KCAL*CM_K/t)
        rows.append(dict(temperature_K=t,TST_RRHO_cm3_molecule_s=float(np.exp(lograte)),
                         Wigner_diagnostic_cm3_molecule_s=float(np.exp(lograte)*(1+(CM_K*tf[0]/t)**2/24))))
    result = dict(surface='CBE2009 POTLIB ch52008',machine='local laptop',
                  method='harmonic saddle TST; Wigner diagnostic only',
                  transverse_mode_definition='bond_adapted_internal_valence_surface',
                  IRC_integrator='adaptive DOP853 mass-weighted Cartesian steepest descent',
                  SCT_SCTST_molecular_rate_qualified=False,rotational_symmetry_reactant=12,
                  rotational_symmetry_TS=3,additional_path_multiplicity=1,
                  classical_barrier_kcal=barrier,reactant_frequencies_cm=rf.tolist(),
                  TS_frequencies_cm=tf.tolist(),rates=rows,IRC_status='running',IRC=[])
    output = REPORT/'h_ch4_molecular_rates_internal.json'
    def save(): output.write_text(json.dumps(result,indent=2)+'\n')
    save(); print(json.dumps(dict(baseline_rates=rows)),flush=True)
    roots = np.repeat(np.sqrt(masses),3)
    tangent = tv[:,0]
    for sign in [-1,1]:
        sol, descent = adaptive_irc(pes, xyz, masses, tangent, sign, length=steps*ds)
        for j in range(0, steps+1, 10):
            arc = .01+j*ds
            x = sol.sol(arc)
            point = (x/roots).reshape(6,3)
            internal = valence_transverse_modes(pes,point,masses)
            transverse = internal['frequencies_cm']
            cartesian,_ = modes(pes,point,masses,descent(arc,x))
            entry = dict(branch=sign,step=j,arc_A_sqrt_amu=sign*arc,
                         xyz_A=point.tolist(),electronic_relative_cm=(pes(point)-pes(react6))*CM_KCAL,
                         transverse_frequencies_cm=transverse.tolist(),
                         cartesian_transverse_frequencies_cm=cartesian.tolist(),
                         metric_condition=internal['metric_condition'],
                         adiabatic_harmonic_relative_cm=(pes(point)-pes(react6))*CM_KCAL+
                             .5*(sum(transverse)-sum(rf)),
                         all_transverse_positive=bool(min(transverse)>0))
            result['IRC'].append(entry); save()
            print('IRC',sign,j,entry['electronic_relative_cm'],min(transverse),flush=True)
    result['IRC_status']='adaptive finite path completed; endpoint and initial-displacement convergence pending'
    save()


if __name__=='__main__': run()
