"""Finite experimental holdout check using existing ZAFF and DVR owners."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from matrix_zaff.radial import MorsePotential
from matrix_dvr.sine_galerkin import sine_product_quadrature
from matrix_gf.harmonic import CM_PER_HARTREE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('observations',type=Path); p.add_argument('output',type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    tick=perf_counter();obs=json.loads(a.observations.read_text())
    if obs['calibration_v'] != [1,2]:raise ValueError('Frozen two-band calibration required')
    measured=np.asarray(obs['observed_shifts_cm'])
    wx=(2*measured[0]-measured[1])/2;we=measured[0]+2*wx
    reduced_mass=126.904473/2*1822.888486209
    depth=we**2/(4*wx);r0=2.6663/.529177210903
    alpha=np.sqrt(2*reduced_mass*wx/CM_PER_HARTREE)
    potential=MorsePotential(depth,r0,alpha*r0)
    cases=[]
    for n,q,bounds in [(192,384,[3.5,8.5]),(256,512,[3.5,8.5]),(320,640,[3.2,9.0])]:
        rule=sine_product_quadrature([bounds],[n],[q])
        v=np.array([potential.derivatives(r).energy+depth for r in rule['points'][:,0]])
        phi=rule['values'];momentum=rule['momenta'][:,0,:]
        h=(momentum.conj().T@momentum).real*CM_PER_HARTREE/(2*reduced_mass)+phi.T@(v[:,None]*phi)
        energies=eigh(h,subset_by_index=(0,15),eigvals_only=True)
        cases.append(dict(basis=n,quadrature=q,bounds_bohr=bounds,shifts_cm=(energies[1:]-energies[0]).tolist()))
    shifts=np.asarray(cases[-1]['shifts_cm']);v=np.arange(1,16)
    rows=[dict(v=int(k),calibration=bool(k in obs['calibration_v']),observed_cm=float(ob),
        DVR_cm=float(calc),DVR_minus_observed_cm=float(calc-ob),
        harmonic_cm=float(we*k),harmonic_minus_observed_cm=float(we*k-ob))
        for k,ob,calc in zip(v,measured,shifts)]
    selected=np.asarray(obs['validation_v'])-1
    result=dict(host=socket.getfqdn(),observations=obs,parameters=dict(omega_e_cm=float(we),
        omega_exe_cm=float(wx),depth_cm=float(depth),beta=float(alpha*r0),r_origin_bohr=float(r0)),
        coordinate_note='Bond length; fixed J=0 reduced mass. Origin uses the gas reference distance only to locate the well, not to fit a rotational observable.',
        controls=cases,maximum_last_basis_domain_change_cm=float(max(abs(shifts-cases[-2]['shifts_cm']))),
        maximum_DVR_minus_exact_Morse_cm=float(max(abs(shifts-(we*v-wx*v*(v+1))))),
        maximum_heldout_error_cm=float(max(abs((shifts-measured)[selected]))),
        maximum_harmonic_heldout_error_cm=float(max(abs((we*v-measured)[selected]))),
        comparisons=rows,new_electronic_points=0,seconds=perf_counter()-tick,
        source_sha256=hashlib.sha256(a.observations.read_bytes()).hexdigest(),
        scope='Two low measured bands calibrate the Morse potential; thirteen higher measured bands are held out. This is not a predictive ab initio potential or an intensity validation.')
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
