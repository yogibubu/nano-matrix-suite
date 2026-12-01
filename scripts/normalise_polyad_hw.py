"""Use the existing uncoupled-band/rotor reference convention for Taylor HW.

Same overlap assignment and phase matching as analyze_fluoroethylene_ir.
The zero-angular calculation supplies the consistently dressed band moment;
no empirical fit or scalar linear-rotor coefficient is introduced.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import eigh,block_diag
from scipy.optimize import linear_sum_assignment
from full_metric_benchmark_common import require_compute_host
from matrix_rovib.herman_wallis import body_fixed_direction_cosines
from matrix_rovib.native_rotor import angular_momentum_operators


def array(record):return np.asarray(record['real'])+1j*np.asarray(record['imag'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--physical',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--operators',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-unreduced-diagnostic',action='store_true',
        help='explicit historical diagnostic only; never a qualified mixed-overtone prediction')
    a=p.parse_args();host=require_compute_host()
    physical=json.loads(a.physical.read_text());reference=json.loads(a.reference.read_text())
    overtone=any(sum(parent)>1 for parent in physical['upper_parents'])
    complete=all(r.get('retained_contact_complete') and r.get('coordinate_gauge_transport_complete')
                 for r in (physical,reference))
    if overtone and not complete and not a.allow_unreduced_diagnostic:
        raise ValueError('Mixed-overtone HW requires consistent retained coordinate gauge and internal contact; '
                         'unreduced results may only be requested explicitly as diagnostics')
    if physical['upper_parents']!=reference['upper_parents'] or physical['operator_sha256']!=reference['operator_sha256']:
        raise ValueError('band moment and physical line must use the same frozen parent field')
    if not reference.get('rotationless_vector_reference'):
        raise ValueError('a declared Cartesian zero-angular reference is required')
    hz=sum(map(array,reference['upper_hamiltonian_orders_cm']))[::3,::3]
    ez,uz=eigh(hz);np_parent=len(ez)
    jl,ju=physical.get('lower_J',0),physical.get('upper_J',1)
    nl,nu=2*jl+1,2*ju+1
    parent_vectors=np.kron(uz,np.eye(nu))
    hp=sum(map(array,physical['upper_hamiltonian_orders_cm']))
    in_bands=parent_vectors.conj().T@hp@parent_vectors
    blocks=[eigh(in_bands[nu*i:nu*i+nu,nu*i:nu*i+nu])[1] for i in range(np_parent)]
    model=parent_vectors@block_diag(*blocks)
    full_vectors=array(physical['upper_eigenvectors'])
    overlaps=model.conj().T@full_vectors
    ii,jj=linear_sum_assignment(-abs(overlaps)**2)
    matched=jj[np.argsort(ii)]
    jet=np.load(a.operators);mu=.5*jet['G0'][-3:,-3:]
    # Phases and degenerate-subspace gauges belong to the saved endpoint
    # basis. A fresh eigensolve may choose different eigenvector signs.
    if 'endpoint_rotations' in physical:
        rotations=list(map(array,physical['endpoint_rotations']))
    else:
        # Historical J=0/1 records used NumPy's endpoint rotor gauge.
        rotations=[]
        for j in (jl,ju):
            angular=np.array(angular_momentum_operators(j))
            rotations.append(np.linalg.eigh(np.einsum('ab,akm,bml->kl',mu,angular,angular))[1])
    phi=np.einsum('ik,akm,mj->aij',rotations[0].conj().T,
        body_fixed_direction_cosines(jl,ju),rotations[1])
    moments=sum(map(array,reference['retained_moment_orders_debye'])).reshape(np_parent,3)
    baseline=np.einsum('pa,alr->lpr',moments,phi).reshape(nl,np_parent*nu)@model
    vl=array(physical['lower_eigenvectors']) if 'lower_eigenvectors' in physical else np.eye(nl)
    baseline=vl.conj().T@baseline
    full_orders=list(map(array,physical['moment_orders_debye']))
    el,eu=(physical.get(key) for key in ('lower_energies_cm','upper_energies_cm'))
    row=[]
    parent_index=np.argmax(abs(uz)**2,axis=0)
    for il in range(nl):
      for i,actual in enumerate(matched):
        ref=baseline[il,i];s0=float(abs(ref)**2)
        amps=[value[il,actual] for value in full_orders];s=float(abs(sum(amps))**2)
        if max(s0,s)<1e-14:continue
        phase=np.exp(-1j*np.angle(overlaps[i,actual]))
        ratios=[value*phase/ref for value in amps] if s0>1e-14 else None
        row.append(dict(parent=physical['upper_parents'][parent_index[i//nu]],
            lower_J=jl,upper_J=ju,lower_level=il,
            band=i//nu,rotor_level=i%nu,matched_root=int(actual),
            frequency_cm=float(eu[actual]-el[il]) if eu is not None else physical['frequencies_cm'][actual],strength_D2=s,
            band_rotor_reference_D2=s0,HW_factor=s/s0 if s0>1e-14 else None,
            signed_amplitude_orders=[dict(real=float((x*phase).real),imag=float((x*phase).imag)) for x in amps],
            signed_amplitude_ratio_orders=([dict(real=float(x.real),imag=float(x.imag)) for x in ratios] if ratios else None),
            parent_overlap=float(abs(overlaps[i,actual])**2)))
    report=dict(host=host,coordinate_kind=physical['coordinate_kind'],
        method='normalized second-order Taylor polyad HW response; PDVCI is separate',
        retained_contact_complete=bool(complete),
        unreduced_diagnostic=bool(overtone and not complete),
        source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.physical,a.reference,a.operators)},
        rotationless_origins_cm=(ez-float(array(reference['lower_hamiltonian_orders_cm'][0])[0,0].real)
            -float(array(reference['lower_hamiltonian_orders_cm'][1])[0,0].real)
            -float(array(reference['lower_hamiltonian_orders_cm'][2])[0,0].real)).tolist(),
        rows=row)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
