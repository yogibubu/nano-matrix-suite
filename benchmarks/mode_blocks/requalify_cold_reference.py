"""Compute cold observables on a requalified finite reference, without refitting."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import socket
import numpy as np
from threadpoolctl import threadpool_limits
from requalify_cascade import result_from_reference,atomic,save
from prepare_cascade_case import load_field
from verify_cascade_probabilities import reference_columns
from extend_cached_cascade import native_pair_batches
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,IR_TRANSITION_FACTOR
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','model','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--compute-host',required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--modal-transport',action='store_true')
    a=p.parse_args();assert socket.gethostname()==a.compute_host=='oracle.sns.it'
    a.output.mkdir(parents=True,exist_ok=True)
    reference=np.load(a.model/'reference.npz');states=reference['states'];columns=reference_columns(reference)
    vacuum=int(np.flatnonzero(states.sum(1)==0)[0]);ground=columns[:,vacuum]
    if not (np.array_equal(ground.indices,[vacuum]) and np.allclose(ground.data,[1.])):
        raise ValueError('This cold projection requires an unmixed vacuum')
    field=load_field(a.case);modal=_modalize_sonic_field(field)
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    if a.modal_transport:
        from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
        gamma=np.sqrt(modal[0]*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM;t=modal[1]/gamma[None,:]
        d1=np.einsum('ai,ij->aj',d1,t)
        d2=np.einsum('aij,ik,jl->akl',d2,t,t,optimize=True)
        d3=np.einsum('aijk,il,jm,kn->almn',d3,t,t,t,optimize=True)
    prop=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(reference),field,prop,modalized=modal,
        maximum_work=1000000000,moment_cache_bytes=0)
    pair=np.column_stack((np.full(len(states),vacuum,np.int64),np.arange(len(states))))
    bare=np.zeros((len(states),3,6),complex)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for packet,orders in native_pair_batches(provider,states,pair,pool,a.workers,completion_order=True):
            bare[packet[:,1]]=orders
    moments=columns.conj().T@bare.sum(1);strength=np.sum(abs(moments.reshape(-1,2,3))**2,axis=2).T
    gaps=reference['energies_cm']-reference['energies_cm'][vacuum]
    intensities=IR_TRANSITION_FACTOR*gaps[None,:]*strength
    rates=EINSTEIN_PER_CM3_AU2*gaps[None,:]**3*strength
    selected=(gaps>=2800)&(gaps<=3400)
    assert np.all(np.isfinite(rates)) and np.all(rates>=0)
    save(a.output/'cold_reference.npz',identity=reference['identity'],frequencies_cm=gaps,
         moments_au=moments,rates_s_inverse=rates,intensities_km_mol=intensities)
    atomic(a.output/'cold_reference.json',dict(verified=True,reference_identity=str(reference['identity']),
        reference_sha256=hashlib.sha256((a.model/'reference.npz').read_bytes()).hexdigest(),
        states=len(states),CH_integral_km_mol=intensities[:,selected].sum(1).tolist(),models=['M+E','M'],
        scope='Cold sticks on the corrected reference and supplied dipole; no fit or empirical rescaling'))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
