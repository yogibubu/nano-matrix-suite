"""Hamiltonian-only experimental-tetrad contact from saved molecular jets.

Reuse occupation transitions, canonical wave/property contraction, retained
unitary transport and native LOCK angular operators. No PES/DMS acquisition,
full external closure, stretching diagonalization or variational reference.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.sparse import bmat,csr_matrix,diags
from calculate_normal_polyad_hw import load
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.occupation_operators import OccupationTransitionOperator
from matrix_pdvci.effective import CanonicalWaveOperator,second_order_transition_property_orders,retained_unitary_property_orders
from matrix_rovib.native_rotor import angular_momentum_operators


def build(o,extra,J):
    n=len(o.frequencies_cm);parents=np.zeros((4,n),int)
    parents[0,3]=1;parents[1,4]=1;parents[2,2]=1;parents[3,0]=2
    A=o.h30+extra['reference_linear_potential'] if 'reference_linear_potential' in extra else o.h30
    H=o.h40+extra['reference_curvature_correction'] if 'reference_curvature_correction' in extra else o.h40
    polys=(A,*o.c21,*o.rotational_orders[1],H,*o.c31_bare,*o.rotational_orders[2])
    tr=OccupationTransitionOperator(polys,units='cm-1').transitions(parents,maximum_dense_bytes=1024**3)
    states=sorted(set(map(tuple,tr.final_occupations))|set(map(tuple,parents)));idx={s:i for i,s in enumerate(states)}
    nr=2*J+1;aj=np.asarray(angular_momentum_operators(J));rr=np.array([next(iter(p.terms.values()),0) for p in o.rotational_orders[0]]).reshape(3,3)
    er,u=np.linalg.eigh(np.einsum('ab,akm,bml->kl',rr,aj,aj));aj=np.einsum('ik,akl,lj->aij',u.conj().T,aj,u)
    words=(np.eye(nr),*aj,*(aj[a]@aj[b] for a in range(3) for b in range(3)))
    mats=[np.zeros((len(states)*nr,4*nr),complex) for _ in range(2)]
    for col,target,amps in zip(tr.initial_rows,tr.final_occupations,tr.amplitudes):
        dest=slice(idx[tuple(target)]*nr,(idx[tuple(target)]+1)*nr);column=slice(col*nr,(col+1)*nr)
        for k in range(2):mats[k][dest,column]+=sum(x*v for x,v in zip(amps[13*k:13*(k+1)],words))
    pp=np.array([idx[tuple(s)]*nr+a for s in parents for a in range(nr)]);qq=np.setdiff1d(np.arange(len(states)*nr),pp)
    energies=((np.asarray(states)+.5)@o.frequencies_cm)[:,None]+er
    ep=energies.ravel()[pp];eq=energies.ravel()[qq];den=ep[None]-eq[:,None]
    gap=float(np.min(abs(den)))
    if gap<=.01:raise ValueError(('unresolved external pole',gap))
    vpp=mats[0][pp];vqp=mats[0][qq];wave=CanonicalWaveOperator(tuple(range(len(pp))),tuple(range(len(pp),len(pp)+len(qq))),vqp/den,np.zeros_like(vqp))
    h0=diags(np.r_[ep,eq]);v=bmat([[csr_matrix(vpp),csr_matrix(vqp.conj().T)],[csr_matrix(vqp),csr_matrix((len(qq),len(qq)))]],format='csr')
    v2=bmat([[csr_matrix(mats[1][pp]),None],[None,csr_matrix((len(qq),len(qq)))]],format='csr')
    h=tuple(np.asarray(x,complex) for x in second_order_transition_property_orders((h0,v,v2),wave,wave))
    # Experimental normal form retains ordinary nu8/nu10 and nu8/nu11
    # Coriolis interactions; scalar nu8/2nu9 and nu10/nu11 Jc are absent.
    remove=np.zeros_like(h[1])
    for a,b in ((0,3),(1,2)):
        remove[a*nr:(a+1)*nr,b*nr:(b+1)*nr]=h[1][a*nr:(a+1)*nr,b*nr:(b+1)*nr]
        remove[b*nr:(b+1)*nr,a*nr:(a+1)*nr]=h[1][b*nr:(b+1)*nr,a*nr:(a+1)*nr]
    gapmat=ep[:,None]-ep[None,:];s1=np.zeros_like(remove);mask=abs(remove)>1e-15
    if np.any(abs(gapmat[mask])<=.01):raise ValueError('internal contact pole')
    s1[mask]=-remove[mask]/gapmat[mask]
    unit=(np.eye(len(pp)),s1,.5*s1@s1)
    hh=retained_unitary_property_orders(h,unit,unit)
    return h,hh,aj,u,dict(first_connected_occupations=len(states),minimum_external_gap_cm=gap,first_elimination_residual_cm=float(np.max(abs(hh[1]-(h[1]-remove)))),first_generator_norm=float(np.linalg.norm(s1,2)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();host=require_compute_host();args.output.mkdir(parents=True,exist_ok=True);report=dict(host=host,parents=['nu8','nu10','nu11','2nu9'],new_electronic_jobs=0,stretchings='perturbative',reuse=['OccupationTransitionOperator','CanonicalWaveOperator','second_order_transition_property_orders','retained_unitary_property_orders','native angular_momentum_operators'],rows=[])
    for chart in ('rectilinear','curvilinear'):
        source=args.campaign/'perturbative_normal_20261121_axial'/f'operators_{chart}.npz'
        binding_path=args.output/'source_binding.json';binding=json.loads(binding_path.read_text()) if binding_path.exists() else {}
        fingerprint=hashlib.sha256(source.read_bytes()).hexdigest()
        if chart in binding and binding[chart]!=fingerprint:raise ValueError('saved tetrad uses another molecular field')
        if chart not in binding and any(args.output.glob(f'{chart}_J*.npz')):raise ValueError('existing unbound checkpoint; inspect its provenance before reuse')
        binding[chart]=fingerprint;binding_path.write_text(json.dumps(binding,indent=2)+'\n')
        o,_,extra=load(source)
        for J in (1,2,3):
            checkpoint=args.output/f'{chart}_J{J}.npz';rowpath=checkpoint.with_suffix('.json')
            if checkpoint.exists():
                if not rowpath.exists():raise ValueError('checkpoint is missing its row/provenance record')
                row=json.loads(rowpath.read_text());report['rows'].append(row);print('RESUMED',chart,J,flush=True);continue
            h,hh,aj,u,audit=build(o,extra,J);nr=2*J+1
            # Report projections as diagnostics; no fitted-parameter claim
            # precedes the angular/reduction audit across J and both charts.
            basis=[1j*aj[0],1j*aj[1],aj[1]@aj[2]+aj[2]@aj[1],aj[0]@aj[2]+aj[2]@aj[0]]
            block=hh[2][nr:2*nr,3*nr:4*nr];design=np.stack([v.ravel() for v in basis],axis=1)
            x,_,rank,_=np.linalg.lstsq(design,block.ravel(),rcond=1e-12)
            error=float(np.max(abs(block-sum(c*v for c,v in zip(x,basis)))))
            row=dict(chart=chart,J=J,linear_a=x[0].real,linear_b=x[1].real,quadratic_bc=x[2].real,quadratic_ac=x[3].real,angular_residual_cm=error,**audit)
            report['rows'].append(row)
            np.savez_compressed(args.output/f'{chart}_J{J}.npz',raw_orders=np.array(h),contact_orders=np.array(hh),rotor_rotation=u,angular=aj)
            rowpath.write_text(json.dumps(row,indent=2)+'\n')
            print(json.dumps(row),flush=True)
    (args.output/'contact_diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
