"""Bounded coefficient matching to the published A/Ir tetrad normal form.

Reuses saved Hamiltonians, coordinate generators, canonical wave images,
retained-unitary transport and native Watson angular operators. This adapter
specifies the experimental retained operator subset; it introduces no new
wave solver, state selection, field acquisition or variational treatment.
"""
from pathlib import Path
from itertools import combinations_with_replacement,permutations
import argparse,json
import numpy as np
from scipy.linalg import lstsq
from compare_hw_tetrad_contact import load
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.normal_polyad_hw import point_map_contact_generators,retained_coordinate_unitary
from matrix_trinity.normal_rovib import contract_normal_operators,contract_normal_product
from matrix_trinity.occupation_operators import OccupationTransitionOperator
from matrix_pdvci.effective import retained_unitary_property_orders
from matrix_rovib.native_rotor import angular_momentum_operators


def sym(aj,word):
    nr=len(aj[0]);seq=set(permutations(word))
    result=np.zeros((nr,nr),complex)
    for w in seq:
        v=np.eye(nr,dtype=complex)
        for k in w:v=v@aj[k]
        result+=v/len(seq)
    return result


def vec(mats):
    z=np.concatenate([m.ravel() for m in mats]);return np.r_[z.real,z.imag]


def first_wave(o,extra,parents,J,u):
    A=o.h30+extra['reference_linear_potential'] if 'reference_linear_potential' in extra else o.h30
    polys=(A,*o.c21,*o.rotational_orders[1]);nr=2*J+1
    tr=OccupationTransitionOperator(polys,units='cm-1').transitions(parents,maximum_dense_bytes=512*1024**2)
    states=sorted(set(map(tuple,tr.final_occupations))|set(map(tuple,parents)));idx={s:i for i,s in enumerate(states)}
    aj0=np.asarray(angular_momentum_operators(J));rot0=np.array([next(iter(p.terms.values()),0) for p in o.rotational_orders[0]]).reshape(3,3)
    er=np.diag(u.conj().T@np.einsum('ab,akm,bml->kl',rot0,aj0,aj0)@u).real
    aj=np.einsum('ik,akl,lj->aij',u.conj().T,aj0,u)
    words=(np.eye(nr),*aj,*(aj[a]@aj[b] for a in range(3) for b in range(3)))
    image=np.zeros((len(states)*nr,len(parents)*nr),complex)
    e=((np.asarray(states)+.5)@o.frequencies_cm)[:,None]+er
    ep=((parents+.5)@o.frequencies_cm)[:,None]+er
    selected=set(map(tuple,parents))
    for col,target,amps in zip(tr.initial_rows,tr.final_occupations,tr.amplitudes):
        if tuple(target) in selected:continue
        row=idx[tuple(target)];matrix=sum(a*w for a,w in zip(amps,words));den=ep[col][None,:]-e[row][:,None]
        if np.min(abs(den))<=.01:raise ValueError('external wave pole')
        image[row*nr:(row+1)*nr,col*nr:(col+1)*nr]+=matrix/den
    # Return the physical angular basis, not an independently rephased rotor.
    image=image.reshape(len(states),nr,len(parents),nr)
    image=np.einsum('ab,sbpc,dc->sapd',u,image,u.conj())
    return states,image.reshape(len(states)*nr,len(parents)*nr)


def contact(h):
    nr=len(h[0])//4;energy=np.diag(h[0]).real
    # h0 is diagonal only in its native rotor eigenbasis.
    remove=np.zeros_like(h[1])
    for a,b in ((0,3),(1,2)):
        remove[a*nr:(a+1)*nr,b*nr:(b+1)*nr]=h[1][a*nr:(a+1)*nr,b*nr:(b+1)*nr]
        remove[b*nr:(b+1)*nr,a*nr:(a+1)*nr]=h[1][b*nr:(b+1)*nr,a*nr:(a+1)*nr]
    den=energy[:,None]-energy[None,:];s=np.zeros_like(remove);mask=abs(remove)>1e-14
    s[mask]=-remove[mask]/den[mask]
    U=(np.eye(len(energy)),s,.5*s@s)
    return retained_unitary_property_orders(h,U,U)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--campaign',type=Path,required=True);ap.add_argument('--post-vibrational',action='store_true');args=ap.parse_args();host=require_compute_host()
    root=args.campaign;out=root/'experimental_tetrad_contact_20261121';n=12
    parents=np.zeros((4,n),int);parents[0,3]=1;parents[1,4]=1;parents[2,2]=1;parents[3,0]=2
    if args.post_vibrational:
        previous_file=out/'harmonic_reference_comparison.json'
        previous=json.loads((previous_file if previous_file.exists() else out/'fit_convention_comparison_qualified.json').read_text())
        if not previous_file.exists():previous_file.write_text(json.dumps(previous,indent=2)+'\n')
        audits=previous['coordinate_audits'];models={c:[] for c in ('rectilinear','curvilinear')}
        for c in models:
            diagonal=next(q for q in previous['diagonal_A_Ir_qualification'] if q['chart']==c)['diagonal_A_reduction']
            for j in (1,2,3):
                h=np.load(out/f'{c}_common_contact_J{j}.npz')['orders'];nr=2*j+1;aj=np.asarray(angular_momentum_operators(j))
                delta=np.zeros_like(h[0])
                for parent,q in enumerate(diagonal):
                    coeff=q['constant_and_rotational_coefficients_cm'];sl=slice(parent*nr,(parent+1)*nr)
                    delta[sl,sl]=coeff[0]*np.eye(nr)+sum(v*(a@a) for v,a in zip(coeff[1:4],aj))
                # Explicit spectral-reference regrading: H0+H1+H2 is unchanged.
                stage=(h[0]+delta,h[1],h[2]-delta)
                if np.max(abs(sum(stage)-sum(h)))>1e-10:raise ValueError('reference regrading changed the Hamiltonian')
                models[c].append(stage);np.savez_compressed(out/f'{c}_reference_stage_J{j}.npz',orders=np.array(stage))
    else:
        old=np.load(root/'perturbative_overtone_closure_20261121/coordinate_contact.npz')
        g1,g2=point_map_contact_generators(old['second_map'],old['third_map'],coordinate_id='saved qualified coordinate map')
        gp=contract_normal_operators((g1,g2),parents);g11=contract_normal_product(g1,g1,parents)
        tr=OccupationTransitionOperator((g1,),units='coordinate generator').transitions(parents,maximum_dense_bytes=512*1024**2)
        gs=sorted(set(map(tuple,tr.final_occupations)));gi={s:i for i,s in enumerate(gs)};gc=np.zeros((len(gs),4),complex)
        for col,target,v in zip(tr.initial_rows,tr.final_occupations,tr.amplitudes):gc[gi[tuple(target)],col]+=v[0]
        sources={c:load(root/'perturbative_normal_20261121_axial'/f'operators_{c}.npz') for c in ('rectilinear','curvilinear')}
        models={c:[] for c in sources};audits=[]
        for J in (1,2,3):
            nr=2*J+1;records={c:np.load(out/f'{c}_J{J}.npz') for c in sources};images={};orders={}
            for c,(o,_,extra) in sources.items():
                u=records[c]['rotor_rotation'];T=np.kron(np.eye(4),u)
                orders[c]=tuple(T@h@T.conj().T for h in records[c]['raw_orders'])
                images[c]=first_wave(o,extra,parents,J,u)
            union=sorted(set(gs)|set(images['rectilinear'][0])|set(images['curvilinear'][0]));ix={s:i for i,s in enumerate(union)}
            def expand(states,columns):
                a=np.zeros((len(union),nr,4,nr),complex);a[[ix[s] for s in states]]=columns.reshape(len(states),nr,4,nr);return a.reshape(len(union)*nr,4*nr)
            ss=np.zeros((len(union),4),complex);ss[[ix[s] for s in gs]]=gc
            W=retained_coordinate_unitary(*(np.kron(x,np.eye(nr)) for x in (*gp,g11)),np.kron(ss,np.eye(nr)),*(expand(*images[c]) for c in sources))
            unitarity=max(float(np.max(abs(sum(W[i].conj().T@W[k-i] for i in range(k+1))-(np.eye(4*nr) if k==0 else 0)))) for k in range(3))
            Wr=tuple(w.conj().T for w in W)
            hc=retained_unitary_property_orders(orders['curvilinear'],Wr,Wr)
            covariance=[float(np.max(abs(a-b))) for a,b in zip(hc,orders['rectilinear'])]
            # Both are now the same R-coordinate canonical convention.
            for c,h in (('rectilinear',orders['rectilinear']),('curvilinear',hc)):
                u=records['rectilinear']['rotor_rotation'];T=np.kron(np.eye(4),u)
                native=tuple(T.conj().T@v@T for v in h);reduced=contact(native)
                physical=tuple(T@v@T.conj().T for v in reduced)
                models[c].append(physical)
                np.savez_compressed(out/f'{c}_common_contact_J{J}.npz',orders=np.array(physical),coordinate_unitary=np.array(W))
            audits.append(dict(J=J,unitarity_error=unitarity,coordinate_covariance_cm=covariance))
            print('COMMON_CONTACT',audits[-1],flush=True)
    js=(1,2,3);angular={j:np.asarray(angular_momentum_operators(j)) for j in js}
    # Weyl-symmetrized angular words make polynomial degree explicit. Include
    # degree five to separate denominator-resummation terms before the fixed
    # quartic spectroscopic normal form is matched.
    words=[]
    for degree in range(1,6):
        for word in combinations_with_replacement(range(3),degree):
            if sum(k in (0,1) for k in word)%2==1:words.append(word)
    ops={w:[(1j if len(w)%2 else 1)*sym(angular[j],w) for j in js] for w in words}
    M=np.column_stack([vec(ops[w]) for w in words]);sc=np.linalg.norm(M,axis=0);Ms=M/sc
    if np.linalg.matrix_rank(Ms)!=len(words):raise ValueError(('angular polynomial rank deficiency',np.linalg.matrix_rank(Ms),len(words)))
    keep=[i for i,w in enumerate(words) if len(w)<=4];target=[words.index((1,)),words.index((1,2))]
    forbidden=[i for i in keep if i not in target]
    def coefficients(mats):
        x=lstsq(Ms,vec(mats),cond=1e-12)[0]/sc
        return x,float(np.max(abs(M@x-vec(mats))))
    report=dict(host=host,common_coordinate_gauge='rectilinear canonical',contact_stage='experimental tetrad first contact plus target-block spectroscopic normal form',angular_degree=4,coordinate_audits=audits,
        reference_stage=('post-vibrational deperturbed energies and rotational constants' if args.post_vibrational else 'harmonic reference diagnostic'),experimental=dict(xi_b_cm=.022858,xi_b_sigma_cm=.000022,eta_bc_cm=-.0000867,eta_bc_sigma_cm=.0000025),rows=[])
    for chart,series in models.items():
        block=[h[2][(2*j+1):2*(2*j+1),3*(2*j+1):4*(2*j+1)] for j,h in zip(js,series)]
        original,source_residual=coefficients(block)
        commcols=[]
        for i in forbidden:
            matrices=[]
            for k,j in enumerate(js):
                nr=2*j+1;h0=series[k][0];s=ops[words[i]][k]
                matrices.append(h0[nr:2*nr,nr:2*nr]@s-s@h0[3*nr:4*nr,3*nr:4*nr])
            cc,_=coefficients(matrices);commcols.append(cc[keep])
        unit=np.eye(len(words))[keep][:,target];unit[:,1]*=2 # fitted eta multiplies the full anticommutator
        L=np.column_stack([unit,-np.column_stack(commcols)])
        norms=np.linalg.norm(L,axis=0);answer,_,rank,sv=lstsq(L/norms,original[keep],cond=1e-12);answer/=norms
        if rank!=len(keep):raise ValueError(('normal-form rank deficiency',rank,len(keep)))
        error=float(np.max(abs(L@answer-original[keep])))
        xi,eta=answer[:2];generator=answer[2:]
        # Direct retained-unitary application checks the matched coefficients.
        transformed=[]
        for k,j in enumerate(js):
            nr=2*j+1;S=np.zeros_like(series[k][0]);sb=sum(c*ops[words[i]][k] for c,i in zip(generator,forbidden))
            S[nr:2*nr,3*nr:4*nr]=sb;S[3*nr:4*nr,nr:2*nr]=-sb.conj().T
            U=(np.eye(4*nr),np.zeros_like(S),S)
            h=retained_unitary_property_orders(series[k],U,U)
            transformed.append(h[2][nr:2*nr,3*nr:4*nr]);np.savez_compressed(out/f'{chart}_normal_form_J{j}.npz',orders=np.array(h),second_generator=S)
        check,_=coefficients(transformed)
        row=dict(chart=chart,xi_b_cm=float(xi),eta_bc_cm=float(eta),relative_xi_error=float(xi/.022858-1),relative_eta_error=float(eta/-.0000867-1),source_polynomial_residual_cm=source_residual,normal_form_coefficient_residual_cm=error,
            transformed_retained_coefficient_error_cm=float(np.max(abs(check[keep]-unit@answer[:2]))),rank=int(rank),condition_number=float(sv[0]/sv[-1]),omitted_degree_five_coefficients={str(words[i]):float(check[i]) for i in range(len(words)) if i not in keep})
        report['rows'].append(row);print('NORMAL_FORM',json.dumps(row),flush=True)
    (out/'fit_convention_comparison.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
