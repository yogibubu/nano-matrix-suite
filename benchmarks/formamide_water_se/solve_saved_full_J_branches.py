"""Finite-J lowest exchange branches using every saved active basis state."""
import argparse, json, os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--field',default='central')
    p.add_argument('--maximum-J',type=int,default=5)
    p.add_argument('--reference-remainder',type=Path)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from scipy.linalg import eigh
    from scipy.sparse.linalg import LinearOperator, lobpcg
    from matrix_rovib.native_rotor import angular_momentum_operators
    z=np.load(a.source/'BO_contraction.npz');H=np.load(a.source/(a.field+'_contraction.npz'))['hamiltonian_cm']
    remainder=np.zeros((3,3))
    if a.reference_remainder is not None:
        remainder=np.array(json.loads(a.reference_remainder.read_text())['remainder_in_spectral_frame_MHz'])/29979.2458
    rows=[];energies={};out=a.source/(a.field+('_matched' if a.reference_remainder else '')+'_full_J.json')
    for sector in sorted(set(z['sectors'].tolist())):
        ids=np.flatnonzero(z['sectors']==sector);h=H[np.ix_(ids,ids)];E,U=eigh(h)
        linear=[U.T.conj()@v[np.ix_(ids,ids)]@U for v in z['linear_cm']]
        quad=[[U.T.conj()@v[np.ix_(ids,ids)]@U for v in row] for row in z['quadratic_cm']]
        n=len(ids);energies[0,sector]=float(E[0])
        for i in range(3):
            for j in range(3):quad[i][j]+=np.eye(n)*remainder[i,j]
        for J in range(1,a.maximum_J+1):
            angular=angular_momentum_operators(J,'Ir');nr=2*J+1;dim=n*nr
            terms=[(linear[i],angular[i]) for i in range(3)]
            terms.extend((quad[i][j],.5*(angular[i]@angular[j]+angular[j]@angular[i])) for i in range(3) for j in range(3))
            terms=[(left,right) for left,right in terms if np.max(abs(right))>0]
            diag=np.repeat(E-E[0],nr).astype(float)
            for left,right in terms:diag+=np.outer(left.diagonal(),right.diagonal()).real.ravel()
            def action(v):
                block=np.asarray(v).reshape(n,nr,-1);value=(E-E[0])[:,None,None]*block
                for left,right in terms:
                    tmp=(left@block.reshape(n,-1)).reshape(n,nr,-1)
                    value=value+np.einsum('ijk,lj->ilk',tmp,right)
                return value.reshape(dim,-1)
            operator=LinearOperator((dim,dim),matvec=lambda v:action(v).ravel(),matmat=action,dtype=complex)
            denominator=np.maximum(diag,.05)
            precondition=LinearOperator((dim,dim),matvec=lambda v:np.asarray(v).ravel()/denominator,
                matmat=lambda v:v/denominator[:,None],dtype=complex)
            seed=np.zeros((dim,min(nr,3)),complex)
            # Seed with the lowest rigid-rotor levels at the band origin.
            rotor=sum(left[0,0]*right for left,right in terms);_,vectors=eigh(rotor)
            seed[:nr]=vectors[:,:seed.shape[1]]
            ev,vec=lobpcg(operator,seed,M=precondition,largest=False,tol=1e-10,maxiter=1500)
            k=int(np.argmin(ev));res=float(np.linalg.norm(action(vec[:,k]).ravel()-ev[k]*vec[:,k]))
            if res>1e-7:raise ValueError(f'Finite-J residual {res} cm^-1 exceeds qualification tolerance')
            energy=float(ev[k]+E[0]);energies[J,sector]=energy
            row=dict(sector=int(sector),J=J,energy_cm=energy,active_states=n,dimension=dim,residual_cm=res,
                frequency_MHz=(energy-energies[J-1,sector])*29979.2458)
            rows.append(row);out.write_text(json.dumps(dict(new_QM=0,all_saved_active_states_used=True,rows=rows),indent=2)+'\n');print(json.dumps(row),flush=True)
    out.write_text(json.dumps(dict(new_QM=0,all_saved_active_states_used=True,complete=True,rows=rows,
        reference_remainder=str(a.reference_remainder) if a.reference_remainder else None,
        scope='Finite-J prescribed-path active Hamiltonian, with explicit constant reference remainder when supplied; variable fast-bath rotation not included'),indent=2)+'\n')


if __name__=='__main__':main()
