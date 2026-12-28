"""Exact polynomial/derivative matrices on arbitrary multimode blocks."""
import numpy as np
from rovib_polynomial_control import PolynomialControl
from rovib_kinetic_polynomial_control import CoefficientPolynomial


class OrderedPolynomial:
    def __init__(self,source,order):
        self.powers=source.powers[:,order];self.coefficients=source.coefficients;self.components=source.components
    def __call__(self,q):
        values=np.prod(np.asarray(q)[:,None,:]**self.powers[None,:,:],axis=2)
        return np.tensordot(values,self.coefficients,axes=(1,0))


def block_polynomial_matrix(polynomial,blocks,rows,*,left=None,right=None):
    size=len(rows);offsets=np.r_[0,np.cumsum([b.coordinates.shape[1] for b in blocks])]
    owner=np.repeat(np.arange(len(blocks)),np.diff(offsets));groups={};moments={}
    result=np.zeros(polynomial.components+(size,size))
    for powers,coefficient in zip(polynomial.powers,polynomial.coefficients):
        support=set(owner[np.flatnonzero(powers)])
        if left is not None:support.add(owner[left])
        if right is not None:support.add(owner[right])
        support=tuple(sorted(support))
        if support not in groups:
            spectators=[b for b in range(len(blocks)) if b not in support];table={}
            for i,row in enumerate(rows):table.setdefault(tuple(row[spectators]),[]).append(i)
            groups[support]=[np.array(indices,int) for indices in table.values()]
        local=[]
        for b in support:
            block=blocks[b];p=tuple(powers[offsets[b]:offsets[b+1]])
            l=None if left is None or owner[left]!=b else left-offsets[b]
            r=None if right is None or owner[right]!=b else right-offsets[b]
            key=(b,p,l,r)
            if key not in moments:
                value=np.prod(block.coordinates**np.array(p)[None,:],axis=1)
                bra=block.values if l is None else block.derivatives[:,l]
                ket=block.values if r is None else block.derivatives[:,r]
                moments[key]=bra.T@(value[:,None]*ket)
            local.append((b,moments[key]))
        for indices in groups[support]:
            small=np.ones((len(indices),len(indices)))
            for b,matrix in local:
                levels=rows[indices,b];small*=matrix[np.ix_(levels,levels)]
            result[...,indices[:,None],indices[None,:]]+=coefficient[...,None,None]*small
    return result


class BlockPolynomialControl(PolynomialControl):
    def __init__(self,field,blocks,rows,reference,reference_matrix,potential,dipole):
        self.field=field;self.reference=reference;self.potential=potential;self.dipole=dipole
        self.matrix=block_polynomial_matrix(dipole,blocks,rows)
        self.hamiltonian=reference_matrix(rows)+block_polynomial_matrix(potential,blocks,rows)
        sizes=[b.coordinates.shape[1] for b in blocks];offsets=np.r_[0,np.cumsum(sizes)];n=offsets[-1]
        v0=float(field(np.zeros((1,n))).potential_cm[0]);self.hamiltonian+=(len(blocks)-1)*v0*np.eye(len(rows))
        for b,block in enumerate(blocks):
            q=np.zeros((len(block.values),n));q[:,offsets[b]:offsets[b+1]]=block.coordinates
            small=block.values.T@(field(q).potential_cm[:,None]*block.values)
            mask=np.ones((len(rows),len(rows)),bool)
            for other in range(len(blocks)):
                if other!=b:mask&=rows[:,None,other]==rows[None,:,other]
            ids=rows[:,b];self.hamiltonian-=small[np.ix_(ids,ids)]*mask


def block_h31_operator(blocks,rows,hessian):
    """Bare quadratic mixed metric, with derivatives inside multimode blocks."""
    dimension=hessian.shape[0];result=np.zeros((3,len(rows),len(rows)),complex)
    for i in range(dimension):
        terms={}
        for k in range(dimension):
            for l in range(k+1):
                coefficient=hessian[i,:,k,l]*(1 if k==l else 2)
                if not np.any(coefficient):continue
                powers=np.zeros(dimension,int);powers[k]+=1;powers[l]+=1
                terms[tuple(powers)]=coefficient
        if not terms:continue
        polynomial=CoefficientPolynomial(terms)
        left=block_polynomial_matrix(polynomial,blocks,rows,left=i)
        right=block_polynomial_matrix(polynomial,blocks,rows,right=i)
        result+=.25j*(left-right)
    if np.max(abs(result-result.conj().swapaxes(-1,-2)))>1e-10:raise ValueError('multimode bare H31 is not Hermitian')
    return result
