"""Exact quadratic-metric kinetic control in correlated multimode blocks.

The reference is subtracted pointwise and added as its exact finite-basis
matrix. The actual metric and density gradient are never truncated.
"""
import numpy as np
from rovib_kinetic_polynomial_control import KineticPolynomialControl,CoefficientPolynomial
from rovib_block_polynomial_control import block_polynomial_matrix


def block_kinetic_matrix(polynomial,ell0,ell1,blocks,rows):
    offsets=np.r_[0,np.cumsum([b.coordinates.shape[1] for b in blocks])]
    dimension=int(offsets[-1]);owner=np.repeat(np.arange(len(blocks)),np.diff(offsets))
    local={};moments={}
    def add(powers,coefficient,left=None,right=None,transpose=False):
        if coefficient==0:return
        support=set(owner[np.flatnonzero(powers)])
        if left is not None:support.add(owner[left])
        if right is not None:support.add(owner[right])
        support=tuple(sorted(support))
        if support not in local:
            states,inverse=np.unique(rows[:,support],axis=0,return_inverse=True)
            local[support]=(states,inverse,np.zeros((len(states),len(states))))
        states,inverse,operator=local[support];small=np.ones(operator.shape)
        for axis,b in enumerate(support):
            block=blocks[b];p=tuple(powers[offsets[b]:offsets[b+1]])
            l=None if left is None or owner[left]!=b else left-offsets[b]
            r=None if right is None or owner[right]!=b else right-offsets[b]
            key=(b,p,l,r)
            if key not in moments:
                value=np.prod(block.coordinates**np.array(p)[None,:],axis=1)
                bra=block.values if l is None else block.derivatives[:,l]-.5*ell0[offsets[b]+l]*block.values
                ket=block.values if r is None else block.derivatives[:,r]-.5*ell0[offsets[b]+r]*block.values
                moments[key]=bra.T@(value[:,None]*ket)
            ids=states[:,axis];small*=moments[key][np.ix_(ids,ids)]
        operator+=coefficient*(small+small.T if transpose else small)
    vector={};scalar={}
    for powers,coefficient in zip(polynomial.powers,polynomial.coefficients):
        for i in range(dimension):
            for j in range(i+1):add(powers,.5*coefficient[i,j],i,j,transpose=i!=j)
        for k in range(dimension):
            power=powers.copy();power[k]+=1;key=tuple(power)
            vector.setdefault(key,np.zeros(dimension));vector[key]+=coefficient@ell1[:,k]
    for powers,coefficient in vector.items():
        for i in range(dimension):add(np.array(powers),-.25*coefficient[i],i,transpose=True)
        for k in range(dimension):
            power=np.array(powers);power[k]+=1;key=tuple(power)
            scalar[key]=scalar.get(key,0.)+.125*(ell1[:,k]@coefficient)
    result=np.zeros((len(rows),len(rows)))
    for support,(states,inverse,operator) in local.items():
        spectators=[b for b in range(len(blocks)) if b not in support];groups={}
        for i,row in enumerate(rows):groups.setdefault(tuple(row[spectators]),[]).append(i)
        for indices in groups.values():
            indices=np.array(indices,int);ids=inverse[indices]
            result[np.ix_(indices,indices)]+=operator[np.ix_(ids,ids)]
    if scalar:result+=block_polynomial_matrix(CoefficientPolynomial(scalar),blocks,rows)
    if np.max(abs(result-result.T))>1e-8:raise ValueError('block reference kinetic matrix is not symmetric')
    return result


class BlockKineticPolynomialControl(KineticPolynomialControl):
    def __init__(self,field,blocks,rows,potential,dipole,metric,ell0,ell1,*,exact_matrices=None):
        self.field=field;self.potential=potential;self.dipole=dipole;self.metric=metric
        self.ell0=np.asarray(ell0);self.ell1=np.asarray(ell1);self.n=len(ell0)
        point=field(np.zeros((1,self.n)));self.coordinate_id=point.coordinate_id
        self.rot0=point.metric_cm[0,self.n:,self.n:]
        if exact_matrices is None:
            self.matrix=block_polynomial_matrix(dipole,blocks,rows)
            self.hamiltonian=block_polynomial_matrix(potential,blocks,rows)+block_kinetic_matrix(metric,ell0,ell1,blocks,rows)
        else:
            self.hamiltonian,self.matrix=exact_matrices
            if self.hamiltonian.shape!=(len(rows),len(rows)) or self.matrix.shape!=(3,len(rows),len(rows)):
                raise ValueError('cached exact reference basis differs')
