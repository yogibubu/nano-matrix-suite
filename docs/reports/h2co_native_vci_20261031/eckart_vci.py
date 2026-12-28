"""Positive quadratic-metric J=0 kinetic correction in complete VCI shells."""
import numpy as np
from scipy.sparse import coo_matrix
from galerkin import NativeGalerkin,shell_basis


def angular_factors(basis,coefficients):
    """Rectangular L/i matrices with a complete two-quanta intermediate pad.

    The kinetic correction is 1/2 sum L^dagger L. Intermediate states must
    not be projected into the smaller source space before forming this product.
    """
    basis=np.asarray(basis,int);modes=basis.shape[1];cutoff=int(basis.sum(axis=1).max())
    coefficients=np.asarray(coefficients,float)
    if coefficients.shape[0]!=modes or coefficients.shape[2]!=modes:raise ValueError('Inconsistent Coriolis factors')
    if np.max(abs(np.diagonal(coefficients,axis1=0,axis2=2)))>1e-10:raise ValueError('Diagonal angular-momentum terms violate Eckart mode symmetry')
    padded=shell_basis(modes,cutoff+2);base=cutoff+3
    if base**modes>160_000_000:raise MemoryError('Padded angular lookup exceeds control budget')
    weights=base**np.arange(modes-1,-1,-1,dtype=np.int64)
    lookup=np.full(base**modes,-1,np.int32);lookup[padded@weights]=np.arange(len(padded))
    codes=basis@weights;source=np.arange(len(basis));answer=[]
    for a in range(coefficients.shape[1]):
        rows=[];cols=[];values=[]
        for i in range(modes):
            for k in range(modes):
                c=coefficients[i,a,k]
                if i==k or abs(c)<1e-12:continue
                for di in (-1,1):
                    for dk in (-1,1):
                        valid=(basis[:,i]+di>=0)&(basis[:,k]+dk>=0)
                        indices=source[valid]
                        targets=lookup[codes[indices]+di*weights[i]+dk*weights[k]]
                        if np.any(targets<0):raise ValueError('Incomplete intermediate angular space')
                        amplitude=.5*c*di*np.sqrt(basis[indices,i]+(di>0))*np.sqrt(basis[indices,k]+(dk>0))
                        rows.append(targets);cols.append(indices);values.append(amplitude)
        if rows:
            matrix=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                              shape=(len(padded),len(basis))).tocsr()
            matrix.eliminate_zeros();answer.append(matrix)
    return tuple(answer)


class EckartGalerkin(NativeGalerkin):
    def __init__(self,w,cutoff,order,potential,coefficients,*,pseudopotential_cm=0.,**kwargs):
        basis=shell_basis(len(w),cutoff)
        self.angular=angular_factors(basis,coefficients)
        self.pseudopotential_cm=float(pseudopotential_cm)
        self.additional_diagonal_cm=sum((.5*np.asarray(a.multiply(a).sum(axis=0)).ravel() for a in self.angular),np.full(len(basis),self.pseudopotential_cm))
        super().__init__(w,cutoff,order,potential,**kwargs)

    def action(self,coefficients):
        out=super().action(coefficients)+self.pseudopotential_cm*coefficients
        for a in self.angular:out+=.5*(a.T@(a@coefficients))
        return out
