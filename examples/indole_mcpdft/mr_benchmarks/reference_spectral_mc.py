"""Reference-Hamiltonian spectral MC model and additive operator completion.

One descriptor and one coefficient set belong to a prescribed physical root
reference, and stay fixed when the resulting operator is diagonalized. The
three nonlinear bridge channels are all included in the product correction.
This is a post-reference spectral model, not an ensemble-density constrained
search functional. Root projectors are physical reference data, also at a
degeneracy; a passive representation change transports those projectors.
"""
from dataclasses import dataclass
import numpy as np
import pbe_family_bridge as bridge
from ensemble_mc_size_consistency import embed,hermitian


@dataclass
class RootReference:
    hamiltonian: np.ndarray
    projectors: np.ndarray
    indices: np.ndarray
    base: np.ndarray
    kos: np.ndarray
    css: np.ndarray
    cos: np.ndarray

    def __post_init__(self):
        self.indices=np.asarray(self.indices,float)
        n=len(self.indices)
        if self.indices.shape!=(n,) or not n or np.any(self.indices<0) or not np.all(np.isfinite(self.indices)):
            raise ValueError('A finite occupation index for each physical root is required.')
        self.projectors=np.asarray(self.projectors,complex)
        if self.projectors.shape!=(n,n,n):
            raise ValueError('Complete rank-one physical reference projectors required.')
        for key in ['hamiltonian','base','kos','css','cos']:
            setattr(self,key,hermitian(getattr(self,key),n))
        np.testing.assert_allclose(sum(self.projectors),np.eye(n),rtol=0,atol=1e-10)
        for p in self.projectors:
            hermitian(p,n)
            np.testing.assert_allclose(p@p,p,rtol=0,atol=1e-10)
            np.testing.assert_allclose(np.trace(p),1,rtol=0,atol=1e-10)
            np.testing.assert_allclose(self.hamiltonian@p,p@self.hamiltonian,rtol=0,atol=1e-9)

    def in_basis(self,unitary):
        q=np.asarray(unitary,complex);n=len(self.indices)
        np.testing.assert_allclose(q.conj().T@q,np.eye(n),rtol=0,atol=1e-10)
        return RootReference(q.conj().T@self.hamiltonian@q,
                             np.array([q.conj().T@p@q for p in self.projectors]),self.indices.copy(),
                             *(q.conj().T@getattr(self,k)@q for k in ['base','kos','css','cos']))

    def operator(self,weights):
        weights=normalized(weights,(len(self.indices),))
        d=float(weights@self.indices)
        h=self.base+bridge.nonlinear_part(d,self.kos,self.css,self.cos)
        return hermitian(h),d,bridge.coefficients(d)


def normalized(weights,shape):
    w=np.asarray(weights,float)
    if w.shape!=shape or not np.all(np.isfinite(w)) or np.any(w<0) or w.sum()<=0:
        raise ValueError('Finite nonnegative weights in the declared reference space required.')
    return w/w.sum()


def product_operator(fragments,joint_weights=None):
    """One Hermitian operator, with exact additive independent-system limit.

    The noninteracting reference Hamiltonian supplies the factorization.
    Every retained product state is present. Marginals, not separately fitted
    state coefficients, determine fragment reference descriptors. This is a
    reference-partition correction, not an automatic-fragmentation algorithm.
    """
    fragments=tuple(fragments)
    if not fragments:raise ValueError('At least one reference factor required.')
    dims=tuple(len(f.indices) for f in fragments)
    w=normalized(np.ones(dims) if joint_weights is None else joint_weights,dims)
    descriptors=[];bases=[];kos=[];css=[];cos=[];target=0
    for pos,f in enumerate(fragments):
        axes=tuple(i for i in range(len(dims)) if i!=pos)
        marginal=w.sum(axis=axes) if axes else w
        local,d,_=f.operator(marginal)
        descriptors.append(d);target=target+embed(local,pos,dims)
        for destination,key in [(bases,'base'),(kos,'kos'),(css,'css'),(cos,'cos')]:
            destination.append(embed(getattr(f,key),pos,dims))
    total_d=sum(descriptors)
    raw=sum(bases)+bridge.nonlinear_part(total_d,sum(kos),sum(css),sum(cos))
    correction=bridge.reference_counterterm(descriptors,kos,css,cos)
    fixed=hermitian(raw+correction)
    return dict(operator=fixed,raw=hermitian(raw),counterterm=hermitian(correction),
                target=hermitian(target),descriptors=descriptors,coefficients=bridge.coefficients(total_d))
