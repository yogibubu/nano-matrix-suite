"""Nonperiodic, cardinal, damped Shepard--Hermite scalar fields.

The inverse-distance partition follows PeriodicShepardHermiteField. Local
curvatures are fitted models, never electronic Hessian observations. Positive
weights and damping alone do not guarantee absence of extra stationary points.
"""
from dataclasses import dataclass
import numpy as np
from .periodic_shepard import inverse_distance_partition


@dataclass
class EuclideanShepardHermiteField:
    nodes: np.ndarray
    values: np.ndarray
    first: np.ndarray
    tangent: np.ndarray
    second: np.ndarray
    lengths: np.ndarray
    radial: np.ndarray
    source_ids: np.ndarray
    curvature_scale: np.ndarray
    theta: np.ndarray
    power: int = 3

    def __post_init__(self):
        for name in ('nodes', 'values', 'first', 'tangent', 'second', 'lengths',
                     'radial', 'curvature_scale', 'theta'):
            setattr(self, name, np.array(getattr(self, name), float, copy=True))
        self.source_ids = np.array(self.source_ids, int, copy=True)
        n, d = self.nodes.shape; k = self.tangent.shape[-1]
        if (self.values.shape != (n,) or self.first.shape != (n,d)
            or self.tangent.shape != (n,d,k) or self.second.shape != (n,k,k)
            or self.lengths.shape != (n,) or self.radial.shape != (n,k)
            or self.source_ids.shape != (n,) or self.curvature_scale.shape != (n,)
            or np.any(self.lengths <= 0) or self.power not in (2,3,4)
            or np.any(self.source_ids < 0) or np.any(self.source_ids >= len(self.theta))
            or not np.allclose(self.second, self.second.swapaxes(-1,-2))
            or not all(np.isfinite(getattr(self,a)).all() for a in
                       ('nodes','values','first','tangent','second','lengths','radial','curvature_scale','theta'))):
            raise ValueError('finite compatible Shepard jets and source-linked curvatures required')

    def local_jets(self, points, directions):
        """Weights, local jets and per-node radial-curvature basis jets."""
        x=np.asarray(points,float); dx=np.asarray(directions,float)
        delta=x[:,None,:]-self.nodes
        distance=np.einsum('pnd,pnd->pn',delta,delta)
        dp=2*np.einsum('pnd,pkd->pnk',delta,dx)
        w,dw=inverse_distance_partition(distance,self.power,dp)
        z=np.einsum('pnd,ndk->pnk',delta,self.tangent)
        hz=np.einsum('nij,pnj->pni',self.second,z)
        t=np.einsum('pnd,nd->pn',delta,self.first)+.5*np.einsum('pnk,pnk->pn',z,hz)
        grad=self.first[None]+np.einsum('ndk,pnk->pnd',self.tangent,hz)
        damping=np.exp(-.5*distance/self.lengths**2)
        e=self.values[None]+damping*t
        g=damping[:,:,None]*(grad-delta*(t/self.lengths**2)[:,:,None])
        zr=np.einsum('pnk,nk->pn',z,self.radial)
        rv=np.einsum('ndk,nk->nd',self.tangent,self.radial)
        phi=.5*zr**2*self.curvature_scale
        pg=self.curvature_scale[None,:,None]*zr[:,:,None]*rv[None]
        pg=damping[:,:,None]*(pg-delta*(phi/self.lengths**2)[:,:,None])
        phi*=damping
        theta=self.theta[self.source_ids]
        e+=phi*theta; g+=pg*theta[None,:,None]
        return w,dw,e,np.einsum('pnd,pkd->pnk',g,dx),phi,np.einsum('pnd,pkd->pnk',pg,dx)

    def predict(self, points, directions=None, design=False):
        x=np.asarray(points,float); d=self.nodes.shape[1]
        dx=np.broadcast_to(np.eye(d),(len(x),d,d)) if directions is None else np.asarray(directions,float)
        if x.ndim!=2 or x.shape[1]!=d or dx.ndim!=3 or dx.shape[0]!=len(x) or dx.shape[2]!=d:
            raise ValueError('matching finite points and directional vectors required')
        if not np.isfinite(x).all() or not np.isfinite(dx).all():raise ValueError('finite queries required')
        values=[]; gradients=[]; matrices=[]
        for start in range(0,len(x),32):
            w,dw,e,g,phi,pg=self.local_jets(x[start:start+32],dx[start:start+32])
            values.append(np.einsum('pn,pn->p',w,e))
            # Subtract a common local energy to reduce cancellation; sum(dw)=0.
            gradients.append(np.einsum('pn,pnk->pk',w,g)+np.einsum('pnk,pn->pk',dw,e-e[:,:1]))
            if design:
                a=np.concatenate(((w*phi)[:,:,None],w[:,:,None]*pg+dw*phi[:,:,None]),axis=2)
                matrix=np.zeros((len(w),1+dx.shape[1],len(self.theta)))
                for j,s in enumerate(self.source_ids):matrix[:,:,s]+=a[:,j]
                matrices.append(matrix)
        e=np.concatenate(values) if values else np.empty(0)
        g=np.concatenate(gradients) if gradients else np.empty((0,dx.shape[1]))
        return (e,g,np.concatenate(matrices)) if design else (e,g)

    def to_dict(self):
        return dict(schema='matrix.dvr.euclidean_shepard_hermite.v1',power=self.power,
            **{name:getattr(self,name).tolist() for name in ('nodes','values','first','tangent','second',
            'lengths','radial','source_ids','curvature_scale','theta')})

    @classmethod
    def from_dict(cls,record):
        if record.get('schema')!='matrix.dvr.euclidean_shepard_hermite.v1':raise ValueError('unsupported Shepard field')
        return cls(**{k:v for k,v in record.items() if k!='schema'})
