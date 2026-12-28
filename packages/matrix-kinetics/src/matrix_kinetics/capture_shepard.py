"""Cardinal Shepard--Hermite capture residual with energy/force local fits.

Eleven distinct construction configurations determine each local curvature.
Only the source-linked radial curvature is subsequently free. Excluded labels
are neither inputs to this owner nor used by its overlap regularizer.
"""
from dataclasses import dataclass
import numpy as np
from .capture_pes import EnvelopedHermiteResidual


def fit_local_shepard(points, directions, target, amplitude, input_scale,
                      permutations, radial_vectors, gate=1e-4):
    from scipy.linalg import qr, lstsq
    from matrix_dvr.euclidean_shepard import EuclideanShepardHermiteField
    units=np.asarray(input_scale); n,d=points.shape; k=directions.shape[1]
    xs=[]; ts=[]; es=[]; gs=[]; rs=[]
    e=target[:,0]/amplitude[:,0,0]
    g=(target[:,1:]-amplitude[:,1:,0]*e[:,None])/amplitude[:,0,0,None]
    for p in permutations:
        xs.append(points[:,p]/units);ts.append(directions[:,:,p]/units)
        es.append(e);gs.append(g);rs.append(radial_vectors[:,p]/units)
    x=np.concatenate(xs);t=np.concatenate(ts);e=np.concatenate(es);g=np.concatenate(gs)
    rv=np.concatenate(rs); ids=np.tile(np.arange(n),len(permutations))
    bases=[]; first=[]; second=[]; lengths=[]; radial=[]; neighbors=[]; ranks=[]
    m=len(x)
    # Full geometry-only distance matrix is small (< 1000 nodes for these fits).
    distance=np.sum((x[:,None]-x[None])**2,axis=2)
    for i in range(m):
        u,r,_=qr(t[i].T,mode='economic',pivoting=True)
        rank=int(np.count_nonzero(abs(np.diag(r))>np.finfo(float).eps*max(t[i].shape)*abs(r).max()))
        if rank!=k:raise ValueError('rank-deficient local tangent; no silent change of coordinate rank')
        u=u[:,:k];gt=lstsq(t[i]@u,g[i],lapack_driver='gelsy')[0]
        if np.max(abs(t[i]@u@gt-g[i]))>gate/max(amplitude[i%n,0,0],1e-300):
            raise ValueError('incompatible nodal directional derivatives')
        # Distinct source configurations, taking the closest symmetry image.
        nearest=[]; seen={int(ids[i])}
        for j in np.argsort(distance[i],kind='stable'):
            if int(ids[j]) in seen:continue
            seen.add(int(ids[j]));nearest.append(j)
            if len(nearest)==11:break
        if len(nearest)!=11:raise ValueError('at least twelve distinct construction configurations required')
        z=(x[nearest]-x[i])@u; dz=t[nearest]@u
        ij=[(a,b) for a in range(k) for b in range(a,k)]
        ae=np.stack([z[:,a]*z[:,b]*(.5 if a==b else 1.) for a,b in ij],axis=-1)
        ag=np.stack([(z[:,a,None]*dz[:,:,b] if a==b else
            z[:,a,None]*dz[:,:,b]+z[:,b,None]*dz[:,:,a]) for a,b in ij],axis=-1)
        # Fit the scalar actually evaluated: a(q) [e_i + D_i(q)(L_i+P*c)].
        # Central first-jet unwrapping above is retained; neighbor residuals
        # stay in physical energy/gradient units, with both product rules.
        delta=x[nearest]-x[i]
        length_squared=distance[i,nearest[-1]]
        damping=np.exp(-.5*distance[i,nearest]/length_squared)
        ddamping=-damping[:,None]*np.einsum('nd,nkd->nk',delta,t[nearest])/length_squared
        linear=z@gt;dlinear=dz@gt
        basis_e=damping[:,None]*ae
        basis_g=damping[:,None,None]*ag+ddamping[:,:,None]*ae[:,None,:]
        amp=amplitude[ids[nearest],0,0]
        damp=amplitude[ids[nearest],1:,0]
        physical_e=amp[:,None]*basis_e
        physical_g=damp[:,:,None]*basis_e[:,None,:]+amp[:,None,None]*basis_g
        a=np.concatenate((physical_e[:,None,:],physical_g),axis=1).reshape(-1,len(ij))/gate
        offset_e=e[i]+damping*linear
        offset_g=damping[:,None]*dlinear+ddamping*linear[:,None]
        offset=np.column_stack((amp*offset_e,damp*offset_e[:,None]+amp[:,None]*offset_g))
        y=((target[ids[nearest]]-offset)/gate).ravel()
        scale=np.linalg.norm(a,axis=0);scale=np.where(scale>0,scale,1.)
        a=a/scale
        co=lstsq(np.vstack((a,1e-5*np.eye(len(ij)))),np.r_[y,np.zeros(len(ij))],lapack_driver='gelsy')[0]/scale
        h=np.zeros((k,k))
        for c,(a,b) in zip(co,ij):h[a,b]=h[b,a]=c
        rvec=rv[i]@u;norm=np.linalg.norm(rvec)
        if norm==0:raise ValueError('radial tangent vanishes')
        bases.append(u);first.append(u@gt);second.append(h)
        lengths.append(np.sqrt(distance[i,nearest[-1]]));radial.append(rvec/norm)
        neighbors.append(nearest);ranks.append(rank)
    lengths=np.array(lengths)
    if np.any(lengths<=0):raise ValueError('coincident distinct configurations require explicit diagnosis')
    # An order-one theta changes a local energy by the fixed gate scale.
    curvature_scale=gate/(np.tile(amplitude[:,0,0],len(permutations))*lengths**2)
    field=EuclideanShepardHermiteField(x,e,np.array(first),np.array(bases),np.array(second),
        lengths,np.array(radial),ids,curvature_scale,np.zeros(n))
    # Coincident symmetry nodes must agree in the full minimum-norm first jet.
    ii,jj=np.where(np.triu(distance<1e-22,1))
    for i,j in zip(ii,jj):
        if abs(e[i]-e[j])>1e-10 or np.max(abs(field.first[i]-field.first[j]))>1e-8:
            raise ValueError('incompatible coincident symmetry jets')
    return field,dict(neighbors=np.array(neighbors),ranks=np.array(ranks))


@dataclass
class ShepardCaptureResidual:
    field: object
    input_scale: np.ndarray
    symmetry_permutations: tuple
    envelope_normalization: float
    envelope_scale_angstrom: float=3.
    envelope_power: int=4
    envelope_feature_power: int=-4

    def __post_init__(self):
        self.input_scale=np.array(self.input_scale,float)
        self.symmetry_permutations=tuple(tuple(p) for p in self.symmetry_permutations)
        d=len(self.input_scale)
        if (self.input_scale.ndim!=1 or d!=self.field.nodes.shape[1]
            or not np.isfinite(self.input_scale).all() or np.any(self.input_scale<=0)
            or not self.symmetry_permutations):
            raise ValueError('positive finite matching coordinate scales and symmetry images required')
        for p in self.symmetry_permutations:
            if sorted(p)!=list(range(d)) or p[0]!=0 or not np.array_equal(self.input_scale,self.input_scale[list(p)]):
                raise ValueError('symmetry must preserve radial coordinate and units')
        self._envelope=EnvelopedHermiteResidual(np.ones((1,d)),np.empty((1,0,d)),np.zeros(1),
            np.ones(d),0.,self.envelope_normalization,reflection=(1.,)*d,
            envelope_indices=(0,),envelope_feature_power=self.envelope_feature_power,
            envelope_scale_angstrom=self.envelope_scale_angstrom,envelope_power=self.envelope_power)

    def predict(self,points,directions=None,design=False):
        x=np.asarray(points,float);d=x.shape[1]
        dx=np.broadcast_to(np.eye(d),(len(x),d,d)) if directions is None else np.asarray(directions,float)
        op=self._envelope.envelope_operator(x,dx)
        value=np.zeros(len(x));grad=np.zeros(dx.shape[:2]);matrix=np.zeros((len(x),1+dx.shape[1],len(self.field.theta))) if design else None
        for p in self.symmetry_permutations:
            result=self.field.predict(x[:,p]/self.input_scale,dx[:,:,p]/self.input_scale,design)
            e,g=result[:2];value+=op[:,0,0]*e
            grad+=op[:,1:,0]*e[:,None]+op[:,0,0,None]*g
            if design:
                a=result[2];matrix[:,0]+=op[:,0,0,None]*a[:,0]
                matrix[:,1:]+=op[:,1:,0,None]*a[:,0,None,:]+op[:,0,0,None,None]*a[:,1:]
        n=len(self.symmetry_permutations)
        return (value/n,grad/n,matrix/n) if design else (value/n,grad/n)

    def energy_values(self,points):
        x=np.asarray(points);return self.predict(x,np.empty((len(x),0,x.shape[1])))[0]

    def to_dict(self):
        return dict(schema='matrix.bane.shepard_capture_residual.v1',field=self.field.to_dict(),
            input_scale=self.input_scale.tolist(),symmetry_permutations=self.symmetry_permutations,
            envelope_normalization=self.envelope_normalization,envelope_scale_angstrom=self.envelope_scale_angstrom,
            envelope_power=self.envelope_power,envelope_feature_power=self.envelope_feature_power)

    @classmethod
    def from_dict(cls,record):
        from matrix_dvr.euclidean_shepard import EuclideanShepardHermiteField
        if record.get('schema')!='matrix.bane.shepard_capture_residual.v1':raise ValueError('unsupported capture Shepard field')
        args={k:v for k,v in record.items() if k not in ('schema','field')}
        return cls(EuclideanShepardHermiteField.from_dict(record['field']),**args)

    def overlap_objective(self,points,directions):
        """Quadratic weighted disagreement of local E/G at geometry-only queries.

        Return Hessian/linear terms for .5 theta.H.theta + linear.theta.
        The unit prior theta^2 is added by the caller. No labels are accepted.
        """
        if np.any(self.field.theta):
            raise ValueError('assemble overlap objective at the zero-curvature baseline')
        x=np.asarray(points);dx=np.asarray(directions);op=self._envelope.envelope_operator(x,dx)
        n=len(self.field.theta);h=np.zeros((n,n));b=np.zeros(n)
        for p in self.symmetry_permutations:
            for i in range(len(x)):
                w,dw,e,g,phi,pg=self.field.local_jets(x[i:i+1,p]/self.input_scale,dx[i:i+1,:,p]/self.input_scale)
                local=np.concatenate((e[:,:,None]*op[i,0,0],
                    e[:,:,None]*op[i,1:,0]+g*op[i,0,0]),axis=2)[0]/1e-4
                a=np.concatenate((phi[:,:,None]*op[i,0,0],
                    phi[:,:,None]*op[i,1:,0]+pg*op[i,0,0]),axis=2)[0]/1e-4
                w=w[0];mean=w@local;design=np.zeros((local.shape[1],n))
                for j,s in enumerate(self.field.source_ids):
                    design[:,s]+=w[j]*a[j]
                    h[s,s]+=w[j]*(a[j]@a[j]);b[s]+=w[j]*(a[j]@local[j])
                h-=design.T@design;b-=design.T@mean
        norm=max(1,len(x)*len(self.symmetry_permutations)*(1+dx.shape[1]))
        return h/norm,b/norm
