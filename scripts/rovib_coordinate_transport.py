"""Unitary chart transport of a common finite nuclear space and quadrature.

Flat-measure wavefunctions acquire sqrt(det(dq_C/dq_R)); the inverse
quadrature Jacobian cancels this factor in weighted basis values. Weighted
covariant derivatives transform by (dq_C/dq_R)^T. This is a covariance
check in one physical function space, not independent basis convergence.
"""
import numpy as np
from matrix_trinity import RovibPointField,ContractedProductRule


def forward_map(geometry,q,order):
    original=np.empty_like(q);original[:,order]=q
    s,jval=geometry.valence(original);x,j=geometry.embedded(s)
    qr=(x-geometry.origin).reshape(len(x),18)@geometry.left.T
    tangent=np.einsum('paik,pkl->pail',j,jval).reshape(len(x),18,12)
    forward=np.einsum('ij,pjk->pik',geometry.left,tangent)[:,:,order]
    return qr,forward,np.linalg.inv(forward)


class TransportedProductRule(ContractedProductRule):
    def __init__(self,source,rectilinear_field,order,dipole_reference):
        self.source=source;self.rectilinear_field=rectilinear_field;self.order=np.asarray(order,int)
        self.geometry=rectilinear_field.geometry;self.dipole_reference=dipole_reference
        self.coordinate_id=rectilinear_field.coordinate_id
        self.diagnostics=dict(source.diagnostics,transported_common_function_space=True)
        self.maximum_point_metric_covariance_error_cm=0.
        self.maximum_point_potential_difference_cm=0.
        self.maximum_point_dipole_difference_D=0.
    def __getattr__(self,name):return getattr(self.source,name)
    def cache_fields(self,*,reference=None):
        callback=self.source._reference_callback if self.source._cached_field is not None else reference
        self.source.cache_fields(reference=callback)
        ids=self.source._ids(0,1)
        q=np.concatenate([b.coordinates[ids[:,k]] for k,b in enumerate(self.source.blocks)],axis=1)
        qr,_,_=forward_map(self.geometry,q,self.order)
        self._cached_field=self.rectilinear_field(qr)
        # Only the constant rotational reference and property-presence flags
        # are read here by the projection engine; batches transport the full
        # reference field explicitly below.
        self._cached_reference=self.source._cached_reference
    def batches(self,*,transform=None,reference=False):
        start=0;n=self.source.modes
        for b,d,fc,refc in self.source.batches(transform=transform,reference=reference):
            stop=start+len(b);ids=self.source._ids(start,stop)
            q=np.concatenate([block.coordinates[ids[:,k]] for k,block in enumerate(self.source.blocks)],axis=1)
            qr,forward,inverse=forward_map(self.geometry,q,self.order);fr=self.rectilinear_field(qr)
            pc=d-.5*fc.log_density_gradient[:,:,None]*b[:,None,:]
            dr=np.einsum('sij,sik->sjk',inverse,pc)+.5*fr.log_density_gradient[:,:,None]*b[:,None,:]
            full=np.broadcast_to(np.eye(n+3),(len(b),n+3,n+3)).copy();full[:,:n,:n]=forward
            transported=np.einsum('sik,skl,sjl->sij',full,fc.metric_cm,full,optimize=True)
            self.maximum_point_metric_covariance_error_cm=max(self.maximum_point_metric_covariance_error_cm,float(np.max(abs(transported-fr.metric_cm))))
            self.maximum_point_potential_difference_cm=max(self.maximum_point_potential_difference_cm,float(np.max(abs(fc.potential_cm-fr.potential_cm))))
            dip=fr.dipole_debye-self.dipole_reference(q)
            self.maximum_point_dipole_difference_D=max(self.maximum_point_dipole_difference_D,float(np.max(abs(fc.dipole_debye-dip))))
            target=RovibPointField(fr.metric_cm,fr.log_density_gradient,fr.potential_cm,dip,self.coordinate_id,fr.provenance+'; common transported function space')
            refr=None
            if reference:
                g=np.einsum('sik,skl,sjl->sij',full,refc.metric_cm,full,optimize=True)
                ell=fr.log_density_gradient+np.einsum('sij,si->sj',inverse,refc.log_density_gradient-fc.log_density_gradient)
                refr=RovibPointField(g,ell,refc.potential_cm,refc.dipole_debye,self.coordinate_id,'unitary image of the same exact polynomial reference')
            yield b,dr,target,refr
            start=stop
