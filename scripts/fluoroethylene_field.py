"""Common resident molecular field in rectilinear and curvilinear normals.

All evaluations use an acquired analytic model, never an electronic callback.
Curvilinear normal coordinates are a linear transform of log bond lengths,
log(tan(angle/2)) and local torsions; the potential/dipole use the exact map to the common Eckart
rectilinear model. No extra Podolsky scalar or effective H31 is added.
"""
from pathlib import Path
from itertools import combinations_with_replacement
from math import factorial
import json
import numpy as np
from matrix_dvr.full_metric import (cartesian_internal_rotation_metric_grid,
    cartesian_affine_rotation_metric_grid)
from matrix_trinity import RovibPointField

BOHR=.529177210903


class FluoroethyleneGeometry:
    def __init__(self,record):
        self.record=record;self.masses=np.array(record['masses_amu'])
        self.origin=np.array(record['reference_xyz_bohr']);self.tangent=np.array(record['tangent_bohr'])
        flat=self.tangent.reshape(18,12);mass=np.repeat(self.masses,3)
        self.left=np.linalg.solve(flat.T@(mass[:,None]*flat),flat.T*mass[None,:])
        x=self.origin;cc=x[1]-x[0]
        vec=[cc,x[3]-x[0],x[4]-x[0],x[2]-x[1],x[5]-x[1]]
        lengths=np.array([np.linalg.norm(v) for v in vec])
        angle=lambda a,b:np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))
        angles=[angle(cc,vec[1]),angle(cc,vec[2]),angle(-cc,vec[3]),angle(-cc,vec[4])]
        self.internal=np.r_[lengths,angles,np.zeros(3)]
        native=self.raw(self.internal)[0][0]
        uu,_,vt=np.linalg.svd((native*self.masses[:,None]).T@self.origin)
        self.native_to_reference=uu@np.diag([1.,1.,np.linalg.det(uu@vt)])@vt
        x0,j0=self.embedded(self.internal)
        if np.max(abs(x0[0]-self.origin))>1e-8:raise ValueError('native valence reference differs from optimized molecule')
        self.normal=np.linalg.inv(self.left@j0[0].reshape(18,12))
        if np.max(abs(j0[0].reshape(18,12)@self.normal-flat))>1e-9:
            raise ValueError('curvilinear tangent differs from common rectilinear normal tangent')
        self.chart_origin=np.r_[np.log(lengths),np.log(np.tan(np.array(angles)/2)),np.zeros(3)]
        self.normal_chart=self.normal/np.r_[lengths,np.sin(angles),np.ones(3)][:,None]
        self.chart_kind='log-bond-log-tan-angle-local-torsion normal coordinates'

    def raw(self,s):
        s=np.atleast_2d(s);count=len(s)
        r=s[:,:5];angles=s[:,5:9];tau=s[:,9:]
        x=np.zeros((count,6,3));d=np.zeros((count,6,3,12))
        x[:,1,2]=r[:,0];d[:,1,2,0]=1
        # atom, radius index, polar-angle index, azimuth and its derivative ids,
        # polar z sign (the C2 substituents are measured from -CC).
        specs=[(3,1,0,np.zeros(count),(),1),
            (4,2,1,np.pi+tau[:,0],(9,),1),
            (2,3,2,tau[:,1],(10,),-1),
            (5,4,3,np.pi+tau[:,1]+tau[:,2],(10,11),-1)]
        for atom,rad,ang,phi,azimuth,zsign in specs:
            radius=r[:,rad];theta=angles[:,ang];st,ct=np.sin(theta),np.cos(theta);sp,cp=np.sin(phi),np.cos(phi)
            unit=np.column_stack((st*cp,st*sp,zsign*ct))
            x[:,atom]=radius[:,None]*unit;d[:,atom,:,rad]=unit
            d[:,atom,:,5+ang]=radius[:,None]*np.column_stack((ct*cp,ct*sp,-zsign*st))
            for axis in azimuth:d[:,atom,:,axis]=radius[:,None]*np.column_stack((-st*sp,st*cp,np.zeros(count)))
            if atom in (2,5):x[:,atom,2]+=r[:,0];d[:,atom,2,0]=1
        x-=np.einsum('a,pai->pi',self.masses,x)[:,None,:]/self.masses.sum()
        d-=np.einsum('a,paik->pik',self.masses,d)[:,None,:,:]/self.masses.sum()
        return x,d

    def embedded(self,s):
        x,d=self.raw(s);m=self.masses;ref=self.origin
        cov=np.einsum('a,pai,aj->pij',m,x,ref)
        u,_,vt=np.linalg.svd(cov);u[:,:,2]*=np.linalg.det(u@vt)[:,None]
        rotation=u@vt;y=x@rotation;d0=np.einsum('paik,pij->pajk',d,rotation)
        sym=np.einsum('a,pai,aj->pij',m,y,ref)
        response=np.trace(sym,axis1=1,axis2=2)[:,None,None]*np.eye(3)-sym
        rhs=np.einsum('a,paki->pki',m,np.cross(ref[None,:,None,:],d0.swapaxes(-1,-2)))
        omega=np.linalg.solve(response,rhs.swapaxes(1,2))
        dy=d0+np.cross(y[:,:,None,:],omega.swapaxes(1,2)[:,None,:,:]).swapaxes(-1,-2)
        return y,dy

    def valence(self,q):
        u=self.chart_origin+np.atleast_2d(q)@self.normal_chart.T
        s=np.column_stack((np.exp(u[:,:5]),2*np.arctan(np.exp(u[:,5:9])),u[:,9:]))
        if np.any(s[:,:5]<=0) or np.any(s[:,5:9]<=0) or np.any(s[:,5:9]>=np.pi):
            raise ValueError('curvilinear box leaves the regular valence chart')
        jac=np.concatenate((s[:,:5],np.sin(s[:,5:9]),np.ones((len(s),3))),axis=1)[:,:,None]*self.normal_chart
        return s,jac

    def curvilinear(self,q):
        s,jac=self.valence(q)
        x,j=self.embedded(s);j=np.einsum('paik,pkl->pail',j,jac)
        qr=(x-self.origin).reshape(len(x),18)@self.left.T
        metric=cartesian_internal_rotation_metric_grid(x*BOHR,self.masses,j*BOHR)
        ell=np.column_stack((np.full((len(s),5),3.),2*np.cos(s[:,5:9]),np.zeros((len(s),3))))@self.normal_chart
        return qr,metric,ell

    def rectilinear(self,q):
        result=cartesian_affine_rotation_metric_grid(self.origin*BOHR,self.masses,self.tangent*BOHR,q)
        return np.asarray(q),result,result['log_volume_gradient']

    def inverse_rectilinear(self,q,*,jacobian=False):
        """Rotation-invariant bond/angle/dihedral inverse of the declared chart."""
        q=np.atleast_2d(q);x=self.origin+np.einsum('aik,pk->pai',self.tangent,q)
        vectors=[x[:,1]-x[:,0],x[:,3]-x[:,0],x[:,4]-x[:,0],x[:,2]-x[:,1],x[:,5]-x[:,1]]
        radii=np.stack([np.linalg.norm(v,axis=1) for v in vectors],axis=1)
        ez=vectors[0]/radii[:,0,None]
        ex=vectors[1]-np.sum(vectors[1]*ez,axis=1)[:,None]*ez
        ex/=np.linalg.norm(ex,axis=1)[:,None];ey=np.cross(ez,ex)
        cosine=np.stack([np.sum(v*ez,axis=1)/radii[:,i]*(1 if i<3 else -1)
            for i,v in enumerate(vectors[1:],1)],axis=1)
        if np.any(abs(cosine)>=1):raise ValueError('inverse map reaches a collinear angle')
        transverse=[(np.sum(v*ex,axis=1),np.sum(v*ey,axis=1)) for v in vectors[2:]]
        (hx,hy),(fx,fy),(gx,gy)=transverse
        torsion=np.column_stack((np.arctan2(-hy,-hx),np.arctan2(fy,fx),
            np.arctan2(-(gy*fx-gx*fy),-(gx*fx+gy*fy))))
        u=np.column_stack((np.log(radii),.5*(np.log1p(-cosine)-np.log1p(cosine)),torsion))
        qc=np.linalg.solve(self.normal_chart,(u-self.chart_origin).T).T
        if not jacobian:return qc
        s,jval=self.valence(qc);_,j=self.embedded(s)
        forward=np.einsum('ij,pjk->pik',self.left,np.einsum('paik,pkl->pail',j,jval).reshape(len(q),18,12))
        return qc,np.linalg.inv(forward)


class SparsePolynomial:
    def __init__(self,derivatives):
        # A derivative tensor may have scalar or Cartesian-vector components.
        self.powers=[];self.coefficients=[]
        first=np.asarray(derivatives[0]);self.components=first.shape
        for degree,tensor in enumerate(derivatives):
            tensor=np.asarray(tensor)
            for ids in combinations_with_replacement(range(12),degree):
                powers=np.bincount(ids,minlength=12)
                coefficient=tensor[(Ellipsis,)+ids]/np.prod([factorial(int(k)) for k in powers])
                if np.max(abs(coefficient),initial=0)<1e-14:continue
                self.powers.append(powers);self.coefficients.append(coefficient)
        self.powers=np.array(self.powers,int);self.coefficients=np.array(self.coefficients)
    def __call__(self,q):
        q=np.atleast_2d(q);values=np.ones((len(q),len(self.powers)))
        for i in range(12):values*=q[:,i,None]**self.powers[None,:,i]
        return values@self.coefficients

    def gradient(self,q):
        q=np.atleast_2d(q);result=np.zeros((len(q),)+self.components+(12,))
        for k in range(12):
            selected=self.powers[:,k]>0;powers=self.powers[selected].copy()
            multiplicity=powers[:,k].copy();powers[:,k]-=1
            values=np.ones((len(q),len(powers)))
            for i in range(12):values*=q[:,i,None]**powers[None,:,i]
            coefficients=self.coefficients[selected]*multiplicity.reshape((-1,)+(1,)*len(self.components))
            result[...,k]=values@coefficients
        return result


class ResidentFluoroethyleneField:
    def __init__(self,campaign,label='fine',chart='curvilinear'):
        root=Path(campaign);self.record=json.loads((root/'reference.json').read_text())
        self.geometry=FluoroethyleneGeometry(self.record)
        data=np.load(root/f'field_{label}.npz')
        self.polynomial_chart=str(data['polynomial_chart']) if 'polynomial_chart' in data else 'rectilinear'
        self.potential=SparsePolynomial([np.array(0.)]+[data[f'force{i}_cm'] for i in range(1,7) if f'force{i}_cm' in data])
        self.dipole=SparsePolynomial([data[f'dipole{i}_debye'] for i in range(6) if f'dipole{i}_debye' in data])
        if chart not in ('curvilinear','rectilinear'):raise ValueError('explicit normal-coordinate chart required')
        self.chart=chart;self.coordinate_id=f'CH2CHF:revDSD/3F12-:{label}:{chart}:common-Eckart-model'
        self.provenance=('resident acquired quartic PES/cubic DMS; approved mixed antipodal Hermite completion'
            if label in ('complete','complete_richardson') else
            'resident full quartic PES/cubic DMS plus only identifiable partial F5/F6/D4/D5; unacquired higher terms not measured zero'
            if label=='complete_partial6' else
            'resident complete quartic PES/cubic DMS Hermite fit in qualified curvilinear chart; actual source forces retained'
            if label in ('curvilinear_fit','curvilinear_fit_derivative_only') else
            'resident full quartic plus identifiable repeated-index fifth/sixth PES terms and cubic DMS in curvilinear chart; other higher terms unacquired'
            if label=='curvilinear_partial6' else
            'resident acquired VPT2 model; explicit semidiagonal zero completion, not measured mixed zeros')
    def dipole_values(self,q):
        q=np.atleast_2d(q)
        if self.polynomial_chart=='curvilinear':
            return self.dipole(q if self.chart=='curvilinear' else self.geometry.inverse_rectilinear(q))
        if self.chart=='rectilinear':return self.dipole(q)
        s,_=self.geometry.valence(q);x,_=self.geometry.embedded(s)
        qr=(x-self.geometry.origin).reshape(len(x),18)@self.geometry.left.T
        return self.dipole(qr)
    def __call__(self,q):
        qr,g,ell=getattr(self.geometry,self.chart)(np.asarray(q))
        model_q=(np.asarray(q) if self.chart=='curvilinear' else self.geometry.inverse_rectilinear(qr)) if self.polynomial_chart=='curvilinear' else qr
        return RovibPointField(g['kinetic_cm'],ell,self.potential(model_q),self.dipole(model_q),
            self.coordinate_id,self.provenance)
