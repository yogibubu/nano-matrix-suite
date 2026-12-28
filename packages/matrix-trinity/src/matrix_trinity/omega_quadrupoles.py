"""Reciprocal quadrupole extension of the existing homogeneous omegaFQFmu model.

The extra atomic susceptibility is supplied explicitly, in bohr^5. A static
susceptibility fixes the Gaussian quadrupole radius through its Coulomb self
energy, using the same convention as the published Gaussian dipole radius.
The original charge/dipole operator and material inputs are reused unchanged.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import gammainc,gamma
from scipy.sparse.linalg import LinearOperator
from .omega_fqfmu import HARTREE_NM,MATERIAL_KEYS,interband_polarizability,_gaussian_pairs,_solve_response,omega_fqfmu_fields
from .omega_matrixfree import AtomisticInteraction


def quadrupole_basis():
    """Orthonormal Cartesian symmetric-traceless basis (Frobenius metric)."""
    b=np.zeros((5,3,3));b[0]=np.diag([1.,-1.,0.])/np.sqrt(2)
    b[1]=np.diag([1.,1.,-2.])/np.sqrt(6)
    for k,(i,j) in enumerate(((0,1),(0,2),(1,2)),2):b[k,i,j]=b[k,j,i]=1/np.sqrt(2)
    return b


def gaussian_high_derivatives(vector,width,order=4):
    """Analytic third/fourth derivatives of erf(r/width)/r, including r=0."""
    v=np.asarray(vector,dtype=float)
    if v.shape[-1:]!=(3,) or not np.isfinite(v).all() or not np.isfinite(width) or width<=0:
        raise ValueError('Require finite Cartesian vectors and positive Gaussian width')
    if order not in (3,4):raise ValueError('Derivative order must be three or four')
    r=np.linalg.norm(v,axis=-1);x=r/width;small=x<.05
    moments={}
    for k in (2,3,4):
        # Integral representation of radial Gaussian-Coulomb derivatives.
        z=x*x;series=np.zeros_like(z);term=np.ones_like(z)
        for n in range(10):
            series+=term/(2*k+2*n+1);term*=(-z)/(n+1)
        near=2/np.sqrt(np.pi)*(-2.)**k*series/width**(2*k+1)
        far=np.zeros_like(r)
        np.divide((-2.)**k*gamma(k+.5)*gammainc(k+.5,z),np.sqrt(np.pi)*r**(2*k+1),out=far,where=~small)
        moments[k]=np.where(small,near,far)
    eye=np.eye(3)
    third=(moments[2][...,None,None,None]*(np.einsum('ij,...k->...ijk',eye,v)
             +np.einsum('ik,...j->...ijk',eye,v)+np.einsum('jk,...i->...ijk',eye,v))
             +moments[3][...,None,None,None]*np.einsum('...i,...j,...k->...ijk',v,v,v))
    if order==3:return third
    fourth=moments[2][...,None,None,None,None]*(np.einsum('ij,kl->ijkl',eye,eye)
             +np.einsum('ik,jl->ijkl',eye,eye)+np.einsum('il,jk->ijkl',eye,eye))
    fourth=fourth+moments[3][...,None,None,None,None]*(
        np.einsum('ij,...k,...l->...ijkl',eye,v,v)+np.einsum('ik,...j,...l->...ijkl',eye,v,v)
        +np.einsum('il,...j,...k->...ijkl',eye,v,v)+np.einsum('jk,...i,...l->...ijkl',eye,v,v)
        +np.einsum('jl,...i,...k->...ijkl',eye,v,v)+np.einsum('kl,...i,...j->...ijkl',eye,v,v))
    fourth=fourth+moments[4][...,None,None,None,None]*np.einsum('...i,...j,...k,...l->...ijkl',v,v,v,v)
    return third,fourth


@dataclass(frozen=True)
class QuadrupolarResponse:
    fields: np.ndarray
    charge: np.ndarray
    dipoles: np.ndarray
    quadrupoles_bohr2: np.ndarray
    total_dipole: np.ndarray
    quadrupole_width_bohr: float
    extinction_bohr2: np.ndarray | None = None
    molecular_dipole: np.ndarray | None = None


class QuadrupolarInteraction:
    """Reuse the charge/dipole operator and append reciprocal Q interactions.

    Dense matrices are cached for small particles. Larger particles apply the
    additional couplings in bounded row tiles without allocating global Q-Q
    arrays. The five variables per atom are t=Theta/sqrt(3).
    """
    def __init__(self,sites_bohr,material,beta_static):
        self.xyz=np.asarray(sites_bohr,dtype=float);self.n=len(self.xyz)
        if self.xyz.shape!=(self.n,3) or self.n==0 or not np.isfinite(self.xyz).all():
            raise ValueError('Require finite Cartesian sites')
        if not np.isfinite(beta_static) or beta_static<=0:raise ValueError('Static quadrupole susceptibility must be positive')
        self.params=np.array([material[key] for key in MATERIAL_KEYS],dtype=float)
        if np.any(~np.isfinite(self.params)) or np.any(self.params<=0):raise ValueError('Material parameters must be positive')
        self.rq=material['charge_width'];self.rmu=material['dipole_width']
        # 1/beta(0) = 2 sqrt(2)/(15 sqrt(pi) R_Q^5), in the t coordinates.
        self.rtheta=(2*np.sqrt(2)*beta_static/(15*np.sqrt(np.pi)))**.2
        self.basis=quadrupole_basis();self.base=AtomisticInteraction(self.xyz,self.params,_gaussian_pairs)
        self.cached=None;self.base_dense=None
        if self.n<=128:
            self.cached=list(self._blocks())
            base_operator=self.base.operator(0.,1.)[0]
            self.base_dense=np.column_stack([base_operator@v for v in np.eye(4*self.n)])
            self.base_dense[self.n:,self.n:]-=np.eye(3*self.n)
    def _blocks(self):
        n=self.n;tile=max(1,min(48,20000//n))
        for start in range(0,n,tile):
            stop=min(n,start+tile);left=self.xyz[start:stop]
            _,_,h=_gaussian_pairs(left,self.xyz,np.hypot(self.rq,self.rtheta),4)
            q=np.einsum('abij,mij->abm',h,self.basis)/np.sqrt(3)
            d3=gaussian_high_derivatives(left[:,None,:]-self.xyz,np.hypot(self.rmu,self.rtheta),3)
            mu=np.einsum('abijk,mjk->aibm',d3,self.basis)/np.sqrt(3)
            _,d4=gaussian_high_derivatives(left[:,None,:]-self.xyz,np.sqrt(2)*self.rtheta,4)
            theta=np.einsum('abijkl,mij,nkl->ambn',d4,self.basis,self.basis)/3
            # Local self response is supplied by beta, not counted again.
            for k,atom in enumerate(range(start,stop)):
                q[k,atom]=0.;mu[k,:,atom,:]=0.;theta[k,:,atom,:]=0.
            yield start,stop,q.reshape(stop-start,5*n),mu.reshape(3*(stop-start),5*n),theta.reshape(5*(stop-start),5*n)
    def couplings(self,charge,dipoles,quadrupoles):
        n=self.n;uq=np.zeros(n,dtype=complex);um=np.zeros(3*n,dtype=complex);ut=np.zeros(5*n,dtype=complex)
        for start,stop,q,mu,theta in self.cached if self.cached is not None else self._blocks():
            uq[start:stop]=q@quadrupoles;um[3*start:3*stop]=mu@quadrupoles
            ut+=q.T@charge[start:stop]+mu.T@dipoles[3*start:3*stop]
            ut[5*start:5*stop]+=theta@quadrupoles
        return uq,um,ut
    def operator(self,shift,alpha,beta):
        n=self.n;size=9*n
        if self.base_dense is not None:
            base=self.base_dense.astype(complex).copy();base[np.arange(n),np.arange(n)]+=shift
            base[n:]*=alpha;base[np.arange(n,4*n),np.arange(n,4*n)]+=1
            q=np.vstack([b[2] for b in self.cached]);mu=np.vstack([b[3] for b in self.cached]);qq=np.vstack([b[4] for b in self.cached])
            upper=np.vstack([self.base.laplacian@q,alpha*mu]);lower=beta*np.hstack([q.T,mu.T])
            return np.block([[base,upper],[lower,np.eye(5*n)+beta*qq]]),None
        old,diagonal=self.base.operator(shift,alpha)
        def apply(v):
            uq,um,ut=self.couplings(v[:n],v[n:4*n],v[4*n:])
            upper=old@v[:4*n]+np.r_[self.base.laplacian@uq,alpha*um]
            return np.r_[upper,v[4*n:]+beta*ut]
        return LinearOperator((size,size),matvec=apply,dtype=complex),np.r_[diagonal,np.ones(5*n)]


def omega_fqfmu_quadrupole_fields(wavelength_nm,*,atoms_bohr,probe_bohr,material,
        optical_constants,quadrupole_polarizability,quadrupole_static,
        solver='auto',return_response=False):
    """Return the full Cartesian field-transfer tensor for unit incident fields.

    The supplied scalar beta(w) is defined by Theta=beta*ST(grad E). Width is
    fixed by beta(0)'s Gaussian self energy. Original material constants remain
    explicit. Uniform illumination has no direct quadrupole source; the local
    field gradients of the other sites induce quadrupoles self-consistently.
    """
    wave=np.atleast_1d(np.asarray(wavelength_nm,dtype=float));beta=np.broadcast_to(np.asarray(quadrupole_polarizability,dtype=complex),wave.shape)
    probe=np.asarray(probe_bohr,dtype=float);single=probe.ndim==1;probe=np.atleast_2d(probe)
    xyz=np.asarray(atoms_bohr,dtype=float);n=len(xyz);table=np.asarray(optical_constants,dtype=float)
    if not np.isfinite(wave).all() or np.any(wave<=0) or not np.isfinite(beta).all():raise ValueError('Require finite positive wavelengths and finite beta')
    if np.any(beta.imag<-1e-12):raise ValueError('Quadrupole response must use the passive exp(-i omega t) convention')
    if table.ndim!=2 or table.shape[1]!=3 or np.any(np.diff(table[:,0])<=0) or np.any(table[:,1:]<0) or not np.isfinite(table).all():raise ValueError('Invalid optical-constant table')
    if wave.min()<table[0,0] or wave.max()>table[-1,0]:raise ValueError('Optical constants do not cover the requested wavelengths')
    if not np.any(beta):
        results=[omega_fqfmu_fields(wave,atoms_bohr=xyz,probe_bohr=probe,material=material,optical_constants=table,polarization=np.eye(3)[i],solver=solver,return_response=True) for i in range(3)]
        fields=np.stack([q.fields for q in results],axis=-1)
        if single:fields=fields[:,0]
        if not return_response:return fields
        return QuadrupolarResponse(fields,np.stack([q.charge for q in results],axis=-1),np.stack([q.dipoles for q in results],axis=-1),np.zeros((len(wave),n,3,3,3),complex),np.stack([q.total_dipole for q in results],axis=-1),0.)
    interaction=QuadrupolarInteraction(xyz,material,quadrupole_static)
    if solver=='auto':solver='direct' if interaction.base_dense is not None else 'matrix_free'
    if solver=='direct' and interaction.base_dense is None:
        raise ValueError('Use the matrix_free solver for a particle above the dense-cache limit')
    _,gradient,_=_gaussian_pairs(probe,xyz,material['charge_width'],2)
    _,_,hessian=_gaussian_pairs(probe,xyz,material['dipole_width'],4)
    third=gaussian_high_derivatives(probe[:,None,:]-xyz,interaction.rtheta,3)
    output=[];allq=[];allmu=[];alltheta=[];totals=[]
    tau,wp,density,*_=interaction.params
    for wnm,b in zip(wave,beta):
        w=HARTREE_NM/wnm
        epsilon=(np.interp(wnm,table[:,0],table[:,1])+1j*np.interp(wnm,table[:,0],table[:,2]))**2
        alpha=interband_polarizability(w,epsilon,material)
        shift=-2*np.pi*w*(w+1j/tau)/wp**2
        matrix,diagonal=interaction.operator(shift,alpha,b)
        source=np.vstack([interaction.base.laplacian@xyz,alpha*np.tile(np.eye(3),(n,1)),np.zeros((5*n,3))])
        response=_solve_response(matrix,source,solver,diagonal)
        q=response[:n];mu=response[n:4*n].reshape(n,3,3);t=response[4*n:].reshape(n,5,3)
        theta=np.sqrt(3)*np.einsum('mij,amk->aijk',interaction.basis,t)
        field=(np.broadcast_to(np.eye(3),(len(probe),3,3)).copy().astype(complex)
              -np.einsum('pak,aj->pkj',gradient,q)+np.einsum('pkij,kjl->pil',hessian,mu)
              -np.einsum('pakij,aijl->pkl',third,theta)/3)
        output.append(field);allq.append(q);allmu.append(mu);alltheta.append(theta);totals.append(xyz.T@q+mu.sum(axis=0))
    fields=np.array(output)
    if single:fields=fields[:,0]
    if not return_response:return fields
    return QuadrupolarResponse(fields,np.array(allq),np.array(allmu),np.array(alltheta),np.array(totals),interaction.rtheta)


def omega_fqfmu_quadrupole_response(wavelength_nm,*,polarization,
        return_response=False,**options):
    """Apply incident polarizations to the full reciprocal quadrupolar response.

    This adapter shares the charge/dipole SERS interface: polarization is one
    complex Cartesian vector or one vector for each supplied wavelength.
    """
    wave=np.atleast_1d(np.asarray(wavelength_nm,dtype=float))
    if wave.ndim!=1:raise ValueError('Wavelengths require a scalar or one-dimensional array')
    incident=np.asarray(polarization,dtype=complex)
    if incident.shape==(3,):incident=np.broadcast_to(incident,(len(wave),3))
    if incident.shape!=(len(wave),3) or not np.isfinite(incident).all():
        raise ValueError('Require one finite Cartesian polarization per wavelength')
    response=omega_fqfmu_quadrupole_fields(wave,return_response=True,**options)
    fields=np.einsum('w...ij,wj->w...i',response.fields,incident)
    if not return_response:return fields
    charge=np.einsum('wnj,wj->wn',response.charge,incident)
    dipoles=np.einsum('wnij,wj->wni',response.dipoles,incident)
    quadrupoles=np.einsum('wnijk,wk->wnij',response.quadrupoles_bohr2,incident)
    total=np.einsum('wij,wj->wi',response.total_dipole,incident)
    norm=np.sum(abs(incident)**2,axis=1)
    numerator=4*np.pi*(HARTREE_NM/wave)/137.035999177*np.sum(incident.conj()*total,axis=1).imag
    extinction=np.divide(numerator,norm,out=np.zeros_like(norm),where=norm>0)
    return QuadrupolarResponse(fields,charge,dipoles,quadrupoles,total,
                               response.quadrupole_width_bohr,extinction)
