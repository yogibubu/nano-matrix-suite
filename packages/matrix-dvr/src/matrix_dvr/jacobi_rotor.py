"""Parity-adapted spin-free Jacobi rotations with coupled electronic fields.

Radial DVRs carry flat dR dr measure. Associated Legendre functions carry
dcos(theta). Electronic matrices are supplied in a fixed diabatic basis.
Electronic angular momentum, spin and derivative connections are not inferred.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import lpmv, gammaln
from scipy.sparse.linalg import LinearOperator
from .jacobi_bend import legendre_bend_dvr
from .curvilinear_sine import CurvilinearSineDVR


@dataclass(frozen=True)
class JacobiRotorBasis:
    total_J: int
    parity: int
    bend: object
    helicities: tuple
    degrees: tuple
    slices: tuple
    transforms: tuple
    dimension: int


def jacobi_rotor_basis(order, *, total_J, parity):
    """Use (-1)^parity inversion and K_min=(J+parity) mod 2.

    Each K has j=K,...,order-1. Rectangular angular transforms are used only
    in a projected Hermitian Hamiltonian, never as a projected exponential.
    """
    if isinstance(total_J,bool) or not isinstance(total_J,(int,np.integer)) or total_J<0 or isinstance(parity,bool) or parity not in (0,1):
        raise ValueError('Nonnegative integer J and inversion parity 0/1 required')
    bend=legendre_bend_dvr(order)
    ks=tuple(range((total_J+parity)%2,min(total_J,order-1)+1))
    if not ks:raise ValueError('Requested sector has no angular basis')
    degrees=[];slices=[];transforms=[];start=0
    for k in ks:
        j=np.arange(k,order)
        normalization=np.sqrt((2*j+1)/2*np.exp(gammaln(j-k+1)-gammaln(j+k+1)))
        U=np.sqrt(bend.weights[:,None])*lpmv(k,j[None,:],bend.cosines[:,None])*normalization
        if np.max(abs(U.T@U-np.eye(len(j))))>1e-10:raise ArithmeticError('Angular quadrature failed orthogonality')
        j.setflags(write=False);U.setflags(write=False)
        degrees.append(j);transforms.append(U);slices.append(slice(start,start+len(j)));start+=len(j)
    return JacobiRotorBasis(int(total_J),int(parity),bend,ks,tuple(degrees),tuple(slices),tuple(transforms),start)


class JacobiRotorHamiltonian(LinearOperator):
    """Full J/parity mechanical operator with arbitrary electronic channel count.

    Packet layout is (R,r,packed_K_j,electronic_state). The field is
    (R,r,theta,state,state); radial kinetic matrices include their masses.
    """
    def __init__(self,separation,fragment,basis,separation_kinetic,fragment_kinetic,potential,*,separation_mass,fragment_mass,
                 separation_kinetic_operator=None,fragment_kinetic_operator=None,packed_angular=False):
        self.R=np.array(separation,float,copy=True);self.r=np.array(fragment,float,copy=True)
        self.basis=basis
        self.tr=np.array(separation_kinetic,float,copy=True);self.tf=np.array(fragment_kinetic,float,copy=True)
        if np.iscomplexobj(potential):raise ValueError('Real symmetric electronic field required')
        self.potential=np.array(potential,float,copy=True)
        v=self.potential
        if (self.R.ndim!=1 or self.r.ndim!=1 or not len(self.R) or not len(self.r)
                or np.any(self.R<=0) or np.any(self.r<=0)
                or self.tr.shape!=(len(self.R),len(self.R)) or self.tf.shape!=(len(self.r),len(self.r))
                or v.ndim!=5 or v.shape[:3]!=(len(self.R),len(self.r),len(basis.bend.cosines))
                or v.shape[3]!=v.shape[4] or not v.shape[3]
                or any(not np.all(np.isfinite(x)) for x in (self.R,self.r,self.tr,self.tf,v))
                or not np.isfinite(separation_mass) or separation_mass<=0
                or not np.isfinite(fragment_mass) or fragment_mass<=0
                or not np.allclose(self.tr,self.tr.T,rtol=0,atol=1e-12)
                or not np.allclose(self.tf,self.tf.T,rtol=0,atol=1e-12)
                or not np.allclose(v,v.swapaxes(-1,-2),rtol=0,atol=1e-12)):
            raise ValueError('Compatible finite Hermitian fields, radii and positive masses required')
        self.separation_action=self._qualified_radial_action(self.tr,separation_kinetic_operator)
        self.fragment_action=self._qualified_radial_action(self.tf,fragment_kinetic_operator)
        self.packet_shape=(len(self.R),len(self.r),basis.dimension,v.shape[3])
        self.uR=1/(2*separation_mass*self.R**2)
        self.ur=1/(2*fragment_mass*self.r**2)
        er,ef=np.linalg.eigvalsh(self.tr),np.linalg.eigvalsh(self.tf)
        if min(er[0],ef[0]) < -1e-12:
            raise ValueError('Positive semidefinite radial kinetic operators required for the spectral enclosure')
        ev=np.linalg.eigvalsh(v)
        self.potential_bounds=(float(ev.min()),float(ev.max()))
        lower=float(ev.min())
        jmax=max(j[-1] for j in basis.degrees);J=basis.total_J
        upper=float(ev.max()+er[-1]+ef[-1]
                    +max(self.ur)*jmax*(jmax+1)+max(self.uR)*(J+jmax)*(J+jmax+1))
        self.energy_bounds=(lower,upper)
        for a in (self.R,self.r,self.tr,self.tf,self.potential,self.uR,self.ur):a.setflags(write=False)
        self.angular_transform=None
        self.angular_diagonal=None
        if packed_angular:
            rows=len(basis.helicities)*len(basis.bend.cosines)*v.shape[-1]
            cols=basis.dimension*v.shape[-1]
            if rows*cols*8>64*1024**2:raise MemoryError('Packed angular transform exceeds 64 MB')
            A=np.zeros((rows,cols));diagonal=np.empty(self.packet_shape[:-1])
            for ik,(k,j,sl,U) in enumerate(zip(basis.helicities,basis.degrees,basis.slices,basis.transforms)):
                nt=len(basis.bend.cosines);ne=v.shape[-1]
                A[ik*nt*ne:(ik+1)*nt*ne,sl.start*ne:sl.stop*ne]=np.kron(U,np.eye(ne))
                diagonal[:,:,sl]=(self.ur[None,:,None]*(j*(j+1))[None,None,:]
                    +self.uR[:,None,None]*(j*(j+1)+basis.total_J*(basis.total_J+1)-2*k*k)[None,None,:])
            A.setflags(write=False);diagonal.setflags(write=False)
            self.angular_transform=A;self.angular_diagonal=diagonal
        n=int(np.prod(self.packet_shape));super().__init__(dtype=float,shape=(n,n))

    @staticmethod
    def _qualified_radial_action(matrix,operator):
        if operator is None:return matrix
        if not isinstance(operator,LinearOperator) or operator.shape!=matrix.shape:
            raise ValueError('Fast radial action must match its explicit kinetic matrix')
        index=np.arange(1,len(matrix)+1)
        probe=np.stack((np.ones(len(matrix)),np.sin(index),np.cos(index)),axis=1)
        expected=matrix@probe
        if not np.allclose(operator@probe,expected,rtol=1e-11,atol=1e-12):
            raise ValueError('Fast radial action differs from its kinetic matrix')
        return operator

    @staticmethod
    def _radial_axis(values,axis,operator):
        if not isinstance(operator,LinearOperator):return CurvilinearSineDVR._axis(values,axis,operator)
        moved=np.moveaxis(values,axis,0);shape=moved.shape
        product=operator@np.ascontiguousarray(moved.reshape(shape[0],-1))
        return np.moveaxis(product.reshape(shape),0,axis)

    def _matvec(self,vector):
        q=np.asarray(vector).reshape(self.packet_shape);b=self.basis
        out=self._radial_axis(q,0,self.separation_action)+self._radial_axis(q,1,self.fragment_action)
        if self.angular_transform is not None:
            A=self.angular_transform
            dvr=(q.reshape(len(self.R)*len(self.r),-1)@A.T).reshape(
                len(self.R),len(self.r),len(b.helicities),len(b.bend.cosines),q.shape[-1])
            value=np.matmul(self.potential[:,:,None,:,:,:],dvr[...,None])[...,0]
            out+=(value.reshape(len(self.R)*len(self.r),-1)@A).reshape(self.packet_shape)
            out+=self.angular_diagonal[:,:,:,None]*q
        else:
            for k,j,s,U in zip(b.helicities,b.degrees,b.slices,b.transforms):
                dvr=CurvilinearSineDVR._axis(q[:,:,s,:],2,U)
                value=np.einsum('...ab,...b->...a',self.potential,dvr,optimize=True)
                out[:,:,s,:]+=CurvilinearSineDVR._axis(value,2,U.T)
                jj=j*(j+1)
                diagonal=(self.ur[None,:,None]*jj[None,None,:]
                    +self.uR[:,None,None]*(jj+b.total_J*(b.total_J+1)-2*k*k)[None,None,:])
                out[:,:,s,:]+=diagonal[:,:,:,None]*q[:,:,s,:]
        for a in range(len(b.helicities)-1):
            k=b.helicities[a];j=b.degrees[a+1]
            if b.helicities[a+1]!=k+1:continue
            left=slice(b.slices[a].start+1,b.slices[a].stop);right=b.slices[a+1]
            coupling=-np.sqrt((j*(j+1)-k*(k+1))*(b.total_J*(b.total_J+1)-k*(k+1)))
            if k==0:coupling*=np.sqrt(2.)
            term=self.uR[:,None,None,None]*coupling[None,None,:,None]
            out[:,:,left,:]+=term*q[:,:,right,:]
            out[:,:,right,:]+=term*q[:,:,left,:]
        return out.ravel()

    def _rmatvec(self,vector):return self._matvec(vector)

    def contract_fragment(self, functions, *, maximum_workspace_bytes=2*1024**3,
            potential_representation='dense'):
        """Project every operator onto fixed orthonormal radial functions.

        The functions include the original DVR measure. All electronic and
        angular couplings, including the off-diagonal inverse-r-squared
        matrix, are retained. Convergence of observables is caller supplied.
        """
        return FragmentContractedJacobiRotorHamiltonian(self,functions,
            maximum_workspace_bytes=maximum_workspace_bytes,potential_representation=potential_representation)


class FragmentContractedJacobiRotorHamiltonian(LinearOperator):
    """Fixed fragment contraction of the complete Jacobi rotor Hamiltonian."""
    def __init__(self,parent,functions,*,maximum_workspace_bytes,potential_representation='dense'):
        u=np.asarray(functions)
        if (u.ndim!=2 or u.shape[0]!=len(parent.r) or not 0<u.shape[1]<=u.shape[0]
                or np.iscomplexobj(u) or not np.all(np.isfinite(u))
                or not np.allclose(u.T@u,np.eye(u.shape[1]),rtol=0,atol=1e-10)):
            raise ValueError('Real orthonormal fragment functions in the original DVR measure required')
        nr,nm=u.shape;ne=parent.packet_shape[-1]
        if potential_representation not in ('dense','quadrature'):
            raise ValueError('Choose dense or exact primitive-quadrature potential action')
        self.potential_representation=potential_representation
        shape=(len(parent.R),len(parent.basis.bend.cosines),nm,ne,nm,ne)
        base_bytes=8*((np.prod(shape) if potential_representation=='dense' else 0)+parent.potential.size+nr*nm)
        per_radius_bytes=(16*nr*nm*ne*ne*shape[1] if potential_representation=='dense' else 24*nr*shape[1]*ne)
        if potential_representation=='quadrature':base_bytes+=per_radius_bytes*shape[0]
        if (isinstance(maximum_workspace_bytes,bool) or not isinstance(maximum_workspace_bytes,int)
                or maximum_workspace_bytes<=0 or base_bytes+per_radius_bytes>maximum_workspace_bytes):
            raise MemoryError('Fragment contraction exceeds the declared preparation workspace')
        self.parent=parent;self.functions=np.array(u,copy=True);self.functions.setflags(write=False)
        self.basis=parent.basis;self.R=parent.R
        self.tr=parent.tr;self.tf=u.T@parent.tf@u;self.ur=u.T@(parent.ur[:,None]*u)
        block=max(1,min(shape[0],int((maximum_workspace_bytes-base_bytes)//per_radius_bytes)))
        self.potential=None
        if potential_representation=='dense':
            self.potential=np.empty(shape)
            for first in range(0,shape[0],block):
                last=min(first+block,shape[0])
                self.potential[first:last]=np.einsum('ra,Irtef,rb->Itaebf',u,parent.potential[first:last],u,optimize=True)
            self.potential=self.potential.reshape(shape[:2]+(nm*ne,nm*ne))
            self.potential.setflags(write=False)
        for value in (self.tf,self.ur):value.setflags(write=False)
        self.packet_shape=(len(parent.R),nm,self.basis.dimension,ne)
        jmax=max(j[-1] for j in self.basis.degrees);J=self.basis.total_J
        vmax=parent.potential_bounds[1]
        upper=(vmax+np.linalg.eigvalsh(self.tr)[-1]+np.linalg.eigvalsh(self.tf)[-1]
            +np.linalg.eigvalsh(self.ur)[-1]*jmax*(jmax+1)
            +max(parent.uR)*(J+jmax)*(J+jmax+1))
        self.energy_bounds=(parent.energy_bounds[0],float(upper))
        self.diagnostics=dict(primitive_fragment_functions=nr,retained_fragment_functions=nm,
            projected_potential_bytes=0 if self.potential is None else self.potential.nbytes,
            potential_representation=potential_representation,all_projected_couplings_retained=True,
            coordinate_dependent_basis=False,radial_preparation_block_size=block)
        n=int(np.prod(self.packet_shape));super().__init__(dtype=float,shape=(n,n))

    def radial_block_inverse(self, shifts, *, maximum_workspace_bytes=1024**3):
        """Inverse radial blocks for preconditioning a coupled resolvent.

        ``shifts`` has the packet shape and energy units of this Hamiltonian.
        Every block retains the complete separation kinetic matrix and the
        exact diagonal internal matrix elements. Inter-block couplings remain
        in the full Hamiltonian used by the iterative solver.
        """
        from scipy.linalg.lapack import zgbtrf, zgbtrs
        if self.potential is None:
            raise ValueError('Radial block preparation requires the dense projected potential')
        z=np.asarray(shifts,complex)
        if z.shape!=self.packet_shape or not np.isfinite(z).all():
            raise ValueError('Finite complex radial shifts with the packet shape required')
        rows,cols=np.nonzero(self.tr)
        bandwidth=int(max(abs(rows-cols)))
        nr=len(self.R);blocks=int(np.prod(self.packet_shape[1:]))
        required=(3*bandwidth+1)*nr*blocks*16+blocks*nr*4+2*z.nbytes
        if required>maximum_workspace_bytes:
            raise MemoryError('Radial block factors exceed the declared workspace')
        diagonal=np.empty(self.packet_shape)
        vd=np.diagonal(self.potential,axis1=2,axis2=3).reshape(
            len(self.R),len(self.basis.bend.cosines),self.packet_shape[1],self.packet_shape[-1])
        for k,j,sl,U in zip(self.basis.helicities,self.basis.degrees,self.basis.slices,self.basis.transforms):
            jj=j*(j+1)
            diagonal[:,:,sl,:]=np.einsum('tq,Rtme->Rmqe',U*U,vd,optimize=True)
            diagonal[:,:,sl,:]+=np.diag(self.tf)[None,:,None,None]
            diagonal[:,:,sl,:]+=np.diag(self.ur)[None,:,None,None]*jj[None,None,:,None]
            diagonal[:,:,sl,:]+=self.parent.uR[:,None,None,None]*(
                jj+self.basis.total_J*(self.basis.total_J+1)-2*k*k)[None,None,:,None]
        values=(z-diagonal).reshape(nr,blocks).T
        factors=[];pivots=[]
        template=np.zeros((3*bandwidth+1,nr),complex,order='F')
        template[2*bandwidth+rows-cols,cols]=-self.tr[rows,cols]
        for value in values:
            block=template.copy(order='F');block[2*bandwidth]+=value
            lu,piv,info=zgbtrf(block,bandwidth,bandwidth,overwrite_ab=True)
            if info:raise ArithmeticError('Singular radial preconditioning block')
            factors.append(lu);pivots.append(piv)
        def solve(vector):
            rhs=np.asarray(vector).reshape(nr,blocks).T
            out=np.empty_like(rhs,dtype=complex)
            for i,(lu,piv) in enumerate(zip(factors,pivots)):
                x,info=zgbtrs(lu,bandwidth,bandwidth,rhs[i,:,None],piv)
                if info:raise ArithmeticError('Radial block solve failed')
                out[i]=x[:,0]
            return out.T.ravel()
        return LinearOperator(self.shape,matvec=solve,dtype=complex)

    def project_packet(self,packet):
        q=np.asarray(packet)
        if q.shape!=self.parent.packet_shape:raise ValueError('Original Jacobi packet shape required')
        return CurvilinearSineDVR._axis(q,1,self.functions.T)

    def lift_packet(self,packet):
        q=np.asarray(packet)
        if q.shape!=self.packet_shape:raise ValueError('Contracted Jacobi packet shape required')
        return CurvilinearSineDVR._axis(q,1,self.functions)

    def _matvec(self,vector):
        q=np.asarray(vector).reshape(self.packet_shape);b=self.basis
        out=JacobiRotorHamiltonian._radial_axis(q,0,self.parent.separation_action)+CurvilinearSineDVR._axis(q,1,self.tf)
        for k,j,s,U in zip(b.helicities,b.degrees,b.slices,b.transforms):
            dvr=CurvilinearSineDVR._axis(q[:,:,s,:],2,U)
            if self.potential_representation=='dense':
                dvr=dvr.transpose(0,2,1,3)
                value=np.einsum('Itab,Itb->Ita',self.potential,dvr.reshape(*dvr.shape[:2],-1),optimize=True)
                value=value.reshape(dvr.shape).transpose(0,2,1,3)
            else:
                primitive=CurvilinearSineDVR._axis(dvr,1,self.functions)
                value=np.einsum('...ab,...b->...a',self.parent.potential,primitive,optimize=True)
                value=CurvilinearSineDVR._axis(value,1,self.functions.T)
            out[:,:,s,:]+=CurvilinearSineDVR._axis(value,2,U.T)
            jj=j*(j+1)
            out[:,:,s,:]+=CurvilinearSineDVR._axis(q[:,:,s,:],1,self.ur)*jj[None,None,:,None]
            out[:,:,s,:]+=self.parent.uR[:,None,None,None]*(jj+ b.total_J*(b.total_J+1)-2*k*k)[None,None,:,None]*q[:,:,s,:]
        for a in range(len(b.helicities)-1):
            k=b.helicities[a];j=b.degrees[a+1]
            if b.helicities[a+1]!=k+1:continue
            left=slice(b.slices[a].start+1,b.slices[a].stop);right=b.slices[a+1]
            coupling=-np.sqrt((j*(j+1)-k*(k+1))*(b.total_J*(b.total_J+1)-k*(k+1)))
            if k==0:coupling*=np.sqrt(2.)
            term=self.parent.uR[:,None,None,None]*coupling[None,None,:,None]
            out[:,:,left,:]+=term*q[:,:,right,:];out[:,:,right,:]+=term*q[:,:,left,:]
        return out.ravel()

    def _rmatvec(self,vector):return self._matvec(vector)
