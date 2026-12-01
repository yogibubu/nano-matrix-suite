"""Spin-free J=0 Jacobi bend DVR with the physical d(cos(theta)) measure."""
from dataclasses import dataclass
import numpy as np
from scipy.special import roots_legendre,eval_legendre

@dataclass(frozen=True)
class LegendreBendDVR:
    cosines: np.ndarray
    weights: np.ndarray
    modal_to_dvr: np.ndarray
    angular_momentum_squared: np.ndarray


def legendre_bend_dvr(order):
    """Return orthonormal Legendre functions and j(j+1) in their DVR.

    The angular scalar product is integral sin(theta) dtheta = integral dx.
    This is the scalar J=0 operator, without electronic angular momentum,
    spin or Coriolis blocks for J>0. Quadrature convergence of the supplied
    angular potential remains the caller's responsibility.
    """
    if isinstance(order,bool) or int(order)!=order or order<2:
        raise ValueError('Integer angular order >=2 required')
    x,w=roots_legendre(int(order));j=np.arange(int(order))
    u=np.sqrt(w[:,None]*(2*j+1)/2)*eval_legendre(j[None,:],x[:,None])
    j2=(u*(j*(j+1))[None,:])@u.T
    for a in (x,w,u,j2):a.setflags(write=False)
    return LegendreBendDVR(x,w,u,j2)


def jacobi_product_operator(separation, fragment_distance, bend, separation_kinetic,
                            fragment_kinetic, potential, *, separation_mass,
                            fragment_mass):
    """Scalar J=0 fixed-measure Jacobi operator on a tensor DVR product.

    The two supplied radial kinetic matrices already include 1/(2*mass).
    The angular coefficient is 1/(2*mu_R*R**2)+1/(2*mu_r*r**2).
    Potential and radial matrices must be real and Hermitian; electronic
    angular momentum and J>0 sectors require their own kinetic operators.
    """
    from scipy.sparse.linalg import LinearOperator
    from .curvilinear_sine import CurvilinearSineDVR
    if any(np.iscomplexobj(a) for a in (separation,fragment_distance,separation_kinetic,fragment_kinetic,potential)):
        raise ValueError('Real scalar mechanical inputs required')
    R,r = np.array(separation,float,copy=True),np.array(fragment_distance,float,copy=True)
    tr,tf = np.array(separation_kinetic,float,copy=True),np.array(fragment_kinetic,float,copy=True)
    v = np.array(potential,float,copy=True)
    masses = np.array([separation_mass,fragment_mass],float)
    shape = (len(R),len(r),len(bend.cosines))
    if (R.ndim!=1 or r.ndim!=1 or np.any(R<=0) or np.any(r<=0)
            or not np.all(np.isfinite(R)) or not np.all(np.isfinite(r))
            or not np.all(np.isfinite(masses)) or np.any(masses<=0)
            or tr.shape!=(len(R),len(R)) or tf.shape!=(len(r),len(r)) or v.shape!=shape
            or not np.all(np.isfinite(tr)) or not np.all(np.isfinite(tf)) or not np.all(np.isfinite(v))
            or not np.allclose(tr,tr.T,rtol=0,atol=1e-12) or not np.allclose(tf,tf.T,rtol=0,atol=1e-12)):
        raise ValueError('Finite physical radii, masses and compatible Hermitian operators required')
    coefficient=1/(2*masses[0]*R[:,None]**2)+1/(2*masses[1]*r[None,:]**2)
    angular=np.array(bend.angular_momentum_squared,copy=True)
    for a in (R,r,tr,tf,v,coefficient,angular):a.setflags(write=False)
    def action(vector):
        q=np.asarray(vector).reshape(shape)
        result=v*q+CurvilinearSineDVR._axis(q,0,tr)+CurvilinearSineDVR._axis(q,1,tf)
        result+=coefficient[:,:,None]*CurvilinearSineDVR._axis(q,2,angular)
        return result.ravel()
    n=int(np.prod(shape))
    return LinearOperator((n,n),matvec=action,rmatvec=action,dtype=float)
