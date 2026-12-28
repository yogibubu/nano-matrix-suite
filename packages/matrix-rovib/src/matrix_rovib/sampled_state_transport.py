"""Common-grid transport of physical half densities and body-fixed states.

Uses the installed spline and rotation owners. This module never changes an
operator or solves an eigenproblem; it only enables independent state overlap
and phase checks across declared numerical quadratures and domains.
"""
import numpy as np
from scipy.interpolate import CubicSpline,make_interp_spline
from scipy.spatial.transform import Rotation
from scipy.linalg import expm
from .native_rotor import angular_momentum_operators,normalize_representation


def body_frame_unitary(J,frame_rotation,*,representation='Ir'):
    rotation=np.asarray(frame_rotation,float)
    if (rotation.shape!=(3,3) or not np.all(np.isfinite(rotation))
            or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-10)
            or np.linalg.det(rotation)<0):raise ValueError('Proper orthogonal body-frame rotation required')
    vector=Rotation.from_matrix(rotation).as_rotvec()
    generator=sum(a*j for a,j in zip(vector,angular_momentum_operators(J,representation)))
    sign=-1 if normalize_representation(representation).endswith('l') else 1
    return expm(sign*1j*generator)


def common_grid_rovib_columns(values,columns,source_axes,source_weights,target_axes,target_weights,
        J,frame_rotation,*,periods,bounds,degree=3,maximum_workspace_bytes=8*1024**3,representation='Ir'):
    """Return source states on a common grid in a common body frame.

    Modal values include sqrt(quadrature weights) and the physical volume
    flattening; dividing only the quadrature factor yields a physical half
    density. Finite Dirichlet domains are extended by zero, never extrapolated.
    Target weights produce the common overlap inner product directly.
    """
    if isinstance(J,bool) or not isinstance(J,(int,np.integer)) or J<0:raise ValueError('Nonnegative integer J required')
    axes=tuple(np.asarray(x,float) for x in source_axes);target=tuple(np.asarray(x,float) for x in target_axes)
    u=np.asarray(values);c=np.asarray(columns);w=np.asarray(source_weights,float);tw=np.asarray(target_weights,float)
    shape=tuple(len(x) for x in axes);tshape=tuple(len(x) for x in target);nr=2*int(J)+1
    if (degree not in (3,5) or not axes or len(axes)!=len(target) or len(periods)!=len(axes) or len(bounds)!=len(axes)
            or any(x.ndim!=1 or len(x)<degree+1 or not np.all(np.diff(x)>0) for x in axes)
            or any(x.ndim!=1 or not np.all(np.isfinite(x)) for x in target)
            or w.shape!=shape or tw.shape!=tshape or np.any(w<=0) or np.any(tw<=0)
            or u.ndim!=2 or u.shape[0]!=np.prod(shape) or c.ndim!=2 or c.shape[0]!=u.shape[1]*nr
            or not all(np.all(np.isfinite(x)) for x in (u,c,w,tw))):
        raise ValueError('Matching finite weighted modal states and ordered grids required')
    required=16*max(np.prod(shape),np.prod(tshape))*nr*c.shape[1]*16
    if required>maximum_workspace_bytes:raise MemoryError('Common-grid state transport exceeds its workspace budget')
    psi=(u@c.reshape(u.shape[1],-1)).reshape(shape+(nr,c.shape[1]))/np.sqrt(w)[(...,)+(None,None)]
    unitary=body_frame_unitary(J,frame_rotation,representation=representation)
    psi=np.einsum('kl,...lr->...kr',unitary,psi,optimize=True)
    for axis,(x,y,period,domain) in enumerate(zip(axes,target,periods,bounds)):
        if period is not None:
            if not np.isfinite(period) or period<=x[-1]-x[0]:raise ValueError('A valid periodic interval is required')
            xx=np.r_[x,x[0]+period];data=np.concatenate((psi,np.take(psi,[0],axis=axis)),axis=axis);query=x[0]+(y-x[0])%period;bc='periodic'
        else:
            if domain is None or len(domain)!=2 or domain[0]>=x[0] or domain[1]<=x[-1]:raise ValueError('Explicit Dirichlet endpoints outside interior quadrature nodes required')
            xx=np.r_[domain[0],x,domain[1]];zshape=list(psi.shape);zshape[axis]=1;zero=np.zeros(zshape,dtype=psi.dtype);data=np.concatenate((zero,psi,zero),axis=axis);query=np.clip(y,*domain);bc=None
        if degree==3:
            psi=CubicSpline(xx,data,axis=axis,bc_type=bc or 'not-a-knot')(query)
        else:
            # Older SciPy periodic B-spline construction discards complex
            # coefficients. Linear interpolation of the two real fields is
            # exactly equivalent and preserves the physical state phase.
            psi=make_interp_spline(xx,data.real,k=degree,axis=axis,bc_type=bc)(query)
            if np.iscomplexobj(data):
                psi=psi+1j*make_interp_spline(xx,data.imag,k=degree,axis=axis,bc_type=bc)(query)
        if period is None:
            mask=(y<domain[0])|(y>domain[1]);index=[slice(None)]*psi.ndim;index[axis]=mask;psi[tuple(index)]=0
    return (psi*np.sqrt(tw)[(...,)+(None,None)]).reshape(-1,c.shape[1])
