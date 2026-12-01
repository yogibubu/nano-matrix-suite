"""Coercive all-mode continuation of a quadratic occupation energy.

For E=A+B with A positive linear and B homogeneous quadratic, keep the
acquired polynomial until B/A=-eta. Beyond that point on each occupation
ray, continue its value and radial derivative by the tangent line.
E >= (1-2 eta) A globally, with 0<eta<1/2. No mixed coefficient is deleted.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def radial_tangent_scalar(polynomial,linear,eta):
    quadratic=polynomial-linear
    if eta>0. and quadratic < -eta*linear:
        return (1.-2.*eta)*linear+eta*eta*linear*linear/(-quadratic)
    return polynomial


def radial_tangent_energies(states,fundamentals_cm,x_matrix_cm,*,eta=.25):
    n=np.asarray(states);nu=np.asarray(fundamentals_cm,float);x=np.asarray(x_matrix_cm,float)
    if (n.ndim!=2 or n.shape[1]!=len(nu) or n.dtype.kind not in 'iu' or np.any(n<0)
            or x.shape!=(len(nu),len(nu)) or not np.all(np.isfinite(x)) or not np.allclose(x,x.T)
            or not np.all(np.isfinite(nu)) or np.any(nu-np.diag(x)<=0)
            or not np.isfinite(eta) or not 0<eta<.5):
        raise ValueError('integer occupations, symmetric finite quadratic field, positive linear part and 0<eta<1/2 required')
    linear=n@(nu-np.diag(x));q=x.copy();q[~np.eye(len(x),dtype=bool)]*=.5
    quadratic=np.einsum('bi,ij,bj->b',n,q,n)
    output=linear+quadratic
    active=quadratic < -eta*linear
    output[active]=(1-2*eta)*linear[active]+eta*eta*linear[active]**2/(-quadratic[active])
    return output


def exact_low_energy_states(fundamentals_cm,x_matrix_cm,energy_ceiling_cm,*,eta=.25,maximum_candidates=1000000):
    """Enumerate a certified low band using the global linear minorant.

    This finite normalization anchor is small even when the complete DOS
    requires Wang--Landau. No sign of an individual forward gap is assumed.
    """
    nu=np.asarray(fundamentals_cm,float);x=np.asarray(x_matrix_cm,float)
    radial_tangent_energies(np.zeros((1,len(nu)),np.int64),nu,x,eta=eta)
    ceiling=float(energy_ceiling_cm)
    if not np.isfinite(ceiling) or ceiling<=0:raise ValueError('positive finite energy ceiling required')
    if isinstance(maximum_candidates,bool) or not isinstance(maximum_candidates,int) or maximum_candidates<1:raise ValueError('positive candidate budget required')
    a=(1-2*eta)*(nu-np.diag(x));order=np.argsort(-a);ordered=a[order]
    candidate=np.zeros(len(nu),np.int64);rows=[]
    def walk(i,remaining):
        if i==len(nu):
            if len(rows)>=maximum_candidates:raise MemoryError('exact normalization anchor candidate budget exceeded')
            rows.append(candidate.copy());return
        for n in range(int(np.floor(remaining/ordered[i]))+1):
            candidate[order[i]]=n;walk(i+1,max(0.,remaining-n*ordered[i]))
    walk(0,ceiling)
    states=np.asarray(rows,np.int64);energy=radial_tangent_energies(states,nu,x,eta=eta)
    active=energy<ceiling
    return states[active],energy[active]
