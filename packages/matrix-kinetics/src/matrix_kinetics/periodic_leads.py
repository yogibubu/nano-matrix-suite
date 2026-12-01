"""Outgoing self energies for an unchanged periodic Hermitian channel lead."""
import numpy as np
from scipy.linalg import eig


def periodic_lead_channels(onsite, outgoing_hopping, energies):
    """Return broadening eigenchannels and retarded contact self energies.

    H[0,1] points OUT into the lead. Propagating roots have positive outward
    group velocity; evanescent roots decay outward. No imaginary absorbing
    energy is added. Exact band edges, at which the modal basis is singular,
    are rejected rather than treated as finite-width incident channels.
    """
    d=np.asarray(onsite,complex);b=np.asarray(outgoing_hopping,complex)
    energy=np.asarray(energies,float)
    if (d.ndim!=2 or d.shape[0]!=d.shape[1] or b.shape!=d.shape
            or not all(np.all(np.isfinite(a)) for a in [d,b,energy])
            or not np.allclose(d,d.conj().T,atol=1e-9,rtol=0)):
        raise ValueError('finite Hermitian onsite and square periodic hopping required')
    n=len(d);unit=np.eye(n);zero=np.zeros_like(d)
    rhs=np.block([[b,zero],[zero,unit]])
    vectors=[];widths=[];self_energies=[]
    for e in energy:
        matrix=np.block([[e*unit-d,-b.conj().T],[unit,zero]])
        roots,modes=eig(matrix,rhs)
        displacement=modes[n:]
        norm=np.sum(abs(displacement)**2,axis=0)
        if np.any(norm<1e-25) or not np.all(np.isfinite(roots)):
            raise ValueError('singular periodic hopping/mode basis')
        velocity=-2*np.imag(roots*np.einsum('ik,ij,jk->k',displacement.conj(),b,displacement))/norm
        propagating=abs(abs(roots)-1)<1e-8
        chosen=np.flatnonzero((~propagating & (abs(roots)<1)) | (propagating & (velocity>1e-9)))
        if len(chosen)!=n:
            raise ValueError('periodic lead band edge or incomplete outgoing modal basis')
        wave=displacement[:,chosen];lam=roots[chosen].copy()
        p=propagating[chosen];lam[p]/=abs(lam[p])
        if np.linalg.cond(wave)>1e12:
            raise ValueError('periodic lead outgoing basis is ill conditioned')
        sigma=b @ ((wave*lam) @ np.linalg.inv(wave))
        residual=sigma-b @ np.linalg.solve(e*unit-d-sigma,b.conj().T)
        if np.linalg.norm(residual)>1e-7*max(1.,np.linalg.norm(sigma)):
            raise ArithmeticError('periodic self energy does not satisfy the lead resolvent')
        gamma=1j*(sigma-sigma.conj().T)
        w,u=np.linalg.eigh((gamma+gamma.conj().T)/2)
        scale=max(1.,float(max(abs(w))))
        if min(w)<-1e-8*scale:
            raise ArithmeticError('periodic outgoing self energy is not retarded')
        # Exact null broadening of closed channels, within eigensolver roundoff.
        w=np.where(w>128*np.finfo(float).eps*scale,w,0.)
        vectors.append(u);widths.append(w);self_energies.append(sigma)
    return np.asarray(vectors),np.asarray(widths),np.asarray(self_energies),None
