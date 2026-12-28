"""Electrostatic fields from complex atom-centered induced multipoles.

Atomic units are used. The traceless quadrupole is
Theta_ab = integral rho(r) [3 r_a r_b - r^2 delta_ab] / 2,
matching the cumulative atomic multipoles supplied by matrix-gfn2.
The charge density includes the electronic charge sign. Fields contain only
induced contributions; add the incident field separately.
"""
from __future__ import annotations

import numpy as np


def atomic_multipole_field(probe_bohr, sites_bohr, charges, dipoles_bohr,
                           quadrupoles_bohr2=None):
    """Return the point-multipole field, with arbitrary leading response axes.

    Charges, dipoles and optional quadrupoles have trailing shapes (n,),
    (n,3), and (n,3,3). Probes have shape (p,3) or (3,). Multipoles are
    expressed about the supplied sites. Coincident probes are rejected.
    """
    probe=np.asarray(probe_bohr,dtype=float);single=probe.ndim==1
    if single:probe=probe[None,:]
    sites=np.asarray(sites_bohr,dtype=float)
    q=np.asarray(charges);mu=np.asarray(dipoles_bohr)
    if sites.ndim!=2 or sites.shape[1]!=3 or not len(sites):
        raise ValueError('Sites require shape (n,3)')
    if probe.ndim!=2 or probe.shape[1]!=3 or not len(probe):
        raise ValueError('Probes require shape (p,3) or (3,)')
    n=len(sites)
    if q.shape[-1:]!=(n,) or mu.shape[-2:]!=(n,3):
        raise ValueError('Multipole shapes do not match the sites')
    if not all(np.isfinite(v).all() for v in (probe,sites,q,mu)):
        raise ValueError('Coordinates and multipoles must be finite')
    vector=probe[:,None,:]-sites[None,:,:]
    distance=np.linalg.norm(vector,axis=-1)
    if np.any(distance<1e-10):raise ValueError('A point-multipole probe coincides with a site')
    hessian=3*vector[:,:,:,None]*vector[:,:,None,:]/distance[:,:,None,None]**5
    hessian-=np.eye(3)/distance[:,:,None,None]**3
    field=np.einsum('...n,pni->...pi',q,vector/distance[:,:,None]**3)
    field=field+np.einsum('...nj,pnij->...pi',mu,hessian)
    if quadrupoles_bohr2 is not None:
        theta=np.asarray(quadrupoles_bohr2)
        if theta.shape[-3:]!=(n,3,3) or not np.isfinite(theta).all():
            raise ValueError('Quadrupoles require finite trailing shape (n,3,3)')
        if not np.allclose(theta,theta.swapaxes(-1,-2),atol=1e-10,rtol=1e-10):
            raise ValueError('Quadrupoles must be symmetric')
        if np.max(abs(np.trace(theta,axis1=-1,axis2=-2)))>1e-9*max(1.,float(abs(theta).max())):
            raise ValueError('Quadrupoles must be traceless')
        qr=np.einsum('...nij,pnj->...pni',theta,vector)
        rqr=np.einsum('pni,...pni->...pn',vector,qr)
        field=field+np.sum(5*rqr[...,None]*vector/distance[...,None]**7
                           -2*qr/distance[...,None]**5,axis=-2)
    return field[...,0,:] if single else field


def induced_field_ao_operators(probe_bohr,sites_bohr,overlap,dipole_integrals,
        second_moment_integrals,orbital_atom,*,include_quadrupoles=True):
    """AO operators whose density contraction gives an induced multipolar field.

    Reuses the native adjoint of the existing cumulative atomic-moment map.
    The AO basis and supplied integrals are real. A complex induced density
    may be contracted with these real operators without splitting its phase.
    Output has shape (probes,3,nao,nao), or (3,nao,nao) for one probe.
    """
    from matrix_gfn2.multipole import prepare_cumulative_multipole_operators,dense_scc_fock
    probe=np.asarray(probe_bohr,dtype=float);single=probe.ndim==1;probe=np.atleast_2d(probe)
    sites=np.asarray(sites_bohr,dtype=float);s=np.asarray(overlap,dtype=float)
    if sites.ndim!=2 or sites.shape[1]!=3 or probe.shape[1]!=3:raise ValueError('Require Cartesian sites and probes')
    vector=probe[:,None,:]-sites;distance=np.linalg.norm(vector,axis=-1)
    if np.any(distance<1e-10):raise ValueError('A point-multipole probe coincides with a site')
    charge=vector/distance[:,:,None]**3
    dipole=3*np.einsum('pai,paj->paij',vector,vector)/distance[:,:,None,None]**5-np.eye(3)/distance[:,:,None,None]**3
    quad=5*np.einsum('pak,pai,paj->pakij',vector,vector,vector)/distance[:,:,None,None,None]**7
    quad-=(np.einsum('ki,paj->pakij',np.eye(3),vector)+np.einsum('kj,pai->pakij',np.eye(3),vector))/distance[:,:,None,None,None]**5
    if not include_quadrupoles:quad*=0
    ops=prepare_cumulative_multipole_operators(s,dipole_integrals,second_moment_integrals,sites,orbital_atom)
    n=len(sites);zero=np.zeros(n);core=np.zeros_like(s);output=[]
    for p in range(len(probe)):
        output.append([dense_scc_fock(core,s,ops,orbital_atom,zero,charge[p,:,k],dipole[p,:,k,:],quad[p,:,k,:,:],zero) for k in range(3)])
    result=np.array(output)
    return result[0] if single else result
