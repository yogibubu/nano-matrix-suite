"""Symmetric, order-resolved continuation of acquired effective operators.

The certified diagonal continuation is supplied separately. Off-diagonal
Hamiltonian and dipole orders use the same positive symmetric envelope.
This is an explicit high-occupation model, not new electronic information.
"""
import numpy as np
from boundary_anchored_statistical_tail import continued_energy,monotonicity_certificate
from local_occupation_continuation import local_energy,local_certificate,saturated_occupations


def envelope(initial,final,reference,radius,onset=None,width=None):
    if onset is not None:
        def ratio(states):
            n=np.asarray(states,float)
            return np.min((saturated_occupations(n,onset,width)+1)/(n+1),axis=-1)
        return np.sqrt(ratio(initial)*ratio(final))**.5
    R=(np.asarray(initial)@reference+np.asarray(final)@reference)/2
    s=np.minimum(1.,np.divide(radius,R,out=np.ones_like(R,dtype=float),where=R>0))
    return np.sqrt(2*s-s*s)


def moment_orders(orders,initial,final,reference,radius,onset=None,width=None):
    scale=envelope(initial,final,reference,radius,onset,width)
    return orders*scale[:,None,None]**np.arange(orders.shape[1])[None,:,None]


def read_continuation(path,linear,quadratic):
    if path is None:return None
    with np.load(path) as z:
        if not np.allclose(z['linear_cm'],linear,rtol=0,atol=1e-10) or not np.allclose(z['quadratic_cm'],quadratic,rtol=0,atol=1e-10):
            raise ValueError('continuation and acquired diagonal coefficients disagree')
        reference=z['reference_frequencies_cm'];radius=float(z['radius_cm'])
        if 'model' in z and str(z['model'])=='local_occupation':
            onset=z['onset_occupations'];width=z['roll_width_occupations']
            if np.any(width<=0) or np.any(onset<0):raise ValueError('invalid local occupation box')
            if not local_certificate(linear,quadratic,reference,onset,width)['positive_global_gradient_certified']:
                raise ValueError('uncertified local occupation continuation')
            return reference,radius,onset,width
    if not monotonicity_certificate(linear,quadratic,reference,radius)['positive_global_gradient_certified']:
        raise ValueError('uncertified statistical continuation')
    return reference,radius


def energies(states,linear,quadratic,continuation=None):
    states=np.asarray(states)
    if continuation is None:return states@linear+np.einsum('...i,ij,...j->...',states,quadratic,states,optimize=True)
    if len(continuation)==4:return local_energy(states,linear,quadratic,continuation[0],*continuation[2:])
    return continued_energy(states,linear,quadratic,*continuation)
