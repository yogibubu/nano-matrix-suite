"""One common ensemble operator with classical Slater-mixture rejection.

W is the density matrix in an orthonormal many-electron state basis and
D[i,j,p,q] = <i|a_q^dagger a_p|j>. The square-root contraction depends on
the physical density operator, not its chosen ensemble decomposition.
All energies are atomic units. This is a fixed-parameter approximate PBE
closure, not an identity for the exact adiabatic-connection complement.
"""
import numpy as np
import ensemble_operator_pbe as reference

A, SCALE, POWER = reference.A, reference.SCALE, reference.POWER


def spectral_map(matrix, function):
    values, vectors = np.linalg.eigh(reference.hermitian(matrix))
    return reference.hermitian((vectors * function(values)) @ vectors.conj().T)


def frechet(matrix, direction, function, derivative):
    values, vectors = np.linalg.eigh(reference.hermitian(matrix))
    f = function(values)
    divided = np.empty((len(values), len(values)))
    for i, x in enumerate(values):
        for j, y in enumerate(values):
            if abs(x-y) < 1e-12:
                divided[i,j] = derivative((x+y)/2)
            else:
                divided[i,j] = (f[i]-f[j])/(x-y)
    return reference.hermitian(vectors @ (divided * (vectors.conj().T @ direction @ vectors)) @ vectors.conj().T)


def intrinsic_operator(weights, transitions):
    w = reference.hermitian(weights)
    d = np.asarray(transitions, dtype=complex)
    if d.shape[:2] != w.shape or d.ndim != 4 or d.shape[2] != d.shape[3]:
        raise ValueError('Transition density dimensions do not match W.')
    if not np.allclose(d.conj().transpose(1,0,3,2), d, atol=1e-10, rtol=0):
        raise ValueError('Transition densities do not obey adjoint symmetry.')
    if not np.isclose(np.trace(w), 1, atol=1e-10, rtol=0):
        raise ValueError('W must have trace one.')
    s = reference.psd_sqrt(w)
    gamma = reference.hermitian(np.einsum('ab,bapq->pq',w,d))
    t = reference.hermitian(np.einsum('ab,cd,bcpq,daqr->pr',s,s,d,d,optimize=True))
    q = reference.hermitian(gamma-t)
    qvalues, qvectors = np.linalg.eigh(q)
    if qvalues.max() > .25+1e-9:
        raise ValueError('Intrinsic nonidempotency exceeds the physical bound.')
    qp = (qvectors*np.maximum(qvalues,0))@qvectors.conj().T
    g = reference.hermitian(1.5*reference.spin_trace(qp))
    values, vectors = np.linalg.eigh(g)
    if values.min() < -1e-9 or values.max() > .75+1e-9:
        raise ValueError('G is outside its physical bounds.')
    chi_values = np.minimum(1.,(np.maximum(values,0)/SCALE)**POWER)
    chi = reference.hermitian((vectors*chi_values)@vectors.conj().T)
    b = A*np.eye(len(g))+.10*chi
    return dict(gamma=gamma,T=t,Q=q,Q_spectrum=qvalues,G=g,G_spectrum=values,
                chi=chi,chi_spectrum=chi_values,B=b,B_spectrum=A+.10*chi_values)


def operator_derivative(weights, transitions, direction):
    """Analytic W derivative on positive-weight support, off spectral kinks.

    Fixed-rank support rotations are differentiable through the represented
    states; this routine differentiates W inside that support. Zero intrinsic
    eigenvalues and the exact cap are handled as nonsmooth strata in the
    formulation rather than assigning a hidden smoothing parameter.
    """
    w, dw = reference.hermitian(weights), reference.hermitian(direction)
    if np.linalg.eigvalsh(w).min() <= 0:
        raise ValueError('Positive represented weights required.')
    d = np.asarray(transitions,dtype=complex)
    s = reference.psd_sqrt(w)
    ds = frechet(w,dw,np.sqrt,lambda x: .5/np.sqrt(x))
    dg = reference.hermitian(np.einsum('ab,bapq->pq',dw,d))
    dt = np.einsum('ab,cd,bcpq,daqr->pr',ds,s,d,d,optimize=True)
    dt += np.einsum('ab,cd,bcpq,daqr->pr',s,ds,d,d,optimize=True)
    op = intrinsic_operator(w,d)
    if np.min(np.abs(op['Q_spectrum'])) < 1e-10:
        raise ValueError('Q derivative at a zero-eigenvalue stratum needs a directional rule.')
    dqp = frechet(op['Q'],reference.hermitian(dg-dt),lambda x:np.maximum(x,0),lambda x:float(x>0))
    dG = reference.hermitian(1.5*reference.spin_trace(dqp))
    dchi = reference.spectral_frechet(op['G'],dG)
    return dict(gamma=dg,G=dG,chi=dchi,B=.10*dchi)


def energy(weights,transitions,pair_density,pair_interaction,classical,
           exchange_gamma,exchange_parent,correlation_parent,c_same,c_opposite):
    op = intrinsic_operator(weights,transitions)
    pair = reference.pair_energy_matrices(op['gamma'],pair_density,pair_interaction)
    chi,b = op['chi'],op['B']
    wave = A*np.trace(pair['T'])+np.trace((2*b-A*np.eye(len(b)))@pair['S'])
    subtraction = A*np.trace(chi@c_same)+np.trace(b@chi@c_opposite)
    value = classical+A*exchange_gamma+(1-A)*exchange_parent+correlation_parent+wave-subtraction
    if abs(np.imag(value)) > 1e-9:
        raise ValueError('Energy is not real.')
    return dict(energy_hartree=float(np.real(value)),wave_cumulant=float(np.real(wave)),
                parent_subtraction=float(np.real(subtraction)),operator=op,pair=pair)
