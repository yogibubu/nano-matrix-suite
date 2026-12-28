"""General ensemble-RDM operator ansatz, with no reference-fragment correction.

Inputs are ensemble RDMs and covariant parent-PBE energy matrices, not a
list of state-specific mixing coefficients. Atomic units, orthonormal spatial
basis, spin-major spinor order (alpha orbitals, beta orbitals). This defines
an approximate energy functional; it is not an exact AC complement.
"""
import numpy as np

A = .20
SCALE = .67
POWER = 6
PAIR_REFERENCE_ORBITALS = 3


def hermitian(matrix):
    x=np.asarray(matrix,dtype=complex)
    if x.ndim!=2 or x.shape[0]!=x.shape[1] or not np.all(np.isfinite(x)):
        raise ValueError('Finite square matrix required.')
    if not np.allclose(x,x.conj().T,rtol=0,atol=1e-10):
        raise ValueError('Matrix is not Hermitian.')
    return (x+x.conj().T)/2


def spin_trace(matrix):
    x=hermitian(matrix);n=x.shape[0]
    if n%2:raise ValueError('Even spinor dimension required.')
    m=n//2
    return x[:m,:m]+x[m:,m:]


def psd_sqrt(matrix):
    x=hermitian(matrix);v,u=np.linalg.eigh(x)
    if v.min() < -1e-10:raise ValueError('Matrix is not positive semidefinite.')
    return (u*np.sqrt(np.maximum(v,0)))@u.conj().T


def shared_operator(gamma):
    gamma=hermitian(gamma);n=gamma.shape[0]
    if n%2:raise ValueError('Even spinor dimension required.')
    occ=np.linalg.eigvalsh(gamma)
    if occ.min() < -1e-10 or occ.max() > 1+1e-10:
        raise ValueError('Spinor occupations are outside [0,1].')
    # Three is the per-channel CAS(2,3) reference, never total system size.
    g=hermitian((PAIR_REFERENCE_ORBITALS/2)*spin_trace(gamma-gamma@gamma))
    values,u=np.linalg.eigh(g)
    if values.min() < -1e-10 or values.max() > .75+1e-10:
        raise ValueError('Nonidempotency operator is out of bounds.')
    values=np.maximum(values,0)
    eigen_chi=np.minimum(1.,(values/SCALE)**POWER)
    chi=(u*eigen_chi)@u.conj().T
    b=A*np.eye(n//2)+.10*chi
    return dict(G=g,chi=hermitian(chi),B=hermitian(b),G_spectrum=values,
                chi_spectrum=eigen_chi,B_spectrum=A+.10*eigen_chi)


def spectral_frechet(g,direction):
    """Derivative of f(G), without differentiating degenerate eigenvectors.

    The cap remains nondifferentiable exactly at SCALE. This function does not
    silently smooth it. Rank-changing square-root derivatives are separate.
    """
    g=hermitian(g);direction=hermitian(direction);values,u=np.linalg.eigh(g)
    if np.any(values<0) or np.any(values==SCALE):
        raise ValueError('Derivative requires nonnegative spectrum off the cap.')
    f=np.minimum(1.,(values/SCALE)**POWER);div=np.empty((len(values),len(values)))
    for i,x in enumerate(values):
        for j,y in enumerate(values):
            if x<SCALE and y<SCALE:
                div[i,j]=sum(x**(POWER-1-k)*y**k for k in range(POWER))/SCALE**POWER
            elif x>SCALE and y>SCALE:div[i,j]=0.
            else:div[i,j]=(f[i]-f[j])/(x-y)
    return hermitian(u@(div*(u.conj().T@direction@u))@u.conj().T)


def parent_energy_matrix(spatial_density,energy_per_particle_matrix):
    """C = sqrt(R) M[e_c/n] sqrt(R); Tr(C) equals the parent energy.

    An active-only block is sufficient for adaptive corrections when inactive
    orbitals are idempotent and virtual orbitals empty. The full parent scalar
    must still include all electrons. No division by orbital count is used.
    """
    r=psd_sqrt(spatial_density);m=hermitian(energy_per_particle_matrix)
    if r.shape!=m.shape:raise ValueError('Parent density and potential dimensions differ.')
    return hermitian(r@m@r)


def singlet_triplet_projectors(m):
    eye=np.eye(2*m);s=[np.kron(pauli,np.eye(m))/2 for pauli in
        [np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]]
    dot=sum(np.kron(x,x) for x in s)
    return hermitian(.25*np.eye((2*m)**2)-dot),hermitian(.75*np.eye((2*m)**2)+dot)


def cumulant(gamma,pair_density):
    g=hermitian(gamma);n=g.shape[0];pair=hermitian(pair_density)
    if pair.shape!=(n*n,n*n):raise ValueError('Pair-density dimensions differ.')
    disconnected=np.einsum('ik,jl->ijkl',g,g)-np.einsum('il,jk->ijkl',g,g)
    return hermitian(pair-disconnected.reshape(n*n,n*n))


def pair_energy_matrices(gamma,pair_density,pair_interaction):
    g=hermitian(gamma);k=g.shape[0];m=k//2
    v=hermitian(pair_interaction)
    if v.shape!=(k*k,k*k):raise ValueError('Interaction dimensions differ.')
    lam=cumulant(g,pair_density);ps,pt=singlet_triplet_projectors(m);result={}
    for name,p in [('S',ps),('T',pt)]:
        block=p@lam@p
        energy_density=(v@block+block@v)/4
        reduced=np.einsum('ijkj->ik',energy_density.reshape(k,k,k,k))
        result[name]=hermitian(spin_trace(reduced))
    result['total_energy']=float(np.trace(v@lam).real/2)
    # For a spin-scalar interaction the cross S/T blocks carry no energy.
    if not np.allclose(v@ps,ps@v,rtol=0,atol=1e-10):
        raise ValueError('The supplied interaction is not spin scalar.')
    np.testing.assert_allclose(np.trace(result['S']+result['T']).real,result['total_energy'],rtol=0,atol=1e-9)
    return result


def energy(gamma,pair_density,pair_interaction,classical,exchange_gamma,
           exchange_parent,correlation_parent,c_same,c_opposite):
    """Evaluate one functional of the ensemble RDMs, not average state energies.

    S/T are physical pair-spin projectors. PBE same/opposite inputs are an
    explicitly chosen parent convention (e.g. Stoll on translated densities).
    They must not be identified with exact spin-resolved AC correlation.
    """
    op=shared_operator(gamma);chi,b=op['chi'],op['B']
    cs,co=hermitian(c_same),hermitian(c_opposite)
    if chi.shape!=cs.shape or chi.shape!=co.shape:raise ValueError('Parent channel dimensions differ.')
    pair=pair_energy_matrices(gamma,pair_density,pair_interaction)
    # Triplet weight a; singlet weight 2B-a. Product-spin opposite diagonal
    # has B, with spin-flip terms retained rather than dropped.
    wave=A*np.trace(pair['T'])+np.trace((2*b-A*np.eye(len(b)))@pair['S'])
    subtraction=A*np.trace(chi@cs)+np.trace((b@chi)@co)
    value=classical+A*exchange_gamma+(1-A)*exchange_parent+correlation_parent+wave-subtraction
    if abs(np.imag(value))>1e-9:raise ValueError('Complex energy from Hermitian inputs.')
    return dict(energy_hartree=float(np.real(value)),wave_cumulant=float(np.real(wave)),
                parent_subtraction=float(np.real(subtraction)),operator=op,pair=pair)
