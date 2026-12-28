"""Independent 2D radial block-Green scattering with explicit channel leads.

Sine DVR in delta, centered finite differences in rho, inner Dirichlet wall.
Both arrangement channels meet the outer rho boundary; half-angle angular
Hamiltonians define left/right asymptotic leads at the declared finite rho.
No SCT/SCTST expressions enter the quantum propagation.
"""
import numpy as np
from scipy.linalg import eigh, inv


def sine_kinetic(points, length):
    j = np.arange(1, points+1)
    transform = np.sqrt(2/(points+1))*np.sin(np.pi*np.outer(j, j)/(points+1))
    return (transform*(j*np.pi/length)**2)@transform.T


def boundary_self_energy(energy, angular, hopping):
    """Retarded semi-infinite discrete lead, including closed channels."""
    eigenvalues, modes = eigh(angular, check_finite=False)
    z = energy-eigenvalues-2*hopping
    root = np.sqrt(z*z-4*hopping*hopping+0j)
    sigma = (z-root)/2
    # Closed lead root must decay; open lead has Im Sigma < 0.
    sigma = np.where(abs(sigma)>hopping*(1+1e-12), (z+root)/2, sigma)
    return (modes*sigma)@modes.T, eigenvalues


def scattering(energy, diagonal_blocks, hopping, lead_left, lead_right, eta=1e-9):
    """CRP and flux conservation; energy and all operators have the same units."""
    size = diagonal_blocks.shape[1]
    identity = np.eye(size)
    z = energy+1j*eta
    sigma_internal = np.zeros((size, size), complex)
    for h in diagonal_blocks[:-1]:
        g = inv(z*identity-h-sigma_internal, check_finite=False)
        sigma_internal = hopping*hopping*g
    half = size//2
    s_left, levels_left = boundary_self_energy(energy, lead_left, hopping)
    s_right, levels_right = boundary_self_energy(energy, lead_right, hopping)
    lead = np.zeros((size, size), complex)
    lead[:half, :half] = s_left; lead[half:, half:] = s_right
    gamma = -2*lead.imag
    eig_gamma, U = eigh(gamma, check_finite=False)
    sqrt_gamma = (U*np.sqrt(np.maximum(eig_gamma, 0)))@U.T
    green = inv(z*identity-diagonal_blocks[-1]-sigma_internal-lead, check_finite=False)
    S = identity-1j*sqrt_gamma@green@sqrt_gamma
    crp = np.linalg.norm(S[half:, :half])**2
    _, incoming_modes = eigh(lead_left, check_finite=False)
    ground_probability = np.linalg.norm(S[half:, :half]@incoming_modes[:, 0])**2
    unitarity = np.linalg.norm(S.conj().T@S-identity, ord=2)
    return dict(cumulative_probability=float(crp), ground_initial_probability=float(ground_probability),
        unitarity_error=float(unitarity),
        open_reactant_channels=int(np.count_nonzero((energy>levels_left)&(energy<levels_left+4*hopping))),
        open_product_channels=int(np.count_nonzero((energy>levels_right)&(energy<levels_right+4*hopping))))


def surface_grid(potential, mass_amu, delta_max, kinetic_scale_cm,
                 radial_points=301, angular_points=80, rho_min=7.4, rho_max=15.,
                 radial_scalar_coefficient=3/8):
    """BCRLM J=0 uses +3*K/(8*mu*rho**2), thesis eq. 2.42.

    A planar 2D polar half-density operator would use -1/8 instead. These
    are different Hamiltonians and this choice is never hidden in the PES.
    """
    if angular_points%2:
        raise ValueError('even angular point count required for arrangement leads')
    r = np.linspace(rho_min, rho_max, radial_points)
    d = delta_max*np.arange(1, angular_points+1)/(angular_points+1)
    step = r[1]-r[0]
    hopping = kinetic_scale_cm/(2*mass_amu*step*step)
    angular_kinetic = kinetic_scale_cm/(2*mass_amu)*sine_kinetic(angular_points, delta_max)
    eye = np.eye(angular_points)
    v = potential(r[:, None], d[None, :])
    angular = angular_kinetic[None, :, :]/r[:, None, None]**2
    blocks = angular+eye[None, :, :]*(v[:, None, :]+2*hopping
        +radial_scalar_coefficient*kinetic_scale_cm/(mass_amu*r[:, None, None]**2))
    half = angular_points//2
    outer = blocks[-1]-2*hopping*eye
    left, right = outer[:half, :half], outer[half:, half:]
    threshold = float(eigh(left, subset_by_index=[0, 0], check_finite=False)[0][0])
    return blocks, hopping, left, right, threshold
