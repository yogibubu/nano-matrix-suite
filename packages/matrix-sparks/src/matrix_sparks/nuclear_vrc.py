"""Reuse a frozen VRC quantum surface for bound-source nuclear dissociation.

The optional kinetics dependency is imported only on requesting this bridge.
No surface, geometry, internal basis, fit or electronic information is rebuilt.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from scipy.constants import physical_constants
from .nuclear_continuum import coupled_nuclear_radial_model

@dataclass(frozen=True)
class VRCNuclearContinuum:
    model: object
    asymptotic_rotation: np.ndarray
    coordinate_id: str
    potential_id: str
    energy_zero_id: str
    basis_id: str


def nuclear_continuum_from_vrc(surface, source_at_radius, breakpoints, *,
        reduced_mass, angular_momenta, radial_origin, coordinate_unit,
        order=10, maximum_matrix_bytes=256*1024**2):
    """Use an existing fixed-basis VRCChannelSurface, including its kinetics.

    VRC energy matrices are cm^-1. Its coordinate and the source argument must
    be the physical separation in bohr, explicitly declared by the caller.
    The full transverse operator already includes the centrifugal terms. Those
    are removed from the matrix passed to the radial assembler, which adds
    them exactly once and uses the same terms for exterior matching.

    angular_momenta labels the eigenvectors of the declared right asymptotic
    matrix, in ascending energy order. This interface accepts real fixed bases
    and a constant radial mass. A covariant surface with derivative connections
    cannot be passed as a potential matrix through this restricted interface.
    Residual noncentrifugal tails must satisfy the radial matching check;
    values at the last grid point are never clipped to the declared limit.
    """
    from matrix_kinetics.vrc_quantum import VRCChannelSurface
    if (not isinstance(surface,VRCChannelSurface)
            or surface.kinetic_convention!='flat_measure_complete'
            or coordinate_unit!='bohr' or not callable(source_at_radius)
            or not np.isfinite(reduced_mass) or reduced_mass<=0
            or not np.isfinite(radial_origin) or radial_origin<0):
        raise ValueError('Existing fixed VRC surface, bohr coordinate, source and positive radial mass required')
    cm=physical_constants['hartree-inverse meter relationship'][0]/100
    def real(a):
        a=np.asarray(a)
        if (not np.all(np.isfinite(a)) or
                np.max(abs(a.imag),initial=0)>1e-12*max(1.,np.max(abs(a),initial=0))):
            raise ValueError('This radial bridge requires finite real operators')
        return a.real
    thresholds,u=eigh(real(surface.right_matrix_cm)/cm)
    ell=np.asarray(angular_momenta)
    if (ell.shape!=thresholds.shape or not np.all(np.isfinite(ell))
            or np.any(ell<0) or np.any(ell!=np.floor(ell))):
        raise ValueError('Explicit nonnegative integer asymptotic angular momenta required')
    def potential(x):
        r=x+radial_origin
        value=u.T@real(surface.evaluate(r))/cm@u
        i=np.arange(len(ell));value[:,i,i]-=ell*(ell+1)/(2*reduced_mass*r[:,None]**2)
        # The existing projection represents a Hermitian operator; remove
        # only roundoff from the two constant basis rotations.
        return .5*(value+value.swapaxes(1,2))
    def source(x):
        value=real(source_at_radius(x+radial_origin))
        if value.ndim!=3 or value.shape[:2]!=(len(x),len(ell)):
            raise ValueError('Source must use the original VRC channel rows')
        return np.einsum('ij,rjs->ris',u.T,value)
    model=coupled_nuclear_radial_model(breakpoints,potential,source,
        reduced_mass=reduced_mass,thresholds=thresholds,angular_momenta=ell,
        radial_origin=radial_origin,order=order,storage='sparse',
        maximum_matrix_bytes=maximum_matrix_bytes)
    u.setflags(write=False)
    return VRCNuclearContinuum(model,u,surface.coordinate_id,surface.potential_id,
        surface.energy_zero_id,surface.basis_id)
