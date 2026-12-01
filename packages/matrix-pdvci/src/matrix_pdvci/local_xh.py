"""Production XH contraction from a certified analytic inverse-distance profile."""
from dataclasses import replace
from hashlib import sha256
import json
import numpy as np
from matrix_zaff.radial_from_jet import require_variational_xh_profile,PROTOCOL_ID
from .basis import contracted_dvr_mode

CM_PER_HARTREE=219474.6313705


def primitive_weyl_integrands(displacements, momentum, momentum_squared=None):
    """All symmetrically ordered q^a p^b through degree four, before pruning."""
    q=np.asarray(displacements,dtype=float)
    p=np.asarray(momentum)
    if p.shape!=(len(q),len(q)) or not np.allclose(p,p.T.conj(),atol=1e-10):
        raise ValueError('A Hermitian primitive momentum is required')
    pp=p@p if momentum_squared is None else np.asarray(momentum_squared)
    powers=[np.eye(len(q)),p,pp,(p@pp+pp@p)/2,pp@pp]
    out={}
    for b in range(5):
        matrix=powers[b]
        for a in range(5-b):
            out[f'weyl_q{a}_p{b}']=matrix
            matrix=(q[:,None]*matrix+matrix*q[None,:])/2
    return out


def contracted_xh_dvr_mode(profile, distance_grid, kinetic_cm, *, label,
        active_size, virtual_size, primitive_momentum, primitive_operators=None):
    """No arbitrary or quartic potential array is accepted on this XH path.

    Coordinates and momentum use the profile's explicit physical distance unit.
    Products q^n and mixed p/q operators are contracted before truncation.
    """
    radial=require_variational_xh_profile(profile)
    r=np.asarray(distance_grid,dtype=float)
    q=r-radial.equilibrium_distance
    operators=dict(primitive_operators or {})
    operators.update(primitive_weyl_integrands(q,primitive_momentum,operators.get('p_p')))
    mode=contracted_dvr_mode(q,kinetic_cm,radial.energy(r)*CM_PER_HARTREE,
        label=label,active_size=active_size,virtual_size=virtual_size,
        primitive_momentum=primitive_momentum,primitive_operators=operators,
        maximum_coordinate_power=4)
    return replace(mode,metadata={**mode.metadata,'coordinate_role':'XH',
        'coordinate_unit':radial.coordinate_unit,'radial_protocol_id':PROTOCOL_ID,
        'radial_profile':radial.to_dict(),
        'radial_profile_sha256':sha256(json.dumps(radial.to_dict(),sort_keys=True).encode()).hexdigest(),
        'operator_projection':'products_before_projection'})
