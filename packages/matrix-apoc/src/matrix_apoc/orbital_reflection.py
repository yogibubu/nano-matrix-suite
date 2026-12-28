"""Reflection character of existing molecular orbitals, without an SCF solve.

The diagnostic evaluates the supplied orbitals on paired physical points. It
also applies to a nearly planar geometry: numerical parity defects remain
visible rather than imposing a molecular point group on the source density.
"""
import numpy as np


def orbital_reflection_character(molecule,coefficients,*,points_bohr,plane_origin_bohr,plane_normal):
    c=np.asarray(coefficients,float);q=np.asarray(points_bohr,float)
    center=np.asarray(plane_origin_bohr,float);normal=np.asarray(plane_normal,float)
    if (c.ndim!=2 or c.shape[0]!=molecule.nao_nr() or q.ndim!=2 or q.shape[1]!=3
            or center.shape!=(3,) or normal.shape!=(3,)
            or not all(np.isfinite(a).all() for a in (c,q,center,normal))
            or not np.isclose(normal@normal,1.,atol=1e-10,rtol=0)):
        raise ValueError('identified AO coefficients, finite probe points and normalized reflection plane required')
    reflected=q-2*((q-center)@normal)[:,None]*normal
    name='GTOval_cart' if molecule.cart else 'GTOval_sph'
    left=molecule.eval_gto(name,q)@c;right=molecule.eval_gto(name,reflected)@c
    norms=np.sum(left*left+right*right,axis=0)
    if np.any(norms<=1e-25):raise ValueError('probe points do not resolve every supplied orbital')
    even=np.sum((left+right)**2,axis=0)/(2*norms)
    odd=np.sum((left-right)**2,axis=0)/(2*norms)
    return dict(even_fraction=even,odd_fraction=odd,signed_reflection_character=even-odd,
        parity_defect=np.minimum(even,odd),source_geometry_modified=False,electronic_solve_performed=False)
