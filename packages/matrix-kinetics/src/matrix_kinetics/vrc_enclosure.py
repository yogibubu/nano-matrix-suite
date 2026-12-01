"""Physical enclosure checks shared by all capture-surface trials."""
import numpy as np


def enclosed_capture_poses(binding, geometries, *, rigidity_tolerance_angstrom=2.e-5):
    """Map Cartesian basin structures to the frozen fragment body frames.

    SVD is used only for finite-geometry alignment, never differentiated.
    Linear-fragment axial gauges leave its atomic pivots and allowed axial
    surface shapes unchanged.
    """
    x=np.asarray(geometries,float)
    if (x.ndim!=3 or not len(x) or x.shape[1:]!=(sum(map(len,binding.fragment_atoms)),3)
            or not np.isfinite(x).all()):
        raise ValueError('finite complete enclosed basin geometries required')
    centers=[];rotations=[];errors=[]
    for group,fragment in zip(binding.fragment_atoms,binding.fragments,strict=True):
        masses=np.asarray(fragment.masses_amu);actual=x[:,np.array(group)-1]
        center=np.einsum('nac,a->nc',actual,masses)/masses.sum()
        moving=actual-center[:,None];body=np.asarray(fragment.coordinates_angstrom)
        covariance=np.einsum('ai,naj,a->nij',body,moving,masses)
        u,_,v=np.linalg.svd(covariance)
        sign=np.linalg.det(u@v);correction=np.broadcast_to(np.eye(3),(len(x),3,3)).copy()
        correction[:,2,2]=sign
        row_rotation=u@correction@v
        fitted=np.einsum('ai,nij->naj',body,row_rotation)
        errors.append(float(abs(fitted-moving).max()))
        centers.append(center);rotations.append(row_rotation)
    if max(errors)>rigidity_tolerance_angstrom:
        raise ValueError('enclosed geometries do not preserve the declared rigid fragments')
    displacement=np.einsum('ni,nji->nj',centers[1]-centers[0],rotations[0])
    relative=rotations[0]@rotations[1].transpose(0,2,1)
    return displacement,relative


def capture_surface_encloses(facets, poses):
    """Every declared basin must lie strictly inside the complete union."""
    from .vrc_tst import surface_signed_scores
    centers,rotations=poses
    return bool(np.all(np.min(surface_signed_scores(facets,centers,rotations),axis=1)<0))
