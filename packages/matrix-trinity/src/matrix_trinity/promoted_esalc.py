"""Prepare one explicit LAM row in a SMITH ESALC-I coordinate definition.

This changes only the basis within an existing complete SMITH out-of-plane
block. LINK remains responsible for all constrained optimization steps.
No primitive, Cartesian optimizer or new physical coordinate is invented.
"""
from dataclasses import replace
import numpy as np
from scipy.linalg import null_space
from matrix_smith import build_gic_b_matrix, evaluate_gic_values
from matrix_smith.models import FrozenGIC
from matrix_chem.soop_contract import frozen_soop_covector


def transport_frozen_esalc_definition(definition,source_angstrom,target_angstrom,masses_amu):
    """Express the same frozen SMITH covectors in ORACLE's rigid input pose.

    ORACLE canonicalizes every imported geometry. A frozen Cartesian SOOP
    covector must undergo that same proper rotation and translation; importing
    a displaced geometry does not authorize resetting its physical coordinate.
    """
    source=np.asarray(source_angstrom,float);target=np.asarray(target_angstrom,float)
    masses=np.asarray(masses_amu,float)
    if source.shape!=target.shape or source.shape!=(len(masses),3):
        raise ValueError('same atom order and rigidly equivalent geometries required')
    left_center=np.average(source,axis=0,weights=masses);right_center=np.average(target,axis=0,weights=masses)
    u,_,vh=np.linalg.svd(((source-left_center)*masses[:,None]).T@(target-right_center))
    rotation=u@np.diag([1.,1.,np.linalg.det(u@vh)])@vh
    translation=right_center-left_center@rotation
    error=float(np.max(abs(source@rotation+translation-target)))
    if error>1e-8:raise ValueError('ORACLE import changed the physical path geometry')
    primitives=[]
    for primitive in definition.primitives:
        if primitive.function in {'SOOP','SYCART'}:
            row,offset=frozen_soop_covector(primitive,len(masses))
            moved=row.reshape(-1,3)@rotation
            offset+=float(np.sum(moved*translation))
            refs=(f'OFFSET:{offset:.17g}',)+tuple(f'B:{i}:{x:.17g}' for i,x in enumerate(moved.ravel()) if x!=0)
            primitive=replace(primitive,refs=refs)
        primitives.append(primitive)
    reference=np.asarray(definition.reference_coordinates_angstrom)@rotation+translation
    result=replace(definition,primitives=tuple(primitives),reference_coordinates_angstrom=tuple(map(tuple,reference)))
    np.testing.assert_allclose(evaluate_gic_values(result,coordinates_angstrom=target),
        evaluate_gic_values(definition,coordinates_angstrom=source),atol=1e-8,rtol=0)
    return result,dict(rotation=rotation.tolist(),translation_angstrom=translation.tolist(),rigid_geometry_error_angstrom=error)


def promoted_out_of_plane_definition(definition, direction_mass_weighted, masses_amu):
    xyz=np.asarray(definition.reference_coordinates_angstrom,float)
    masses=np.repeat(np.asarray(masses_amu,float),3)
    direction=np.asarray(direction_mass_weighted,float).reshape(-1)
    if masses.shape!=direction.shape or masses.shape!=(xyz.size,) or np.any(masses<=0):
        raise ValueError('identified mass-weighted molecular direction and isotope masses required')
    primitives={p.identifier:p for p in definition.primitives}
    selected=[i for i,g in enumerate(definition.gics) if g.coefficients and
        all(primitives[p].function=='SOOP' for p,c in g.coefficients if c!=0)]
    if not selected:
        raise ValueError('SMITH must provide an explicit complete SOOP block for the promoted direction')
    b=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=xyz).rows)
    # A mode orthogonal to rotations at an excited-state structure need not
    # be orthogonal to rotations at S0. Pull its covector into the complete
    # mass-weighted SMITH tangent space before selecting the SOOP block.
    # This removes only external motion. Genuine in-plane content is retained
    # by the full projection and is rejected by the subsequent SOOP check.
    weighted=b/np.sqrt(masses)[None,:]
    projected=np.linalg.lstsq(weighted.T,direction,rcond=None)[0]@weighted
    external=float(np.linalg.norm(direction-projected)/np.linalg.norm(direction))
    norm=float(np.linalg.norm(projected))
    if not np.isfinite(norm) or norm<1e-12:
        raise ValueError('selected direction contains no internal molecular motion')
    projected/=norm
    c=np.linalg.lstsq(weighted[selected].T,projected,rcond=None)[0]
    row=c@b[selected]
    residual=float(np.linalg.norm(row/np.sqrt(masses)-projected))
    if residual>1e-4:
        raise ValueError('selected molecular direction is not in the SMITH out-of-plane block')
    row/=np.sqrt(np.sum(row*row/masses))
    c=np.linalg.lstsq(b[selected].T,row,rcond=None)[0]
    transform=np.vstack([c,null_space(c[None,:]).T])
    gics=list(definition.gics)
    for k,index in enumerate(selected):
        combined={}
        for weight,old in zip(transform[k],selected):
            for primitive,value in definition.gics[old].coefficients:
                combined[primitive]=combined.get(primitive,0.)+weight*value
        name='LAM001' if k==0 else f'LAMB{k:03d}'
        gics[index]=FrozenGIC(name,name,'OUT_OF_PLANE',definition.gics[index].irrep,
            next(iter(combined)),'NONE',tuple((p,float(c)) for p,c in combined.items() if c!=0))
    modified=replace(definition,gics=tuple(gics),
        semantic_diagnostics=(*definition.semantic_diagnostics,'TRINITY_PROMOTED_LAM_FROM_EXISTING_SMITH_SOOP_BLOCK'))
    realized=np.asarray(build_gic_b_matrix(modified,coordinates_angstrom=xyz).rows)
    if np.linalg.matrix_rank(realized)!=definition.rank:
        raise ValueError('promoted SMITH coordinate definition lost rank')
    values=np.asarray(evaluate_gic_values(modified,coordinates_angstrom=xyz))
    return modified,dict(promoted_label='LAM001',promoted_full_index=selected[0],
        transverse_labels=[g.name or g.identifier for g in modified.gics if g.identifier!='LAM001'],
        source_direction_out_of_plane_projection_residual=residual,
        source_external_motion_fraction=external,
        internal_direction_norm_before_normalization=norm,
        normalized_mass_weighted_direction=row/np.sqrt(masses),
        reference_promoted_value=float(values[selected[0]]),rank=definition.rank,
        owner='SMITH primitive/GIC evaluation; LINK optimizes the transverse ESALC-I subspace')
