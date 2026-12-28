import numpy as np
import pytest
from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_smith import write_gicforge_build_sections, build_gic_b_matrix
from matrix_trinity.promoted_esalc import promoted_out_of_plane_definition,transport_frozen_esalc_definition


def reference(tmp_path):
    xyz=tmp_path/'formaldehyde.xyz'
    xyz.write_text('4\nplanar reference\nC 0 0 0\nO 1.21 0 0\nH -.59 .94 0\nH -.59 -.94 0\n')
    xyzin=tmp_path/'formaldehyde.xyzin'
    preprocess_to_enriched_xyz(xyz,xyzin)
    write_validation_section(xyzin,require_fragments=False)
    definition=write_gicforge_build_sections(xyzin,symmetrize=True,symmetry_group='Cs',out_of_plane_model='soop')
    masses=np.array([12.,16.,1.,1.])
    b=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=definition.reference_coordinates_angstrom).rows)
    primitives={p.identifier:p for p in definition.primitives}
    selected=[i for i,g in enumerate(definition.gics) if g.coefficients and all(primitives[p].function=='SOOP' for p,c in g.coefficients if c)]
    direction=b[selected[0]]/np.sqrt(np.repeat(masses,3))
    return definition,masses,direction/np.linalg.norm(direction)


def test_excited_structure_rotation_is_removed_in_reference_mass_metric(tmp_path):
    definition,masses,direction=reference(tmp_path)
    xyz=np.asarray(definition.reference_coordinates_angstrom)
    xyz=xyz-np.average(xyz,axis=0,weights=masses)
    rotation=(np.cross(xyz,[1.,0.,0.])*np.sqrt(masses)[:,None]).ravel()
    rotation/=np.linalg.norm(rotation)
    mixed=direction+.03*rotation
    updated,audit=promoted_out_of_plane_definition(definition,mixed,masses)
    realized=np.asarray(audit['normalized_mass_weighted_direction'])
    np.testing.assert_allclose(realized,direction,atol=1e-12)
    assert audit['source_external_motion_fraction']>.02
    assert audit['source_direction_out_of_plane_projection_residual']<1e-12
    assert updated.rank==definition.rank


def test_genuine_in_plane_component_is_not_removed(tmp_path):
    definition,masses,direction=reference(tmp_path)
    b=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=definition.reference_coordinates_angstrom).rows)
    primitives={p.identifier:p for p in definition.primitives}
    index=next(i for i,g in enumerate(definition.gics) if all(primitives[p].function!='SOOP' for p,c in g.coefficients if c))
    inplane=b[index]/np.sqrt(np.repeat(masses,3));inplane/=np.linalg.norm(inplane)
    with pytest.raises(ValueError,match='not in the SMITH out-of-plane block'):
        promoted_out_of_plane_definition(definition,direction+.03*inplane,masses)


def test_promoted_covector_has_unit_mass_metric_and_preserves_full_rank(tmp_path):
    definition,masses,direction=reference(tmp_path)
    updated,audit=promoted_out_of_plane_definition(definition,direction,masses)
    b=np.asarray(build_gic_b_matrix(updated,coordinates_angstrom=updated.reference_coordinates_angstrom).rows)
    row=b[audit['promoted_full_index']]
    assert np.sum(row*row/np.repeat(masses,3))==pytest.approx(1.,abs=1e-12)
    assert np.linalg.matrix_rank(b)==len(b)
    assert len(audit['transverse_labels'])==len(b)-1


def test_frozen_soop_value_and_wilson_row_follow_oracle_input_pose(tmp_path):
    from scipy.spatial.transform import Rotation
    from matrix_smith import evaluate_gic_values
    definition,masses,direction=reference(tmp_path)
    definition,audit=promoted_out_of_plane_definition(definition,direction,masses)
    xyz=np.array(definition.reference_coordinates_angstrom)+.4*direction.reshape(-1,3)/np.sqrt(masses)[:,None]
    rotation=Rotation.from_rotvec([.13,-.08,.24]).as_matrix();translation=np.array([.2,-.4,.7])
    target=xyz@rotation+translation
    moved,pose=transport_frozen_esalc_definition(definition,xyz,target,masses)
    np.testing.assert_allclose(evaluate_gic_values(moved,coordinates_angstrom=target),evaluate_gic_values(definition,coordinates_angstrom=xyz),atol=1e-12)
    b0=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=xyz).rows)
    b1=np.asarray(build_gic_b_matrix(moved,coordinates_angstrom=target).rows)
    np.testing.assert_allclose(b1,(b0.reshape(-1,len(masses),3)@rotation).reshape(b0.shape),atol=1e-10)
    assert pose['rigid_geometry_error_angstrom']<1e-12
    target[0,0]+=.001
    with pytest.raises(ValueError,match='changed the physical path'):
        transport_frozen_esalc_definition(definition,xyz,target,masses)
