from types import SimpleNamespace
import numpy as np
import pytest
from matrix_kinetics.vrc_tst import PivotFacet
from matrix_kinetics.vrc_radial_closure import certify_inner_radius_saturation


def binding(distance):
    return SimpleNamespace(
        surfaces=((PivotFacet((0.,0.,0.),(0.,0.,0.),4.),
                   PivotFacet((distance,0.,0.),(0.,0.,0.),4.)),),
        provenance={'attachment_records':[
            dict(facet_index=0,symmetry_orbit_id='a'),
            dict(facet_index=1,symmetry_orbit_id='b')]},
        domain_scores_cartesian=lambda x:np.array([[3.,3.]]))


def test_buried_inner_spheres_prove_saturation_for_all_enclosing_unions():
    result=certify_inner_radius_saturation(binding(1.),[2.,4.],
                                         enclosed_coordinates=np.zeros((1,2,3)))
    assert result['inner_saturation_proved']
    assert result['enclosing_surface_count']==3
    assert result['checked_inner_facet_count']==2
    assert result['minimum_containment_clearance_angstrom']==1.


def test_exposed_inner_sphere_blocks_certificate_even_with_enclosure():
    result=certify_inner_radius_saturation(binding(3.),[2.,4.],
                                         enclosed_coordinates=np.zeros((1,2,3)))
    assert not result['inner_saturation_proved']
    assert result['minimum_containment_clearance_angstrom']==-1.


def test_shaped_surfaces_cannot_use_spherical_containment_proof():
    from dataclasses import replace
    b=binding(1.)
    b.surfaces=(tuple(replace(f,shape_a=np.eye(3)*.1) for f in b.surfaces[0]),)
    with pytest.raises(ValueError,match='spherical'):
        certify_inner_radius_saturation(b,[2.,4.],enclosed_coordinates=np.zeros((1,2,3)))
