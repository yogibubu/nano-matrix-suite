import numpy as np
import pytest
from matrix_cypher.solvent import hydrogen_bond_geometry_mask


def test_distinct_angle_vertices_and_distance_cutoffs():
    # H--O--N=40 degrees but O--H--N<135 degrees. A supplementary
    # conversion would incorrectly reject this valid donor-centered contact.
    oxygen = np.zeros(3)
    hydrogen = np.array([0.96, 0., 0.])
    nitrogen = 2.8 * np.array([np.cos(np.deg2rad(40)), np.sin(np.deg2rad(40)), 0.])
    assert hydrogen_bond_geometry_mask(
        oxygen, hydrogen, nitrogen,
        maximum_hydrogen_acceptor_distance_angstrom=2.6,
        maximum_donor_acceptor_distance_angstrom=3.3,
        maximum_donor_centered_angle_degree=50., strict_cutoffs=True,
    )
    assert not hydrogen_bond_geometry_mask(
        oxygen, hydrogen, nitrogen,
        maximum_hydrogen_acceptor_distance_angstrom=2.5,
        minimum_hydrogen_centered_angle_degree=135.,
    )
    assert not hydrogen_bond_geometry_mask(
        oxygen, hydrogen, [3.4, 0., 0.],
        maximum_hydrogen_acceptor_distance_angstrom=2.6,
        maximum_donor_acceptor_distance_angstrom=3.3,
        maximum_donor_centered_angle_degree=50.,
    )


def test_strict_boundary_and_invalid_geometry():
    arguments = dict(maximum_hydrogen_acceptor_distance_angstrom=2.)
    assert hydrogen_bond_geometry_mask([0.,0.,0.], [1.,0.,0.], [3.,0.,0.], **arguments)
    assert not hydrogen_bond_geometry_mask(
        [0.,0.,0.], [1.,0.,0.], [3.,0.,0.], strict_cutoffs=True, **arguments)
    with pytest.raises(ValueError):
        hydrogen_bond_geometry_mask([0.,0.,0.], [1.,0.,0.], [np.nan,0.,0.], **arguments)
