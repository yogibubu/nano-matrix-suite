import math

import numpy as np
import pytest


def test_density_control_rejects_fractional_iteration_counts():
    from matrix_architect import IceShellSpecification

    with pytest.raises(ValueError, match="at least one iteration"):
        IceShellSpecification(density_compensation_max_iterations=1.5)


def test_solvated_ellipsoid_uses_fixed_principal_solute_and_spherical_parent():
    from matrix_architect import build_solvated_ellipsoid

    solute = np.asarray(((-2.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.8, 0.0)))
    water = np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.24, 0.927, 0.0)))
    assembly = build_solvated_ellipsoid(
        ("C", "O", "H"),
        solute,
        ("O", "H", "H"),
        water,
        solvent_count=4,
        shell_count=1,
        end_clearance_angstrom=1.0,
        seed=73,
    )

    np.testing.assert_allclose(
        np.mean(assembly.solute_coordinates_angstrom, axis=0),
        0.0,
        atol=1.0e-15,
    )
    assert assembly.parent_sphere_radius_angstrom == pytest.approx(
        np.max(assembly.semiaxes_angstrom)
    )
    assert assembly.retained_solvent_count == 4
    assert assembly.solvent_vdw_diameter_angstrom > 0.0
    assert np.max(
        np.linalg.norm(
            assembly.solvent_coordinates_angstrom / assembly.semiaxes_angstrom,
            axis=2,
        )
    ) < 0.999
    assert len(assembly.sha256) == 64


def test_ice_shell_is_reproducible_and_geometrically_valid():
    from matrix_chem.geometry_alignment import rotation_matrix_from_vector

    from matrix_architect import (
        IceShellSpecification,
        build_tip3p_fb_ice_ellipsoid,
        build_tip3p_fb_ice_shell,
        tip3p_fb_parameters,
    )

    elements = ("C", "O", "H")
    coordinates = np.asarray(
        (
            (-1.3, 0.0, 0.0),
            (1.2, 0.0, 0.0),
            (-1.8, 0.9, 0.0),
        )
    )
    specification = IceShellSpecification(
        padding_angstrom=7.0,
        loop_flips_per_water=0.25,
        seed=725001,
    )
    first = build_tip3p_fb_ice_shell(
        elements,
        coordinates,
        specification=specification,
    )
    second = build_tip3p_fb_ice_shell(
        elements,
        coordinates,
        specification=specification,
    )
    assert first.shape in {
        "SPHERE",
        "OBLATE_SPHEROID",
        "PROLATE_SPHEROID",
        "TRIAXIAL_ELLIPSOID",
    }
    assert len(first.water_coordinates_angstrom) >= 5
    assert first.schema == "matrix.zaff.solvent_shell.v2"
    assert abs(len(first.water_coordinates_angstrom) - first.target_molecule_count) <= max(
        1,
        math.ceil(
            specification.density_tolerance_fraction * first.target_molecule_count
        ),
    )
    assert first.density_compensation_iterations >= 1
    assert first.target_molecule_count > 0
    np.testing.assert_allclose(
        first.nominal_number_density_angstrom3,
        len(first.water_coordinates_angstrom) / first.fill_volume_angstrom3,
    )
    assert first.fill_volume_angstrom3 == first.ellipsoid_volume_angstrom3
    np.testing.assert_array_equal(
        first.water_coordinates_angstrom,
        second.water_coordinates_angstrom,
    )
    np.testing.assert_array_equal(
        first.water_poses_angstrom_radian,
        second.water_poses_angstrom_radian,
    )
    homothetic_radius = np.linalg.norm(
        first.water_coordinates_angstrom / first.semiaxes_angstrom,
        axis=2,
    )
    assert np.max(homothetic_radius) < specification.boundary_scale
    water = tip3p_fb_parameters()
    oh = np.linalg.norm(
        first.water_coordinates_angstrom[:, 1:, :]
        - first.water_coordinates_angstrom[:, :1, :],
        axis=2,
    )
    np.testing.assert_allclose(oh, water.oh_distance_angstrom, atol=1.0e-12)
    first_vector = (
        first.water_coordinates_angstrom[:, 1, :]
        - first.water_coordinates_angstrom[:, 0, :]
    )
    second_vector = (
        first.water_coordinates_angstrom[:, 2, :]
        - first.water_coordinates_angstrom[:, 0, :]
    )
    cosine = np.einsum("ij,ij->i", first_vector, second_vector) / (
        np.linalg.norm(first_vector, axis=1)
        * np.linalg.norm(second_vector, axis=1)
    )
    np.testing.assert_allclose(
        np.degrees(np.arccos(cosine)),
        water.hoh_angle_degree,
        atol=1.0e-10,
    )
    reference = water.reference_geometry_bohr() / 1.8897261254578281
    reconstructed = np.asarray(
        [
            pose[:3]
            + reference @ rotation_matrix_from_vector(pose[3:]).T
            for pose in first.water_poses_angstrom_radian
        ]
    )
    np.testing.assert_allclose(
        reconstructed,
        first.water_coordinates_angstrom,
        atol=1.0e-12,
    )
    pure = build_tip3p_fb_ice_ellipsoid(
        (8.0, 7.5, 7.0),
        specification=IceShellSpecification(
            loop_flips_per_water=0.25,
            seed=725002,
        ),
    )
    assert pure.solute_elements == ()
    assert pure.solute_coordinates_angstrom.shape == (0, 3)
    np.testing.assert_allclose(pure.semiaxes_angstrom, (8.0, 7.5, 7.0))
    assert np.max(
        np.linalg.norm(
            pure.water_coordinates_angstrom / pure.semiaxes_angstrom,
            axis=2,
        )
    ) < 0.999


def test_low_polarity_solvent_lattice_catalog_is_seeded_and_clipped():
    from matrix_architect import (
        available_molecular_solvent_lattices,
        build_molecular_solvent_shell,
        molecular_solvent_lattice_centers,
    )

    templates = {
        template.name: template for template in available_molecular_solvent_lattices()
    }
    assert {
        "benzene-pbca",
        "carbon-tetrachloride-fcc-plastic",
        "cyclohexane-fcc-plastic",
    } <= templates.keys()
    assert all(template.provenance_doi for template in templates.values())
    axes = np.asarray((10.0, 9.0, 8.0))
    first_centers, first_rotations = molecular_solvent_lattice_centers(
        "cyclohexane-fcc-plastic",
        axes,
        number_density_angstrom3=0.0065,
        seed=871,
    )
    second_centers, second_rotations = molecular_solvent_lattice_centers(
        "cyclohexane-fcc-plastic",
        axes,
        number_density_angstrom3=0.0065,
        seed=871,
    )
    assert len(first_centers) > 5
    np.testing.assert_array_equal(first_centers, second_centers)
    np.testing.assert_array_equal(first_rotations, second_rotations)
    assert np.max(np.linalg.norm(first_centers / axes, axis=1)) < 0.999
    np.testing.assert_allclose(
        first_rotations @ np.transpose(first_rotations, (0, 2, 1)),
        np.broadcast_to(np.eye(3), (len(first_rotations), 3, 3)),
        atol=1.0e-12,
    )

    tetrahedral = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
        )
    )
    tetrahedral[1:] *= 1.77 / np.sqrt(3.0)
    shell = build_molecular_solvent_shell(
        ("C",),
        np.zeros((1, 3)),
        ("C", "Cl", "Cl", "Cl", "Cl"),
        tetrahedral,
        template_name="carbon-tetrachloride-fcc-plastic",
        number_density_angstrom3=0.0062,
        padding_angstrom=11.0,
        seed=872,
    )
    assert len(shell.solvent_coordinates_angstrom) > 5
    assert abs(
        len(shell.solvent_coordinates_angstrom) - shell.target_molecule_count
    ) <= max(1, math.ceil(0.01 * shell.target_molecule_count))
    assert shell.density_compensation_iterations >= 1
    assert shell.fill_volume_angstrom3 < shell.ellipsoid_volume_angstrom3
    np.testing.assert_allclose(
        shell.nominal_number_density_angstrom3,
        len(shell.solvent_coordinates_angstrom) / shell.fill_volume_angstrom3,
    )
    assert (
        np.max(
            np.linalg.norm(
                shell.solvent_coordinates_angstrom / shell.semiaxes_angstrom,
                axis=2,
            )
        )
        < 0.999
    )
