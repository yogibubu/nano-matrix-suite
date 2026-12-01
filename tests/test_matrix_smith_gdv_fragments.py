from __future__ import annotations

import numpy as np

from matrix_smith.coordinate_registry import gaussian_primitive_lowering
from matrix_smith.gaussian_export import _gaussian_gic_block_lines
from matrix_smith.models import FrozenGIC, GICDefinition, GICPrimitive
from matrix_smith.numerics import _fragment_frame


AL13_NH3_COORDINATES = (
    (0.0, 0.0, 0.21312393),
    (0.0, 1.65122177, 2.54830415),
    (-2.86, 0.0, 0.21312393),
    (2.86, 0.0, 0.21312393),
    (0.0, -1.65122177, -2.12205629),
    (1.43, -0.82561088, 2.54830415),
    (-1.43, -2.47683265, 0.21312393),
    (1.43, 2.47683265, 0.21312393),
    (-1.43, 0.82561088, -2.12205629),
    (-1.43, -0.82561088, 2.54830415),
    (1.43, -2.47683265, 0.21312393),
    (-1.43, 2.47683265, 0.21312393),
    (1.43, 0.82561088, -2.12205629),
    (0.0, 0.0, -4.32205629),
    (0.0, 0.9, -4.70205629),
    (0.77942286, -0.45, -4.70205629),
    (-0.77942286, -0.45, -4.70205629),
)


def _al13_nh3_relative_orientation_definition() -> GICDefinition:
    substrate = tuple(range(1, 14))
    ammonia = (14, 15, 16, 17)
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{mode + 1:03d}",
            name=f"FRot{mode + 1:04d}",
            family="FRAG_ORIENTATION",
            function="FROT",
            atoms=ammonia,
            mode=mode,
            ref_atoms=substrate,
            refs=("F002", "F001"),
            frame_atoms=(15, 14),
            ref_frame_atoms=(3, 5),
        )
        for mode in range(3)
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"GIC{mode + 1:03d}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression="NONE",
            coefficients=((primitive.identifier, 1.0),),
        )
        for mode, primitive in enumerate(primitives)
    )
    return GICDefinition(
        backend="al13-nh3-gdv-regression.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=3,
        rank=3,
        candidate_count=3,
        reference_coordinates_angstrom=AL13_NH3_COORDINATES,
        primitives=primitives,
        gics=gics,
    )


def test_al13_nh3_gdv_fragment_export_uses_explicit_atom_lists() -> None:
    lines = _gaussian_gic_block_lines(_al13_nh3_relative_orientation_definition())

    assert "F001=Fragment(1,2,3,4,5,6,7,8,9,10,11,12,13)" in lines
    assert "F002=Fragment(14,15,16,17)" in lines
    assert not any("Fragment(1-13)" in line for line in lines)


def test_native_pseudobond_provenance_does_not_declare_gaussian_fragments() -> None:
    primitive = GICPrimitive(
        identifier="P001",
        name="R0001",
        family="FRAG_DISTANCE",
        function="R",
        atoms=(2, 5),
        refs=("PSEUDOBOND_CONTACT_SUPPORT", "F001", "F002"),
    )
    definition = GICDefinition(
        backend="pseudobond-provenance-regression.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 5,
        primitives=(primitive,),
        gics=(
            FrozenGIC(
                identifier="GIC001",
                name=primitive.name,
                family=primitive.family,
                irrep="A",
                primitive_id=primitive.identifier,
                gaussian_expression="NONE",
                coefficients=((primitive.identifier, 1.0),),
            ),
        ),
    )

    lines = _gaussian_gic_block_lines(definition)

    assert not any("Fragment(" in line for line in lines)
    assert any("R(2,5)" in line for line in lines)


def test_al13_nh3_gdv_frot_is_relative_to_the_frozen_pose() -> None:
    definition = _al13_nh3_relative_orientation_definition()
    coordinates = np.asarray(definition.reference_coordinates_angstrom, dtype=float)
    moving = _fragment_frame(coordinates, (14, 15, 16, 17), frame_atoms=(15, 14))
    reference = _fragment_frame(coordinates, tuple(range(1, 14)), frame_atoms=(3, 5))
    rotation = moving.T @ reference
    lines = _gaussian_gic_block_lines(definition)

    assert np.trace(rotation) < 0.0
    assert int(np.argmax(np.diag(rotation))) == 1
    reference_relative_rotation = rotation @ rotation.T
    np.testing.assert_allclose(reference_relative_rotation, np.eye(3), atol=1.0e-12)
    assert any(line.startswith("C11F002F001(Inactive)=") for line in lines)
    assert any(line.startswith("R11F002F001(Inactive)=") for line in lines)
    assert "KwF002F001(Inactive)=0.5*SQRT(R11F002F001+R22F002F001+R33F002F001+1)" in lines
    assert "ExF002F001(Inactive)=4*KxF002F001/(1+KwF002F001)" in lines
    assert "EyF002F001(Inactive)=4*KyF002F001/(1+KwF002F001)" in lines
    assert "EzF002F001(Inactive)=4*KzF002F001/(1+KwF002F001)" in lines
    assert gaussian_primitive_lowering("FROT") == (
        "REFERENCE_RELATIVE_QUATERNION_STEREOGRAPHIC_4K_OVER_1_PLUS_KW"
    )
    assert not any(line.startswith(("KnF002F001", "ThF002F001")) for line in lines)
    assert not any("ATAN2(" in line for line in lines)
    assert not any(line.startswith("KsF002F001") for line in lines)
    assert not any("ARCCOS(KwF002F001)" in line for line in lines)


def test_gaussian_frot_stereographic_lowering_matches_expmap_through_second_order() -> None:
    def exponential_map(rotation_vector: np.ndarray) -> np.ndarray:
        return rotation_vector.copy()

    def quaternion_stereographic_lowering(rotation_vector: np.ndarray) -> np.ndarray:
        angle = float(np.linalg.norm(rotation_vector))
        if angle == 0.0:
            return np.zeros(3)
        quaternion_vector = np.sin(0.5 * angle) * rotation_vector / angle
        quaternion_scalar = np.cos(0.5 * angle)
        return 4.0 * quaternion_vector / (1.0 + quaternion_scalar)

    def finite_difference_jacobian(function, step: float) -> np.ndarray:
        basis = np.eye(3) * step
        return np.column_stack(
            [(function(direction) - function(-direction)) / (2.0 * step) for direction in basis]
        )

    def finite_difference_hessian(function, component: int, step: float) -> np.ndarray:
        origin = np.zeros(3)
        basis = np.eye(3) * step
        hessian = np.empty((3, 3))
        for left in range(3):
            for right in range(3):
                if left == right:
                    hessian[left, right] = (
                        function(basis[left])[component]
                        - 2.0 * function(origin)[component]
                        + function(-basis[left])[component]
                    ) / step**2
                else:
                    hessian[left, right] = (
                        function(basis[left] + basis[right])[component]
                        - function(basis[left] - basis[right])[component]
                        - function(-basis[left] + basis[right])[component]
                        + function(-basis[left] - basis[right])[component]
                    ) / (4.0 * step**2)
        return hessian

    origin = np.zeros(3)
    np.testing.assert_array_equal(
        quaternion_stereographic_lowering(origin), exponential_map(origin)
    )
    step = 1.0e-4
    np.testing.assert_allclose(
        finite_difference_jacobian(quaternion_stereographic_lowering, step),
        finite_difference_jacobian(exponential_map, step),
        atol=1.0e-9,
        rtol=0.0,
    )
    for component in range(3):
        np.testing.assert_allclose(
            finite_difference_hessian(quaternion_stereographic_lowering, component, step),
            finite_difference_hessian(exponential_map, component, step),
            atol=1.0e-8,
            rtol=0.0,
        )
