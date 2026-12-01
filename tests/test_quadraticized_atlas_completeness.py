from types import SimpleNamespace

import numpy as np


def test_quadraticized_unit_atlas_covers_every_oracle_primitive_function():
    from matrix_link.optimizer import (
        GDV_ANGULAR_COORDINATE_FUNCTIONS,
        GDV_LENGTH_COORDINATE_FUNCTIONS,
    )

    oracle_functions = {
        "R",
        "A",
        "L",
        "U",
        "SOOP",
        "IMPD",
        "D",
        "FACE_FLAP",
        "FACE_HINGE",
        "H",
        "CENTER_FACE_DIST",
        "FACE_DIRECTION_ANGLE",
        "CONTACT_CENTER_ANGLE",
        "CENTER_ATOM_DIST",
        "FCA_DIST",
        "FC_DIST",
        "FTRANS",
        "FLIN_TRANS",
        "FROT",
        "FAXIS",
    }
    covered = GDV_LENGTH_COORDINATE_FUNCTIONS | GDV_ANGULAR_COORDINATE_FUNCTIONS
    assert oracle_functions <= covered
    assert not (GDV_LENGTH_COORDINATE_FUNCTIONS & GDV_ANGULAR_COORDINATE_FUNCTIONS)


def test_derived_contact_support_inherits_each_oracle_primitive_unit():
    from matrix_link.optimizer import ANGSTROM_TO_BOHR, GeometryEvaluationService

    primitives = tuple(
        SimpleNamespace(identifier=identifier, family="CONTACT_SUPPORT", function=function)
        for identifier, function in (("P1", "R"), ("P2", "A"), ("P3", "D"))
    )
    gics = tuple(
        SimpleNamespace(
            identifier=f"G{index}",
            family="CONTACT_SUPPORT",
            coefficients=((primitive.identifier, 1.0),),
        )
        for index, primitive in enumerate(primitives, start=1)
    )
    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.coordinate_model = SimpleNamespace(
        kind="sonic", labels=tuple(gic.identifier for gic in gics), projected_unit_scales=None
    )
    service._sonic_definition = SimpleNamespace(primitives=primitives, gics=gics)
    service._sonic_active_families = tuple(gic.family for gic in gics)
    service._sonic_coordinate_indices = (0, 1, 2)

    assert service._gdv_internal_coordinate_functions() == ("R", "A", "D")
    np.testing.assert_allclose(
        service.gdv_internal_coordinate_scales(),
        np.asarray((ANGSTROM_TO_BOHR, 1.0, 1.0)),
    )


def test_backtransform_atlas_accepts_unregistered_derived_family():
    from matrix_link.optimizer import ANGSTROM_TO_BOHR, GeometryEvaluationService

    primitive = SimpleNamespace(identifier="P1", family="CONTACT_SUPPORT", function="R")
    gic = SimpleNamespace(
        identifier="G1", family="CONTACT_SUPPORT", coefficients=(("P1", 1.0),)
    )
    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.coordinate_model = SimpleNamespace(
        kind="sonic", labels=("G1",), projected_unit_scales=None
    )
    service._sonic_definition = SimpleNamespace(primitives=(primitive,), gics=(gic,))
    service._sonic_active_families = ("CONTACT_SUPPORT",)
    service._sonic_coordinate_indices = (0,)

    np.testing.assert_allclose(
        service.gdv_backtransform_coordinate_scales(1),
        np.asarray((ANGSTROM_TO_BOHR,)),
    )
