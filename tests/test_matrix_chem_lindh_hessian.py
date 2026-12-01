from __future__ import annotations

import numpy as np


def test_lindh_1995_reference_seed_is_finite_symmetric_and_unit_annotated():
    from matrix_chem import LINDH_XTB_PARITY_REFERENCE, lindh_1995_cartesian_hessian

    result = lindh_1995_cartesian_hessian(
        ("O", "H", "H"),
        np.asarray(
            [
                [0.000000, 0.000000, 0.000000],
                [0.957200, 0.000000, 0.000000],
                [-0.239987, 0.927297, 0.000000],
            ]
        ),
    )

    assert result.raw_hessian_hartree_per_bohr2.shape == (9, 9)
    assert np.all(np.isfinite(result.effective_hessian_hartree_per_bohr2))
    np.testing.assert_allclose(
        result.effective_hessian_hartree_per_bohr2,
        result.effective_hessian_hartree_per_bohr2.T,
        atol=1.0e-14,
    )
    assert len(result.nulled_mode_indices) == 6
    assert LINDH_XTB_PARITY_REFERENCE == "xtb-6.7.1-ddvopt-detrotra8"


def test_lindh_1995_reference_keeps_linear_rigid_body_count():
    from matrix_chem import lindh_1995_cartesian_hessian

    result = lindh_1995_cartesian_hessian(
        ("O", "C", "O"),
        np.asarray([[-1.16, 0.0, 0.0], [0.0, 0.0, 0.0], [1.16, 0.0, 0.0]]),
    )

    assert result.linear
    assert len(result.nulled_mode_indices) == 5


def test_lindh_valence_pair_exclusion_replaces_only_declared_valence_structure():
    from matrix_chem import lindh_1995_cartesian_hessian

    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.85, 0.0, 0.0]])
    ordinary = lindh_1995_cartesian_hessian(
        ("Fe", "C"),
        coordinates,
        s6=0.0,
        condition_anc=False,
    )
    center_based = lindh_1995_cartesian_hessian(
        ("Fe", "C"),
        coordinates,
        s6=0.0,
        condition_anc=False,
        excluded_valence_pairs=((1, 0), (0, 1)),
    )

    assert ordinary.raw_hessian_hartree_per_bohr2[0, 0] > 0.0
    np.testing.assert_allclose(
        center_based.raw_hessian_hartree_per_bohr2,
        np.zeros((6, 6)),
        atol=1.0e-15,
    )
    assert center_based.excluded_valence_pairs == ((0, 1),)


def test_lindh_valence_pair_exclusion_validates_zero_based_atom_indices():
    from matrix_chem import lindh_1995_cartesian_hessian

    with np.testing.assert_raises_regex(ValueError, "outside the geometry"):
        lindh_1995_cartesian_hessian(
            ("Fe", "C"),
            np.asarray([[0.0, 0.0, 0.0], [1.85, 0.0, 0.0]]),
            excluded_valence_pairs=((0, 2),),
        )


def test_lindh_closed_form_dihedral_row_matches_reference_definition():
    from matrix_chem.lindh_hessian import _analytic_dihedral_gradient
    from matrix_chem.primitive_coordinates import Primitive, grad_primitive

    coordinates = np.asarray(
        [
            [-0.7, 0.2, 0.4],
            [0.0, 0.0, 0.0],
            [1.2, 0.3, -0.1],
            [1.8, -0.5, 0.9],
        ]
    )
    reference = grad_primitive(
        Primitive("dihedral", (0, 1, 2, 3)),
        coordinates,
    )
    np.testing.assert_allclose(
        _analytic_dihedral_gradient(*coordinates),
        reference,
        atol=1.0e-14,
        rtol=1.0e-14,
    )
