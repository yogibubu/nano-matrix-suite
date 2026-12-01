from __future__ import annotations

import math
import re
import pytest

from matrix_gaussian import (
    GaussianInputError,
    GaussianWriteError,
    validate_gaussian_readallgic_input,
    write_gicforge_gaussian_input,
)
from matrix_gaussian.writers import (
    _evaluate_gaussian_gic_expression,
    _gaussian_base_label,
    _gaussian_compact_transport_labels,
    _gaussian_gic_lines_with_values,
    _gaussian_definition,
    _gaussian_factor_long_gic_lines,
    _gaussian_top_level_addends,
)


def test_gaussian_transport_labels_are_compact_and_dependencies_are_rewritten():
    lines = [
        "ACONTACT_013 = R(5,6)",
        "ApCONTACT_034(Frozen) = R(9,13)",
        "ATorsM001 = 0.5*ACONTACT_013-0.25*ApCONTACT_034",
    ]

    compact = _gaussian_compact_transport_labels(lines)

    assert compact == [
        "G0001 = R(5,6)",
        "G0002(Frozen) = R(9,13)",
        "ATorsM001 = 0.5*G0001-0.25*G0002",
    ]
    assert all(
        len(_gaussian_base_label(_gaussian_definition(line)[0])) <= 11
        for line in compact
    )


def test_gaussian_transport_labels_replace_irrep_primes_and_dependencies():
    lines = [
        "A'FCDi0016 = R(5,12)",
        "A''PBAn0004(Frozen) = L(4,5,8,11,-2)",
        "ApMix001 = 0.25*A'FCDi0016-0.75*A''PBAn0004",
    ]

    compact = _gaussian_compact_transport_labels(lines)

    assert compact == [
        "G0001 = R(5,12)",
        "G0002(Frozen) = L(4,5,8,11,-2)",
        "ApMix001 = 0.25*G0001-0.75*G0002",
    ]
    assert all(
        re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_]*",
            _gaussian_base_label(_gaussian_definition(line)[0]),
        )
        for line in compact
    )


def test_gaussian_long_gic_factorization_preserves_value_options_and_values():
    original = (
        "AgStr001(Value=9.25) = "
        "0.5*(R(1,2))+0.25*(R(2,3))-0.5*(R(3,4))"
        "+0.75*(R(4,5))-0.25*(R(1,5))+0.125*(R(2,5))"
    )
    factored = _gaussian_factor_long_gic_lines([original], max_addends=2)

    assert factored[-1].startswith("AgStr001(Value=9.25) = V")
    assert all("(Inactive)" in line for line in factored[:-1])
    assert all(
        len(_gaussian_top_level_addends(_gaussian_definition(line)[1])) <= 2
        for line in factored
    )

    coordinates = [
        (0.0, 0.0, 0.0),
        (1.1, 0.0, 0.0),
        (2.0, 0.8, 0.0),
        (2.8, 1.1, 0.7),
        (1.4, 1.9, 1.0),
    ]
    original_expression = _gaussian_definition(original)[1]
    expected = _evaluate_gaussian_gic_expression(
        original_expression,
        coordinates,
        {},
    )
    values: dict[str, float] = {}
    for line in factored:
        label, expression = _gaussian_definition(line)
        values[_gaussian_base_label(label)] = _evaluate_gaussian_gic_expression(
            expression,
            coordinates,
            values,
        )
    assert values["AgStr001"] == pytest.approx(expected, abs=1.0e-12)


def test_gaussian_long_gic_factorization_is_hierarchical_and_collision_safe():
    terms = "+".join(f"R({index},{index + 1})" for index in range(1, 11))
    lines = [
        "V0001(Inactive) = R(1,2)",
        f"HgBtFl001(Frozen) = {terms}",
    ]
    factored = _gaussian_factor_long_gic_lines(lines, max_addends=2)

    definitions = [_gaussian_definition(line) for line in factored]
    labels = [_gaussian_base_label(parsed[0]) for parsed in definitions]
    assert len(labels) == len(set(labels))
    assert labels[0] == "V0001"
    assert "V0002" in labels
    assert factored[-1].startswith("HgBtFl001(Frozen) = V")
    assert all(
        len(_gaussian_top_level_addends(parsed[1])) <= 2
        for parsed in definitions
    )


@pytest.mark.parametrize("last_sign", ("+", "-"))
def test_gaussian_long_gic_factorization_never_emits_single_reference_aliases(
    last_sign: str,
) -> None:
    terms = [f"R({index},{index + 1})" for index in range(1, 66)]
    expression = "+".join(terms[:-1]) + last_sign + terms[-1]
    original = f"AgStr001 = {expression}"

    factored = _gaussian_factor_long_gic_lines([original], max_addends=8)
    parsed = [_gaussian_definition(line) for line in factored]

    assert all(item is not None for item in parsed)
    assert not any(
        "(Inactive)" in label
        and re.fullmatch(r"[+-]?V[0-9]{4}", value)
        for label, value in parsed
    )
    assert all(len(_gaussian_top_level_addends(value)) <= 8 for _label, value in parsed)

    coordinates = [(float(index), 0.0, 0.0) for index in range(67)]
    expected = _evaluate_gaussian_gic_expression(expression, coordinates, {})
    values: dict[str, float] = {}
    for label, value in parsed:
        values[_gaussian_base_label(label)] = _evaluate_gaussian_gic_expression(
            value,
            coordinates,
            values,
        )
    assert values["AgStr001"] == pytest.approx(expected, abs=1.0e-12)


def test_gaussian_long_gic_factorization_can_be_disabled_and_validates_limit():
    lines = ["A1Str001 = R(1,2)+R(2,3)+R(3,4)"]

    assert _gaussian_factor_long_gic_lines(lines, max_addends=None) == lines
    with pytest.raises(GaussianWriteError, match="at least 2"):
        _gaussian_factor_long_gic_lines(lines, max_addends=1)
    with pytest.raises(GaussianWriteError, match="integer or None"):
        _gaussian_factor_long_gic_lines(lines, max_addends=True)


def test_gaussian_top_level_addends_do_not_split_nested_or_exponent_signs():
    expression = (
        "1.0D-04*(R(1,2))+SQRT((X(1)-X(2))**2+(Y(1)-Y(2))**2)"
        "-0.5*(D(1,2,3,4))"
    )

    assert _gaussian_top_level_addends(expression) == [
        "1.0D-04*(R(1,2))",
        "+SQRT((X(1)-X(2))**2+(Y(1)-Y(2))**2)",
        "-0.5*(D(1,2,3,4))",
    ]


def test_gaussian_out_of_plane_uses_native_atom_order_and_units() -> None:
    coordinates = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 1.0),
    ]

    direct = _evaluate_gaussian_gic_expression("U(1,2,3,4)", coordinates, {})
    composite = _evaluate_gaussian_gic_expression(
        "1.0*(U(1,2,3,4))",
        coordinates,
        {},
    )

    # Gaussian U(center, plane1, plane2, out) is -asin(out . normal).
    # A direct U Value is printed/read in degrees; U inside a generic GIC is
    # evaluated in radians before the primitive coefficients are combined.
    assert direct == pytest.approx(-45.0, abs=1.0e-12)
    assert composite == pytest.approx(-math.pi / 4.0, abs=1.0e-12)


def test_gaussian_linear_bends_defer_both_native_components_to_gaussian() -> None:
    coordinates = [
        (0.0, 0.0, -1.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ]
    lines = [
        "Lin1 = L(1,2,3,0,-1)",
        "Lin2 = L(1,2,3,0,-2)",
        "LinMix = 0.707106781187*(L(1,2,3,0,-1))+0.707106781187*(L(1,2,3,0,-2))",
    ]

    valued = _gaussian_gic_lines_with_values(lines, coordinates)

    # Gaussian's two L values are periodic angular coordinates (180 degrees
    # at this linear geometry), whereas SMITH's local components are zero.
    # Supplying the latter as Value= would change the initial geometry.
    assert valued == lines


def test_gaussian_writer_rejects_precomputed_direct_angle_in_radians() -> None:
    coordinates = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ]

    with pytest.raises(GaussianWriteError, match="inconsistent Value="):
        _gaussian_gic_lines_with_values(
            ["Bend001(Value=1.57079632679) = A(2,1,3)"],
            coordinates,
        )


def test_gaussian_writer_accepts_matching_precomputed_direct_angle_in_degrees() -> None:
    line = "Bend001(Value=90.0) = A(2,1,3)"

    assert _gaussian_gic_lines_with_values(
        [line],
        [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
        ],
    ) == [line]


def test_readallgic_execution_validator_rejects_radian_direct_angle(tmp_path) -> None:
    target = tmp_path / "bad.gjf"
    target.write_text(
        """#p hf/sto-3g opt=readallgic

bad

0 1
O 0.0 0.0 0.0
H 1.0 0.0 0.0
H 0.0 1.0 0.0

Bend001(Value=1.57079632679) = A(2,1,3)

""",
        encoding="utf-8",
    )

    with pytest.raises(GaussianInputError, match="inconsistent Value="):
        validate_gaussian_readallgic_input(target)


def test_readallgic_execution_validator_accepts_canonical_direct_angle(tmp_path) -> None:
    target = tmp_path / "good.gjf"
    target.write_text(
        """#p hf/sto-3g opt=readallgic

good

0 1
O 0.0 0.0 0.0
H 1.0 0.0 0.0
H 0.0 1.0 0.0

Bend001(Value=90.0) = A(2,1,3)

""",
        encoding="utf-8",
    )

    assert validate_gaussian_readallgic_input(target) == (
        "#p hf/sto-3g opt=readallgic",
    )


def test_readallgic_execution_validator_rejects_empty_fragment(tmp_path) -> None:
    target = tmp_path / "empty-fragment.gjf"
    target.write_text(
        """#p hf/sto-3g opt=readallgic

empty fragment

0 1
H 0.0 0.0 0.0
H 1.0 0.0 0.0

F001=Fragment()
Bond001(Value=1.0)=R(1,2)

""",
        encoding="utf-8",
    )

    with pytest.raises(GaussianInputError, match="empty Gaussian Fragment"):
        validate_gaussian_readallgic_input(target)


def test_readallgic_execution_validator_rejects_cartesian_reference_change(tmp_path) -> None:
    target = tmp_path / "changed.gjf"
    target.write_text(
        """#p hf/sto-3g opt=readallgic

changed

0 1
O 0.0 0.0 0.0
H 1.0 0.0 0.0
H 0.0 1.0 0.0

Bend001(Value=90.0) = A(2,1,3)

""",
        encoding="utf-8",
    )
    reference = tmp_path / "reference.xyzin"
    reference.write_text(
        "3\nreference\nO 0.0 0.0 0.0\nH 1.0 0.0 0.0\nH 0.0 1.01 0.0\n",
        encoding="utf-8",
    )

    with pytest.raises(GaussianInputError, match="changed the SMITH Cartesian reference"):
        validate_gaussian_readallgic_input(target, reference_xyzin=reference)


def test_gaussian_writer_preserves_constructed_local_linear_bend_reference() -> None:
    coordinates = [
        (1.48748492, 0.49111934, 0.0),
        (1.15178093, -0.62968520, 0.0),
        (-1.08503840, 0.04028814, 0.0),
        (0.82841478, -1.70929779, 0.0),
    ]
    lines = [
        "Lin1 = L(1,2,4,3,-1)",
        "Lin2 = L(1,2,4,3,-2)",
    ]

    valued = _gaussian_gic_lines_with_values(lines, coordinates)

    assert valued == [
        "Lin1 = L(1,2,4,3,-1)",
        "Lin2 = L(1,2,4,3,-2)",
    ]


def test_gaussian_writer_does_not_invent_local_linear_bend_reference() -> None:
    coordinates = [
        (1.45175087, 0.13152045, 0.0),
        (-0.45208950, -0.48117183, 0.0),
        (-1.28971749, 0.27730026, 0.0),
        (1.48160312, 1.16108798, 0.0),
        (0.34847509, -1.20608253, 0.0),
        (1.92775982, -0.22527049, 0.840842),
        (1.92775982, -0.22527049, -0.840842),
    ]
    lines = [
        "Lin1 = L(3,2,5,0,-1)",
        "Lin2 = L(3,2,5,0,-2)",
        "LinMix = 0.5*(L(3,2,5,0,-1))+0.5*(L(3,2,5,0,-2))",
    ]

    valued = _gaussian_gic_lines_with_values(lines, coordinates)

    assert valued == lines


def test_gaussian_globally_linear_molecule_keeps_plane_referenced_linear_bends() -> None:
    coordinates = [
        (0.0, 0.0, -2.0),
        (0.0, 0.0, -0.5),
        (0.0, 0.0, 0.5),
        (0.0, 0.0, 2.0),
    ]
    lines = [
        "Lin1 = L(1,2,3,0,-1)",
        "Lin2 = L(1,2,3,0,-2)",
    ]

    valued = _gaussian_gic_lines_with_values(lines, coordinates)

    assert valued == lines


@pytest.mark.parametrize(
    "options, message",
    (
        ({"total_symmetric_only": True}, "complete SMITH chart"),
        ({"freeze_non_total": True}, "activation state must come from the SMITH contract"),
    ),
)
def test_native_sonic_writer_rejects_scientific_coordinate_decisions(
    tmp_path,
    options,
    message,
) -> None:
    with pytest.raises(GaussianWriteError, match=message):
        write_gicforge_gaussian_input(
            tmp_path / "input.xyzin",
            tmp_path / "output.gjf",
            g16_compatibility=False,
            **options,
        )


def test_readallgic_writer_preserves_cartesian_precision(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from matrix_gaussian import read_gaussian_cartesian_input
    from matrix_gaussian import writers

    xyz = np.array([[1.81086466359123, .17093618134214, .12345678912345],
                    [1.15456953834219, -.17093618134214, -.01234567891234]])
    geometry = SimpleNamespace(atoms=("H", "H"), coordinates_angstrom=xyz,
                               charge=0, multiplicity=1, comment="precision")
    monkeypatch.setattr(writers, "_require_gic_section", lambda path: None)
    monkeypatch.setattr(writers, "read_enriched_xyz", lambda path: geometry)
    monkeypatch.setattr(writers, "_gaussian_gic_lines", lambda *a, **k: ["Bond001=R(1,2)"])
    target = tmp_path / "precise.gjf"
    write_gicforge_gaussian_input(tmp_path / "source.xyzin", target,
                                 route="#p hf/sto-3g opt=readallgic")
    np.testing.assert_allclose(read_gaussian_cartesian_input(target).coordinates_angstrom,
                               xyz, rtol=0, atol=2.e-16)
    assert validate_gaussian_readallgic_input(target)
