import numpy as np
import pytest

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_smith.bmatrix import SparseBRow
from matrix_smith.working_functions import (
    WORKING_FUNCTION_CATALOG, WorkingCoordinateFunction, cosine_bend,
    augment_shared_proton_coordinates, evaluate_working_functions, half_angle_flap,
    independent_zaff_analysis_definition, inverse_stretch,
    proton_transfer_coordinate, proton_transfer_coordinates, replace_working_gic_lines,
)
from matrix_smith.models import FrozenGIC, GICDefinition, GICPrimitive


FUNCTIONS = (
    inverse_stretch(1, 2), cosine_bend(1, 2, 3),
    cosine_bend(1, 2, 3, reference_radian=1.1),
    half_angle_flap(1, 2, 3, 4, reference_radian=1.1),
    *proton_transfer_coordinates(1, 2, 3),
)


def primitive_data(function, x):
    values, rows, seconds = {}, {}, {}
    for i, source in enumerate(function.sources):
        values[source] = 1.2 + .1*i + (1+.2*i)*x[0] + .3*x[1] + .1*x[0]**2 + .2*x[1]**2
        rows[source] = SparseBRow.from_dense(np.array([1+.2*i+.2*x[0], .3+.4*x[1]]))
        seconds[source] = np.diag([.2, .4])
    return values, rows, seconds


@pytest.mark.parametrize("function", FUNCTIONS)
def test_exact_chain_rule_against_finite_differences(function):
    x = np.array([.12, -.13])
    values, rows, seconds = primitive_data(function, x)
    result = function.evaluate(values, rows, seconds)
    h = 1e-4

    def value(z):
        v, b, _ = primitive_data(function, z)
        return function.evaluate(v, b).value

    numeric_b = np.zeros(2)
    numeric_bp = np.zeros((2, 2))
    for i in range(2):
        di = np.eye(2)[i]*h
        numeric_b[i] = (value(x+di)-value(x-di))/(2*h)
        for j in range(2):
            dj = np.eye(2)[j]*h
            numeric_bp[i, j] = (
                value(x+di+dj)-value(x+di-dj)-value(x-di+dj)+value(x-di-dj)
            )/(4*h*h)
    assert np.allclose(result.b_row.to_dense(), numeric_b, atol=1e-8)
    assert np.allclose(result.b_prime, numeric_bp, atol=1e-7)
    assert np.allclose(result.b_prime, result.b_prime.T)


@pytest.mark.parametrize("function", FUNCTIONS)
def test_gaussian_and_native_value_match_in_angstrom_units(function):
    values, rows, _ = primitive_data(function, np.array([.1, .2]))
    source_values = {(s.operator, s.atoms): v for s, v in values.items()}
    namespace = {
        "R": lambda *a: source_values[("R", a)]/BOHR_TO_ANGSTROM,
        "A": lambda *a: source_values[("A", a)],
        "D": lambda *a: source_values[("D", a)],
        "SIN": np.sin, "COS": np.cos, "ATAN2": np.arctan2,
    }
    exported = eval(function.gaussian_expression(), {"__builtins__": {}}, namespace)
    assert exported == pytest.approx(function.evaluate(values, rows).value, abs=1e-14)


def test_catalog_has_only_requested_families():
    assert set(WORKING_FUNCTION_CATALOG) == {
        "inverse_stretch", "cosine_bend", "half_angle_flap", "proton_transfer",
    }
    assert all("alpha" not in repr(function) for function in FUNCTIONS)


def test_reciprocal_is_one_over_r_without_hidden_scale():
    f = inverse_stretch(1, 2)
    s = f.sources[0]
    result = f.evaluate({s: 2.}, {s: SparseBRow.from_dense([1.])}, {s: np.zeros((1, 1))})
    assert result.value == .5
    assert result.b_row.to_dense()[0] == -.25
    assert result.b_prime[0, 0] == .25
    assert f.units == "angstrom^-1"


def test_cosine_centering_is_not_cosine_of_angle_difference():
    f = cosine_bend(1, 2, 3, reference_radian=1.2)
    s = f.sources[0]
    result = f.evaluate({s: 1.2}, {s: SparseBRow.from_dense([1.])})
    assert result.value == pytest.approx(0)
    assert result.b_row.to_dense()[0] == pytest.approx(-np.sin(1.2))


def test_first_order_working_functions_do_not_materialize_wilson_rows(monkeypatch):
    function = inverse_stretch(1, 2)
    source = function.sources[0]

    def forbidden_dense(_row):
        raise AssertionError("first-order working-function path densified a Wilson row")

    monkeypatch.setattr(SparseBRow, "to_dense", forbidden_dense)
    result = function.evaluate(
        {source: 1.4},
        {source: SparseBRow.from_dense([1.0, -1.0])},
    )
    assert result.value == pytest.approx(1.0 / 1.4)
    assert result.b_prime is None


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_distance(value):
    f = inverse_stretch(1, 2)
    s = f.sources[0]
    with pytest.raises(ValueError):
        f.evaluate({s: value}, {s: SparseBRow.from_dense([1.])})


@pytest.mark.parametrize("value", [0., np.pi, 1e-9, np.pi+1, -1])
def test_invalid_bend(value):
    f = cosine_bend(1, 2, 3)
    s = f.sources[0]
    with pytest.raises(ValueError):
        f.evaluate({s: value}, {s: SparseBRow.from_dense([1.])})


def test_proton_transfer_pair_preserves_two_dimensions():
    functions = proton_transfer_coordinates(1, 2, 3)
    a, b = functions[0].sources
    values = {a: 1.1, b: 1.6}
    rows = {a: SparseBRow.from_dense([1., 0.]), b: SparseBRow.from_dense([0., 1.])}
    result = evaluate_working_functions(functions, values, rows)
    assert [r.value for r in result] == pytest.approx([-.5, 2.7])
    assert np.linalg.matrix_rank(np.stack([r.b_row.to_dense() for r in result])) == 2
    reverse = proton_transfer_coordinate(3, 2, 1).evaluate(values, rows)
    assert reverse.value == pytest.approx(.5)
    with pytest.raises(ValueError, match="rank deficient"):
        evaluate_working_functions((functions[0], functions[0]), values, rows)


def test_shared_proton_augments_redundant_zaff_field_then_reduces_for_analysis():
    provenance = "ORACLE_SHARED_PROTON_LONE_PAIR_CENTERS"
    primitives = (
        GICPrimitive("R1", "DH", "MULTICENTER_DISTANCE", "R", (1, 2),
                     provenance=provenance, semantic_id="HB1"),
        GICPrimitive("R2", "HA", "MULTICENTER_DISTANCE", "R", (2, 3),
                     provenance=provenance, semantic_id="HB1"),
        GICPrimitive("A1", "DHA", "ANGLE", "A", (1, 2, 3)),
    )
    gics = tuple(
        FrozenGIC(f"Q{index}", primitive.name, primitive.family, "A", primitive.identifier,
                  primitive.gaussian_expression())
        for index, primitive in enumerate(primitives, start=1)
    )
    definition = GICDefinition(
        backend="PYTHON", point_group="C1", symmetrize=False,
        target_rank=3, rank=3, candidate_count=3,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                                        (1.8, 0.6, 0.0)),
        primitives=primitives, gics=gics,
    )

    field = augment_shared_proton_coordinates(definition)
    assert len(field.gics) == 4
    assert field.gics[:3] == gics
    assert field.gics[-1].family == "PROTON_TRANSFER"
    assert field.gics[-1].coefficients == (("R1", 1.0), ("R2", -1.0))
    assert field.rank == field.target_rank == 3

    analysis = independent_zaff_analysis_definition(field)
    assert len(analysis.gics) == analysis.rank == analysis.target_rank == 3
    assert any(gic.family == "PROTON_TRANSFER" for gic in analysis.gics)
    assert len(field.gics) == 4  # reduction does not mutate the force-field chart


def test_export_preserves_flags_and_rejects_missing_or_dependent_labels():
    f = inverse_stretch(1, 2)
    source = ["Stretch(Frozen) = R(1,2)", "Bend = A(1,2,3)"]
    result = replace_working_gic_lines(source, {"Stretch": f})
    assert len(result) == 2
    assert result[0].startswith("Stretch(Frozen) = 1/")
    assert result[1] == source[1]
    with pytest.raises(ValueError):
        replace_working_gic_lines(source, {"Missing": f})
    with pytest.raises(ValueError, match="dependency"):
        replace_working_gic_lines(["Stretch = R(1,2)", "Other = 2*Stretch"], {"Stretch": f})


def test_support_and_validation():
    f = inverse_stretch(1, 2)
    s = f.sources[0]
    result = f.evaluate({s: 1.}, {s: SparseBRow.from_dense([1., 0., -1., 0.])},
                        {s: np.zeros((4, 4))})
    assert np.all(result.b_prime[[1, 3], :] == 0)
    assert np.all(result.b_prime[:, [1, 3]] == 0)
    with pytest.raises(ValueError):
        f.evaluate({s: 1.}, {s: SparseBRow.from_dense([1.])}, {s: np.zeros((2, 2))})
    with pytest.raises(ValueError):
        inverse_stretch(1, 1)
    with pytest.raises(ValueError):
        half_angle_flap(1, 2, 3, 4, reference_radian=float("nan"))
    with pytest.raises(ValueError):
        WorkingCoordinateFunction("morse", (s,))
    with pytest.raises(ValueError):
        proton_transfer_coordinates(1, 1, 3)


def test_half_angle_is_continuous_across_original_dihedral_cut():
    f = half_angle_flap(1, 2, 3, 4, reference_radian=np.radians(-179.99))
    source = f.sources[0]
    rows = {source: SparseBRow.from_dense([1.])}
    values = []
    for angle in (np.radians(179.999), np.radians(-179.999)):
        result = f.evaluate({source: angle}, rows)
        exported = eval(f.gaussian_expression(), {"__builtins__": {}}, {
            "D": lambda *atoms: angle, "SIN": np.sin, "COS": np.cos, "ATAN2": np.arctan2,
        })
        assert exported == pytest.approx(result.value, abs=1e-14)
        assert result.b_row.to_dense()[0] > .999
        values.append(result.value)
    assert abs(values[1]-values[0]) < 4e-5


def test_half_angle_rejects_opposite_reference_branch():
    f = half_angle_flap(1, 2, 3, 4, reference_radian=.1)
    source = f.sources[0]
    with pytest.raises(ValueError):
        f.evaluate({source: .1+np.pi}, {source: SparseBRow.from_dense([1.])})
