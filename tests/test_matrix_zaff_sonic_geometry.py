from dataclasses import dataclass, replace

import numpy as np
import pytest
from scipy import sparse

from matrix_smith.models import GICDefinition, GICPrimitive
from matrix_zaff.sonic_variables import NaturalSonicVariable, SonicVariableMap
from matrix_zaff.sonic_embedding import SparseSonicEmbedding
from matrix_zaff.sonic_geometry import SonicGeometryMap, SonicGeometryError
from matrix_zaff.sonic_bonded import DirectSonicBondedRuntime, LocalSonicTerm
from matrix_zaff.sonic_nonbonded import SonicNonbondedRuntime
from matrix_link.zaff_sonic import ZaffSonicObjective


@dataclass
class Harmonic:
    reference: float

    def evaluate(self, values, direction):
        delta = values - self.reference
        return .1 * float(delta @ delta), .2 * delta, None if direction is None else .2 * direction


def _case(*, redundant=False, active=None, **policy):
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [.3, 1.1, 0.]])
    primitives = [GICPrimitive("r1", "r1", "STRETCH", "R", (1, 2)),
                  GICPrimitive("r2", "r2", "STRETCH", "R", (1, 3)),
                  GICPrimitive("a", "a", "BEND", "A", (2, 1, 3))]
    q0 = [1., np.linalg.norm(xyz[2]), np.arccos(.3 / np.linalg.norm(xyz[2]))]
    kinds = ["inverse_distance", "inverse_distance", "cosine_angle"]
    if redundant:
        primitives.append(GICPrimitive("r3", "r3", "STRETCH", "R", (2, 3)))
        q0.append(np.linalg.norm(xyz[2] - xyz[1]))
        kinds.append("inverse_distance")
    variables = SonicVariableMap([NaturalSonicVariable(kind, ref)
                                 for kind, ref in zip(kinds, q0)])
    definition = GICDefinition(
        backend="native-test", point_group="C1", symmetrize=False, target_rank=3,
        rank=3, candidate_count=len(primitives), reference_coordinates_angstrom=tuple(map(tuple, xyz)),
        primitives=tuple(primitives), gics=())
    matrix = np.array([[1., 1., 0.], [1., -1., 0.], [0., 0., 1.]])
    if redundant:
        matrix = np.column_stack((matrix, np.zeros(3)))
    embedding = SparseSonicEmbedding(
        sparse.csr_matrix(matrix), local_labels=[p.identifier for p in primitives],
        labels=("s1", "s2", "s3"), reference_natural=np.zeros(len(primitives)), active_labels=active)
    geometry = SonicGeometryMap(definition, variables, embedding, **policy)
    bonded = DirectSonicBondedRuntime(
        variables, [LocalSonicTerm((i,), Harmonic(ref * .92)) for i, ref in enumerate(q0)])
    nonbonded = SonicNonbondedRuntime(
        np.full(3, .0001), np.full(3, .3), charges=[-.2, .1, .1], widths_bohr=[.4, .3, .3],
        cutoff_angstrom=10., backend="direct_reference")
    return geometry, ZaffSonicObjective(geometry, bonded, nonbonded)


@pytest.mark.parametrize("redundant", [False, True])
def test_real_geometry_inverse_adjoint_and_nonstationary_curvature(redundant):
    geometry, _ = _case(redundant=redundant)
    z, v, step = np.array([.02, -.03, .04]), np.array([.2, -.1, .15]), 1e-5
    state = geometry.realize(z)
    np.testing.assert_allclose(geometry.embedding.analysis @ state.natural_values, z, atol=3e-11)
    np.testing.assert_allclose(geometry.gauge @ (state.coordinates_bohr - geometry.reference).ravel(),
                              0., atol=3e-11)
    plus, minus = geometry.realize(z + step * v), geometry.realize(z - step * v)
    tangent = state.push(v)
    np.testing.assert_allclose(tangent, (plus.coordinates_bohr - minus.coordinates_bohr).ravel()
                              / (2 * step), atol=2e-8)
    gx = np.linspace(-.3, .4, 9)
    assert gx @ tangent == pytest.approx(state.pull(gx) @ v, abs=1e-12)
    # E(x)=constant Cartesian covector dot x has Hx=0 but nonzero Hz.
    product = state.pull_hessian_vector(gx, np.zeros(9), v)
    assert np.linalg.norm(product) > 1e-3
    np.testing.assert_allclose(product, (plus.pull(gx) - minus.pull(gx)) / (2 * step), atol=2e-8)
    if redundant:
        assert abs(state.natural_values[-1]) > 1e-3
        assert geometry.embedding.expand(z)[-1] == 0.  # Algebraic lift is NOT the geometry.


@pytest.mark.parametrize("redundant", [False, True])
@pytest.mark.parametrize("active", [None, ("s1", "s3")])
def test_complete_link_energy_gradient_hvp_and_frozen_sonic_rows(redundant, active):
    geometry, objective = _case(redundant=redundant, active=active)
    n = len(geometry.active)
    z, v, step = np.linspace(-.025, .04, n), np.linspace(.15, -.1, n), 1e-5
    value = objective.evaluate(z, direction=v)
    plus, minus = objective.evaluate(z + step * v), objective.evaluate(z - step * v)
    assert value.gradient_sonic @ v == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2 * step), abs=2e-9)
    np.testing.assert_allclose(value.hessian_vector_sonic,
                              (plus.gradient_sonic - minus.gradient_sonic) / (2 * step), atol=2e-8)
    assert value.execution["inverse_map_curvature"]
    assert value.execution["bonded_pullback"] == (
        "GEOMETRICALLY_COMPATIBLE_SPARSE" if redundant else "DIRECT_SONIC")
    state = geometry.realize(z)
    actual = geometry.embedding.analysis @ state.natural_values
    target = np.zeros(3)
    target[geometry.active] = z
    np.testing.assert_allclose(actual, target, atol=3e-11)
    energy, gradient = objective.energy_gradient(z)
    assert energy == value.energy_hartree
    np.testing.assert_array_equal(gradient, value.gradient_sonic)


def test_no_global_dense_fallback_and_exact_point_cache(monkeypatch):
    import matrix_smith.evaluation as smith

    def forbidden(*args, **kwargs):
        raise AssertionError("global dense B used")

    monkeypatch.setattr(smith, "build_primitive_b_matrix", forbidden)
    geometry, objective = _case(redundant=True)
    objective.evaluate(np.zeros(3))
    monkeypatch.setattr(geometry, "realize", forbidden)
    objective.hessian_vector_product(np.zeros(3), np.ones(3))


def test_fail_closed_on_bad_chart_reference_policy_and_unconverged_inverse():
    geometry, _ = _case()
    args = geometry.variables, geometry.embedding
    with pytest.raises(ValueError, match="dense B"):
        SonicGeometryMap(replace(geometry.definition, backend="matrix-smith-gicforge.v1"), *args)
    with pytest.raises(ValueError, match="solver policy"):
        _case(maximum_linear_iterations=0)
    geometry, _ = _case(maximum_iterations=1)
    with pytest.raises(SonicGeometryError, match="did not converge"):
        geometry.realize([.1, -.1, .1])
    with pytest.raises(ValueError, match="vector"):
        geometry.realize([np.nan, 0., 0.])
    geometry.maximum_linear_iterations = 1
    with pytest.raises(SonicGeometryError, match="linear solve"):
        geometry.realize([.1, -.1, .1])


def test_geometrically_dependent_rows_rejected_despite_independent_coefficients():
    geometry, _ = _case(redundant=True)
    # Algebraically independent r1,r2,2*r1 is geometrically rank deficient.
    primitives = list(geometry.definition.primitives)
    primitives[-1] = replace(primitives[-1], atoms=(1, 2))
    definition = replace(geometry.definition, primitives=tuple(primitives))
    variables = SonicVariableMap([*geometry.variables.variables[:3],
                                  NaturalSonicVariable("inverse_distance", 1.)])
    embedding = SparseSonicEmbedding(
        sparse.csr_matrix([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 1.]]),
        local_labels=geometry.embedding.local_labels, labels=("s1", "s2", "s3"),
        reference_natural=np.zeros(4))
    with pytest.raises(SonicGeometryError, match="condition"):
        SonicGeometryMap(definition, variables, embedding)


def test_closed_ring_flap_and_switches_through_complete_inverse_map():
    from matrix_smith.evaluation import evaluate_primitive_values
    from matrix_zaff.flap_ring import ZaffDissociativeFlapRingPotential
    from matrix_zaff.bonded import BondOrderRadialFactor
    from matrix_zaff.sonic_bonded import FlapSonicKernel

    xyz = ((0., 0., 0.), (1.4, 0., 0.), (1.3, 1.3, .25), (0., 1.4, -.2))
    specs = [("R", (1, 2)), ("R", (2, 3)), ("R", (3, 4)),
             ("A", (1, 2, 3)), ("A", (2, 3, 4)), ("D", (1, 2, 3, 4)),
             ("R", (4, 1)), ("H", (1, 2, 3, 4))]
    primitives = tuple(GICPrimitive(str(i), str(i), "LOCAL", function, atoms)
                       for i, (function, atoms) in enumerate(specs))
    definition = GICDefinition(
        backend="native-test", point_group="C1", symmetrize=False, target_rank=6, rank=6,
        candidate_count=8, reference_coordinates_angstrom=xyz, primitives=primitives, gics=())
    qdict = evaluate_primitive_values(definition)
    q = np.array([qdict[p.identifier] for p in primitives])
    kinds = {"R": "inverse_distance", "A": "cosine_angle", "D": "periodic", "H": "linear"}
    variables = SonicVariableMap([NaturalSonicVariable(kinds[p.function], ref)
                                 for p, ref in zip(primitives, q)])
    embedding = SparseSonicEmbedding(
        sparse.eye(6, 8, format="csr"), local_labels=tuple(str(i) for i in range(8)),
        labels=tuple(str(i) for i in range(6)), reference_natural=np.zeros(8))
    geometry = SonicGeometryMap(definition, variables, embedding)
    potential = ZaffDissociativeFlapRingPotential(
        ring_atoms=(0, 1, 2, 3), flap_atoms=((0, 1, 2, 3),),
        reference_flap_angles_radian=(q[5] - .15,), flap_force_constants_hartree=(.05,),
        ring_bond_factors=tuple(BondOrderRadialFactor(reference_distance=q[i], covalent_radius_sum=1.4)
                                for i in (0, 1, 2, 6)))
    bonded = DirectSonicBondedRuntime(
        variables, [LocalSonicTerm((0, 1, 2, 6, 5), FlapSonicKernel(potential)),
                    LocalSonicTerm((7,), Harmonic(q[7] - .1))])
    nonbonded = SonicNonbondedRuntime(
        np.full(4, .0001), np.full(4, .3), charges=[-.2, .1, .15, -.05], widths_bohr=np.full(4, .4),
        cutoff_angstrom=10., backend="direct_reference")
    objective = ZaffSonicObjective(geometry, bonded, nonbonded)
    z, v, step = np.linspace(-.015, .02, 6), np.linspace(.03, -.05, 6), 1e-5
    value = objective.evaluate(z, direction=v)
    plus, minus = objective.evaluate(z + step * v), objective.evaluate(z - step * v)
    assert value.gradient_sonic @ v == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2 * step), abs=1e-9)
    np.testing.assert_allclose(value.hessian_vector_sonic,
                              (plus.gradient_sonic - minus.gradient_sonic) / (2 * step), atol=2e-8)
    # The ring closing distance is implied by the six independent coordinates.
    assert abs(geometry.realize(z).natural_values[6]) > 1e-4


def test_all_frozen_and_local_curvature_memory_guard():
    geometry, objective = _case(active=())
    value = objective.evaluate([], direction=[])
    assert value.gradient_sonic.shape == value.hessian_vector_sonic.shape == (0,)
    np.testing.assert_allclose(value.coordinates_bohr, geometry.reference, atol=1e-14)
    geometry, _ = _case(maximum_local_atoms=2)
    state = geometry.realize(np.zeros(3))
    with pytest.raises(SonicGeometryError, match="bounded analytic curvature"):
        state.weighted_curvature([0., 0., 1.], np.ones(9))
