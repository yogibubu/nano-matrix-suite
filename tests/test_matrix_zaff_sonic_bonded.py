"""Direct local SONIC E/G/Hv with existing physical ZAFF kernels."""

import numpy as np
import pytest

from matrix_zaff.bonded import BondOrderDampedAnglePotential, BondOrderRadialFactor
from matrix_zaff.radial import MorsePotential
from matrix_zaff.sonic_variables import NaturalSonicVariable, SonicVariableMap
from matrix_zaff.sonic_bonded import (
    DirectSonicBondedRuntime, FlapSonicKernel, LocalSonicTerm,
    ScalarSonicKernel, SmallBlockSonicKernel,
)


def _angle_runtime():
    angle = BondOrderDampedAnglePotential(
        force_constant=.08, theta0=1.9,
        bond1=BondOrderRadialFactor(1.10, 1.05),
        bond2=BondOrderRadialFactor(1.45, 1.35),
    )
    stretch = MorsePotential(epsilon=.2, r_min=1.1, beta=2.4)
    variables = SonicVariableMap([
        NaturalSonicVariable("inverse_distance", 1.1),
        NaturalSonicVariable("inverse_distance", 1.45),
        NaturalSonicVariable("cosine_angle", 1.9),
    ])
    runtime = DirectSonicBondedRuntime(variables, [
        LocalSonicTerm((0,), ScalarSonicKernel(stretch)),
        LocalSonicTerm((0, 1, 2), SmallBlockSonicKernel(angle)),
    ], energy_reference_hartree=-2.)
    return runtime, angle, stretch


def test_near_linear_angle_uses_regular_sine_branch() -> None:
    radial = BondOrderRadialFactor(1.2, 1.2)
    angle = BondOrderDampedAnglePotential(
        force_constant=0.2,
        theta0=np.deg2rad(174.5),
        bond1=radial,
        bond2=radial,
    )
    assert angle.linear
    assert angle.amplitude == pytest.approx(0.1)
    assert np.isfinite(angle.energy(1.2, 1.2, np.deg2rad(141.0)))


def _check_directional_derivatives(runtime, u, direction):
    result = runtime.evaluate(u, direction=direction)
    step = 1e-5
    plus = runtime.evaluate(u + step * direction)
    minus = runtime.evaluate(u - step * direction)
    assert result.gradient_natural @ direction == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2 * step), abs=1e-9)
    np.testing.assert_allclose(result.hessian_vector_natural,
                              (plus.gradient_natural - minus.gradient_natural) / (2 * step),
                              rtol=2e-7, atol=1e-9)
    assert result.execution["cartesian_transformations"] == 0
    assert result.execution["global_dense_matrices"] == 0
    assert plus.hessian_vector_natural is None
    return result


def test_mixed_family_terms_preserve_physical_energy_and_all_chain_rule_terms():
    runtime, angle, stretch = _angle_runtime()
    q = np.array([1.17, 1.52, 2.05])
    u = runtime.variables.forward(q)
    result = _check_directional_derivatives(runtime, u, np.array([.1, -.2, .3]))
    assert result.energy_hartree == pytest.approx(
        -2. + angle.derivatives(*q).energy + stretch.derivatives(q[0]).energy, abs=1e-14)


def test_dissociative_angle_keeps_switch_derivatives_in_inverse_distance():
    runtime, _angle, _stretch = _angle_runtime()
    angle_only = DirectSonicBondedRuntime(runtime.variables, [runtime.terms[1]])
    for index in (0, 1):
        q = np.array([1.1, 1.45, 2.1])
        q[index] = 30.
        result = angle_only.evaluate(runtime.variables.forward(q), direction=np.ones(3))
        assert abs(result.energy_hartree) < 1e-20
        assert np.linalg.norm(result.gradient_natural) < 1e-18
        assert np.linalg.norm(result.hessian_vector_natural) < 1e-16


def test_flaps_retain_couplings_and_dissociation_without_dense_hessian(monkeypatch):
    from matrix_zaff.flap_ring import ZaffDissociativeFlapRingPotential
    from matrix_zaff import balanced_flap_stencils

    potential = ZaffDissociativeFlapRingPotential(
        ring_atoms=tuple(range(6)), flap_atoms=balanced_flap_stencils(tuple(range(6))),
        reference_flap_angles_radian=(.20, -.35, .42),
        flap_force_constants_hartree=(.035, .050, .042),
        flap_couplings_hartree=((0, 1, .004), (0, 2, -.002), (1, 2, .006)),
        ring_bond_factors=tuple(BondOrderRadialFactor(1.52, 1.50) for _ in range(6)),
        quartic_stabilizers_hartree=(.010, .012, .009),
    )
    variables = SonicVariableMap([
        *(NaturalSonicVariable("inverse_distance", 1.52) for _ in range(6)),
        *(NaturalSonicVariable("periodic", q) for q in potential.reference_flap_angles_radian),
    ])
    runtime = DirectSonicBondedRuntime(variables, [
        LocalSonicTerm(tuple(range(9)), FlapSonicKernel(potential))])
    q = np.array([1.48, 1.55, 1.5, 1.57, 1.51, 1.46, .31, -.18, .55])
    legacy = potential.derivatives(q[:6], q[6:])
    def forbidden(*args, **kwargs):
        raise AssertionError("dense ring derivatives must not be called")
    monkeypatch.setattr(ZaffDissociativeFlapRingPotential, "derivatives", forbidden)
    monkeypatch.setattr(ZaffDissociativeFlapRingPotential, "_angular_derivatives", forbidden)
    u = variables.forward(q)
    direction = np.linspace(-.2, .3, 9)
    result = _check_directional_derivatives(runtime, u, direction)
    _q, first, second = variables.inverse(u)
    assert result.energy_hartree == pytest.approx(legacy.energy, abs=1e-14)
    np.testing.assert_allclose(result.gradient_natural, first * legacy.gradient, atol=1e-14)
    np.testing.assert_allclose(result.hessian_vector_natural,
                              first * (legacy.hessian @ (first * direction))
                              + second * legacy.gradient * direction, atol=1e-13)
    for index in range(6):
        dissociated = q.copy()
        dissociated[index] = 30.
        value = runtime.evaluate(variables.forward(dissociated), direction=direction)
        assert abs(value.energy_hartree) < 1e-20
        assert np.linalg.norm(value.gradient_natural) < 1e-18
        assert np.linalg.norm(value.hessian_vector_natural) < 1e-16


def test_large_diagonal_system_never_allocates_a_global_square_matrix(monkeypatch):
    count = 4096
    variables = SonicVariableMap([NaturalSonicVariable("inverse_distance", 1.4)] * count)
    kernel = ScalarSonicKernel(MorsePotential(.2, 1.4, 2.4))
    runtime = DirectSonicBondedRuntime(variables,
                                     [LocalSonicTerm((i,), kernel) for i in range(count)])
    original_zeros = np.zeros
    def no_square(shape, *args, **kwargs):
        assert not (isinstance(shape, tuple) and len(shape) == 2 and min(shape) > 8)
        return original_zeros(shape, *args, **kwargs)
    monkeypatch.setattr(np, "zeros", no_square)
    result = runtime.evaluate(np.full(count, -.01), direction=np.ones(count))
    assert result.gradient_natural.shape == (count,)
    assert result.hessian_vector_natural.shape == (count,)
    assert result.execution["maximum_local_arity"] == 1


def test_invalid_bindings_and_directions_are_rejected():
    variables = SonicVariableMap([NaturalSonicVariable("linear", 0.)] * 3)
    for indices in ((0, 0), (3,), (-1,), (1.2,), ()):
        with pytest.raises(ValueError, match="SONIC ind"):
            DirectSonicBondedRuntime(variables, [LocalSonicTerm(indices, object())])
    runtime, _angle, _stretch = _angle_runtime()
    with pytest.raises(ValueError, match="direction"):
        runtime.evaluate(np.zeros(3), direction=np.zeros(4))
    with pytest.raises(ValueError, match="matrix-free local kernel"):
        SmallBlockSonicKernel(object()).evaluate(np.zeros(9), None)
