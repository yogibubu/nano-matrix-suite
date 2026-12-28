from __future__ import annotations

import numpy as np
import pytest

from matrix_mifune import (
    AnalyticEvaluation,
    CartesianState,
    ExactMinusSurrogate,
    MultipleTimeStepSchedule,
    ReversibleRESPA,
    TorchPairwiseElectrostaticSurrogate,
)


torch = pytest.importorskip("torch")


@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_compiled_coulomb_retains_every_pair_and_matches_reference(device):
    from matrix_mifune.gpu import TorchPointChargeElectrostaticOperator
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('Metal device unavailable')
    rng = np.random.default_rng(411)
    xyz = np.column_stack(np.unravel_index(np.arange(51), (4, 4, 4)))*4.
    xyz = xyz + rng.normal(scale=.1, size=xyz.shape)
    charge = rng.normal(size=51)
    charge -= charge.mean()
    native = TorchPointChargeElectrostaticOperator(charge, device=device)
    actual = native.evaluate(xyz)
    expected = _ExactCoulomb(charge, np.arange(51)).energy_gradient(xyz)
    np.testing.assert_allclose(actual.energy_hartree, expected.energy_hartree, atol=2.e-6, rtol=2.e-6)
    np.testing.assert_allclose(actual.gradient_hartree_per_bohr.reshape(-1, 3), expected.gradient_hartree_per_bohr, atol=2.e-6, rtol=2.e-6)
    assert native.persistent_long_range
    np.testing.assert_array_equal(actual.gradient_hartree_per_bohr, native.evaluate(xyz).gradient_hartree_per_bohr)


def test_water_composition_does_not_mutate_cached_gpu_forces():
    from matrix_mifune.gpu import TorchPointChargeElectrostaticOperator
    from matrix_mifune.zaff_water import Tip3pFbMifuneEvaluator
    water=Tip3pFbMifuneEvaluator(2,np.array([20.,19.,18.]),require_fmm_for_large_systems=False)
    water.electrostatics=TorchPointChargeElectrostaticOperator(water.charges,device='cpu')
    ref=water.reference_geometry_bohr
    xyz=np.vstack([ref+[-3.,0.,0.],ref+[3.,0.,0.]])
    first=water.energy_gradient(xyz);second=water.energy_gradient(xyz)
    np.testing.assert_array_equal(first.gradient_hartree_per_bohr,second.gradient_hartree_per_bohr)
    assert first.energy_hartree==second.energy_hartree


class _ExactCoulomb:
    def __init__(self, charges: np.ndarray, groups: np.ndarray) -> None:
        self.charges = np.asarray(charges, dtype=float)
        self.groups = np.asarray(groups, dtype=int)

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        gradient = np.zeros_like(coordinates)
        energy = 0.0
        for left in range(len(coordinates)):
            for right in range(left + 1, len(coordinates)):
                if self.groups[left] == self.groups[right]:
                    continue
                displacement = coordinates[left] - coordinates[right]
                distance = float(np.linalg.norm(displacement))
                pair = self.charges[left] * self.charges[right] / distance
                pair_gradient = -pair * displacement / distance**2
                energy += pair
                gradient[left] += pair_gradient
                gradient[right] -= pair_gradient
        return AnalyticEvaluation(energy, gradient)


def test_gpu_surrogate_plus_cpu_correction_recovers_exact_hamiltonian():
    rng = np.random.default_rng(71)
    coordinates = rng.normal(size=(12, 3))
    charges = rng.normal(size=12)
    groups = np.repeat(np.arange(4), 3)
    exact = _ExactCoulomb(charges, groups)
    surrogate = TorchPairwiseElectrostaticSurrogate(
        charges,
        groups,
        device="cpu",
        block_size=16,
    )
    correction = ExactMinusSurrogate(exact, surrogate)
    approximate = surrogate.energy_gradient(coordinates)
    corrected = correction.energy_gradient(coordinates)
    reference = exact.energy_gradient(coordinates)
    assert approximate.energy_hartree != reference.energy_hartree
    assert approximate.gradient_hartree_per_bohr.dtype == np.float64
    assert approximate.energy_hartree + corrected.energy_hartree == pytest.approx(
        reference.energy_hartree,
        abs=2.0e-15,
    )
    np.testing.assert_allclose(
        (
            approximate.gradient_hartree_per_bohr
            + corrected.gradient_hartree_per_bohr
        ),
        reference.gradient_hartree_per_bohr,
        atol=2.0e-15,
        rtol=0.0,
    )


def test_gpu_surrogate_is_a_corrected_fast_respa_component():
    coordinates = np.asarray(
        ((-0.7, 0.0, 0.0), (0.8, 0.1, 0.0), (0.0, 1.1, 0.2))
    )
    charges = np.asarray((0.7, -0.4, -0.3))
    groups = np.arange(3)
    exact = _ExactCoulomb(charges, groups)
    surrogate = TorchPairwiseElectrostaticSurrogate(
        charges,
        groups,
        device="cpu",
        block_size=16,
    )
    integrator = ReversibleRESPA(
        MultipleTimeStepSchedule(("gpu", "cpu-correction"), (0.001, 0.004)),
        {
            "gpu": surrogate,
            "cpu-correction": ExactMinusSurrogate(exact, surrogate),
        },
    )
    state = CartesianState(
        coordinates_bohr=coordinates,
        velocities_bohr_per_atomic_time=np.zeros_like(coordinates),
        masses_electron=np.ones(3),
        mobile_atoms=np.ones(3, dtype=bool),
    )
    updated, _ = integrator.step(state)
    reference = exact.energy_gradient(updated.coordinates_bohr)
    assert updated.energy_hartree == pytest.approx(
        reference.energy_hartree,
        abs=2.0e-15,
    )
    np.testing.assert_allclose(
        updated.gradient_hartree_per_bohr,
        reference.gradient_hartree_per_bohr,
        atol=2.0e-15,
        rtol=0.0,
    )
    assert surrogate.evaluation_count == 5
