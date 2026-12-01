from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import matrix_mifune.ane as ane
from matrix_mifune import CoreMLNeuralEnergyGradientSurrogate


class _FakeModel:
    def __init__(self, path: str, *, compute_units: object) -> None:
        self.path = path
        self.compute_units = compute_units

    def predict(self, payload: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        coordinates = payload["coordinates"]
        return {
            "energy": np.asarray([[np.sum(coordinates)]], dtype=np.float32),
            "gradient": np.ones_like(coordinates),
        }


def test_coreml_surrogate_requests_neural_engine_and_caches(
    monkeypatch,
    tmp_path,
):
    model_path = tmp_path / "surrogate.mlpackage"
    model_path.mkdir()
    fake = SimpleNamespace(
        __version__="test",
        ComputeUnit=SimpleNamespace(CPU_AND_NE="ane", CPU_ONLY="cpu"),
        models=SimpleNamespace(MLModel=_FakeModel),
    )
    monkeypatch.setattr(ane, "_coremltools", lambda: fake)
    surrogate = CoreMLNeuralEnergyGradientSurrogate(
        model_path,
        atom_count=2,
        coordinate_input="coordinates",
        energy_output="energy",
        gradient_output="gradient",
    )
    coordinates = np.asarray(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)))
    first = surrogate.energy_gradient(coordinates)
    second = surrogate.energy_gradient(coordinates.copy())
    assert surrogate._model.compute_units == "ane"
    assert first is second
    assert first.energy_hartree == 21.0
    np.testing.assert_array_equal(
        first.gradient_hartree_per_bohr,
        np.ones((2, 3)),
    )
    assert surrogate.evaluation_count == 1
