from __future__ import annotations

import pytest

from matrix_gui.simulation_hardware import choose_simulation_hardware


def test_auto_keeps_md_on_cpu_until_accelerated_integrator_is_certified() -> None:
    decision = choose_simulation_hardware(
        "AUTO",
        sampler="MOLECULAR_DYNAMICS",
        capabilities={"GPU_DYNAMICS_ACCELERATION", "NEURAL_ENGINE_DYNAMICS_ACCELERATION"},
    )
    assert decision.selected == "CPU"


def test_auto_prefers_ane_for_non_md_when_available() -> None:
    decision = choose_simulation_hardware(
        "AUTO", sampler="MONTE_CARLO", capabilities={"NEURAL_ENGINE_DYNAMICS_ACCELERATION"}
    )
    assert decision.selected == "ANE"


def test_explicit_accelerator_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="non disponibile"):
        choose_simulation_hardware("GPU", capabilities=())
