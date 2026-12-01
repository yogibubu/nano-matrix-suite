from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tools.campaigns.run_lcb26_l0_population import _spin_population_payload


def test_closed_shell_population_omits_spin_density() -> None:
    payload = _spin_population_payload(SimpleNamespace(), multiplicity=1)

    assert payload == {"spin_population_status": "NOT_REQUIRED_CLOSED_SHELL"}


def test_open_shell_population_requires_and_serializes_spin_density() -> None:
    observables = SimpleNamespace(spin_populations=np.array([0.6, 0.4]))

    payload = _spin_population_payload(observables, multiplicity=2)

    assert payload == {
        "spin_populations_e": [0.6, 0.4],
        "spin_population_present": True,
        "spin_population_status": "CALCULATED_OPEN_SHELL",
    }
    with pytest.raises(RuntimeError, match="missing atomic spin populations"):
        _spin_population_payload(SimpleNamespace(), multiplicity=2)
