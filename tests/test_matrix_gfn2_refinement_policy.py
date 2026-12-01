from copy import deepcopy

import pytest

from matrix_gfn2.refinement_policy import qualified_calibration, select_refinement


def calibration():
    return {"schema": "matrix.gfn2.refinement-policy.v1", "id": "test-only",
            "fingerprint": {"hardware": "synthetic"}, "host_threads": 1,
            "accuracy_passed": True, "nve_passed": True,
            "cases": [{"orbitals": 128, "canonical_seconds": 1., "occupied_seconds": .7},
                      {"orbitals": 512, "canonical_seconds": 4., "occupied_seconds": 3.}]}


def choose(size=256, mode="auto", **kwargs):
    defaults = dict(eligible=True, fingerprint={"hardware": "synthetic"},
                    host_threads=1, calibration=calibration())
    defaults.update(kwargs)
    return select_refinement(mode, size, **defaults)


def test_auto_uses_both_bracketing_sizes_and_safety_margin():
    assert choose().method == "occupied"
    assert choose(128).method == "occupied"
    data = calibration()
    data["cases"][1]["occupied_seconds"] = 3.9
    assert choose(calibration=data).method == "canonical"
    assert choose(128, calibration=data).method == "occupied"
    assert choose(64).reason == "outside-qualified-range"
    assert choose(1024).reason == "outside-qualified-range"


@pytest.mark.parametrize("kwargs", [
    {"fingerprint": {"hardware": "different"}}, {"host_threads": 8},
    {"qualified_domain": False}, {"eligible": False},
])
def test_auto_fails_closed_on_unqualified_conditions(kwargs):
    assert choose(**kwargs).method == "canonical"


@pytest.mark.parametrize("key,value", [("accuracy_passed", False), ("nve_passed", False),
                                      ("schema", "unknown"), ("cases", [])])
def test_bad_calibration_returns_canonical(key, value):
    data = calibration()
    data[key] = value
    assert choose(calibration=data).method == "canonical"


@pytest.mark.parametrize("value", [0., -1., float("nan"), float("inf")])
def test_nonphysical_timings_are_rejected(value):
    data = calibration()
    data["cases"][0]["occupied_seconds"] = value
    assert choose(calibration=data).reason == "invalid-calibration"


def test_manual_overrides_and_ineligibility():
    assert choose(mode="0").method == "canonical"
    assert choose(mode="canonical").method == "canonical"
    assert choose(mode="1", qualified_domain=False).method == "occupied"
    assert choose(mode="occupied", eligible=False).method == "canonical"
    with pytest.raises(ValueError):
        choose(mode="invalid")


def test_packaged_calibration_is_available_and_conservative():
    data = deepcopy(qualified_calibration())
    for case in data["cases"]:
        result = select_refinement("auto", case["orbitals"], eligible=True,
                                   fingerprint=data["fingerprint"], host_threads=1,
                                   calibration=data)
        assert result.method == "canonical"
        assert result.calibration == data["id"]


def test_canonical_decision_overrides_sp2_and_occupied_paths(monkeypatch):
    import numpy as np
    from matrix_gfn2.density_solver import HybridDensitySolver, SCFSolverPolicy
    builder = HybridDensitySolver(
        overlap=np.eye(2), orthogonalizer=np.eye(2), electrons=2,
        multiplicity=1, temperature_kelvin=300,
        initial_energies=np.asarray((-1., 1.)), initial_occupations=np.asarray((2., 0.)),
        policy=SCFSolverPolicy(mode="sp2"), diagonalizer_backend="numpy")
    builder.canonical_refinement = builder.iterative_refinement = True
    builder._canonical_reference = (np.eye(2), np.asarray((-1., 1.)), np.asarray((2., 0.)))

    def forbidden(*args):
        raise AssertionError("canonical selection must not enter occupied refinement")

    monkeypatch.setattr(builder, "_refine_occupied", forbidden)
    result = builder.solve(np.diag((-1., 1.)))
    assert result.solver == "diagonalization"
    assert builder.canonical_solves == 1
