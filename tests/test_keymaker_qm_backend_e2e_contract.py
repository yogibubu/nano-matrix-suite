import pytest

from matrix_core import (
    QM_BACKEND_PHASES,
    QM_BACKENDS,
    validate_qm_backend_fixture,
    validate_qm_backend_matrix,
)


BACKEND_MATRIX = {
    name: {phase: {"fixture": f"{name}-{phase}"} for phase in QM_BACKEND_PHASES}
    for name in QM_BACKENDS
}


def test_all_qm_backends_cover_optimization_hessian_and_failure():
    result = validate_qm_backend_matrix(BACKEND_MATRIX)
    assert result["valid"] is True
    assert tuple(result["backends"]) == QM_BACKENDS
    assert tuple(result["phases"]) == QM_BACKEND_PHASES


@pytest.mark.parametrize("missing", [("MRCC", "hessian"), ("eT", "controlled_failure")])
def test_qm_backend_matrix_rejects_missing_phase(missing):
    matrix = {name: dict(value) for name, value in BACKEND_MATRIX.items()}
    matrix[missing[0]][missing[1]] = None
    with pytest.raises(ValueError, match="missing phases"):
        validate_qm_backend_matrix(matrix)


@pytest.mark.parametrize("backend", QM_BACKENDS)
def test_each_backend_fixture_covers_realistic_qm_phases(backend):
    fixture = {
        "optimization": {"geometry": [[0.0, 0.0, 0.0]], "energy": -1.0},
        "hessian": {"dimension": 3, "frequencies_cm1": [100.0]},
        "controlled_failure": {"status": "failed", "reason": "synthetic executable failure"},
    }
    assert validate_qm_backend_fixture(backend, fixture)["valid"] is True
