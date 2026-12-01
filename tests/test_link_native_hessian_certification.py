"""Native Hessian routing for LINK minimum and saddle certification."""

from types import SimpleNamespace
import sys

import numpy as np
import pytest


def test_resident_native_hessian_upgrade_and_cache(monkeypatch):
    from matrix_link.matrix_gfn2_backend import MatrixGFN2Session

    calls = []
    orbital_state = SimpleNamespace(alpha_occupations=np.ones(1), beta_occupations=np.ones(1))

    class Calculator:
        def __init__(self, *args, **kwargs):
            self._valence = np.ones(2)

        def evaluate(self, xyz, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                energy_hartree=-1.0, gradient_hartree_per_bohr=np.zeros((2, 3)),
                iterations=2, charges_electron=np.zeros(2),
                orbital_state=orbital_state,
            )

        def ground_state_hessian(self, state):
            assert state is orbital_state
            return SimpleNamespace(hessian_hartree_per_bohr2=np.eye(6))

    monkeypatch.setitem(sys.modules, "matrix_gfn2", SimpleNamespace(
        GFN2Calculator=Calculator,
        molecular_dipole_mo=lambda state: np.zeros((3, 1, 1)),
        qualification_status=lambda: SimpleNamespace(require_production_ready=lambda: None),
    ))
    session = MatrixGFN2Session(("H", "H"), population_analysis="never")
    xyz = np.array([[0., 0., 0.], [0., 0., .74]])
    assert session.evaluate(xyz).hessian_hartree_per_bohr2 is None
    exact = session.evaluate(xyz, compute_hessian=True)
    assert not exact.cache_hit
    assert calls[-1]["retain_orbitals"]
    np.testing.assert_array_equal(exact.hessian_hartree_per_bohr2, np.eye(6))
    exact.hessian_hartree_per_bohr2[:] = 99
    cached = session.evaluate(xyz, compute_hessian=True)
    assert cached.cache_hit
    np.testing.assert_array_equal(cached.hessian_hartree_per_bohr2, np.eye(6))
    assert len(calls) == 2
    assert session.evaluate(xyz).hessian_hartree_per_bohr2 is None


@pytest.mark.parametrize("available", [True, False])
def test_certification_prefers_native_hessian(monkeypatch, available):
    import matrix_link.optimizer as module
    from matrix_link.scan import QMScanBackend

    exact = SimpleNamespace(result=SimpleNamespace(
        hessian_hartree_per_bohr2=np.eye(6) if available else None,
    ))
    requests = []

    def evaluate(q, **kwargs):
        requests.append(kwargs)
        return exact

    fallback = object()
    fd_calls = []
    def finite_difference(*args, **kwargs):
        fd_calls.append(kwargs)
        return fallback

    monkeypatch.setattr(module, "_finite_difference_final_cartesian_hessian", finite_difference)
    service = SimpleNamespace(backend=QMScanBackend(name="matrix_gfn2"), evaluate=evaluate)
    result = module._evaluate_final_cartesian_hessian(service, None, np.zeros(6), tag="cert")
    assert result is (exact if available else fallback)
    assert requests[0]["requested_properties"] == ("energy", "gradient", "hessian")
    assert requests[0]["use_cache"] is False
    assert len(fd_calls) == int(not available)


def test_certification_does_not_hide_analytic_failure(monkeypatch):
    import matrix_link.optimizer as module
    from matrix_link.scan import QMScanBackend

    def evaluate(*args, **kwargs):
        raise RuntimeError("CPSCF did not converge")

    service = SimpleNamespace(backend=QMScanBackend(name="matrix_gfn2"), evaluate=evaluate)
    with pytest.raises(RuntimeError, match="CPSCF"):
        module._evaluate_final_cartesian_hessian(service, None, np.zeros(6), tag="cert")


def test_excited_state_certification_keeps_gradient_fallback(monkeypatch):
    import matrix_link.optimizer as module
    from matrix_link.scan import QMScanBackend

    sentinel = object()
    monkeypatch.setattr(module, "_finite_difference_final_cartesian_hessian", lambda *a, **k: sentinel)
    service = SimpleNamespace(backend=QMScanBackend(name="matrix_gfn2", electronic_state=1))
    assert module._evaluate_final_cartesian_hessian(service, None, np.zeros(6), tag="cert") is sentinel


@pytest.mark.parametrize("route", ["scan", "optimizer"])
def test_native_point_routes_forward_hessian_request(route):
    from matrix_link.optimizer import GeometryEvaluationService
    from matrix_link.scan import QMScanBackend, ScanPoint, _run_matrix_gfn2_scan_point

    calls = []
    def evaluate(xyz, *, compute_hessian=False):
        calls.append(compute_hessian)
        return SimpleNamespace(
            energy_hartree=-1., gradient_hartree_per_bohr=np.zeros(6),
            hessian_hartree_per_bohr2=np.eye(6),
        )

    session = SimpleNamespace(evaluate=evaluate)
    backend = QMScanBackend(name="matrix_gfn2", properties=("energy", "gradient", "hessian"))
    point = ScanPoint(0, 0., np.zeros((2, 3)))
    if route == "scan":
        result = _run_matrix_gfn2_scan_point(backend, ("H", "H"), point, session)
    else:
        service = GeometryEvaluationService.__new__(GeometryEvaluationService)
        service.backend = backend
        service._matrix_gfn2_session = session
        result = service._evaluate_builtin_backend(point, tag="cert")
    assert calls == [True]
    np.testing.assert_array_equal(result.hessian_hartree_per_bohr2, np.eye(6))
    assert result.execution["hessian_evaluations"] == 1
    assert result.execution["hessian_source"] == "analytic"
