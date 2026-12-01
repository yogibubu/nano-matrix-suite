from pathlib import Path
import runpy
import numpy as np
import pytest
from matrix_rovib import fit_lam_assigned_spectrum
from matrix_rovib.lam_checkpoint import lam_restart_contract, read_lam_workspace


def test_full_native_restart_bypasses_basis_and_diagonalization(tmp_path, monkeypatch):
    surface, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py"))
    )["_fit_problem"]()
    path = tmp_path / "native.npz"
    request["options"].update(method="trust_region", workspace_checkpoint_path=str(path))
    initial = fit_lam_assigned_spectrum(surface, request).to_dict()
    assert initial["success"]
    payload = read_lam_workspace(path, contract=lam_restart_contract(surface, request))
    assert payload["reference"].basis.vectors.shape[1] == 3
    request["options"]["resume_workspace"] = str(path)
    import matrix_rovib.lam_fit as module

    def forbidden(*args, **kwargs):
        raise AssertionError("restart recomputed an eigensystem")

    monkeypatch.setattr(module, "solve_lam_rotation", forbidden)
    result = fit_lam_assigned_spectrum(surface, request).to_dict()
    assert result["success"]
    assert result["workspace_restart"]["reused"]
    np.testing.assert_array_equal(
        [o["calculated_MHz"] for o in result["comparisons"]],
        [o["calculated_MHz"] for o in initial["comparisons"]],
    )
    from dataclasses import replace

    with pytest.raises(ValueError, match="contract mismatch"):
        fit_lam_assigned_spectrum(
            replace(surface, potential_MHz=surface.potential_MHz * 1.01), request
        )


def test_joint_workspace_restores_native_systems_without_diagonalization(tmp_path, monkeypatch):
    from matrix_rovib import fit_global_lam_spectra

    systems, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_joint_parallel.py"))
    )["problem"]()
    path = tmp_path / "joint.npz"
    request["options"] = dict(workspace_checkpoint_path=str(path))
    first = fit_global_lam_spectra(systems, request)
    assert first["success"]
    request["options"]["resume_workspace"] = str(path)
    import matrix_rovib.lam_fit as module

    def forbidden(*args, **kwargs):
        raise AssertionError("joint restart recomputed eigenstates")

    monkeypatch.setattr(module, "solve_lam_rotation", forbidden)
    second = fit_global_lam_spectra(systems, request)
    assert second["success"]
    np.testing.assert_array_equal(first["covariance"], second["covariance"])


def test_workspace_preserves_response_preconditioner_and_detects_corruption(tmp_path):
    from matrix_numerics.sternheimer import DeflatedResponseSolver
    from matrix_rovib.lam_checkpoint import snapshot_response_workspace, write_lam_workspace

    h = np.diag([0.0, 2.0, 3.0])
    solver = DeflatedResponseSolver(lambda v: h @ v, np.diag(h), np.diag(h), np.eye(3), 0.0, [0])
    solver.solve(np.array([0.0, 1.0, 2.0]), key="qc")
    payload = snapshot_response_workspace(dict(prepared={(0, 1, "digest"): solver}))
    target = tmp_path / "response.npz"
    write_lam_workspace(target, payload, contract="test")
    restored = read_lam_workspace(target, contract="test")["prepared"][(0, 1, "digest")]
    np.testing.assert_array_equal(restored["warm"]["qc"], solver.warm["qc"])
    assert restored["counts"] == solver.counts
    with np.load(target, allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    key = next(k for k in arrays if k != "metadata")
    arrays[key].flat[0] += 1
    np.savez(target, **arrays)
    with pytest.raises(ValueError, match="checksum"):
        read_lam_workspace(target, contract="test")
