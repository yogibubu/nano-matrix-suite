from copy import deepcopy
from pathlib import Path
import runpy
import numpy as np
import pytest
from matrix_rovib import fit_global_lam_spectra
from matrix_rovib.resource_planner import plan_lam_fit_resources


def problem():
    surface, local = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py"))
    )["_fit_problem"]()
    request = dict(
        schema="matrix.lock.global_lam_spectral_fit.v1",
        datasets=[dict(system=n, request=deepcopy(local)) for n in ("a", "b")],
        variables=[
            dict(
                name="x",
                initial=5.0,
                scale=10.0,
                targets=[dict(system=n, path="R.offset.0.0") for n in ("a", "b")],
            )
        ],
    )
    return dict(a=surface, b=surface), request


def test_parallel_joint_fit_equals_serial_and_respects_single_budget():
    systems, request = problem()
    serial = fit_global_lam_spectra(systems, request)
    request["options"] = dict(workers=4, dataset_workers=2)
    parallel = fit_global_lam_spectra(systems, request)
    assert parallel["success"]
    np.testing.assert_allclose(parallel["covariance"], serial["covariance"], rtol=1.0e-12)
    np.testing.assert_allclose(
        [o["calculated_MHz"] for o in parallel["comparisons"]],
        [o["calculated_MHz"] for o in serial["comparisons"]],
        atol=1.0e-10,
    )
    plan = parallel["parallelism"]
    assert plan["dataset_workers"] * plan["workers_per_system"] <= plan["cpu_budget"]
    assert plan["blas_threads"] == 1


def test_memory_budget_caps_outer_workers_and_rejects_unrunnable_problem():
    systems, request = problem()
    request["options"] = dict(workers=4)
    estimate = plan_lam_fit_resources(systems, request)["systems"][0]["estimated_working_bytes"]
    request["options"]["memory_budget_bytes"] = estimate
    assert plan_lam_fit_resources(systems, request)["dataset_workers"] == 1
    request["options"]["memory_budget_bytes"] = 1
    with pytest.raises(MemoryError):
        plan_lam_fit_resources(systems, request)
