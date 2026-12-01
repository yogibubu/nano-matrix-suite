from __future__ import annotations

import json

import numpy as np

from matrix_architect import (
    ZaffForceField,
    evaluate_force_field,
    evaluate_force_field_batch,
    save_force_field,
)
from matrix_numerics import (
    ComputeBackend,
    resolve_compute_backend,
    resolve_neural_inference_backend,
)


def _field() -> ZaffForceField:
    return ZaffForceField(
        atoms=("H",),
        reference_coordinates_angstrom=np.zeros((1, 3), dtype=float),
        hessian_hartree_per_bohr2=np.diag((1.0, 2.0, 3.0)),
        energy_reference_hartree=-1.0,
        gradient_reference_hartree_per_bohr=np.asarray((0.01, -0.02, 0.03)),
    )


def _available_mps() -> ComputeBackend:
    return ComputeBackend(
        name="torch",
        device="mps",
        precision="float32",
        available=True,
        accelerated=True,
        supports_float64=False,
    )


def _missing_cuda() -> ComputeBackend:
    return ComputeBackend(
        name="torch",
        device="cuda",
        precision="float64",
        available=False,
        accelerated=True,
        supports_float64=True,
        reason="no CUDA device",
    )


def _available_ane() -> ComputeBackend:
    return ComputeBackend(
        name="coreml",
        device="ane",
        precision="float16",
        available=True,
        accelerated=True,
        supports_float64=False,
        core_count=32,
    )


def test_neural_inference_has_separate_ane_policy_and_cpu_fallback(monkeypatch):
    from matrix_numerics import compute

    monkeypatch.setattr(compute, "_coreml_neural_engine_backend", _available_ane)
    selected = resolve_neural_inference_backend("auto")
    disabled = resolve_neural_inference_backend("off")

    assert (selected.device, selected.core_count) == ("ane", 32)
    assert disabled.device == "cpu"
    assert "disabled" in disabled.reason


def test_compute_auto_uses_gpu_only_for_eligible_workloads(monkeypatch):
    from matrix_numerics import compute

    monkeypatch.setattr(compute, "_torch_mps_backend", _available_mps)
    monkeypatch.setattr(compute, "_torch_cuda_backend", _missing_cuda)

    small = resolve_compute_backend(
        "auto", workload_size=8, allow_mixed_precision=True, gpu_min_batch=64
    )
    large = resolve_compute_backend(
        "auto", workload_size=64, allow_mixed_precision=True, gpu_min_batch=64
    )
    exact = resolve_compute_backend(
        "auto",
        workload_size=64,
        allow_mixed_precision=True,
        require_float64=True,
        gpu_min_batch=64,
    )

    assert (small.device, small.precision) == ("cpu", "float64")
    assert (large.device, large.precision) == ("mps", "float32")
    assert (exact.device, exact.precision) == ("cpu", "float64")
    assert "no suitable GPU" in exact.reason


def test_architect_backend_command_reports_runtime_policy(capsys):
    from matrix_architect.cli import main

    assert main(("backend", "--json")) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["schema"] == "matrix.compute.report.v1"
    assert payload["policy"]["cpu_reference_precision"] == "float64"
    assert {item["device"] for item in payload["backends"]} == {
        "cpu",
        "cuda",
        "mps",
        "ane",
    }


def test_zaff_cpu_batch_matches_scalar_reference_and_records_execution():
    field = _field()
    geometries = np.zeros((7, 1, 3), dtype=float)
    geometries[:, 0, 0] = np.linspace(-0.02, 0.02, geometries.shape[0])

    batch = evaluate_force_field_batch(
        field,
        geometries,
        properties=("energy", "gradient", "hessian"),
        device="cpu",
    )

    assert len(batch) == geometries.shape[0]
    for geometry, result in zip(geometries, batch, strict=True):
        scalar = evaluate_force_field(field, geometry)
        assert np.isclose(result.energy_hartree, scalar.energy_hartree)
        assert np.allclose(result.gradient_hartree_per_bohr, scalar.gradient_hartree_per_bohr)
        assert np.allclose(result.hessian_hartree_per_bohr2, scalar.hessian_hartree_per_bohr2)
        assert result.execution["backend"] == "numpy"
        assert result.execution["precision"] == "float64"
        assert result.execution["cpu_validation"] is True
        assert result.to_dict()["execution"]["device"] == "cpu"


def test_zaff_validated_gpu_batch_preserves_accelerated_result(monkeypatch):
    from matrix_architect import model

    field = _field()
    geometries = np.zeros((5, 1, 3), dtype=float)
    geometries[:, 0, 1] = np.linspace(-0.01, 0.01, geometries.shape[0])
    monkeypatch.setattr(model, "resolve_compute_backend", lambda *args, **kwargs: _available_mps())

    def fake_torch(force_field, batch, hessian, *, device):
        assert device == "mps"
        return model._evaluate_force_field_batch_numpy(force_field, batch, hessian)

    monkeypatch.setattr(model, "_evaluate_force_field_batch_torch", fake_torch)

    results = evaluate_force_field_batch(
        field,
        geometries,
        properties=("energy", "gradient"),
        cpu_validation=True,
    )

    execution = results[0].execution
    assert execution["backend"] == "torch"
    assert execution["device"] == "mps"
    assert execution["precision"] == "float32"
    assert execution["validation_samples"] == 3
    assert execution["validation_fallback"] is False


def test_zaff_gpu_validation_failure_recomputes_full_batch_on_cpu(monkeypatch):
    from matrix_architect import model

    field = _field()
    geometries = np.zeros((5, 1, 3), dtype=float)
    monkeypatch.setattr(model, "resolve_compute_backend", lambda *args, **kwargs: _available_mps())

    def inaccurate_torch(force_field, batch, hessian, *, device):
        energies, gradients = model._evaluate_force_field_batch_numpy(
            force_field, batch, hessian
        )
        return energies + 1.0e-2, gradients + 1.0e-2

    monkeypatch.setattr(model, "_evaluate_force_field_batch_torch", inaccurate_torch)

    results = evaluate_force_field_batch(
        field,
        geometries,
        properties=("energy", "gradient"),
        cpu_validation=True,
    )

    assert all(np.isclose(result.energy_hartree, -1.0) for result in results)
    execution = results[0].execution
    assert execution["backend"] == "numpy"
    assert execution["device"] == "cpu"
    assert execution["validation_fallback"] is True
    assert "exceeded" in execution["reason"]


def test_link_zaff_scan_uses_batch_contract_and_serializes_backend(tmp_path):
    from matrix_link import QMScanBackend, ScanPoint, run_qm_scan_points

    field = _field()
    force_field = save_force_field(tmp_path / "hydrogen.zaff.json", field)
    xyzin = tmp_path / "hydrogen.xyzin"
    xyzin.write_text("1\nhydrogen\nH 0.0 0.0 0.0\n", encoding="utf-8")
    points = tuple(
        ScanPoint(
            index=index,
            displacement=offset,
            coordinates_angstrom=np.asarray(((offset, 0.0, 0.0),)),
            result_path=tmp_path / "results" / f"point_{index:04d}.json",
        )
        for index, offset in enumerate((-0.01, 0.0, 0.01))
    )

    results = run_qm_scan_points(
        xyzin,
        points,
        QMScanBackend(
            name="zaff",
            force_field=force_field,
            properties=("energy", "gradient"),
            device="cpu",
        ),
        run_dir=tmp_path / "run",
    )

    assert len(results) == 3
    assert all(result.hessian_hartree_per_bohr2 is None for result in results)
    assert all(result.execution["backend"] == "numpy" for result in results)
    payload = json.loads(points[0].result_path.read_text(encoding="utf-8"))
    assert payload["execution"]["device"] == "cpu"
    assert payload["execution"]["precision"] == "float64"


def test_link_geometry_service_batches_homogeneous_zaff_points(tmp_path):
    from matrix_link import QMScanBackend
    from matrix_link.optimizer import (
        GeometryEvaluationService,
        OptimizerCoordinateModel,
    )

    force_field = save_force_field(tmp_path / "hydrogen.zaff.json", _field())
    xyzin = tmp_path / "hydrogen.xyzin"
    xyzin.write_text("1\nhydrogen\nH 0.0 0.0 0.0\n", encoding="utf-8")
    model = OptimizerCoordinateModel(
        kind="cartesian",
        labels=("X", "Y", "Z"),
        directions_angstrom=np.eye(3),
        metric_diagonal=np.ones(3),
    )
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "service",
        coordinate_model=model,
        backend=QMScanBackend(
            name="zaff",
            force_field=force_field,
            device="cpu",
        ),
    )

    evaluations = service.evaluate_resident_potential_batch(
        (np.asarray((0.0, 0.0, 0.0)), np.asarray((0.01, 0.0, 0.0))),
        tags=("reference", "displaced"),
        requested_properties=("energy", "gradient"),
    )

    assert len(evaluations) == 2
    assert service.qm_evaluations == 2
    assert service.energy_evaluations == 2
    assert service.gradient_evaluations == 2
    assert service.hessian_evaluations == 0
    assert all(item.result.execution["device"] == "cpu" for item in evaluations)
