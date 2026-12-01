from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_apoc import StateFingerprint
from matrix_link import (
    GeometryEvaluationService,
    OptimizerSettings,
    QMScanBackend,
    coordinate_model_from_xyzin,
)
from matrix_link.scan import PointEvaluationResult
from matrix_qm import load_canonical_qm_ladder, load_qm_capability_registry_v2


ROOT = Path(__file__).resolve().parents[1]


def test_validation_status_cannot_silently_promote_the_ladder() -> None:
    status = json.loads(
        (ROOT / "docs/science/CANONICAL_QM_VALIDATION_STATUS.json").read_text(encoding="utf-8")
    )
    ladder = load_canonical_qm_ladder()
    capabilities = load_qm_capability_registry_v2()

    assert status["certification_status"] == "validation_only"
    assert status["required_gate_ids"] == [f"T{index}" for index in range(1, 18)]
    assert {gate["id"] for gate in status["gates"]} == set(status["required_gate_ids"])
    assert any(gate["status"] != "automated_complete" for gate in status["gates"])
    assert ladder.production_ready is False
    assert {item.capability_id for item in capabilities.records if item.production_enabled} == {
        "xtb.gfn2.ground.any.v1"
    }
    assert status["governance"] == {
        "silent_promotion": False,
        "molecule_specific_patches": False,
        "backend_specific_optimizer_patches": False,
        "unverified_threshold_freezing": False,
        "change_policy": "new_manifest_version_and_explicit_approval",
    }


def test_strict_apoc_expands_root_space_before_accepting_state(tmp_path, monkeypatch) -> None:
    xyzin = tmp_path / "h.xyzin"
    xyzin.write_text("1\nh\nH 0 0 0\n", encoding="utf-8")
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "run",
        coordinate_model=coordinate_model_from_xyzin(xyzin, kind="cartesian"),
        backend=QMScanBackend(
            name="et",
            method="CCSD",
            basis="def2-TZVP",
            electronic_state=1,
            excited_states=6,
            state_tracking_initial_roots=6,
            state_tracking_root_increment=2,
            state_tracking_max_roots=8,
        ),
        settings=OptimizerSettings(),
    )
    service._state_reference = StateFingerprint(  # noqa: SLF001 - protocol test
        1,
        np.asarray([1.0, 0.0]),
        "test-transition-density.v1",
        energy_hartree=-1.0,
    )
    attempted: list[int] = []

    def fake_backend(point, *, tag, requested_properties, backend_override, state_attempt):
        del tag, requested_properties, state_attempt
        roots = int(backend_override.excited_states)
        attempted.append(roots)
        archive = tmp_path / f"roots-{roots}.npz"
        if roots == 6:
            vectors = np.asarray([[1.0, 1.0], [1.0, -1.0], *([[0.0, 1.0]] * (roots - 2))])
        else:
            vectors = np.asarray([[1.0, 0.0], *([[0.0, 1.0]] * (roots - 1))])
        np.savez_compressed(
            archive,
            state_ids=np.arange(1, roots + 1),
            excitation_energies_hartree=np.linspace(0.1, 0.1 * roots, roots),
            vectors=vectors,
            representation=np.asarray(["test-transition-density.v1"]),
        )
        return PointEvaluationResult(
            point_index=point.index,
            displacement=0.0,
            energy_hartree=-0.9,
            execution={
                "state_fingerprint_file": str(archive),
                "ground_energy_hartree": -1.0,
                "energy_evaluations": 1,
            },
        )

    monkeypatch.setattr(service, "_evaluate_builtin_backend", fake_backend)
    evaluation = service.evaluate(np.zeros(3), tag="root-expansion")

    assert attempted == [6, 8]
    assert evaluation.result.execution["state_root_spaces_attempted"] == [6, 8]
    assert evaluation.result.execution["state_root_expansion_count"] == 1
    assert evaluation.result.execution["state_assignment_ambiguous"] is False
