"""The GDV matched stencil must not reuse independently reoriented points."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from benchmarks.trinity_esalci_formic_d3bj.compare import ElectronicPoints, ROUTE
from benchmarks.trinity_esalci_acetic_uracil_d3bj import (
    compare, punch_checkpoint_validation, three_hessian_punch,
)
from matrix_core import load_keymaker_protocol_library
from matrix_trinity import keymaker_esalci_gvpt2


def test_planar_checkpoint_property_frame_recovers_reflection_and_modal_signs() -> None:
    source_dipole = np.array([0.8, 0.5, 0.0])
    source_first = np.array([[0.3, -0.2, 0.4],
                             [0.6, 0.5, -0.1],
                             [0.2, -0.4, 0.7]])
    angle = 0.37
    planar = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                       [np.sin(angle), np.cos(angle), 0.0],
                       [0.0, 0.0, 1.0]])
    reflection = np.diag([1.0, -1.0, -1.0])
    expected_rotation = planar @ reflection
    expected_signs = np.array([-1.0, 1.0, -1.0])
    target_dipole = expected_rotation @ source_dipole
    target_first = expected_rotation @ source_first * expected_signs
    rotation, signs, error = punch_checkpoint_validation._planar_property_frame(
        source_dipole, target_dipole, source_first, target_first,
    )
    np.testing.assert_allclose(rotation, expected_rotation, atol=1e-14)
    np.testing.assert_array_equal(signs, expected_signs)
    assert error < 1e-14


def test_cartesian_gdv_step_uses_one_gaussian_job(monkeypatch) -> None:
    calls = []

    def same_job(name: str) -> dict:
        calls.append(name)
        return {"field_source": "same Gaussian Freq=Anharm job"}

    monkeypatch.setattr(punch_checkpoint_validation, "validate", same_job)
    assert compare.run("acetic_acid", gdv_step=True, cartesian_only=True) == {
        "field_source": "same Gaussian Freq=Anharm job",
    }
    assert calls == ["acetic_acid"]


def test_repeated_cubic_indices_average_distinct_displaced_modes() -> None:
    raw = np.zeros((2, 2, 2))
    raw[0, 0, 1] = 10.0
    raw[0, 1, 0] = raw[1, 0, 0] = 20.0
    cubic = three_hessian_punch._average_distinct_cubic_directions(raw)
    assert cubic[0, 0, 1] == cubic[0, 1, 0] == cubic[1, 0, 0] == 15.0


def test_same_job_gdv_force_field_when_numeric_records_are_available() -> None:
    reference = punch_checkpoint_validation.ROOT / "acetic_acid/reference"
    if not (reference / "pes_punch5.dat").exists():
        pytest.skip("same-job G16.C02 numeric records are not installed")
    report = punch_checkpoint_validation.validate("acetic_acid")
    assert report["point_count"] == 37
    assert report["modal_cubic_max_abs_difference_au"] < 1e-8
    assert report["modal_semidiagonal_quartic_max_abs_difference_au"] < 1e-7
    assert abs(report["first_mode_fundamental_difference_cm"]) < 0.01


def test_checkpoint_energy_index_requires_one_match() -> None:
    values = np.array([0.0, -20.0, -229.0, 15.0])
    assert punch_checkpoint_validation._checkpoint_energy_index(values, -229.0) == 2
    with pytest.raises(ValueError, match="not unique"):
        punch_checkpoint_validation._checkpoint_energy_index(
            np.array([-229.0, 1.0, -229.0]), -229.0,
        )


def test_checkpoint_reader_retains_mixed_quartic_polyad_couplings() -> None:
    values = np.arange(15.0)
    _, quartic = punch_checkpoint_validation._checkpoint_modal_field(values, 2, 0)
    assert quartic[1, 1, 1, 0] == 13.0
    assert quartic[0, 1, 1, 1] == 13.0


def test_fixed_frame_points_have_a_distinct_cache_namespace(tmp_path) -> None:
    xyz_bohr = np.array([[0.0, 0.0, 0.0]])
    xyz_angstrom = xyz_bohr.copy()
    old_key = hashlib.sha256(
        ROUTE.encode() + np.ascontiguousarray(xyz_angstrom).tobytes()
    ).hexdigest()
    cache = tmp_path / "point_cache"
    cache.mkdir()
    np.savez_compressed(
        cache / f"{old_key}.npz", xyz=xyz_angstrom, energy=0.0,
        gradient=np.zeros(3), hessian=np.eye(3),
        dipole_jacobian=np.zeros((3, 3)),
    )

    legacy = ElectronicPoints(tmp_path, xyz_bohr, ("H",), allow_new=False)
    assert legacy.point(xyz_angstrom)["energy"] == 0.0
    fixed = ElectronicPoints(
        tmp_path, xyz_bohr, ("H",), allow_new=False, fixed_frame=True,
    )
    assert "NoSymm" not in fixed.route
    assert fixed.route == legacy.route
    assert fixed.cache_route != legacy.cache_route
    assert fixed.grid_orientation_fixed is False
    with pytest.raises(RuntimeError, match="missing an electronic point"):
        fixed.point(xyz_angstrom)


def test_gdv_frame_keymaker_action_fixes_step_and_requires_provider_contract(
    monkeypatch,
) -> None:
    manifest = load_keymaker_protocol_library().resolve_action(
        "prediction_assignment", "trinity.esalci_gvpt2_ir_gdv_frame",
    )
    assert manifest.protocol_id == "trinity-esalci-gvpt2-ir-gdv-frame.v6"
    assert manifest.action == "run_esalci_gvpt2_gdv_frame_protocol"
    calls = []
    monkeypatch.setattr(
        keymaker_esalci_gvpt2,
        "run_esalci_gvpt2_smith_metric_eckart_protocol",
        lambda **kwargs: calls.append(kwargs),
    )
    run = keymaker_esalci_gvpt2.run_esalci_gvpt2_gdv_frame_protocol
    with pytest.raises(ValueError, match="fixed-frame"):
        run(smith_definition=object())
    with pytest.raises(ValueError, match="0.01 angstrom"):
        run(smith_definition=object(), fixed_cartesian_frame=True,
            step_mass_weighted_angstrom=0.02)
    with pytest.raises(ValueError, match="Hessian-direction"):
        run(smith_definition=object(), fixed_cartesian_frame=True,
            cubic_estimator_policy="hessian_gradient_mean")
    run(smith_definition="smith", fixed_cartesian_frame=True)
    assert calls == [{"smith_definition": "smith", "step_mass_weighted_angstrom": 0.01,
                      "cubic_estimator_policy": "hessian_mean"}]
    run(smith_definition="smith", fixed_cartesian_frame=True,
        force_constant_cutoff_au=3.707425249075197e-5,
        final_force_constant_cutoff_au=0.0)
    assert calls[-1]["force_constant_cutoff_au"] == pytest.approx(3.707425249075197e-5)
    assert calls[-1]["final_force_constant_cutoff_au"] == 0.0
