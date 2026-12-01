from __future__ import annotations

import json

import pytest

import matrix_link.canonical_adapter as canonical_adapter
from matrix_link import (
    acquire_canonical_modal_hessian,
    canonical_backend_adapter_schema_path,
    load_canonical_backend_adapter_registry,
    plan_canonical_backend_adapter,
)
from matrix_qm import (
    CanonicalQMRequest,
    load_qm_capability_registry_v2,
    resolve_canonical_qm_run,
)


def _request(**updates: object) -> CanonicalQMRequest:
    values: dict[str, object] = {
        "level_or_profile": "PRE0",
        "backend": "xtb",
        "electronic_state": "ground",
        "spin": "closed_shell",
        "state_root": None,
        "target_state_spin": None,
        "charge": 0,
        "multiplicity": 1,
        "atomic_numbers": (1, 8, 1),
        "ecp_mask": (False, False, False),
        "derivative": "gradient",
        "derivative_mode": "analytic",
        "accelerator": "none",
        "platform": "macos-arm64",
        "application_domain": "ordinary_neutral",
        "single_reference_confirmed": True,
        "basis_available": None,
        "basis_source": None,
        "core_valence_requested": False,
        "validation_mode": True,
    }
    values.update(updates)
    return CanonicalQMRequest(**values)  # type: ignore[arg-type]


def _resolved(**updates: object) -> dict[str, object]:
    return resolve_canonical_qm_run(_request(**updates)).to_dict()


def test_adapter_registry_covers_exact_capabilities_and_validates_schema() -> None:
    adapters = load_canonical_backend_adapter_registry()
    capabilities = load_qm_capability_registry_v2()
    schema = json.loads(canonical_backend_adapter_schema_path().read_text(encoding="utf-8"))

    assert {item["capability_id"] for item in adapters.payload["records"]} == {
        item.capability_id for item in capabilities.records
    }
    assert adapters.payload["governance"]["molecule_specific_patches"] is False
    assert adapters.payload["governance"]["backend_specific_optimizer_patches"] is False
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(adapters.payload, schema)


def test_certified_xtb_mapping_builds_the_existing_link_point_boundary() -> None:
    plan = plan_canonical_backend_adapter(_resolved())

    assert plan.executable is True
    assert plan.validation_execution is False
    assert plan.point_adapter == "matrix_link.scan:xTB"
    assert plan.backend_spec is not None
    assert plan.backend_spec.name == "xtb"
    assert plan.backend_spec.method == "GFN2-xTB"
    assert plan.backend_spec.properties == ("energy", "gradient")
    assert plan.backend_spec.resolution["capability_id"] == plan.capability_id


def test_uncertified_adapter_requires_both_validation_manifest_and_explicit_gate() -> None:
    run = _resolved(
        level_or_profile="L0",
        backend="pyscf",
        basis_available=True,
        basis_source="pyscf_builtin:STO-3G",
    )

    blocked = plan_canonical_backend_adapter(run)
    enabled = plan_canonical_backend_adapter(run, allow_uncertified_validation=True)

    assert blocked.executable is False
    assert enabled.executable is True
    assert enabled.validation_execution is True
    assert enabled.backend_spec is not None
    assert enabled.backend_spec.name == "pyscf"
    assert enabled.backend_spec.method == "HF"


def test_pyscf_l1_mapping_carries_the_shared_dispersion_contract() -> None:
    run = _resolved(
        level_or_profile="L1",
        backend="pyscf",
        derivative_mode="composed_analytic",
        basis_available=True,
        basis_source="pyscf_builtin:def2-SVP",
    )

    plan = plan_canonical_backend_adapter(run, allow_uncertified_validation=True)

    assert plan.executable is True
    assert plan.backend_spec is not None
    assert plan.backend_spec.method == "PBE0"
    assert plan.backend_spec.basis == "def2-SVP"
    assert plan.backend_spec.dispersion_contract == "pbe0-d3bj-atm-v1"


def test_pyscf_l1_open_shell_mapping_preserves_roks_reference() -> None:
    run = _resolved(
        level_or_profile="L1",
        backend="pyscf",
        spin="open_shell",
        multiplicity=2,
        atomic_numbers=(8, 1),
        ecp_mask=(False, False),
        derivative_mode="composed_analytic",
        basis_available=True,
        basis_source="pyscf_builtin:def2-SVP",
    )

    plan = plan_canonical_backend_adapter(run, allow_uncertified_validation=True)

    assert plan.executable is True
    assert plan.engine_reference == "ROKS"
    assert plan.backend_spec is not None
    assert plan.backend_spec.reference == "ROKS"
    assert plan.backend_spec.multiplicity == 2


def test_mapping_only_backend_never_becomes_executable_by_request() -> None:
    run = _resolved(
        level_or_profile="L2",
        backend="pyscf",
        basis_available=True,
        basis_source="pyscf_builtin:def2-TZVP",
        accelerator="density_fitting",
    )

    plan = plan_canonical_backend_adapter(run, allow_uncertified_validation=True)

    assert plan.adapter_status == "mapping_only"
    assert plan.executable is False
    assert plan.backend_spec is None
    assert plan.blockers == ("explicit_frozen_orbital_writer_and_verification",)


def test_orca_l2_closed_shell_mapping_is_manifest_driven() -> None:
    run = _resolved(
        level_or_profile="L2",
        backend="orca",
        derivative_mode="analytic",
        accelerator="rijcosx",
        basis_available=True,
        basis_source="orca_builtin:def2-TZVP",
    )

    plan = plan_canonical_backend_adapter(run, allow_uncertified_validation=True)

    assert plan.executable is True
    assert plan.validation_execution is True
    assert plan.engine_method == "RI-MP2"
    assert plan.engine_reference == "RHF"
    assert plan.engine_route == "RHF RIJCOSX FrozenCore def2/J def2-TZVP/C"
    assert plan.backend_spec is not None
    assert plan.backend_spec.route == plan.engine_route
    assert plan.backend_spec.method == "RI-MP2"
    assert plan.backend_spec.reference == "RHF"
    assert plan.backend_spec.freeze_core is True
    assert plan.backend_spec.gradient_mode == "analytic"


def test_orca_l2_closed_energy_only_mapping_requests_no_backend_gradient() -> None:
    run = _resolved(
        level_or_profile="L2",
        backend="orca",
        derivative_mode="link_numerical_energy",
        accelerator="rijcosx",
        basis_available=True,
        basis_source="orca_builtin:def2-TZVP",
    )

    plan = plan_canonical_backend_adapter(run, allow_uncertified_validation=True)

    assert plan.capability_id == "orca.rimp2.def2tzvp.rhf.fc.energy-only.v1"
    assert plan.executable is True
    assert plan.backend_spec is not None
    assert plan.backend_spec.gradient_mode == "numerical"
    assert plan.backend_spec.properties == ("energy",)
    assert plan.backend_spec.freeze_core is True
    assert plan.backend_spec.scf_convergence == {
        "energy_tolerance": 1.0e-10,
        "orbital_gradient_tolerance": 1.0e-7,
        "diis_error_tolerance": 1.0e-8,
    }
    assert plan.backend_spec.restart_reuse_for_displacements is True


def test_orca_l2_open_shell_energy_only_mapping_preserves_rohf() -> None:
    run = _resolved(
        level_or_profile="L2",
        backend="orca",
        spin="open_shell",
        multiplicity=2,
        atomic_numbers=(8, 1),
        ecp_mask=(False, False),
        derivative_mode="link_numerical_energy",
        accelerator="rijcosx",
        basis_available=True,
        basis_source="orca_builtin:def2-TZVP",
    )

    plan = plan_canonical_backend_adapter(run, allow_uncertified_validation=True)

    assert plan.capability_id == "orca.rimp2.def2tzvp.rohf.fc.v1"
    assert plan.executable is True
    assert plan.engine_reference == "semicanonical_ROHF"
    assert plan.engine_route == "ROHF RIJCOSX FrozenCore def2/J def2-TZVP/C"
    assert plan.backend_spec is not None
    assert plan.backend_spec.reference == "semicanonical_ROHF"
    assert plan.backend_spec.gradient_mode == "numerical"
    assert plan.backend_spec.properties == ("energy",)
    assert plan.backend_spec.freeze_core is True
    assert plan.backend_spec.scf_convergence == {
        "energy_tolerance": 1.0e-10,
        "orbital_gradient_tolerance": 1.0e-7,
        "diis_error_tolerance": 1.0e-8,
    }
    assert plan.backend_spec.restart_reuse_for_displacements is False


def test_excited_et_mapping_preserves_state_and_frozen_core_contract() -> None:
    run = _resolved(
        level_or_profile="L3",
        backend="et",
        electronic_state="excited",
        state_root=2,
        target_state_spin="singlet",
        derivative_mode="link_numerical_energy",
        accelerator="cholesky",
        basis_available=True,
        basis_source="BSE:G94:def2-TZVP",
    )

    plan = plan_canonical_backend_adapter(run, allow_uncertified_validation=True)

    assert plan.executable is True
    assert plan.engine_method == "CCSD"
    assert plan.state_following == "strict_APOC_root_expansion_then_displacement_halving"
    assert plan.backend_spec is not None
    assert plan.backend_spec.electronic_state == 2
    assert plan.backend_spec.excited_states == 6
    assert plan.backend_spec.state_spin == "singlet"
    assert plan.backend_spec.state_tracking == "apoc"
    assert plan.backend_spec.freeze_core is True
    assert plan.backend_spec.gradient_mode == "numerical"
    assert plan.backend_spec.properties == ("energy",)


def test_canonical_modal_hessian_reuses_the_single_link_engine(monkeypatch) -> None:
    run = _resolved(
        level_or_profile="L3",
        backend="et",
        derivative="hessian",
        derivative_mode="modal_finite_difference_analytic_gradient",
        accelerator="cholesky",
        basis_available=True,
        basis_source="BSE:G94:def2-TZVP",
    )
    captured: dict[str, object] = {}

    def fake_acquire(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return {"schema": "matrix.link.modal_hessian_result.v2"}

    monkeypatch.setattr(canonical_adapter, "acquire_modal_hessian", fake_acquire)
    result = acquire_canonical_modal_hessian(
        "molecule.xyzin",
        run_dir="modal-run",
        resolved_run=run,
        curvatures_hartree_per_q2=(0.1, 0.2, 0.3),
        curvature_floor_hartree_per_q2=0.01,
        allow_uncertified_validation=True,
        workers=2,
        backend_processors=3,
    )

    assert result["schema"] == "matrix.link.modal_hessian_result.v2"
    kwargs = captured["kwargs"]
    assert kwargs["property_source"] == "cartesian-gradient"
    assert kwargs["curvature_source"] == "resolved_canonical_lower_level_hessian"
    assert kwargs["verify_step_convergence"] is True
    assert kwargs["totally_symmetric_only"] is True
    assert kwargs["workers"] == 2
    assert captured["args"] == ("molecule.xyzin",)
    assert kwargs["backend"].processors == 3


def test_adapter_rejects_a_tampered_resolved_run() -> None:
    run = _resolved()
    run["request"]["backend"] = "pyscf"  # type: ignore[index]

    with pytest.raises(RuntimeError, match="hash mismatch"):
        plan_canonical_backend_adapter(run)
