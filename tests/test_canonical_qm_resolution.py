from __future__ import annotations

import json

import pytest

from matrix_qm import (
    CANONICAL_QM_REQUEST_SCHEMA,
    CANONICAL_QM_RUN_SCHEMA,
    BasisAvailabilityUnverified,
    CanonicalBasisSetConfirmationRequired,
    CanonicalQMRequest,
    canonical_qm_request_from_dict,
    canonical_qm_request_schema_path,
    canonical_qm_run_schema_path,
    resolve_canonical_qm_run,
    validate_resolved_canonical_qm_run,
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


def test_resolved_run_is_complete_deterministic_and_schema_valid() -> None:
    first = resolve_canonical_qm_run(_request())
    second = resolve_canonical_qm_run(_request())
    schema = json.loads(canonical_qm_run_schema_path().read_text(encoding="utf-8"))

    assert first.payload["schema"] == CANONICAL_QM_RUN_SCHEMA
    assert first.payload["resolution_status"] == "validation_only"
    assert first.capability_id == "xtb.gfn2.ground.any.v1"
    assert first.manifest_sha256 == second.manifest_sha256
    assert len(first.manifest_sha256) == 64
    assert first.payload["basis"] == {
        "name": "native",
        "availability": "native",
        "source": "backend_native_model",
        "bse_confirmation_required": False,
    }
    assert first.payload["authorities"]["optimizer"] == {
        "protocol_id": "link-sonic-optimizer-v2",
        "manifest_version": "2.15.9",
        "settings_duplicated": False,
    }
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(first.to_dict(), schema)
    validate_resolved_canonical_qm_run(first.to_dict())

    tampered = first.to_dict()
    tampered["scientific_model"]["basis"] = "invented"
    with pytest.raises(RuntimeError, match="hash mismatch"):
        validate_resolved_canonical_qm_run(tampered)


def test_shared_cli_keymaker_request_round_trip_is_strict_and_schema_valid() -> None:
    request = _request()
    payload = request.to_dict()
    schema = json.loads(canonical_qm_request_schema_path().read_text(encoding="utf-8"))

    assert payload["schema"] == CANONICAL_QM_REQUEST_SCHEMA
    assert canonical_qm_request_from_dict(payload) == request
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(payload, schema)

    payload["backend_patch"] = "water-only"
    with pytest.raises(ValueError, match="unknown=backend_patch"):
        canonical_qm_request_from_dict(payload)

    payload = request.to_dict()
    payload["validation_mode"] = "false"
    with pytest.raises(TypeError, match="validation_mode"):
        canonical_qm_request_from_dict(payload)

    payload = request.to_dict()
    payload["ecp_mask"] = ["false", "false", "false"]
    with pytest.raises(TypeError, match="ecp_mask"):
        canonical_qm_request_from_dict(payload)


def test_canonical_ladder_cannot_run_as_production_before_certification() -> None:
    with pytest.raises(RuntimeError, match="not production-certified"):
        resolve_canonical_qm_run(_request(validation_mode=False))


def test_level_semantics_and_candidate_backend_are_resolved_exactly() -> None:
    run = resolve_canonical_qm_run(
        _request(
            level_or_profile="L2",
            backend="pyscf",
            derivative_mode="analytic",
            accelerator="density_fitting",
            platform="linux-x86_64",
            basis_available=True,
            basis_source="pyscf_builtin:def2-TZVP",
        )
    )

    assert run.payload["scientific_model"] == {
        "level_or_profile": "L2",
        "kind": "level",
        "method": "MP2",
        "basis": "def2-TZVP",
        "electronic_state": "ground",
        "spin": "closed_shell",
        "reference": "RHF",
        "state_model": "ground",
        "frozen_core": "mandatory",
    }
    assert run.capability_id == "pyscf.mp2.def2tzvp.rhf.v1"
    assert run.payload["element_policy"]["total_applied_frozen_electrons"] == 2


def test_orca_l2_closed_analytic_and_energy_only_open_shell_resolve_exactly() -> None:
    closed = resolve_canonical_qm_run(
        _request(
            level_or_profile="L2",
            backend="orca",
            derivative_mode="analytic",
            accelerator="rijcosx",
            basis_available=True,
            basis_source="orca_builtin:def2-TZVP",
        )
    )
    assert closed.capability_id == "orca.rimp2.def2tzvp.rhf.fc.v1"
    closed_energy_only = resolve_canonical_qm_run(
        _request(
            level_or_profile="L2",
            backend="orca",
            derivative_mode="link_numerical_energy",
            accelerator="rijcosx",
            basis_available=True,
            basis_source="orca_builtin:def2-TZVP",
        )
    )
    assert closed_energy_only.capability_id == (
        "orca.rimp2.def2tzvp.rhf.fc.energy-only.v1"
    )
    opened = resolve_canonical_qm_run(
        _request(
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
    )
    assert opened.capability_id == "orca.rimp2.def2tzvp.rohf.fc.v1"
    assert opened.payload["scientific_model"]["reference"] == "semicanonical_ROHF"


def test_frozen_core_eom_energy_path_is_not_mislabelled_analytic_gradient() -> None:
    run = resolve_canonical_qm_run(
        _request(
            level_or_profile="L3",
            backend="et",
            electronic_state="excited",
            state_root=1,
            target_state_spin="singlet",
            derivative_mode="link_numerical_energy",
            accelerator="cholesky",
            basis_available=True,
            basis_source="BSE:G94:def2-TZVP",
        )
    )

    assert run.capability_id == "et.eomccsd.def2tzvp.rhf.fc.v1"
    assert run.payload["scientific_model"]["state_model"] == "EE-EOM-CCSD"
    assert run.payload["capability"]["record"]["frozen_core_policy"] == ("mandatory_energy_only")


def test_missing_or_unverified_basis_stops_before_backend_resolution() -> None:
    common = {
        "level_or_profile": "L2",
        "backend": "pyscf",
        "accelerator": "density_fitting",
    }
    with pytest.raises(BasisAvailabilityUnverified, match="was not verified"):
        resolve_canonical_qm_run(_request(**common))
    with pytest.raises(CanonicalBasisSetConfirmationRequired, match="explicit confirmation") as exc:
        resolve_canonical_qm_run(_request(**common, basis_available=False))
    assert exc.value.basis == "def2-TZVP"
    assert exc.value.backend == "pyscf"


def test_unsupported_science_and_backend_combinations_fail_without_substitution() -> None:
    with pytest.raises(RuntimeError, match="unsupported for excited"):
        resolve_canonical_qm_run(
            _request(
                level_or_profile="L2",
                electronic_state="excited",
                state_root=1,
                target_state_spin="singlet",
                basis_available=True,
                basis_source="backend-library",
            )
        )
    with pytest.raises(RuntimeError, match="no method, basis"):
        resolve_canonical_qm_run(
            _request(
                level_or_profile="L2",
                backend="orca",
                accelerator="none",
                basis_available=True,
                basis_source="orca-library",
            )
        )
    with pytest.raises(RuntimeError, match="separate explicitly approved profile"):
        resolve_canonical_qm_run(_request(application_domain="Rydberg_state"))
    with pytest.raises(RuntimeError, match="single-reference"):
        resolve_canonical_qm_run(_request(single_reference_confirmed=False))


def test_any_ecp_blocks_complete_cv_and_never_uses_an_ecp_unsupported_backend() -> None:
    common = {
        "level_or_profile": "L2",
        "backend": "pyscf",
        "atomic_numbers": (1, 37),
        "ecp_mask": (False, True),
        "accelerator": "density_fitting",
        "basis_available": True,
        "basis_source": "pyscf-library-with-Karlsruhe-ECP",
    }
    run = resolve_canonical_qm_run(_request(**common))
    assert run.payload["element_policy"]["any_ecp"] is True
    assert run.payload["capability"]["record"]["ecp_policy"] == "native"

    with pytest.raises(RuntimeError, match="core--valence correction is unsupported"):
        resolve_canonical_qm_run(_request(**common, core_valence_requested=True))


def test_charge_multiplicity_parity_is_checked_before_resolution() -> None:
    with pytest.raises(ValueError, match="parity"):
        resolve_canonical_qm_run(_request(charge=1, multiplicity=1))
