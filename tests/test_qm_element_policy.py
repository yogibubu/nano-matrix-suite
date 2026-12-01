from __future__ import annotations

import json

import pytest

from matrix_qm import (
    QM_ELEMENT_POLICY_ID,
    QM_ELEMENT_POLICY_SCHEMA,
    QM_ELEMENT_POLICY_VERSION,
    load_qm_element_policy,
    qm_element_policy_schema_path,
    resolve_element_policy,
    validate_qm_element_policy,
)


def test_element_policy_manifest_and_schema_are_packaged() -> None:
    policy = load_qm_element_policy()
    schema = json.loads(qm_element_policy_schema_path().read_text(encoding="utf-8"))

    assert policy.payload["schema"] == QM_ELEMENT_POLICY_SCHEMA
    assert policy.payload["policy_id"] == QM_ELEMENT_POLICY_ID
    assert policy.payload["manifest_version"] == QM_ELEMENT_POLICY_VERSION
    assert len(policy.sha256) == 64
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(policy.to_dict(), schema)


def test_frozen_core_is_resolved_centrally_as_spatial_orbitals() -> None:
    resolved = resolve_element_policy(
        [1, 8, 1, 11, 17],
        frozen_core_required=True,
        core_valence_requested=False,
    )

    assert [atom.canonical_frozen_electrons for atom in resolved.atoms] == [
        0,
        2,
        0,
        10,
        10,
    ]
    assert resolved.total_applied_frozen_electrons == 22
    assert resolved.frozen_core.spatial_orbital_count == 11
    assert resolved.frozen_core.spatial_orbital_indices == tuple(range(11))
    assert resolved.frozen_core.alpha_spatial_orbital_indices == tuple(range(11))
    assert resolved.frozen_core.beta_spatial_orbital_indices == tuple(range(11))
    assert resolved.frozen_core.backend_default_allowed is False


@pytest.mark.parametrize(
    ("atomic_number", "expected_basis", "expected_status"),
    [
        (1, "cc-pVTZ", "companion"),
        (2, "cc-pVTZ", "companion"),
        (3, "cc-pCVTZ", "supported"),
        (4, "cc-pCVTZ", "supported"),
        (5, "cc-pwCVTZ", "supported"),
        (10, "cc-pwCVTZ", "supported"),
        (11, "cc-pCVTZ", "supported"),
        (12, "cc-pCVTZ", "supported"),
        (13, "cc-pwCVTZ", "supported"),
        (18, "cc-pwCVTZ", "supported"),
        (20, "cc-pCVTZ", "supported"),
        (21, "cc-pwCVTZ", "supported"),
        (30, "cc-pwCVTZ", "supported"),
    ],
)
def test_supported_cv_basis_classes(
    atomic_number: int, expected_basis: str, expected_status: str
) -> None:
    resolved = resolve_element_policy(
        [atomic_number],
        frozen_core_required=True,
        core_valence_requested=True,
    )

    assert resolved.core_valence_supported is True
    assert resolved.atoms[0].cv_basis == expected_basis
    assert resolved.atoms[0].cv_basis_status == expected_status


@pytest.mark.parametrize("atomic_number", [19, 31, 36])
def test_unsupported_no_ecp_cv_elements_fail_the_complete_cv_label(
    atomic_number: int,
) -> None:
    resolved = resolve_element_policy(
        [1, atomic_number],
        frozen_core_required=True,
        core_valence_requested=True,
    )

    assert resolved.core_valence_supported is False
    assert resolved.core_valence_status == "unsupported_element_basis"
    assert resolved.unsupported_cv_atomic_numbers == (atomic_number,)


def test_any_ecp_disables_cv_for_the_complete_molecule() -> None:
    resolved = resolve_element_policy(
        [1, 8, 37],
        ecp_mask=[False, False, True],
        frozen_core_required=True,
        core_valence_requested=True,
    )

    assert resolved.any_ecp is True
    assert resolved.core_valence_supported is False
    assert resolved.core_valence_status == ("unsupported_any_ecp_disables_complete_molecular_cv")
    assert resolved.atoms[0].cv_basis == "cc-pVTZ"
    assert resolved.atoms[1].cv_basis == "cc-pwCVTZ"
    assert resolved.atoms[2].cv_basis is None
    assert resolved.atoms[2].applied_frozen_electrons == 0


def test_heavy_karlsruhe_atom_without_ecp_fails_closed() -> None:
    with pytest.raises(ValueError, match="requires an approved ECP"):
        resolve_element_policy(
            [37],
            frozen_core_required=False,
            core_valence_requested=False,
        )


def test_element_policy_rejects_invalid_input_and_manifest_drift() -> None:
    with pytest.raises(ValueError, match="at least one"):
        resolve_element_policy([], frozen_core_required=True, core_valence_requested=False)
    with pytest.raises(ValueError, match="one entry per atom"):
        resolve_element_policy(
            [1, 8],
            ecp_mask=[False],
            frozen_core_required=True,
            core_valence_requested=False,
        )

    payload = load_qm_element_policy().to_dict()
    payload["ecp_contract"]["partial_cv_forbidden"] = False
    with pytest.raises(RuntimeError, match="ECP"):
        validate_qm_element_policy(payload)
