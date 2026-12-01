from __future__ import annotations

from copy import deepcopy
import json

import pytest

from matrix_qm import (
    QM_CAPABILITY_REGISTRY_SCHEMA,
    QM_CAPABILITY_REGISTRY_V2_ID,
    QM_CAPABILITY_REGISTRY_V2_SCHEMA,
    QM_CAPABILITY_REGISTRY_V2_VERSION,
    ScientificCapabilityKey,
    backend_capability_registry,
    load_qm_capability_registry_v2,
    qm_capability_registry_v2_schema_path,
    validate_qm_capability_registry_v2,
)


def _xtb_key(**updates: object) -> ScientificCapabilityKey:
    values: dict[str, object] = {
        "backend": "xtb",
        "method": "GFN2-xTB",
        "basis": "native",
        "electronic_state": "ground",
        "spin": "closed_shell",
        "reference": "GFN2-xTB",
        "state_model": "ground",
        "charge": 0,
        "multiplicity": 1,
        "frozen_core_policy": "not_applicable",
        "ecp_policy": "not_applicable",
        "derivative": "gradient",
        "derivative_mode": "analytic",
        "accelerator": "none",
        "platform": "macos-arm64",
        "require_production": True,
    }
    values.update(updates)
    return ScientificCapabilityKey(**values)  # type: ignore[arg-type]


def test_exact_capability_registry_and_schema_are_packaged() -> None:
    registry = load_qm_capability_registry_v2()
    schema = json.loads(qm_capability_registry_v2_schema_path().read_text(encoding="utf-8"))

    assert registry.payload["schema"] == QM_CAPABILITY_REGISTRY_V2_SCHEMA
    assert registry.payload["registry_id"] == QM_CAPABILITY_REGISTRY_V2_ID
    assert registry.payload["manifest_version"] == QM_CAPABILITY_REGISTRY_V2_VERSION
    assert registry.payload["selection_policy"] == "exact_full_key_fail_closed"
    assert len(registry.sha256) == 64
    assert len({record.capability_id for record in registry.records}) == len(registry.records)
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(registry.to_dict(), schema)


def test_registry_contains_only_approved_open_or_free_backends() -> None:
    registry = load_qm_capability_registry_v2()

    assert {record.backend for record in registry.records} <= {
        "xtb",
        "pyscf",
        "et",
        "orca",
        "psi4",
    }
    serialized = json.dumps(registry.to_dict()).casefold()
    for excluded in ("gaussian", "g16", "gdv", "molpro", "cfour", "mrcc"):
        assert excluded not in serialized
    assert {record.backend for record in registry.records if record.production_enabled} == {"xtb"}


def test_exact_full_key_resolves_without_method_or_basis_substitution() -> None:
    registry = load_qm_capability_registry_v2()

    capability = registry.resolve_exact(_xtb_key())
    assert capability.capability_id == "xtb.gfn2.ground.any.v1"

    with pytest.raises(RuntimeError, match="unsupported exact QM capability"):
        registry.resolve_exact(_xtb_key(basis="STO-3G"))
    with pytest.raises(RuntimeError, match="unsupported exact QM capability"):
        registry.resolve_exact(_xtb_key(derivative_mode="link_numerical_energy"))


def test_documented_candidates_require_explicit_validation_mode() -> None:
    registry = load_qm_capability_registry_v2()
    key = ScientificCapabilityKey(
        backend="pyscf",
        method="MP2",
        basis="def2-TZVP",
        electronic_state="ground",
        spin="closed_shell",
        reference="RHF",
        state_model="ground",
        charge=0,
        multiplicity=1,
        frozen_core_policy="mandatory_supported",
        ecp_policy="native",
        derivative="gradient",
        derivative_mode="analytic",
        accelerator="density_fitting",
        platform="linux-x86_64",
        require_production=False,
    )

    capability = registry.resolve_exact(key)
    assert capability.payload["certification"] == "documented_candidate"
    with pytest.raises(RuntimeError, match="production mode"):
        registry.resolve_exact(
            ScientificCapabilityKey(
                **{
                    **key.__dict__,
                    "require_production": True,
                }
            )
        )


def test_orca_l2_closed_and_open_shell_contracts_are_exact() -> None:
    registry = load_qm_capability_registry_v2()

    closed = registry.resolve_exact(
        ScientificCapabilityKey(
            backend="orca",
            method="MP2",
            basis="def2-TZVP",
            electronic_state="ground",
            spin="closed_shell",
            reference="RHF",
            state_model="ground",
            charge=0,
            multiplicity=1,
            frozen_core_policy="mandatory_supported",
            ecp_policy="native",
            derivative="gradient",
            derivative_mode="analytic",
            accelerator="rijcosx",
            platform="macos-arm64",
            require_production=False,
        )
    )
    opened = registry.resolve_exact(
        ScientificCapabilityKey(
            backend="orca",
            method="MP2",
            basis="def2-TZVP",
            electronic_state="ground",
            spin="open_shell",
            reference="semicanonical_ROHF",
            state_model="ground",
            charge=0,
            multiplicity=2,
            frozen_core_policy="mandatory_supported",
            ecp_policy="native",
            derivative="gradient",
            derivative_mode="link_numerical_energy",
            accelerator="rijcosx",
            platform="macos-arm64",
            require_production=False,
        )
    )
    closed_energy_only = registry.resolve_exact(
        ScientificCapabilityKey(
            backend="orca",
            method="MP2",
            basis="def2-TZVP",
            electronic_state="ground",
            spin="closed_shell",
            reference="RHF",
            state_model="ground",
            charge=0,
            multiplicity=1,
            frozen_core_policy="mandatory_supported",
            ecp_policy="native",
            derivative="gradient",
            derivative_mode="link_numerical_energy",
            accelerator="rijcosx",
            platform="macos-arm64",
            require_production=False,
        )
    )

    assert closed.capability_id == "orca.rimp2.def2tzvp.rhf.fc.v1"
    assert closed_energy_only.capability_id == (
        "orca.rimp2.def2tzvp.rhf.fc.energy-only.v1"
    )
    assert opened.capability_id == "orca.rimp2.def2tzvp.rohf.fc.v1"
    assert opened.payload["state_vectors"] == "ROHF_orbitals"
    assert "no UMP2 substitution" in opened.payload["note"]
    assert "independent SCF" in opened.payload["note"]


def test_energy_only_high_level_contracts_cannot_claim_analytic_gradients() -> None:
    registry = load_qm_capability_registry_v2()

    for capability_id in (
        "et.eomccsd.def2tzvp.rhf.fc.v1",
        "pyscf.fno_ccsdt.def2tzvpp.rhf.v1",
        "orca.dlpno_ccsdt1.def2tzvpp.rhf.v1",
        "orca.rimp2.def2tzvp.rhf.fc.energy-only.v1",
        "orca.rimp2.def2tzvp.rohf.fc.v1",
    ):
        capability = registry.by_id(capability_id)
        assert capability.derivative_mode("gradient") == "link_numerical_energy"
        assert capability.derivative_mode("hessian") == "unavailable"


def test_registry_rejects_governance_and_scientific_drift() -> None:
    payload = load_qm_capability_registry_v2().to_dict()
    payload["records"][0]["backend"] = "gaussian"
    with pytest.raises(RuntimeError, match="backend"):
        validate_qm_capability_registry_v2(payload)

    payload = load_qm_capability_registry_v2().to_dict()
    payload["records"][1]["production_enabled"] = True
    with pytest.raises(RuntimeError, match="uncertified"):
        validate_qm_capability_registry_v2(payload)

    payload = load_qm_capability_registry_v2().to_dict()
    record = next(item for item in payload["records"] if item["id"].startswith("et.eomccsd"))
    record["derivatives"]["gradient"] = "analytic"
    with pytest.raises(RuntimeError, match="gradient contract"):
        validate_qm_capability_registry_v2(payload)


def test_v2_loading_does_not_mutate_the_historical_v1_registry() -> None:
    legacy = backend_capability_registry()
    snapshot = deepcopy(legacy)

    load_qm_capability_registry_v2()

    assert legacy == snapshot
    assert legacy["schema"] == QM_CAPABILITY_REGISTRY_SCHEMA
