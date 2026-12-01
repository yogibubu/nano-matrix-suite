from __future__ import annotations

from matrix_oracle import (
    AuxiliaryContactProviderSettings,
    ORACLE_CHEMICAL_PERCEPTION_POLICIES,
    chemical_perception_policy_manifest,
    validate_chemical_perception_policies,
)


def test_policy_manifest_has_family_specific_contacts_and_provenance() -> None:
    validate_chemical_perception_policies()
    families = {item.family for item in ORACLE_CHEMICAL_PERCEPTION_POLICIES}
    assert {
        "HYDROGEN_BOND",
        "DATIVE_CONTACT",
        "STRUCTURAL_LIGAND_CONTACT",
        "TETREL_BOND",
        "PNICTOGEN_BOND",
        "CHALCOGEN_BOND",
        "HALOGEN_BOND",
    }.issubset(families)
    manifest = chemical_perception_policy_manifest()
    assert manifest["owner"] == "ORACLE"
    assert manifest["rank_tolerances_owner"] == "SMITH"
    assert len(manifest["sha256"]) == 64
    assert all(item.provider and item.provider_version for item in ORACLE_CHEMICAL_PERCEPTION_POLICIES)


def test_contact_settings_expose_independent_family_thresholds() -> None:
    settings = AuxiliaryContactProviderSettings(
        family_maximum_rho_vdw=(
            ("HYDROGEN_BOND", 0.98),
            ("HALOGEN_BOND", 1.04),
        ),
        family_minimum_confidence=(
            ("HYDROGEN_BOND", 0.30),
            ("HALOGEN_BOND", 0.25),
        ),
    )
    assert settings.maximum_rho_for("HYDROGEN_BOND") == 0.98
    assert settings.maximum_rho_for("HALOGEN_BOND") == 1.04
    assert settings.minimum_confidence_for("HYDROGEN_BOND") == 0.30


def test_primary_multicenter_policy_can_never_be_a_vdw_pseudobond() -> None:
    policy = next(
        item
        for item in ORACLE_CHEMICAL_PERCEPTION_POLICIES
        if item.family == "PRIMARY_MULTICENTER_HYPEREDGE"
    )
    assert "never vdW pseudobonds" in policy.applicability
    assert "REQUIRE_TRANSITION" in policy.fallback
