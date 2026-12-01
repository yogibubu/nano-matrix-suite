from __future__ import annotations

import pytest

from matrix_gaussian import (
    GaussianRoutePolicyError,
    create_gaussian_route_override,
    gaussian_route_policy_manifest,
    gaussian_route_violations,
    validate_gaussian_route_policy,
    validate_gaussian_route_transformation,
)


def test_gaussian_route_policy_manifest_is_frozen():
    payload = gaussian_route_policy_manifest()

    assert payload["schema"] == "matrix.gaussian.route-policy.v2"
    assert payload["version"] == "2.0.0"
    assert payload["default_action"] == "reject"
    assert payload["change_policy"] == "new_manifest_version_and_explicit_approval"
    assert set(payload["forbidden_rules"]) == {"nosymm", "tight"}
    assert payload["override_policy"]["non_overridable_rules"] == ["nosymm"]


@pytest.mark.parametrize(
    ("route", "rule"),
    (
        ("#p HF/STO-3G Force NoSymm", "nosymm"),
        ("#p HF/STO-3G Symmetry=None", "nosymm"),
        ("#p HF/STO-3G Symm=Off", "nosymm"),
        ("#p HF/STO-3G SCF=Tight", "tight"),
        ("#p HF/STO-3G SCF=(XQC,VeryTight)", "tight"),
        ("#p HF/STO-3G Opt=(Tight,MaxCycle=50)", "tight"),
        ("#p HF/STO-3G TightSCF", "tight"),
    ),
)
def test_gaussian_route_policy_recognizes_forbidden_aliases(route, rule):
    assert gaussian_route_violations(route) == {rule}
    with pytest.raises(GaussianRoutePolicyError, match=rule):
        validate_gaussian_route_policy(route)


def test_gaussian_route_override_is_rule_specific_and_route_bound():
    route = "#p HF/STO-3G Force SCF=Tight"
    override = create_gaussian_route_override(
        route,
        allow_tight=True,
        reason="Explicit reproducibility check requested by the user",
    )

    validate_gaussian_route_policy(route, override=override)
    with pytest.raises(GaussianRoutePolicyError, match="exact route"):
        validate_gaussian_route_policy(route + " Pop=Full", override=override)


def test_nosymm_cannot_be_overridden():
    route = "#p HF/STO-3G Force NoSymm"
    with pytest.raises(GaussianRoutePolicyError, match="permanently forbidden"):
        create_gaussian_route_override(
            route, allow_nosymm=True, reason="legacy compatibility",
        )
    tight = create_gaussian_route_override(
        "#p HF/STO-3G SCF=Tight", allow_tight=True,
        reason="tight convergence",
    )
    with pytest.raises(GaussianRoutePolicyError, match="permanently forbidden"):
        validate_gaussian_route_policy(route, override=tight)


def test_gaussian_route_transformation_cannot_introduce_forbidden_rules():
    with pytest.raises(GaussianRoutePolicyError, match="introduced"):
        validate_gaussian_route_transformation(
            "#p HF/STO-3G Force",
            "#p HF/STO-3G Force NoSymm",
        )


def test_gaussian_route_policy_does_not_confuse_unrelated_keywords():
    route = "#p PBE0/def2-TZVPP EmpiricalDispersion=GD3BJ"

    assert gaussian_route_violations(route) == frozenset()
    validate_gaussian_route_policy(route)
