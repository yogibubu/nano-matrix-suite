from __future__ import annotations

import pytest

from matrix_architect.protocol import (
    GeometrySource,
    ZaffFieldLevel,
    ZaffProtocolManifest,
)
from matrix_core.keymaker_protocol import validate_zaff_promotion_chain
from matrix_architect.zaff_certification import certify_zaff_promotion
from matrix_architect.zaff_ladder import load_zaff_ladder_report
from matrix_architect.zaff_pruning import (
    ZaffPruningCandidate,
    ZaffPruningPolicy,
    ZaffSpectroscopicPruningPolicy,
    ZaffSpectroscopicTerm,
    certify_zaff3_spectroscopic_coverage,
    fit_pruned_zaff_surface,
    prune_zaff_spectroscopic_terms,
    prune_zaff_terms,
)
from matrix_qm.surface_fit import ArchitectLinearFitProblem


def _manifest(**overrides):
    values = {
        "molecule_id": "glycine-I",
        "geometry_source": GeometrySource.LCB25,
        "geometry_hash": "g" * 64,
        "synthon_hash": "s" * 64,
        "cm5_provenance": {"kind": "CM5"},
        "mayer_provenance": {
            "kind": "MAYER",
            "total_source": "QM_APOC_MAYER_MATRIX",
            "component_source": "ORACLE_SYNTHON_DECOMPOSITION",
        },
        "available_levels": (ZaffFieldLevel.ZERO,),
        "primitive_contract_hash": "p" * 64,
        "sonic_contract_hash": "c" * 64,
        "ring_contract_hash": "r" * 64,
        "acceptance_diagnostics": {
            "charge_conservation": True,
            "topology_synthon_identity": True,
            "derivative_checks": "PENDING",
        },
    }
    values.update(overrides)
    return ZaffProtocolManifest(**values)


def test_protocol_requires_monotonic_levels_and_provenance() -> None:
    assert _manifest().to_dict()["schema"].endswith(".v2")
    with pytest.raises(ValueError, match="monotonically"):
        _manifest(available_levels=(ZaffFieldLevel.ZERO, ZaffFieldLevel.TWO, ZaffFieldLevel.ONE))
    with pytest.raises(ValueError, match="CM5"):
        _manifest(cm5_provenance={})


def test_targeted_qm_requires_frozen_baseline_metadata() -> None:
    with pytest.raises(ValueError, match="geometry_hash"):
        _manifest(
            targeted_qm_calculations=(
                {"geometry_mode": "L0_RIGID", "terms": ["torsion"]},
            )
        )


def test_promoted_manifest_requires_passed_adjacent_certificate() -> None:
    diagnostics = {
        "asymptotically_correct": True,
        "compact_support_c4": True,
        "condition_number": 20.0,
        "gradient_max_hartree_per_bohr": 1.0e-10,
        "frequency_rms_cm": 3.0,
        "minimum_mode_overlap": 0.90,
        "pareto_selected": True,
    }
    certificate = certify_zaff_promotion("ZAFF0", "ZAFF1", diagnostics)
    manifest = _manifest(
        available_levels=(ZaffFieldLevel.ZERO, ZaffFieldLevel.ONE),
        qm_geometry_available=True,
        promotion_certifications=(certificate.to_dict(),),
    )
    assert manifest.to_dict()["active_level"] == "ZAFF1"
    with pytest.raises(ValueError, match="promotion certificate"):
        _manifest(
            available_levels=(ZaffFieldLevel.ZERO, ZaffFieldLevel.ONE),
            qm_geometry_available=True,
        )


def test_keymaker_requires_complete_adjacent_promotion_chain() -> None:
    certificates = tuple({
        "schema": "matrix.architect.zaff_promotion_certification.v1",
        "source_level": f"ZAFF{index - 1}", "target_level": f"ZAFF{index}",
        "passed": True, "diagnostics": {}, "thresholds": {}, "failures": [],
    } for index in range(1, 4))
    accepted = validate_zaff_promotion_chain("ZAFF3", certificates)
    assert [item["target_level"] for item in accepted] == ["ZAFF1", "ZAFF2", "ZAFF3"]
    with pytest.raises(ValueError, match="adjacent promotion certificates"):
        validate_zaff_promotion_chain("ZAFF3", certificates[:-1])
    assert ZaffFieldLevel.FAST is ZaffFieldLevel.ZERO


def test_glycine_ladder_is_complete_and_keymaker_certified() -> None:
    report = load_zaff_ladder_report(
        "data/certification/glycine_zaff_ladder_v1.json"
    )
    assert [item["level"] for item in report.levels] == [
        "ZAFF0", "ZAFF1", "ZAFF2", "ZAFF3", "ZAFF4"
    ]
    assert report.levels[2]["frequency_rms_cm"] == pytest.approx(0.0872)
    assert all(item["passed"] for item in report.promotion_certifications)


def test_pruning_combines_catalog_x_matrix_and_independent_holdouts() -> None:
    policy = ZaffPruningPolicy(
        maximum_stiffness_ratio=20.0,
        minimum_x_matrix_impact_cm=0.05,
        posterior_rescue_x_matrix_impact_cm=0.20,
    )
    report = prune_zaff_terms(
        (
            ZaffPruningCandidate("mandatory", False, 100.0, 0.0, mandatory=True),
            ZaffPruningCandidate("catalog", True, 2.0, 0.10),
            ZaffPruningCandidate("rescued", False, 100.0, 0.25),
            ZaffPruningCandidate(
                "small",
                True,
                2.0,
                0.01,
                holdout_energy_delta_kj_mol=(0.01, -0.01),
                holdout_frequency_delta_cm=(0.2, -0.1),
                holdout_intensity_relative_delta=(0.005, -0.004),
            ),
        ),
        policy=policy,
    )
    assert report.retained == ("mandatory", "catalog", "rescued")
    assert report.rescued_by_spectrum == ("rescued",)
    assert report.rejected == ("small",)
    assert report.passed


def test_pruning_fails_closed_when_removed_terms_break_holdout_gate() -> None:
    report = prune_zaff_terms(
        (
            ZaffPruningCandidate(
                "unsafe",
                True,
                1.0,
                0.0,
                holdout_frequency_delta_cm=(2.0,),
            ),
        )
    )
    assert not report.passed


def test_pruning_report_is_an_operational_zaff2_promotion_gate() -> None:
    report = prune_zaff_terms(
        (ZaffPruningCandidate("kept", True, 1.0, 0.20),)
    )
    diagnostics = {
        "asymptotically_correct": True,
        "compact_support_c4": True,
        "condition_number": 10.0,
        "gradient_max_hartree_per_bohr": 1.0e-10,
        "hessian_relative_error": 1.0e-10,
        "frequency_rms_cm": 0.01,
        "minimum_mode_overlap": 0.9999,
        "imaginary_mode_mismatch_count": 0,
        "pruning_report": report.to_dict(),
    }
    certificate = certify_zaff_promotion("ZAFF1", "ZAFF2", diagnostics)
    assert certificate.passed
    failed = certify_zaff_promotion(
        "ZAFF1", "ZAFF2", {**diagnostics, "pruning_report": {**report.to_dict(), "passed": False}}
    )
    assert failed.failures == ("pruning_report",)


def test_pruning_is_applied_to_the_operational_surface_fit() -> None:
    problem = ArchitectLinearFitProblem(
        coefficient_labels=("keep", "drop"),
        design_matrix=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        observations=[2.0, 7.0, 2.0],
    )
    result = fit_pruned_zaff_surface(
        problem,
        (
            ZaffPruningCandidate("keep", True, 1.0, 0.20),
            ZaffPruningCandidate("drop", True, 1.0, 0.0),
        ),
    )
    assert result.fit.coefficient_map["keep"] == pytest.approx(2.0)
    assert result.fit.coefficient_map["drop"] == 0.0
    assert result.fit.metadata["zaff_pruning"]["rejected"] == ["drop"]


def test_spectroscopic_pruning_protects_resonances_and_certifies_full_change() -> None:
    terms = (
        ZaffSpectroscopicTerm("fiii", 3, (0, 0, 0), 0.0, diagonal=True),
        ZaffSpectroscopicTerm("fermi", 3, (0, 1, 1), 0.0, active_resonance=True),
        ZaffSpectroscopicTerm("weak3", 3, (0, 1, 2), 0.004),
        ZaffSpectroscopicTerm("dd", 4, (0, 0, 1, 1), 0.0, active_resonance=True),
        ZaffSpectroscopicTerm("strong4", 4, (0, 0, 2, 2), 0.7),
        ZaffSpectroscopicTerm("weak4", 4, (0, 1, 2, 3), 0.0),
    )
    report = prune_zaff_spectroscopic_terms(
        terms, fundamental_changes_cm=(0.2, -0.4, 0.1)
    )
    assert report.passed
    assert report.retained == ("fiii", "fermi", "dd", "strong4")
    assert report.protected_resonances == ("fermi", "dd")
    assert report.rejected == ("weak3", "weak4")
    failed = prune_zaff_spectroscopic_terms(
        terms,
        fundamental_changes_cm=(0.0, 1.1),
        policy=ZaffSpectroscopicPruningPolicy(),
    )
    assert not failed.passed


def test_spectroscopic_pruning_combines_chemical_and_stiffness_priors() -> None:
    terms = (
        ZaffSpectroscopicTerm("allowed", 3, (0, 0, 1), 0.2),
        ZaffSpectroscopicTerm(
            "catalog_rejected", 3, (0, 1, 2), 2.0, catalog_allowed=False
        ),
        ZaffSpectroscopicTerm(
            "scale_rejected", 4, (0, 0, 1, 1), 2.0, stiffness_ratio=40.0
        ),
        ZaffSpectroscopicTerm(
            "resonant_rescue", 3, (0, 1, 2), 0.0,
            catalog_allowed=False, stiffness_ratio=40.0, active_resonance=True,
        ),
    )
    report = prune_zaff_spectroscopic_terms(
        terms, fundamental_changes_cm=(0.1, -0.2)
    )
    assert report.retained == ("allowed", "resonant_rescue")
    assert report.rejected_by_prior == ("catalog_rejected", "scale_rejected")
    assert report.protected_resonances == ("resonant_rescue",)


def test_zaff3_spectroscopic_coverage_fails_closed() -> None:
    cubic = [
        (i, j, k) for i in range(3) for j in range(i, 3) for k in range(j, 3)
    ]
    quartic = [
        (i, j, k, l)
        for i in range(3)
        for j in range(i, 3)
        for k in range(j, 3)
        for l in range(k, 3)
        if len({i, j, k, l}) <= 2
    ]
    complete = certify_zaff3_spectroscopic_coverage(
        3, cubic_indices=cubic, quartic_indices=quartic
    )
    assert complete.passed
    assert complete.expected_cubic_count == 10
    assert complete.expected_semidiagonal_quartic_count == 12

    missing = certify_zaff3_spectroscopic_coverage(
        3, cubic_indices=cubic[:-1], quartic_indices=quartic, fit_rank=21,
        parameter_count=22,
    )
    assert not missing.passed
    assert missing.missing_cubic == ((2, 2, 2),)
    assert missing.fit_rank == 21
