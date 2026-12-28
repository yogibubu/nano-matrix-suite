from __future__ import annotations

import json

import numpy as np
import pytest

from matrix_architect import (
    EsalciSamplingCandidate,
    IncrementalSparseZaffFit,
    ZaffOperationalFieldContract,
    certify_zaff_observables,
    load_zaff_operational_field,
    require_zaff_consumer,
    select_esalci_acquisition_points,
    write_zaff_operational_field,
)
from matrix_architect.protocol import ZaffFieldLevel
from matrix_architect.zaff_certification import certify_zaff_promotion
from matrix_architect.zaff_pruning import (
    ZaffPruningCandidate,
    certify_zaff3_spectroscopic_coverage,
    prune_zaff_terms,
)


def test_observable_certification_uses_gauge_invariant_mode_subspaces() -> None:
    angle = 0.71
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    reference_modes = np.eye(3)
    predicted_modes = np.eye(3)
    predicted_modes[:, :2] = predicted_modes[:, :2] @ rotation
    certificate = certify_zaff_observables(
        purpose="spectroscopy",
        reference_geometry_angstrom=np.zeros((1, 3)),
        predicted_geometry_angstrom=np.full((1, 3), 0.001),
        reference_frequencies_cm=[1000.0, 1000.0, 3000.0],
        predicted_frequencies_cm=[1000.2, 999.8, 3000.4],
        reference_modes=reference_modes,
        predicted_modes=predicted_modes,
        mode_subspaces=((0, 1), (2,)),
        reference_x_matrix_cm=np.eye(3),
        predicted_x_matrix_cm=np.eye(3) + 0.01,
        reference_fundamentals_cm=[990.0, 991.0, 2950.0],
        predicted_fundamentals_cm=[990.2, 990.8, 2950.3],
    )
    assert certificate.passed
    assert certificate.metrics["minimum_mode_subspace_overlap"] == pytest.approx(1.0)


def test_kinetics_certificate_fails_on_final_barrier_not_derivative_noise() -> None:
    certificate = certify_zaff_observables(
        purpose="kinetics",
        reference_geometry_angstrom=np.zeros((1, 3)),
        predicted_geometry_angstrom=np.zeros((1, 3)),
        reference_frequencies_cm=[800.0],
        predicted_frequencies_cm=[800.1],
        reference_modes=[[1.0]],
        predicted_modes=[[-1.0]],
        reference_barrier_kj_mol=20.0,
        predicted_barrier_kj_mol=22.0,
        reference_path_curvatures=[1.0, 2.0, 1.0],
        predicted_path_curvatures=[1.0, 2.0, 1.0],
    )
    assert not certificate.passed
    assert certificate.failures == ("barrier_error_kj_mol",)


def test_zaff3_promotion_requires_passed_final_observable_certificate() -> None:
    observable = certify_zaff_observables(
        purpose="spectroscopy",
        reference_geometry_angstrom=np.zeros((1, 3)),
        predicted_geometry_angstrom=np.zeros((1, 3)),
        reference_frequencies_cm=[1000.0],
        predicted_frequencies_cm=[1000.0],
        reference_modes=[[1.0]],
        predicted_modes=[[1.0]],
        reference_x_matrix_cm=[[1.0]],
        predicted_x_matrix_cm=[[1.0]],
        reference_fundamentals_cm=[990.0],
        predicted_fundamentals_cm=[990.0],
    )
    pruning = prune_zaff_terms((ZaffPruningCandidate("term", True, 1.0, 0.2),))
    coverage = certify_zaff3_spectroscopic_coverage(
        1, cubic_indices=((0, 0, 0),), quartic_indices=((0, 0, 0, 0),)
    )
    diagnostics = {
        "asymptotically_correct": True,
        "compact_support_c4": True,
        "condition_number": 10.0,
        "gradient_max_hartree_per_bohr": 0.0,
        "zaff2_parent_immutable": True,
        "lam_valleys_complete": True,
        "independent_validation_points": 1,
        "pruning_report": pruning.to_dict(),
        "spectroscopic_coverage": coverage.to_dict(),
    }
    rejected = certify_zaff_promotion("ZAFF2", "ZAFF3", diagnostics)
    accepted = certify_zaff_promotion(
        "ZAFF2", "ZAFF3", diagnostics, observable_certificate=observable.to_dict()
    )
    assert rejected.failures == ("observable_certificate",)
    assert accepted.passed
    without_coverage = dict(diagnostics)
    without_coverage.pop("spectroscopic_coverage")
    incomplete = certify_zaff_promotion(
        "ZAFF2", "ZAFF3", without_coverage,
        observable_certificate=observable.to_dict(),
    )
    assert incomplete.failures == ("spectroscopic_coverage",)


def test_esalci_sampling_closes_lam_families_and_symmetry_orbits() -> None:
    candidates = (
        EsalciSamplingCandidate(
            "torsion-0", [1.0, 0.0], 0.1, 0.1,
            coordinate_family="TORSION", orbit_id="torsion-orbit", is_lam_scan_anchor=True,
        ),
        EsalciSamplingCandidate(
            "torsion-symmetry-copy", [-1.0, 0.0], 9.0, 9.0,
            coordinate_family="TORSION", orbit_id="torsion-orbit", is_lam_scan_anchor=True,
        ),
        EsalciSamplingCandidate("stretch", [0.0, 1.0], 1.0, 1.0),
        EsalciSamplingCandidate("parallel", [2.0, 0.0], 0.9, 0.9),
    )
    selected = select_esalci_acquisition_points(
        candidates,
        maximum_points=2,
        esalci_contract_hash="a" * 64,
        metric=np.diag([2.0, 1.0]),
    )
    assert [item["point_id"] for item in selected] == ["torsion-0", "stretch"]
    assert selected[0]["selection_reason"] == "LAM_SCAN_ANCHOR"
    assert all(item["esalci_contract_hash"] == "a" * 64 for item in selected)


def test_sparse_incremental_fit_matches_one_shot_and_preserves_fixed_parent() -> None:
    fit = IncrementalSparseZaffFit(
        ("parent", "cubic", "quartic"), fixed_coefficients={"parent": 2.0}
    )
    fit.add_block(
        "single-coordinate",
        (
            {"parent": 1.0, "cubic": 1.0},
            {"parent": 1.0, "quartic": 1.0},
        ),
        (5.0, 6.0),
    )
    fit.add_block(
        "pair-coordinate",
        ({"parent": 1.0, "cubic": 1.0, "quartic": 1.0},),
        (9.0,),
    )
    result = fit.solve()
    assert result.coefficient_map == pytest.approx(
        {"parent": 2.0, "cubic": 3.0, "quartic": 4.0}
    )
    assert result.numerical_rank == 2
    assert result.residual_norm < 1.0e-10


def _field() -> ZaffOperationalFieldContract:
    return ZaffOperationalFieldContract(
        field_id="glycine-I-ZAFF3",
        level=ZaffFieldLevel.THREE,
        atoms=("C", "H"),
        reference_geometry_angstrom=((0.0, 0.0, 0.0), (1.1, 0.0, 0.0)),
        esalci_definition_sha256="a" * 64,
        esalci_basis_sha256="b" * 64,
        gaussian_charges=(
            {"atom": 0, "charge": -0.1, "width": 0.8},
            {"atom": 1, "charge": 0.1, "width": 0.7},
        ),
        bond_orders=({"atoms": [0, 1], "mayer": 1.0},),
        bonded_terms=({"id": "R-0-1", "family": "inverse_r"},),
        nonbonded_terms=({"family": "exp-PE", "scope": "all_pairs"},),
        switch_functions=({"id": "R-0-1", "kind": "quintic"},),
        electronic_provenance={"method": "PBE0", "basis": "def2-SVP"},
        fit_policy={"space": "ESALC-I", "baseline_subtraction": "ZAFF2"},
        pruning_policy={"catalog": True, "spectral_rescue": True},
        certificates=({"schema": "test", "passed": True},),
        runtime_payload={"energy_unit": "hartree", "gradient": "analytic"},
    )


def test_operational_contract_round_trip_is_fingerprinted_and_consumer_complete(tmp_path) -> None:
    field = _field()
    path = tmp_path / "field.zaff-operational.json"
    write_zaff_operational_field(path, field)
    loaded = load_zaff_operational_field(path)
    assert loaded.sha256 == field.sha256
    assert loaded.consumers == ("LINK", "TRINITY", "SENTINEL", "KINETICS")
    for consumer in ("LINK", "TRINITY", "SENTINEL", "KINETICS"):
        assert require_zaff_consumer(loaded, consumer).sha256 == field.sha256
    changed = json.loads(path.read_text())
    changed["runtime_payload"]["energy_unit"] = "kcal/mol"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_zaff_operational_field(path)
