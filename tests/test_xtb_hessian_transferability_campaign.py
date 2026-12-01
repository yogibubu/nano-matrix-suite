from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LCB26 = ROOT / "data" / "lcb26"
CAMPAIGN = ROOT / "benchmarks" / "xtb_hessian_transferability" / "campaign.v1.json"
FIT = ROOT / "benchmarks" / "xtb_hessian_transferability" / "fit" / "transferable_fit.v2.json"


def _row(identifier: str) -> dict:
    index = json.loads((LCB26 / "enriched" / "index.json").read_text(encoding="utf-8"))
    matches = [item for item in index["records"] if item["identifier"] == identifier]
    assert len(matches) == 1
    return matches[0]


def _parent(identifier: str) -> dict:
    row = _row(identifier)
    return json.loads((LCB26 / row["record_path"]).read_text(encoding="utf-8"))


def _harmonic_record(parent: dict) -> dict:
    matches = [
        item
        for item in parent.get("vibro_rotational_records", ())
        if item.get("method") == "MP2" and item.get("basis") == "def2-TZVP"
    ]
    assert len(matches) == 1
    return json.loads((LCB26 / matches[0]["path"]).read_text(encoding="utf-8"))


def test_transferability_campaign_uses_disjoint_whole_molecule_splits() -> None:
    payload = json.loads(CAMPAIGN.read_text(encoding="utf-8"))
    cases = payload["cases"]
    identifiers = [case["lcb26_identifier"] for case in cases]
    assert len(identifiers) == len(set(identifiers))
    assert {case["split"] for case in cases} == {
        "train",
        "validation",
        "external_validation",
    }
    for case in cases:
        row = _row(case["lcb26_identifier"])
        assert row["charge"] == 0
        assert row["multiplicity"] == 1
        assert row["open_shell"] is False
        assert row["atom_count"] == case["atoms"]
        assert (ROOT / case["geometry"]).is_file()


def test_completed_campaign_hessians_are_linked_and_certified() -> None:
    payload = json.loads(CAMPAIGN.read_text(encoding="utf-8"))
    completed = [case for case in payload["cases"] if case.get("status") == "COMPLETE"]
    # The source campaign explicitly contains pending calculations. Validate
    # every completed artifact without certifying the unfinished campaign.
    assert completed
    assert all(case.get("status") in {"COMPLETE", "PENDING"} for case in payload["cases"])
    assert {case["id"] for case in completed}.isdisjoint(
        case["id"] for case in payload["cases"] if case.get("status") == "PENDING"
    )
    for case in completed:
        parent = _parent(case["lcb26_identifier"])
        assert parent["electronic_level"]["method"] == "PBE0"
        record = _harmonic_record(parent)
        assert record["target_quantity"].endswith("not experimental fundamentals")
        assert record["cartesian_hessian"]["dimension"] == 3 * case["atoms"]
        assert (ROOT / case["harmonic_record"]).is_file()


def test_water_record_is_keymaker_authorized_and_has_no_imaginary_mode() -> None:
    record = _harmonic_record(_parent("LCB26:PCS2:water"))
    assert record["provenance"]["entrypoint"] == "KEYMAKER"
    assert len(record["provenance"]["launch_plan_sha256"]) == 64
    assert record["harmonic_validation"]["negative_modes_below_minus_10_cm-1"] == 0
    assert record["harmonic_frequencies_cm-1"] == [1613.4858, 3818.8656, 3946.0192]


def test_furan_record_certifies_the_frozen_keymaker_protocol() -> None:
    record = _harmonic_record(_parent("LCB26:PCS2:furan"))
    provenance = record["provenance"]
    assert provenance["keymaker_protocol_id"] == "lcb26-mp2-harmonic.v1"
    assert len(provenance["keymaker_protocol_sha256"]) == 64
    assert record["harmonic_validation"]["negative_modes_below_minus_10_cm-1"] == 0


def test_water_link_xtb_fit_input_is_resident_and_self_consistent() -> None:
    record_path = (
        ROOT / "benchmarks/xtb_hessian_transferability/artifacts/water/record.json"
    )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    hessian = json.loads(
        (ROOT / record["artifacts"]["cartesian_hessian"]["path"]).read_text(
            encoding="utf-8"
        )
    )
    observables = json.loads(
        (ROOT / record["artifacts"]["scaling_observables"]["path"]).read_text(
            encoding="utf-8"
        )
    )

    assert record["protocol"]["id"] == "lcb26-link-xtb-harmonic.v1"
    assert hessian["source_schema"] == "matrix-gfn2/sycart-hessian-result/v2"
    assert hessian["rigid_coordinates_excluded"] == 6
    assert observables["backend"] == "LINK-XTB/MATRIX-GFN2"
    assert observables["charge_model"] == "GFN2-SCC"
    assert observables["bond_order_model"] == "Mayer"
    assert len(observables["charges_electron"]) == 3


def test_transferable_fit_uses_whole_molecule_plateau_and_self_consistent_terms() -> None:
    payload = json.loads(FIT.read_text(encoding="utf-8"))
    selection = payload["selection"]
    assert payload["schema"] == "matrix.architect.xtb_hessian_corpus_fit.v3"
    assert selection["plateau_detected"] is True
    assert any(label.startswith("bond_order:") for label in selection["labels"])
    assert any(label.startswith("scc:") for label in selection["labels"])
    assert not any(label.startswith("atom_role:") for label in selection["labels"])
    assert selection["factor_count"] == 9
    assert "hydrogen:XH" in selection["labels"]
    assert payload["hydrogen_role_audit"]["selected"] == "hydrogen:XH"
    assert set(payload["hydrogen_role_audit"]["rejected"]) == {
        "hydrogen:HXH", "hydrogen:SOOP_H"
    }
    assert set(payload["split_molecules"]) == {
        "train", "validation", "external_validation"
    }
    assert "saccharin" not in payload["split_molecules"]["train"]
    assert payload["model"]["descriptor_source"].startswith("same-state LINK-XTB")
    assert payload["model"]["atom_type_policy"].startswith("forbidden")
