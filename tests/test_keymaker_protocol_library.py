from __future__ import annotations

from copy import deepcopy
import importlib

import pytest

from matrix_core import (
    ARCHITECT_ZAFF_REFERENCE_PROTOCOL_ID,
    ARCHITECT_ZAFF_REFERENCE_SHA256,
    KEYMAKER_PROTOCOL_MANIFEST_SCHEMA,
    load_architect_zaff_reference_protocol,
    resolve_keymaker_protocol,
    load_keymaker_protocol_library,
    validate_keymaker_protocol_manifest,
)


def test_architect_zaff_reference_is_pinned_and_shared_with_field_compiler(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    from matrix_architect import zaff_workflow_contract
    from matrix_core import architect_zaff_reference

    reference = load_architect_zaff_reference_protocol()
    workflow = zaff_workflow_contract()
    assert reference["protocol_id"] == workflow["reference_protocol_id"]
    assert workflow["reference_protocol_id"] == ARCHITECT_ZAFF_REFERENCE_PROTOCOL_ID
    assert workflow["reference_protocol_sha256"] == ARCHITECT_ZAFF_REFERENCE_SHA256
    assert [level["id"] for level in reference["levels"]] == [
        "ZAFF0", "ZAFF1", "ZAFF2", "ZAFF3", "ZAFF4",
    ]
    assert "independent_asymptotic_certification_at_every_ZAFF_zoom_level" in reference["invariants"]
    assert workflow["invariants"]["asymptotic_correctness"].startswith("REQUIRED_INDEPENDENTLY")
    historical = load_architect_zaff_reference_protocol("architect-zaff-hierarchy.v1")
    assert historical["protocol_id"] == "architect-zaff-hierarchy.v1"
    previous = load_architect_zaff_reference_protocol("architect-zaff-hierarchy.v2")
    assert previous["protocol_id"] == "architect-zaff-hierarchy.v2"
    superseded = load_architect_zaff_reference_protocol("architect-zaff-hierarchy.v3")
    assert superseded["protocol_id"] == "architect-zaff-hierarchy.v3"
    previous_reference = load_architect_zaff_reference_protocol(
        "architect-zaff-hierarchy.v4"
    )
    assert previous_reference["protocol_id"] == "architect-zaff-hierarchy.v4"
    unified_predecessor = load_architect_zaff_reference_protocol(
        "architect-zaff-hierarchy.v5"
    )
    assert unified_predecessor["protocol_id"] == "architect-zaff-hierarchy.v5"
    assert reference["population"]["empirical_fallback"]["qm_calculations_required"] is False
    assert reference["levels"][1]["reference_inputs"].endswith(
        "partial_Hessian_information"
    )
    assert reference["nonbonded"]["vdw"] == "ExpPE_only_without_D3_or_D4"
    assert reference["nonbonded"]["channels"] == (
        "separate_switchable_covalent_and_ExpPE_components"
    )
    assert reference["nonbonded"]["new_bond_formation_ExpPE_to_covalent_blending"] == (
        "deferred_not_active"
    )
    assert reference["radial_form_contract"]["all_levels"] == (
        "one_permanent_inverse_distance_stretch_family_from_ZAFF0_onward"
    )
    forged = tmp_path / "data" / "architect_zaff_hierarchy_v7.json"
    forged.parent.mkdir()
    forged.write_text('{"protocol_id":"architect-zaff-hierarchy.v7"}')
    monkeypatch.setattr(architect_zaff_reference.resources, "files", lambda _: tmp_path)
    with pytest.raises(RuntimeError, match="changed in place"):
        load_architect_zaff_reference_protocol()


def test_installed_keymaker_protocol_library_is_complete_and_stable() -> None:
    from matrix_core.protocol_library import EXPECTED_KEYMAKER_PROTOCOL_LIBRARY_SHA256

    library = load_keymaker_protocol_library()
    identifiers = {item.protocol_id for item in library.manifests}
    assert len(library.manifests) == len(identifiers) == 158
    assert "water-referenced-pair-fit.v1" in identifiers
    assert {"lcb26-mp2-harmonic.v1", "lcb26-mp2-harmonic.v2"} <= identifiers
    assert len(library.sha256) == 64
    assert library.sha256 == EXPECTED_KEYMAKER_PROTOCOL_LIBRARY_SHA256
    assert all(item.status == "approved" for item in library.manifests)
    assert all(item.payload["schema"] == KEYMAKER_PROTOCOL_MANIFEST_SCHEMA for item in library.manifests)


def test_keymaker_protocol_resolution_and_dependency_order() -> None:
    harmonic = resolve_keymaker_protocol("lcb26_mp2_harmonic_current")
    assert harmonic.protocol_id == "lcb26-mp2-harmonic.v2"
    assert [item.protocol_id for item in load_keymaker_protocol_library().dependency_order(harmonic.protocol_id)] == [
        "sonic-soop-default.v1",
        "trinity-harmonic-field.v1",
        "lcb26-mp2-harmonic.v2",
    ]
    assert resolve_keymaker_protocol("sonic_soop_default").protocol_id == "sonic-soop-default.v1"
    order = load_keymaker_protocol_library().dependency_order("zaff-sparse-coupling-fit.v1")
    assert [item.protocol_id for item in order] == [
        "sonic-soop-default.v1",
        "zaff-diagonal-harmonic-fit.v1",
        "zaff-sparse-coupling-fit.v1",
    ]
    assert resolve_keymaker_protocol("solution_md").protocol_id == (
        "solution-md-fixed-solute-ellipsoid.v1"
    )
    assert resolve_keymaker_protocol("beyond_pmm").protocol_id == (
        "beyond-pmm-tight-binding.v1"
    )


def test_exact_route_resolution_uses_options() -> None:
    library = load_keymaker_protocol_library()
    isotope = library.resolve("trinity-isotope-deltabvib-acquisition.v1")
    assert isotope.sha256 == "ba0b3bb962d72e9b2538456ca0eb2a553b0a7dedb7574efd458a977113628621"
    for method in ("auto", "isotope_energy_gradient", "parent_analytic_hessian"):
        assert library.resolve_action(
            "prediction_assignment", "trinity.acquire_isotope_deltabvib",
            options={"method": method},
        ).protocol_id == isotope.protocol_id
    diagonal = library.resolve_action(
        "prediction_assignment", "architect.fit_validate_zaff", options={"model": "diagonal"}
    )
    sparse = library.resolve_action(
        "prediction_assignment", "architect.fit_validate_zaff", options={"model": "sparse"}
    )
    assert diagonal.protocol_id == "zaff-diagonal-harmonic-fit.v1"
    assert sparse.protocol_id == "zaff-sparse-coupling-fit.v1"
    dynamics = library.resolve_action(
        "prediction_assignment", "architect.fit_validate_zaff",
        options={"model": "zaff3_dynamics"},
    )
    assert dynamics.protocol_id == "zaff3-dynamics.v1"
    coupled = library.resolve_action(
        "prediction_assignment", "architect.fit_validate_zaff",
        options={"model": "stretch_coupled"},
    )
    assert coupled.protocol_id == "zaff-stretch-coupled-harmonic-fit.v1"
    current = library.resolve_action(
        "prediction_assignment", "architect.fit_validate_zaff",
        options={"model": "geminal_coupled"},
    )
    assert current.protocol_id == "zaff-geminal-coupled-harmonic-fit.v1"
    residual = library.resolve_action(
        "prediction_assignment", "architect.fit_validate_zaff",
        options={"model": "gfn2_residual"},
    )
    assert residual.protocol_id == "zaff-gfn2-residual-fit.v1"
    primitive_residual = library.resolve_action(
        "prediction_assignment", "architect.fit_validate_zaff",
        options={"model": "gfn2_residual_primitive"},
    )
    assert primitive_residual.protocol_id == "zaff-gfn2-residual-fit.v2"
    two_morse = library.resolve_action(
        "prediction_assignment", "architect.fit_validate_zaff",
        options={"model": "gfn2_residual_two_morse"},
    )
    assert two_morse.protocol_id == "zaff-gfn2-residual-fit.v3"
    assert library.resolve_action(
        "prediction_assignment", "architect.fit_validate_zaff",
        options={"model": "gfn2_residual_two_morse_energy_xh"},
    ).protocol_id == "zaff-gfn2-residual-fit.v4"
    from matrix_core import ACTIVE_GFN2_ZAFF_FIT_PROTOCOL_ID, GFN2_ZAFF_FIT_PROTOCOL_IDS

    assert ACTIVE_GFN2_ZAFF_FIT_PROTOCOL_ID == "zaff-gfn2-residual-fit.v4"
    assert {library.resolve(identifier).protocol_id for identifier in GFN2_ZAFF_FIT_PROTOCOL_IDS} == GFN2_ZAFF_FIT_PROTOCOL_IDS
    composite = library.resolve_action(
        "exploitation", "link.optimize_gfn2_zaff",
        options={"backend": "gfn2_zaff_composite"},
    )
    assert composite.protocol_id == "link-gfn2-zaff-composite.v1"
    assert library.resolve_action(
        "exploitation", "link.optimize_gfn2_zaff",
        options={"backend": "gfn2_zaff_composite_two_morse"},
    ).protocol_id == "link-gfn2-zaff-composite.v2"
    definitive_link = library.resolve_action(
        "exploitation", "link.optimize_gfn2_zaff",
        options={"backend": "gfn2_zaff_composite_two_morse_energy_xh"},
    )
    assert definitive_link.protocol_id == "link-gfn2-zaff-composite.v3"
    assert definitive_link.dependencies == ("zaff-gfn2-residual-fit.v4",)
    excited = library.resolve_action(
        "exploitation", "link.optimize_sf_tda", options={"backend": "matrix-gfn2"}
    )
    assert excited.protocol_id == "link-sf-tda-optimization.v1"
    meci = library.resolve_action(
        "exploitation", "link.optimize_sf_tda_meci", options={"backend": "matrix-gfn2"}
    )
    assert meci.protocol_id == "link-sf-tda-meci.v1"
    assert library.resolve_action(
        "exploitation", "fast_xtb.evaluate", options={"backend": "matrix-gfn2"}
    ).protocol_id == "gfn2-fast-xtb-evaluation.v1"
    assert library.resolve_action(
        "prediction_assignment", "sf_tda.evaluate", options={"backend": "matrix-gfn2"}
    ).protocol_id == "gfn2-sf-tda-evaluation.v1"
    differential = library.resolve_action(
        "prediction_assignment",
        "cypher.beyond_pmm_tight_binding",
        options={"backend": "matrix-gfn2"},
    )
    assert differential.protocol_id == "beyond-pmm-tight-binding.v1"
    hdcpt2 = library.resolve_action(
        "prediction_assignment", "vpt2_vci.solve_hdcpt2_gfn2_zaff",
        options={"model": "gfn2_zaff_harmonic_residual"},
    )
    assert hdcpt2.protocol_id == "vpt2-vci-gfn2-zaff-hdcpt2.v1"
    assert hdcpt2.calculation_protocol == "spectroscopy.hdcpt2_gfn2_zaff.v1"
    definitive_hdcpt2 = library.resolve_action(
        "prediction_assignment", "vpt2_vci.solve_hdcpt2_gfn2_zaff",
        options={"model": "gfn2_zaff_harmonic_residual_energy_xh"},
    )
    assert definitive_hdcpt2.protocol_id == "vpt2-vci-gfn2-zaff-hdcpt2.v2"
    assert definitive_hdcpt2.dependencies == ("zaff-gfn2-residual-fit.v4",)


def test_exact_manifests_and_calculation_atlas_have_identical_routes() -> None:
    library = load_keymaker_protocol_library()
    from matrix_core import load_calculation_protocol_atlas

    atlas = load_calculation_protocol_atlas()
    for manifest in library.manifests:
        for route in manifest.routes:
            calculation = atlas.resolve_keymaker_action(
                route.menu, route.action, options=route.option_equals
            )
            assert calculation.protocol_id == manifest.calculation_protocol


def test_manifest_rejects_owner_escape_and_weakened_change_policy() -> None:
    payload = resolve_keymaker_protocol("zaff-diagonal-harmonic-fit.v1").to_dict()
    escaped = deepcopy(payload)
    escaped["implementation"]["owner_api"] = "matrix_trinity.harmonic_field"
    with pytest.raises(RuntimeError, match="escapes its scientific owner"):
        validate_keymaker_protocol_manifest(escaped)
    weakened = deepcopy(payload)
    weakened["change_policy"] = "edit_in_place"
    with pytest.raises(RuntimeError, match="weakened"):
        validate_keymaker_protocol_manifest(weakened)


def test_every_registered_owner_action_exists() -> None:
    for manifest in load_keymaker_protocol_library().manifests:
        module = importlib.import_module(manifest.owner_api)
        assert callable(getattr(module, manifest.action))


@pytest.mark.parametrize(
    ("flag", "owner_api", "arguments"),
    [
        ("--sparks-response", "matrix_sparks.response_cli", ["response.npz", "screened.npz"]),
        (
            "--sparks-photoelectron",
            "matrix_sparks.photoelectron_cli",
            ["--continuum", "continuum.npz", "--nuclear", "nuclear.npz",
             "--photon-energies-ev", "21.2", "--output", "lines.npz"],
        ),
    ],
)
def test_sparks_protocol_delegates_to_registered_owner(monkeypatch, flag, owner_api, arguments):
    from matrix_gui.keymaker_cli import run

    calls = []
    monkeypatch.setattr(importlib.import_module(owner_api), "main", calls.append)
    assert run([flag, *arguments]) == 0
    assert calls == [arguments]


def test_thermal_rovibrational_delegates_saved_request(monkeypatch, tmp_path, capsys):
    from matrix_gui.keymaker_cli import run
    from matrix_rovib import thermal_rovibrational_workflow

    calls = []

    def owner(request):
        calls.append(request)
        return {"schema": "matrix.lock.thermal_rovibrational_result.v1"}

    monkeypatch.setattr(thermal_rovibrational_workflow, "run_thermal_rovibrational_workflow", owner)
    request = tmp_path / "thermal.json"
    assert run(["--thermal-rovibrational", str(request)]) == 0
    assert calls == [request]
    assert "matrix.lock.thermal_rovibrational_result.v1" in capsys.readouterr().out
