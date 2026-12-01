from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import write_xyz
from matrix_gui.owner_engines.seraph_workflow import (
    KeymakerSeraphWorkflow,
    seraph_intent,
    seraph_surface_intent,
)
from matrix_seraph import (
    AdsorbateTemplate,
    SERAPH_SURFACE_HANDOFF_SCHEMA,
    SeraphSurfaceBuilder,
    SeraphSurfaceStudyRequest,
    SurfaceCutRequest,
    SurfaceDiffusionRequest,
    SurfaceSite,
    automatic_surface_sites,
    cut_solid_surface,
    write_seraph_surface_study,
)


def _solid() -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    coordinates = np.asarray(
        [
            (x, y, z)
            for z in (0.0, 1.0, 2.0, 3.0)
            for x in (-1.0, 1.0)
            for y in (-1.0, 1.0)
        ]
    )
    return (
        tuple("Si" for _ in coordinates),
        coordinates,
        np.zeros(len(coordinates)),
    )


def _cut():
    elements, coordinates, charges = _solid()
    return cut_solid_surface(
        SurfaceCutRequest(
            elements,
            coordinates,
            charges,
            normal=np.asarray((0.0, 0.0, 1.0)),
            explicit_depth_angstrom=2.2,
            substrate_dielectric=11.7,
            exclusion_gap_angstrom=0.05,
        )
    )


def test_seraph_cuts_a_frozen_finite_surface_above_one_sided_bulk() -> None:
    cut = _cut()

    assert len(cut.elements) == 12
    assert np.min(cut.coordinates_angstrom[:, 2]) == pytest.approx(1.0)
    assert cut.interface_level_angstrom == pytest.approx(0.8)
    assert cut.exposed_level_angstrom == pytest.approx(3.0)
    assert len(cut.surface_atom_indices) == 4
    assert cut.preparation["boundary_conditions"] == "NON_PERIODIC"
    assert cut.preparation["implicit_bulk_side"] == "NEGATIVE"
    assert cut.preparation["energetic_topology_changes"] is False
    assert cut.interface.image_factor == pytest.approx((1.0 - 11.7) / 12.7)


def test_seraph_generates_atop_and_bridge_surface_sites_deterministically() -> None:
    cut = _cut()

    first = automatic_surface_sites(cut)
    second = automatic_surface_sites(cut)

    assert [site.label for site in first] == [site.label for site in second]
    assert sum(site.kind == "atop" for site in first) == 4
    assert any(site.kind == "bridge" for site in first)
    assert all(
        float(site.coordinate_angstrom @ cut.interface.normal)
        == pytest.approx(3.0)
        for site in first
    )


def test_seraph_surface_study_builds_adsorption_and_c2_diffusion_handoff() -> None:
    cut = _cut()
    start = SurfaceSite("left", "custom", np.asarray((-1.0, -1.0, 3.0)))
    end = SurfaceSite("right", "custom", np.asarray((1.0, 1.0, 3.0)))
    adsorbate = AdsorbateTemplate(
        "H",
        ("H",),
        np.zeros((1, 3)),
        np.zeros(1),
    )
    study = SeraphSurfaceBuilder(
        SeraphSurfaceStudyRequest(
            cut,
            adsorbate,
            adsorption_height_angstrom=1.5,
            sites=(start, end),
            diffusion_paths=(SurfaceDiffusionRequest(start, end, images=11),),
        )
    ).build()

    assert len(study.configurations) == 2
    assert len(study.diffusion_paths) == 1
    path = study.diffusion_paths[0]
    assert path.interpolation == "QUINTIC_SMOOTHERSTEP_C2"
    np.testing.assert_allclose(
        path.images_angstrom[0, -1], (-1.0, -1.0, 4.5)
    )
    np.testing.assert_allclose(
        path.images_angstrom[-1, -1], (1.0, 1.0, 4.5)
    )
    first_step = path.images_angstrom[1, -1] - path.images_angstrom[0, -1]
    last_step = path.images_angstrom[-1, -1] - path.images_angstrom[-2, -1]
    np.testing.assert_allclose(first_step, last_step, atol=1.0e-14)
    assert study.handoff["schema"] == SERAPH_SURFACE_HANDOFF_SCHEMA
    assert study.handoff["boundary_conditions"] == "NON_PERIODIC"
    assert study.handoff["implicit_bulk_side"] == "NEGATIVE"
    assert (
        study.handoff["electrostatics"]
        == "GAUSSIAN_ERF_PENETRATION_ALL_PAIRS"
    )
    assert "interfacial_pcm_reaction_field" in study.handoff[
        "zaff_seed_model_overlay"
    ]


def test_seraph_surface_writer_emits_all_configurations_and_diffusion_images(
    tmp_path,
) -> None:
    cut = _cut()
    sites = automatic_surface_sites(cut, include_bridge=False)
    study = SeraphSurfaceBuilder(
        SeraphSurfaceStudyRequest(
            cut,
            AdsorbateTemplate(
                "H2",
                ("H", "H"),
                np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 0.74))),
                np.zeros(2),
            ),
            adsorption_height_angstrom=1.8,
            sites=sites[:2],
            diffusion_paths=(
                SurfaceDiffusionRequest(sites[0], sites[1], images=5),
            ),
        )
    ).build()

    paths = write_seraph_surface_study(study, tmp_path)
    manifest = json.loads((tmp_path / "seraph-surface-study.json").read_text())

    assert manifest["configuration_count"] == 2
    assert manifest["diffusion_path_count"] == 1
    assert len(paths["configuration_paths"]) == 2
    trajectory = (tmp_path / "seraph-diffusion-0001.xyz").read_text()
    assert trajectory.count("reaction_coordinate=") == 5
    assert not list(tmp_path.glob("*.tmp"))


def test_seraph_surface_rejects_a_cut_that_crosses_the_interface_gap() -> None:
    elements, coordinates, charges = _solid()
    with pytest.raises(ValueError, match="depth"):
        SurfaceCutRequest(
            elements,
            coordinates,
            charges,
            normal=np.asarray((0.0, 0.0, 1.0)),
            explicit_depth_angstrom=0.01,
            substrate_dielectric=11.7,
            exclusion_gap_angstrom=0.05,
        )


def test_keymaker_recognizes_and_executes_the_seraph_surface_workflow(
    tmp_path,
) -> None:
    assert seraph_intent("studia un adsorbato su una superficie solida")
    assert seraph_surface_intent("diffusione superficiale con SERAPH")
    elements, coordinates, _charges = _solid()
    solid_path = write_xyz(tmp_path / "solid.xyz", elements, coordinates)
    adsorbate_path = write_xyz(
        tmp_path / "h.xyz",
        ("H",),
        np.zeros((1, 3)),
    )
    workflow = KeymakerSeraphWorkflow(tmp_path)

    assert workflow.answer(
        "SERAPH: studia un adsorbato su una superficie"
    )["seraph"]["stage"] == "surface_solid"
    workflow.update("surface_solid", {"xyz_path": str(solid_path)})
    workflow.update(
        "adsorbate",
        {"label": "H", "xyz_path": str(adsorbate_path)},
    )
    ready = workflow.update(
        "surface_options",
        {
            "normal": [0.0, 0.0, 1.0],
            "explicit_depth_angstrom": 2.2,
            "substrate_dielectric": 11.7,
            "adsorption_height_angstrom": 1.5,
            "maximum_sites": 8,
            "diffusion_images": 5,
        },
    )
    assert ready["stage"] == "ready"
    complete = workflow.update("execute", {})

    assert complete["stage"] == "complete"
    assert complete["workflow_kind"] == "surface"
    assert complete["result"]["configuration_count"] == 8
    route = complete["result"]["handoff"]["environment_route"]
    assert route["goal"] == "surface-interface"
    assert route["owners"] == ["ZAFF", "SENTINEL", "LINK", "CYPHER"]
    assert route["seraph_role"] == "experiment-profile-and-handoff"
    assert complete["result"]["diffusion_path_count"] == 1
    assert Path(complete["result"]["manifest"]).is_file()
