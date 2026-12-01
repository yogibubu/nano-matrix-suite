from pathlib import Path

import numpy as np
import pytest

from matrix_chem import read_geometry
from matrix_smith.runtime.gicforge_python import (
    MAX_NORMALIZED_SONIC_CONDITION,
    _coordinate_b_rank,
    _normalized_coordinate_b_condition,
    build_gicforge_python_model,
)


ROOT = Path(__file__).resolve().parents[1]
STEP1 = ROOT / "tests" / "fixtures" / "lcb26_sonic_step1"


@pytest.mark.parametrize(
    ("name", "source"),
    (
        (
            "tryptophan",
            ROOT
            / "data"
            / "lcb26"
            / "l1_geometries"
            / "records"
            / "00423_tryptophan_371eba09a9.xyz",
        ),
        (
            "uridine",
            ROOT
            / "data"
            / "lcb26"
            / "l1_geometries"
            / "records"
            / "00430_uridine_0fff4603e1.xyz",
        ),
    ),
)
def test_lcb26_sonic_chart_remains_full_rank_after_first_optimization_step(
    name: str,
    source: Path,
) -> None:
    reference = read_geometry(source)
    displaced = read_geometry(STEP1 / f"{name}.xyz")
    assert displaced.atoms == reference.atoms

    model = build_gicforge_python_model(
        reference.atoms,
        reference.coordinates_angstrom,
        local_salc=True,
        xy3_torsions=True,
        xy2_torsions=True,
        separate_exocyclic_torsions=True,
    )

    assert model.diagnostics["condition_accepted"] is True
    assert _coordinate_b_rank(model.coordinates, displaced.coordinates_angstrom) == model.target_rank
    displaced_condition = _normalized_coordinate_b_condition(
        model.coordinates,
        displaced.coordinates_angstrom,
    )
    assert displaced_condition > 0.0
    assert displaced_condition < float("inf")
    if name == "uridine":
        # The consolidated cyclic chart is no longer merely full rank beyond
        # the old advisory threshold: it remains inside the canonical SONIC
        # conditioning gate after the recorded first step.
        assert displaced_condition < MAX_NORMALIZED_SONIC_CONDITION


@pytest.mark.parametrize(
    "record",
    (
        "00500_artemisinine_dpcs3_22787af267.xyz",
        "00501_artemisinine_pdb_df45070aef.xyz",
    ),
)
def test_artemisinine_peroxide_chart_is_complete_and_stable(record: str) -> None:
    geometry = read_geometry(ROOT / "data" / "lcb26" / "l1_geometries" / "records" / record)
    model = build_gicforge_python_model(
        geometry.atoms,
        geometry.coordinates_angstrom,
        local_salc=True,
        xy3_torsions=True,
        xy2_torsions=True,
        separate_exocyclic_torsions=True,
    )
    peroxide_stretches = {
        primitive.atoms
        for coordinate in model.primitive_candidates
        for _coefficient, primitive in coordinate.terms
        if primitive.kind == "bond"
        and geometry.atoms[primitive.atoms[0]] == "O"
        and geometry.atoms[primitive.atoms[1]] == "O"
    }
    displaced = geometry.coordinates_angstrom + np.random.default_rng(20260822).normal(
        scale=1.0e-4,
        size=geometry.coordinates_angstrom.shape,
    )

    assert peroxide_stretches
    assert len(model.coordinates) == model.target_rank
    assert _coordinate_b_rank(model.coordinates, geometry.coordinates_angstrom) == model.target_rank
    assert _coordinate_b_rank(model.coordinates, displaced) == model.target_rank
    assert np.isfinite(_normalized_coordinate_b_condition(model.coordinates, displaced))
