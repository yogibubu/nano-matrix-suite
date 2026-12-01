from __future__ import annotations

from importlib.resources import files

import numpy as np
import pytest

from matrix_zaff import (
    SynthonDescriptor,
    compile_gfnff_synthon_torsion,
    load_gfnff_parameter_bundle,
    synthon_type_key,
    zaff_level,
    zaff_level_manifest,
)


def _descriptor(z: int, charge: float, coordination: float, pi: float) -> SynthonDescriptor:
    return SynthonDescriptor(
        z,
        (
            charge,
            coordination,
            4.0 if pi < 0.2 else 3.0,
            0.76,
            1.2,
            0.5,
            0.1,
            0.05,
            3.0,
            pi,
            0.0,
        ),
    )


def test_zaff_level_manifest_defines_normative_four_state_hierarchy() -> None:
    manifest = zaff_level_manifest()
    assert [item["id"] for item in manifest["levels"]] == ["ZAFF0", "ZAFF1", "ZAFF2", "ZAFF3"]
    assert zaff_level("ZAFF-fast")["id"] == "ZAFF0"
    assert zaff_level("FAST")["id"] == "ZAFF0"
    assert zaff_level("Z0")["id"] == "ZAFF0"
    assert zaff_level("zaff-flex")["id"] == "ZAFF2"
    assert zaff_level("ZAFF-full")["id"] == "ZAFF3"
    from matrix_core import load_architect_zaff_reference_protocol
    reference = load_architect_zaff_reference_protocol()["population"]
    preferred = manifest["electronic_reference"]["preferred"]
    assert preferred["method"] + "/" + preferred["basis"] == reference["preferred_qm"]["method"]
    assert manifest["electronic_reference"]["preferred"]["method"] == "PBE0"
    assert manifest["electronic_reference"]["empirical_fallback"]["qm_calculations_required"] is False



def test_gfnff_bundle_contains_torsional_atomic_priors() -> None:
    if not files("matrix_zaff").joinpath("data/gfnff_reference_v671.npz").is_file():
        pytest.skip("optional GFN-FF reference bundle is not distributed in the lightweight repository")
    bundle = load_gfnff_parameter_bundle()
    assert bundle.torsion_central.shape == (86,)
    assert bundle.torsion_terminal.shape == (86,)
    assert np.all(np.isfinite(bundle.torsion_central))
    assert np.all(np.isfinite(bundle.torsion_terminal))


def test_synthon_torsion_compiles_charge_and_coordination_into_fixed_type_rule() -> None:
    if not files("matrix_zaff").joinpath("data/gfnff_reference_v671.npz").is_file():
        pytest.skip("optional GFN-FF reference bundle is not distributed in the lightweight repository")
    descriptors = (
        _descriptor(1, 0.10, 1.0, 0.0),
        _descriptor(6, -0.10, 4.0, 0.0),
        _descriptor(6, -0.08, 4.0, 0.0),
        _descriptor(1, 0.08, 1.0, 0.0),
    )
    record = compile_gfnff_synthon_torsion(
        descriptors,
        (0, 1, 2, 3),
        central_bond_order=1.0,
        reference_coordinates_angstrom=np.asarray(
            [[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [2.63, 0.0, 0.0], [3.72, 0.1, 0.0]]
        ),
    )
    assert record is not None
    assert record["runtime_parameterization"] == (
        "FOUR_SYNTHON_LOOKUP_NO_SEPARATE_CHARGE_OR_COORDINATION_SCALING"
    )
    assert record["synthon_types"] == [synthon_type_key(item) for item in descriptors]
    assert record["terms"]
    changed = list(descriptors)
    changed[1] = _descriptor(6, -0.30, 4.0, 0.0)
    assert synthon_type_key(changed[1]) != record["synthon_types"][1]
