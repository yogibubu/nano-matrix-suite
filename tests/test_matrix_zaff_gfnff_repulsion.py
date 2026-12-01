from __future__ import annotations

import numpy as np
import pytest

from matrix_architect import (
    GfnffPreparedBondLayer,
    GfnffPreparedRepulsionLayer,
    compile_gfnff_migration_model,
    compile_zaff_seed_model,
)
from matrix_zaff import GFNFFRepulsionModel, GFNFFRepulsionSession
from matrix_zaff.gfnff_repulsion import (
    _python_energy_gradient,
    _python_hessian_vector,
)
from matrix_zaff.native_kernels import (
    gfnff_repulsion_energy_gradient,
    gfnff_repulsion_hessian_vector,
    native_zaff_build_info,
)


def _model() -> GFNFFRepulsionModel:
    return GFNFFRepulsionModel(
        bonded_pairs=np.asarray(((0, 1), (1, 2), (2, 3))),
        bonded_amplitudes_hartree_bohr=np.asarray((1.8, 2.1, 1.9)),
        bonded_exponents_per_bohr3over2=np.asarray((0.7, 0.8, 0.75)),
        nonbonded_amplitude_factors=np.asarray((0.7, 1.1, 1.2, 0.8)),
        nonbonded_exponent_factors=np.asarray((0.9, 1.0, 1.1, 0.95)),
        nonbonded_class_codes=np.asarray((1, 2, 3, 1)),
        scale_override_pairs=np.asarray(((0, 3),)),
        scale_override_values=np.asarray((0.6290 * 0.7080,)),
        nonbonded_cutoff_bohr=8.0,
    )


def _coordinates() -> np.ndarray:
    return np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.8, 0.1, 0.0),
            (3.4, 0.8, -0.2),
            (5.0, 0.2, 0.5),
        )
    )


def test_exact_repulsion_gradient_and_hvp_match_finite_differences(monkeypatch):
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    session = GFNFFRepulsionSession(_model(), neighbor_skin_bohr=1.0)
    coordinates = _coordinates()
    direction = np.asarray(
        ((0.12, -0.08, 0.03), (-0.04, 0.05, 0.09), (0.02, -0.07, 0.06), (-0.1, 0.1, -0.18))
    )
    result = session.evaluate(coordinates)
    step = 2.0e-5
    plus = session.evaluate(coordinates + step * direction)
    minus = session.evaluate(coordinates - step * direction)
    directional = (plus.energy_hartree - minus.energy_hartree) / (2.0 * step)
    assert directional == pytest.approx(
        result.gradient_hartree_per_bohr @ direction.reshape(-1), abs=2.0e-9
    )
    product = session.hessian_vector_product(coordinates, direction)
    reference = (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr) / (2.0 * step)
    np.testing.assert_allclose(product, reference, atol=2.0e-8, rtol=2.0e-8)
    assert result.bonded_pair_count == 3
    assert result.nonbonded_pair_count == 3


def test_native_repulsion_matches_python_reference():
    if not native_zaff_build_info()["available"]:
        pytest.skip("optional ZAFF native extension was not built")
    model = _model()
    coordinates = _coordinates()
    candidates = np.asarray(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)), dtype=np.intp)
    nonbonded, amplitudes, exponents = model.nonbonded_parameters(candidates)
    pairs = np.concatenate((model.bonded_pairs, nonbonded))
    amplitudes = np.concatenate((model.bonded_amplitudes_hartree_bohr, amplitudes))
    exponents = np.concatenate((model.bonded_exponents_per_bohr3over2, exponents))
    direction = np.arange(12, dtype=float).reshape(4, 3) / 50.0
    energy, gradient = _python_energy_gradient(coordinates, pairs, amplitudes, exponents)
    native_energy, native_gradient, count = gfnff_repulsion_energy_gradient(
        coordinates, pairs, amplitudes, exponents
    )
    assert count == len(pairs)
    assert native_energy == pytest.approx(energy, abs=2.0e-14)
    np.testing.assert_allclose(native_gradient, gradient, atol=2.0e-14)
    reference_product = _python_hessian_vector(coordinates, pairs, amplitudes, exponents, direction)
    native_product, count = gfnff_repulsion_hessian_vector(
        coordinates, pairs, amplitudes, exponents, direction
    )
    assert count == len(pairs)
    np.testing.assert_allclose(native_product, reference_product, atol=3.0e-14)


def test_repulsion_session_reuses_sparse_verlet_candidates(monkeypatch):
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    session = GFNFFRepulsionSession(_model(), neighbor_skin_bohr=1.0)
    session.evaluate(_coordinates())
    session.evaluate(_coordinates() + 1.0e-3)
    assert session.neighbor_list.rebuild_count == 1
    assert session.neighbor_list.reuse_count == 1
    assert session.parameter_rebuild_count == 1


def test_repulsion_parameters_follow_cutoff_crossings_inside_verlet_skin():
    from dataclasses import replace

    model = replace(_model(), nonbonded_cutoff_bohr=5.1)
    session = GFNFFRepulsionSession(model, neighbor_skin_bohr=1.0)
    xyz = _coordinates()
    first = session.evaluate(xyz)
    moved = xyz.copy()
    moved[3, 0] += 0.2
    result = session.evaluate(moved)
    reference = GFNFFRepulsionSession(model).evaluate(moved)
    assert result.nonbonded_pair_count == first.nonbonded_pair_count - 1
    assert session.neighbor_list.rebuild_count == 1
    assert session.parameter_rebuild_count == 2
    assert result.energy_hartree == reference.energy_hartree
    np.testing.assert_array_equal(result.gradient_hartree_per_bohr, reference.gradient_hartree_per_bohr)


def test_architect_compiles_both_repulsion_families_fail_closed():
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.75, 0.0, 0.0)))
    seed = compile_zaff_seed_model(("H", "H"), coordinates)
    bonds = GfnffPreparedBondLayer(
        bonds=((0, 1),),
        amplitudes_hartree=np.asarray((-0.2,)),
        exponents_per_bohr2=np.asarray((0.8,)),
        reference_distances_bohr=np.asarray((1.42,)),
    )
    repulsion = GfnffPreparedRepulsionLayer(
        bonded_pairs=((0, 1),),
        bonded_amplitudes_hartree_bohr=np.asarray((1.7583,)),
        bonded_exponents_per_bohr3over2=np.asarray((0.9,)),
        nonbonded_amplitude_factors=np.asarray((0.65, 0.65)),
        nonbonded_exponent_factors=np.asarray((0.8, 0.8)),
        nonbonded_class_codes=np.asarray((1, 1)),
    )
    model = compile_gfnff_migration_model(seed, bonds, repulsion=repulsion)
    assert model["gfnff_repulsion"]["pair_storage"] == ("SPARSE_VERLET_PLUS_TOPOLOGY_BONDS")
    assert model["gfnff_repulsion"]["derivative_storage"] == "MATRIX_FREE"
    assert model["gfnff_migration"]["implemented_term_families"] == [
        "bond",
        "bonded_repulsion",
        "nonbonded_repulsion",
    ]
    assert model["gfnff_migration"]["calculator_ready"] is False
