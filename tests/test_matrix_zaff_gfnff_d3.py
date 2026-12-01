from __future__ import annotations

import numpy as np
import pytest

from matrix_architect import (
    GfnffPreparedBondLayer,
    GfnffPreparedCoordinationLayer,
    GfnffPreparedD3Layer,
    GfnffPreparedEEQLayer,
    GfnffPreparedRepulsionLayer,
    compile_gfnff_migration_model,
    compile_zaff_seed_model,
)
from matrix_zaff import GFNFFD3Model, GFNFFD3Session


def _coordinates() -> np.ndarray:
    return np.asarray(
        (
            (0.0, 0.0, 0.0),
            (2.1, 0.2, -0.1),
            (4.0, -0.4, 0.3),
            (5.7, 0.5, -0.2),
        )
    )


def _model() -> GFNFFD3Model:
    pairs = np.asarray(
        ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        dtype=np.intp,
    )
    return GFNFFD3Model(
        atomic_numbers=np.asarray((1, 6, 6, 1)),
        zeta_factors=np.asarray((0.92, 1.08, 1.04, 0.97)),
        sqrt_z_r4_over_r2=np.asarray((2.0, 3.1, 3.1, 2.0)),
        reference_cn_by_atomic_number={
            1: np.asarray((0.0, 1.0)),
            6: np.asarray((2.0, 4.0)),
        },
        reference_c6_by_pair={
            (1, 1): np.asarray(((2.0, 2.4), (2.4, 3.0))),
            (1, 6): np.asarray(((4.0, 5.2), (4.8, 6.1))),
            (6, 6): np.asarray(((8.0, 9.5), (9.5, 12.0))),
        },
        coordination_pairs=pairs,
        coordination_radii_bohr=np.full(len(pairs), 2.5),
        dispersion_pairs=pairs,
    )


def test_d3_dynamic_cn_gradient_and_hvp_match_finite_differences() -> None:
    model = _model()
    coordinates = _coordinates()
    direction = np.asarray(
        (
            (0.11, -0.07, 0.03),
            (-0.05, 0.08, 0.04),
            (0.02, -0.06, 0.09),
            (-0.08, 0.05, -0.16),
        )
    )
    result = model.evaluate(coordinates)
    product = model.hessian_vector_product(coordinates, direction)
    step = 2.0e-5
    plus = model.evaluate(coordinates + step * direction)
    minus = model.evaluate(coordinates - step * direction)

    assert result.gradient_hartree_per_bohr @ direction.reshape(-1) == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2.0 * step),
        abs=2.0e-11,
    )
    np.testing.assert_allclose(
        product,
        (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr) / (2.0 * step),
        atol=3.0e-9,
        rtol=3.0e-8,
    )
    assert result.pair_count == 6


def test_d3_single_reference_reduces_to_closed_pair_formula() -> None:
    model = GFNFFD3Model(
        atomic_numbers=np.asarray((1, 1)),
        zeta_factors=np.asarray((0.8, 1.1)),
        sqrt_z_r4_over_r2=np.asarray((2.0, 2.0)),
        reference_cn_by_atomic_number={1: np.asarray((0.0,))},
        reference_c6_by_pair={(1, 1): np.asarray(((3.2,),))},
        coordination_pairs=np.asarray(((0, 1),)),
        coordination_radii_bohr=np.asarray((2.0,)),
        dispersion_pairs=np.asarray(((0, 1),)),
    )
    coordinates = np.asarray(((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)))
    result = model.evaluate(coordinates)
    r4_product = 4.0
    damping = 0.58 * np.sqrt(3.0 * r4_product) + 4.8
    radial = 1.0 / (5.0**6 + damping**6) + 6.0 * r4_product / (5.0**8 + damping**8)
    assert result.energy_hartree == pytest.approx(-3.2 * 0.8 * 1.1 * radial)


def test_native_d3_reference_interpolation_matches_python(monkeypatch) -> None:
    model = _model()
    coordination = model._coordination(_coordinates()).values
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    reference = model._pair_c6_derivatives(coordination)
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")
    native = model._pair_c6_derivatives(coordination)

    for actual, expected in zip(native, reference, strict=True):
        np.testing.assert_allclose(actual, expected, atol=3.0e-14, rtol=3.0e-14)


def test_d3_session_reuses_both_sparse_verlet_lists() -> None:
    model = _model()
    d3_record = {
        "kind": "GFNFF_D3_BJ_TWO_BODY",
        "atomic_numbers": model.atomic_numbers.tolist(),
        "zeta_factors": model.zeta_factors.tolist(),
        "sqrt_z_r4_over_r2": model.sqrt_z_r4_over_r2.tolist(),
        "reference_cn_by_atomic_number": {
            str(key): value.tolist() for key, value in model.reference_cn_by_atomic_number.items()
        },
        "reference_c6_by_pair": {
            f"{key[0]}:{key[1]}": value.tolist()
            for key, value in model.reference_c6_by_pair.items()
        },
        "cutoff_bohr": 12.0,
    }
    coordination_record = {
        "kind": "GFNFF_LOG_ERF",
        "covalent_radii_angstrom": (np.full(4, 1.25) * 0.52917721092).tolist(),
        "cutoff_angstrom": 10.0 * 0.52917721092,
        "cn_max": 4.4,
        "steepness": 7.5,
    }
    session = GFNFFD3Session(d3_record, coordination_record, neighbor_skin_bohr=1.0)
    session.evaluate(_coordinates())
    session.evaluate(_coordinates() + 1.0e-3)

    assert session.coordination_neighbors.rebuild_count == 1
    assert session.coordination_neighbors.reuse_count == 1
    assert session.dispersion_neighbors.rebuild_count == 1
    assert session.dispersion_neighbors.reuse_count == 1


def test_architect_compiles_d3_from_resident_reference_tables_fail_closed() -> None:
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.75, 0.0, 0.0)))
    seed = compile_zaff_seed_model(("H", "H"), coordinates)
    bonds = GfnffPreparedBondLayer(
        bonds=((0, 1),),
        amplitudes_hartree=np.asarray((-0.2,)),
        exponents_per_bohr2=np.asarray((0.8,)),
        reference_distances_bohr=np.asarray((1.42,)),
        reference_cn_coefficients_bohr=np.asarray(((0.01, 0.01),)),
        coordination_numbers=np.asarray((1.0, 1.0)),
    )
    coordination = GfnffPreparedCoordinationLayer(np.asarray((0.6, 0.6)))
    d3 = GfnffPreparedD3Layer.from_reference_parameters(
        np.asarray((1, 1)), np.asarray((0.02, -0.02))
    )
    model = compile_gfnff_migration_model(seed, bonds, coordination, d3_two_body=d3)

    assert model["gfnff_d3_two_body"]["pair_storage"] == "SPARSE_VERLET"
    assert model["gfnff_d3_two_body"]["cn_response"] == "DYNAMIC_MATRIX_FREE"
    assert model["gfnff_migration"]["implemented_term_families"] == [
        "coordination",
        "bond",
        "d3_two_body",
    ]
    assert model["gfnff_migration"]["calculator_ready"] is False
    result = GFNFFD3Session.from_model(model).evaluate(coordinates / 0.52917721092)
    assert np.isfinite(result.energy_hartree)
    assert result.pair_count == 1


def test_architect_ledger_orders_all_resident_migration_families() -> None:
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.75, 0.0, 0.0)))
    seed = compile_zaff_seed_model(("H", "H"), coordinates)
    bonds = GfnffPreparedBondLayer(
        bonds=((0, 1),),
        amplitudes_hartree=np.asarray((-0.2,)),
        exponents_per_bohr2=np.asarray((0.8,)),
        reference_distances_bohr=np.asarray((1.42,)),
        reference_cn_coefficients_bohr=np.asarray(((0.01, 0.01),)),
        coordination_numbers=np.asarray((1.0, 1.0)),
    )
    coordination = GfnffPreparedCoordinationLayer(np.asarray((0.6, 0.6)))
    eeq = GfnffPreparedEEQLayer(
        electronegativities_hartree=np.asarray((1.2, 1.2)),
        cn_coefficients_hartree=np.asarray((0.05, 0.05)),
        gaussian_alpha_bohr2=np.asarray((1.1, 1.1)),
        hardness_hartree=np.asarray((0.4, 0.4)),
        fragment_ids=np.asarray((0, 0)),
        fragment_charges=np.asarray((0.0,)),
    )
    repulsion = GfnffPreparedRepulsionLayer(
        bonded_pairs=((0, 1),),
        bonded_amplitudes_hartree_bohr=np.asarray((1.7583,)),
        bonded_exponents_per_bohr3over2=np.asarray((0.9,)),
        nonbonded_amplitude_factors=np.asarray((0.65, 0.65)),
        nonbonded_exponent_factors=np.asarray((0.8, 0.8)),
        nonbonded_class_codes=np.asarray((1, 1)),
    )
    d3 = GfnffPreparedD3Layer.from_reference_parameters(np.asarray((1, 1)), np.asarray((0.0, 0.0)))
    model = compile_gfnff_migration_model(
        seed,
        bonds,
        coordination,
        eeq=eeq,
        repulsion=repulsion,
        d3_two_body=d3,
    )

    assert model["gfnff_migration"]["implemented_term_families"] == [
        "coordination",
        "eeq",
        "bond",
        "bonded_repulsion",
        "nonbonded_repulsion",
        "d3_two_body",
    ]
    assert model["gfnff_migration"]["missing_term_families"] == [
        "angle",
        "torsion",
        "special_torsion",
        "hydrogen_bond",
        "halogen_bond",
        "bonded_atm",
    ]
