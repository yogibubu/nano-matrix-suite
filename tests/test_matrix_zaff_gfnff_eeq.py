from __future__ import annotations

import math

import numpy as np
import pytest

from matrix_zaff import GFNFFEEQModel, GFNFFEEQSession
from matrix_zaff.native_kernels import (
    direct_gaussian_directional_potential,
    direct_gaussian_potential,
)


def _model() -> tuple[GFNFFEEQModel, np.ndarray]:
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.45, 0.10, 0.0),
            (2.65, -0.20, 0.15),
            (3.85, 0.25, -0.10),
        )
    )
    left, right = np.triu_indices(len(coordinates), k=1)
    pairs = np.column_stack((left, right)).astype(np.intp)
    atomic_radii = np.asarray((1.15, 1.30, 1.25, 1.20))
    return (
        GFNFFEEQModel(
            electronegativities_hartree=np.asarray((1.20, 1.34, 1.48, 1.27)),
            cn_coefficients_hartree=np.asarray((0.08, 0.11, 0.07, 0.09)),
            gaussian_alpha_bohr2=np.asarray((1.10, 1.35, 1.22, 1.16)),
            hardness_hartree=np.asarray((0.42, 0.48, 0.45, 0.44)),
            fragment_ids=np.zeros(4, dtype=np.intp),
            fragment_charges=np.asarray((0.0,)),
            coordination_pairs=pairs,
            coordination_radii_bohr=atomic_radii[left] + atomic_radii[right],
            tolerance=2.0e-13,
            backend="direct",
        ),
        coordinates,
    )


def _dense_reference(model: GFNFFEEQModel, coordinates: np.ndarray) -> np.ndarray:
    state = model._coordination(coordinates)
    chi = model.electronegativities_hartree + model.cn_coefficients_hartree * np.sqrt(
        state.values
    )
    count = len(coordinates)
    matrix = np.diag(
        np.sqrt(2.0 / math.pi) / np.sqrt(model.gaussian_alpha_bohr2)
        + model.hardness_hartree
    )
    for left in range(1, count):
        for right in range(left):
            distance = float(np.linalg.norm(coordinates[left] - coordinates[right]))
            value = math.erf(
                distance
                / math.sqrt(
                    model.gaussian_alpha_bohr2[left]
                    + model.gaussian_alpha_bohr2[right]
                )
            ) / distance
            matrix[left, right] = matrix[right, left] = value
    constraint = np.ones((count, 1))
    kkt = np.block([[matrix, constraint], [constraint.T, np.zeros((1, 1))]])
    return np.linalg.solve(kkt, np.concatenate((chi, model.fragment_charges)))[:count]


def test_gfnff_eeq_projected_pcg_matches_dense_kkt_without_storing_it() -> None:
    model, coordinates = _model()
    result = model.evaluate(coordinates)
    reference = _dense_reference(model, coordinates)

    np.testing.assert_allclose(result.charges, reference, atol=3.0e-13, rtol=3.0e-13)
    assert np.sum(result.charges) == pytest.approx(0.0, abs=2.0e-14)
    assert result.residual_norm < 2.0e-12
    assert result.backend == "DIRECT_PROJECTED_PCG_GAUSSIAN_EEQ"


def test_gfnff_eeq_accepts_negative_atomic_gamma_when_full_diagonal_is_positive() -> None:
    model, coordinates = _model()
    gamma = model.hardness_hartree.copy()
    gamma[0] = -0.40
    result = GFNFFEEQModel(
        **{
            **model.__dict__,
            "hardness_hartree": gamma,
        }
    ).evaluate(coordinates)
    assert np.all(np.isfinite(result.charges))

    gamma[0] = -2.0
    with pytest.raises(ValueError, match="self-interaction diagonal"):
        GFNFFEEQModel(
            **{
                **model.__dict__,
                "hardness_hartree": gamma,
            }
        )


def test_gfnff_eeq_gradient_and_relaxed_hvp_are_analytic() -> None:
    model, coordinates = _model()
    direction = np.asarray(
        (
            (0.20, -0.10, 0.05),
            (-0.30, 0.15, 0.10),
            (0.12, -0.07, 0.18),
            (-0.08, 0.02, -0.14),
        )
    )
    result = model.evaluate(coordinates)
    product = model.hessian_vector_product(coordinates, direction)
    step = 2.0e-5
    plus = model.evaluate(coordinates + step * direction)
    minus = model.evaluate(coordinates - step * direction)

    assert float(result.gradient_hartree_per_bohr @ direction.reshape(-1)) == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2.0 * step),
        abs=3.0e-10,
    )
    np.testing.assert_allclose(
        product,
        (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr)
        / (2.0 * step),
        atol=2.0e-8,
        rtol=2.0e-7,
    )


def test_native_gaussian_matrix_products_match_dense_reference() -> None:
    model, coordinates = _model()
    widths = np.sqrt(0.5 * model.gaussian_alpha_bohr2)
    vector = np.asarray((0.2, -0.4, 0.1, 0.1))
    direction = np.asarray(
        ((0.1, 0.0, -0.2), (-0.2, 0.3, 0.1), (0.0, -0.1, 0.2), (0.1, 0.2, -0.1))
    )
    potential = direct_gaussian_potential(coordinates, vector, widths)
    step = 2.0e-6
    plus = direct_gaussian_potential(coordinates + step * direction, vector, widths)
    minus = direct_gaussian_potential(coordinates - step * direction, vector, widths)
    derivative = direct_gaussian_directional_potential(
        coordinates, vector, widths, direction
    )
    np.testing.assert_allclose(
        derivative, (plus - minus) / (2.0 * step), atol=2.0e-10, rtol=2.0e-9
    )
    assert np.all(np.isfinite(potential))


def test_gfnff_eeq_session_reuses_verlet_candidates() -> None:
    model, coordinates = _model()
    coordination_record = {
        "kind": "GFNFF_LOG_ERF",
        "covalent_radii_angstrom": (
            np.asarray((1.15, 1.30, 1.25, 1.20)) * 0.52917721092
        ).tolist(),
        "cutoff_angstrom": 10.0 * 0.52917721092,
        "cn_max": 4.4,
        "steepness": 7.5,
    }
    eeq_record = {
        "kind": "GFNFF_EEQ_GAUSSIAN",
        "electronegativities_hartree": model.electronegativities_hartree.tolist(),
        "cn_coefficients_hartree": model.cn_coefficients_hartree.tolist(),
        "gaussian_alpha_bohr2": model.gaussian_alpha_bohr2.tolist(),
        "hardness_hartree": model.hardness_hartree.tolist(),
        "fragment_ids": model.fragment_ids.tolist(),
        "fragment_charges": model.fragment_charges.tolist(),
        "tolerance": model.tolerance,
        "maximum_iterations": model.maximum_iterations,
        "backend": "direct",
    }
    session = GFNFFEEQSession(eeq_record, coordination_record)
    first = session.evaluate(coordinates)
    second = session.evaluate(coordinates + 1.0e-3)

    assert first.energy_hartree == pytest.approx(second.energy_hartree, abs=2.0e-14)
    assert session.neighbor_list.rebuild_count == 1
    assert session.neighbor_list.reuse_count == 1
    assert session.evaluation_count == 2


def test_gfnff_eeq_fmm_and_compiled_direct_paths_agree() -> None:
    pytest.importorskip("fmm3dpy")
    rng = np.random.default_rng(20260910)
    count = 20
    coordinates = np.column_stack(
        (np.arange(count) * 2.2, rng.normal(0.0, 0.05, size=(count, 2)))
    )
    left, right = np.triu_indices(count, k=1)
    common = dict(
        electronegativities_hartree=1.2 + rng.normal(0.0, 0.05, count),
        cn_coefficients_hartree=np.full(count, 0.05),
        gaussian_alpha_bohr2=np.full(count, 1.2),
        hardness_hartree=np.full(count, 0.45),
        fragment_ids=np.zeros(count, dtype=np.intp),
        fragment_charges=np.asarray((0.0,)),
        coordination_pairs=np.column_stack((left, right)).astype(np.intp),
        coordination_radii_bohr=np.full(len(left), 2.5),
        tolerance=1.0e-10,
        fmm_precision=1.0e-12,
        fmm_minimum_atoms=1,
    )
    direct = GFNFFEEQModel(**common, backend="direct").evaluate(coordinates)
    fmm = GFNFFEEQModel(**common, backend="fmm").evaluate(coordinates)

    assert fmm.energy_hartree == pytest.approx(direct.energy_hartree, abs=2.0e-13)
    np.testing.assert_allclose(fmm.charges, direct.charges, atol=2.0e-12, rtol=2.0e-11)
    np.testing.assert_allclose(
        fmm.gradient_hartree_per_bohr,
        direct.gradient_hartree_per_bohr,
        atol=2.0e-12,
        rtol=2.0e-11,
    )
