from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    continuous_electrostatic_pair_components,
    continuous_topology_pair_scales,
    nonbonded_cartesian_hessian_components,
    preferred_atomic_charges_from_xyzin,
)
from matrix_chem.nonbonded import ANGSTROM_TO_BOHR, KCAL_MOL_TO_HARTREE
from matrix_chem.topology.vdw_radii import uff_vdw_radius, uff_well_depth_kcal


def _finite_difference_hessian(energy, coordinates: np.ndarray, step: float = 5.0e-4) -> np.ndarray:
    reference = np.asarray(coordinates, dtype=float).reshape(-1)
    size = reference.size
    result = np.zeros((size, size), dtype=float)
    e0 = float(energy(reference.reshape((-1, 3))))
    for i in range(size):
        plus = reference.copy()
        minus = reference.copy()
        plus[i] += step
        minus[i] -= step
        result[i, i] = (
            float(energy(plus.reshape((-1, 3)))) - 2.0 * e0 + float(energy(minus.reshape((-1, 3))))
        ) / step**2
        for j in range(i):
            pp = reference.copy()
            pm = reference.copy()
            mp = reference.copy()
            mm = reference.copy()
            pp[i] += step
            pp[j] += step
            pm[i] += step
            pm[j] -= step
            mp[i] -= step
            mp[j] += step
            mm[i] -= step
            mm[j] -= step
            value = (
                float(energy(pp.reshape((-1, 3))))
                - float(energy(pm.reshape((-1, 3))))
                - float(energy(mp.reshape((-1, 3))))
                + float(energy(mm.reshape((-1, 3))))
            ) / (4.0 * step**2)
            result[i, j] = value
            result[j, i] = value
    return result


def _finite_difference_gradient(
    energy, coordinates: np.ndarray, step: float = 1.0e-5
) -> np.ndarray:
    reference = np.asarray(coordinates, dtype=float).reshape(-1)
    result = np.zeros_like(reference)
    for index in range(reference.size):
        plus = reference.copy()
        minus = reference.copy()
        plus[index] += step
        minus[index] -= step
        result[index] = (
            float(energy(plus.reshape((-1, 3)))) - float(energy(minus.reshape((-1, 3))))
        ) / (2.0 * step)
    return result


def test_cached_continuous_electrostatic_pair_basis_reconstructs_full_egh():
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.8, 0.1, 0.0], [3.2, -0.2, 0.3]],
        dtype=float,
    )
    numbers = np.asarray([8, 6, 1])
    charges = np.asarray([-0.35, 0.22, 0.13])
    basis = continuous_electrostatic_pair_components(
        coordinates,
        numbers,
        one_four_scale=0.4,
    )
    energy = 0.0
    gradient = np.zeros(9)
    hessian = np.zeros((9, 9))
    for (left, right), (pair_energy, pair_gradient, pair_hessian) in basis.items():
        factor = charges[left] * charges[right]
        energy += factor * pair_energy
        gradient += factor * pair_gradient
        hessian += factor * pair_hessian
    direct = nonbonded_cartesian_hessian_components(
        coordinates,
        numbers,
        (),
        charges=charges,
        electrostatic=True,
        uff_vdw=False,
        one_four_scale=0.4,
    )

    assert energy == pytest.approx(direct.electrostatic_energy, abs=1.0e-14)
    np.testing.assert_allclose(gradient, direct.electrostatic_gradient, atol=1.0e-13)
    np.testing.assert_allclose(hessian, direct.electrostatic, atol=1.0e-13)


def test_nonbonded_electrostatic_and_uff_hessians_match_finite_differences():
    coordinates = np.asarray([[0.1, -0.2, 0.3], [7.4, 1.1, -0.7]], dtype=float)
    numbers = np.asarray([6, 8], dtype=int)
    charges = np.asarray([0.35, -0.35], dtype=float)
    components = nonbonded_cartesian_hessian_components(
        coordinates,
        numbers,
        (),
        charges=charges,
        charge_source="unit CM5",
        electrostatic=True,
        uff_vdw=True,
    )

    def electrostatic_energy(xyz: np.ndarray) -> float:
        return float(charges[0] * charges[1] / np.linalg.norm(xyz[0] - xyz[1]))

    xi = 2.0 * float(uff_vdw_radius(6)) * ANGSTROM_TO_BOHR
    xj = 2.0 * float(uff_vdw_radius(8)) * ANGSTROM_TO_BOHR
    xij = float(np.sqrt(xi * xj))
    dij = float(np.sqrt(uff_well_depth_kcal(6) * uff_well_depth_kcal(8)))
    dij *= KCAL_MOL_TO_HARTREE

    def uff_energy(xyz: np.ndarray) -> float:
        distance = float(np.linalg.norm(xyz[0] - xyz[1]))
        ratio6 = (xij / distance) ** 6
        return dij * (ratio6**2 - 2.0 * ratio6)

    assert components.electrostatic_energy == pytest.approx(electrostatic_energy(coordinates))
    assert components.uff_vdw_energy == pytest.approx(uff_energy(coordinates))
    assert np.allclose(
        components.electrostatic_gradient,
        _finite_difference_gradient(electrostatic_energy, coordinates),
        atol=2.0e-10,
        rtol=2.0e-8,
    )
    assert np.allclose(
        components.uff_vdw_gradient,
        _finite_difference_gradient(uff_energy, coordinates),
        atol=2.0e-10,
        rtol=2.0e-8,
    )
    assert np.allclose(
        components.electrostatic,
        _finite_difference_hessian(electrostatic_energy, coordinates),
        atol=2.0e-8,
        rtol=2.0e-6,
    )
    assert np.allclose(
        components.uff_vdw,
        _finite_difference_hessian(uff_energy, coordinates),
        atol=2.0e-8,
        rtol=2.0e-6,
    )
    assert np.allclose(components.total, components.total.T)
    assert components.total_energy == pytest.approx(
        electrostatic_energy(coordinates) + uff_energy(coordinates)
    )
    assert np.allclose(
        components.total_gradient,
        components.electrostatic_gradient + components.uff_vdw_gradient,
    )


def test_gaussian_all_pair_electrostatics_has_analytic_gradient_and_hessian():
    coordinates = np.asarray(
        [[0.1, -0.2, 0.3], [2.4, 0.7, -0.5], [-1.1, 1.8, 0.4]],
        dtype=float,
    )
    numbers = np.asarray([6, 8, 1], dtype=int)
    charges = np.asarray([0.35, -0.42, 0.07], dtype=float)

    def energy(xyz: np.ndarray) -> float:
        return nonbonded_cartesian_hessian_components(
            xyz,
            numbers,
            (),
            charges=charges,
            electrostatic=True,
            uff_vdw=False,
            electrostatic_model="gaussian_erf_all_pairs",
        ).electrostatic_energy

    components = nonbonded_cartesian_hessian_components(
        coordinates,
        numbers,
        (),
        charges=charges,
        electrostatic=True,
        uff_vdw=False,
        electrostatic_model="gaussian_erf_all_pairs",
    )
    np.testing.assert_allclose(
        components.electrostatic_gradient,
        _finite_difference_gradient(energy, coordinates),
        atol=2.0e-10,
        rtol=2.0e-8,
    )
    np.testing.assert_allclose(
        components.electrostatic,
        _finite_difference_hessian(energy, coordinates),
        atol=3.0e-7,
        rtol=3.0e-5,
    )


def test_charge_selection_uses_only_cm5_or_canonical_oracle_vector(tmp_path: Path):
    xyzin = tmp_path / "charges.xyzin"
    xyzin.write_text(
        "2\ncharges\nC 0 0 0\nO 2 0 0\n"
        "#SYNTHONS\n"
        "CHARGE_SOURCE Gaussian CM5\n"
        "COLUMNS ATOM Z ZEFF CHARGE COVALENCY\n"
        "1 C 6.0 0.25 4.0\n"
        "2 O 8.0 -0.25 2.0\n",
        encoding="utf-8",
    )

    canonical, source = preferred_atomic_charges_from_xyzin(
        xyzin,
        2,
        hessian_charges=(0.1, -0.1),
        hessian_charge_model="Mulliken",
    )
    assert np.allclose(canonical, [0.25, -0.25])
    assert source == "#SYNTHONS Gaussian CM5"

    same_source, source = preferred_atomic_charges_from_xyzin(
        xyzin,
        2,
        hessian_charges=(0.3, -0.3),
        hessian_charge_model="CM5",
    )
    assert np.allclose(same_source, [0.3, -0.3])
    assert source == "#CARTESIAN_HESSIAN CM5"

    without_synthon = tmp_path / "without-synthon.xyzin"
    without_synthon.write_text("2\ncharges\nC 0 0 0\nO 2 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="complete charge column"):
        preferred_atomic_charges_from_xyzin(
            without_synthon,
            2,
            hessian_charges=(0.1, -0.1),
            hessian_charge_model="Mulliken",
        )


def test_exppe_from_uff_preserves_the_pair_minimum_hessian_and_is_analytic():
    numbers = np.asarray([6, 8], dtype=int)
    xi = 2.0 * float(uff_vdw_radius(6)) * ANGSTROM_TO_BOHR
    xj = 2.0 * float(uff_vdw_radius(8)) * ANGSTROM_TO_BOHR
    r_min = float(np.sqrt(xi * xj))
    coordinates = np.asarray(((0.0, 0.0, 0.0), (r_min, 0.0, 0.0)))
    exppe = nonbonded_cartesian_hessian_components(
        coordinates,
        numbers,
        (),
        uff_vdw=True,
        vdw_model="exppe_from_uff",
    )
    uff = nonbonded_cartesian_hessian_components(
        coordinates,
        numbers,
        (),
        uff_vdw=True,
        vdw_model="uff_12_6",
    )

    def exppe_energy(xyz: np.ndarray) -> float:
        return nonbonded_cartesian_hessian_components(
            xyz,
            numbers,
            (),
            uff_vdw=True,
            vdw_model="exppe_from_uff",
        ).uff_vdw_energy

    assert exppe.vdw_model == "exppe_from_uff"
    assert exppe.uff_vdw_energy == pytest.approx(uff.uff_vdw_energy)
    np.testing.assert_allclose(exppe.uff_vdw_gradient, uff.uff_vdw_gradient, atol=1.0e-13)
    np.testing.assert_allclose(exppe.uff_vdw, uff.uff_vdw, atol=1.0e-12)
    np.testing.assert_allclose(
        exppe.uff_vdw_gradient,
        _finite_difference_gradient(exppe_energy, coordinates),
        atol=2.0e-10,
        rtol=2.0e-8,
    )
    np.testing.assert_allclose(
        exppe.uff_vdw,
        _finite_difference_hessian(exppe_energy, coordinates),
        atol=2.0e-8,
        rtol=2.0e-6,
    )


def test_exppe_radius_and_well_depth_scales_are_physical_parameters():
    numbers = np.asarray([6, 8], dtype=int)
    xi = 2.0 * float(uff_vdw_radius(6)) * ANGSTROM_TO_BOHR
    xj = 2.0 * float(uff_vdw_radius(8)) * ANGSTROM_TO_BOHR
    radius_scale = 1.04
    well_depth_scale = 1.35
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (radius_scale * float(np.sqrt(xi * xj)), 0.0, 0.0))
    )
    reference = nonbonded_cartesian_hessian_components(
        coordinates / radius_scale,
        numbers,
        (),
        uff_vdw=True,
        vdw_model="exppe_from_uff",
    )
    scaled = nonbonded_cartesian_hessian_components(
        coordinates,
        numbers,
        (),
        uff_vdw=True,
        vdw_model="exppe_from_uff",
        vdw_radius_scale=radius_scale,
        vdw_well_depth_scale=well_depth_scale,
    )

    assert scaled.vdw_radius_scale == pytest.approx(radius_scale)
    assert scaled.vdw_well_depth_scale == pytest.approx(well_depth_scale)
    assert scaled.uff_vdw_energy == pytest.approx(
        well_depth_scale * reference.uff_vdw_energy
    )
    np.testing.assert_allclose(scaled.uff_vdw_gradient, 0.0, atol=1.0e-13)


def test_collective_field_is_topology_independent_and_analytic():
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (2.90, 0.15, 0.0), (5.9, -0.2, 0.4)),
        dtype=float,
    )
    numbers = np.asarray((6, 8, 1), dtype=int)
    charges = np.asarray((0.30, -0.42, 0.12), dtype=float)

    def energy(xyz: np.ndarray) -> float:
        return nonbonded_cartesian_hessian_components(
            xyz,
            numbers,
            ((1, 2), (2, 3)),
            charges=charges,
            electrostatic=True,
            uff_vdw=True,
            vdw_model="damped_exppe_from_uff",
            electrostatic_model="gaussian_erf_all_pairs",
            topology_scaling="collective_all_pairs",
        ).total_energy

    bonded = nonbonded_cartesian_hessian_components(
        coordinates,
        numbers,
        ((1, 2), (2, 3)),
        charges=charges,
        electrostatic=True,
        uff_vdw=True,
        vdw_model="damped_exppe_from_uff",
        electrostatic_model="gaussian_erf_all_pairs",
        topology_scaling="collective_all_pairs",
    )
    unbonded = nonbonded_cartesian_hessian_components(
        coordinates,
        numbers,
        (),
        charges=charges,
        electrostatic=True,
        uff_vdw=True,
        vdw_model="damped_exppe_from_uff",
        electrostatic_model="gaussian_erf_all_pairs",
        topology_scaling="collective_all_pairs",
    )
    assert bonded.total_energy == pytest.approx(unbonded.total_energy, abs=1.0e-14)
    np.testing.assert_allclose(bonded.total_gradient, unbonded.total_gradient, atol=1.0e-14)
    np.testing.assert_allclose(bonded.total, unbonded.total, atol=1.0e-14)
    np.testing.assert_allclose(
        bonded.total_gradient,
        _finite_difference_gradient(energy, coordinates),
        atol=5.0e-9,
        rtol=5.0e-7,
    )
    np.testing.assert_allclose(
        bonded.total,
        _finite_difference_hessian(energy, coordinates, step=2.0e-4),
        atol=2.0e-6,
        rtol=2.0e-4,
    )


def test_collective_field_evaluates_geminal_pair_but_switches_off_radial_term():
    bond = 2.75
    angle = np.deg2rad(108.0)
    coordinates = np.asarray(
        (
            (bond, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (bond * np.cos(angle), bond * np.sin(angle), 0.0),
        )
    )
    numbers = np.asarray((6, 6, 8), dtype=int)
    charges = np.asarray((0.20, 0.05, -0.25), dtype=float)

    def collective(
        xyz: np.ndarray,
        atomic_numbers: np.ndarray,
        atomic_charges: np.ndarray,
        bonds: tuple[tuple[int, int], ...] = (),
    ):
        return nonbonded_cartesian_hessian_components(
            xyz,
            atomic_numbers,
            bonds,
            charges=atomic_charges,
            electrostatic=True,
            uff_vdw=True,
            vdw_model="damped_exppe_from_uff",
            electrostatic_model="gaussian_erf_all_pairs",
            topology_scaling="collective_all_pairs",
        )

    triad = collective(coordinates, numbers, charges, ((1, 2), (2, 3)))
    pair_sum = 0.0
    for left, right in ((0, 1), (1, 2), (0, 2)):
        pair_sum += collective(
            coordinates[[left, right]],
            numbers[[left, right]],
            charges[[left, right]],
        ).total_energy
    assert triad.total_energy == pytest.approx(pair_sum, abs=1.0e-14)

    # In particular, the terminal 1--3 pair is present even though the graph
    # labels it geminal; its topology-dependent compensation belongs to bend.
    without_geminal = sum(
        collective(
            coordinates[[left, right]],
            numbers[[left, right]],
            charges[[left, right]],
        ).total_energy
        for left, right in ((0, 1), (1, 2))
    )
    geminal = collective(
        coordinates[[0, 2]],
        numbers[[0, 2]],
        charges[[0, 2]],
    ).total_energy
    assert triad.total_energy - without_geminal == pytest.approx(geminal, abs=1.0e-14)

    geminal_radial = nonbonded_cartesian_hessian_components(
        coordinates[[0, 2]],
        numbers[[0, 2]],
        (),
        uff_vdw=True,
        vdw_model="damped_exppe_from_uff",
        topology_scaling="collective_all_pairs",
    ).uff_vdw_energy
    unswitched_radial = nonbonded_cartesian_hessian_components(
        coordinates[[0, 2]],
        numbers[[0, 2]],
        (),
        uff_vdw=True,
        vdw_model="exppe_from_uff",
        topology_scaling="collective_all_pairs",
    ).uff_vdw_energy
    assert abs(geminal_radial / unswitched_radial) <= 0.05


def test_uff_well_depths_cover_transition_metals_and_actinides():
    assert uff_well_depth_kcal(28) == pytest.approx(0.015)
    assert uff_well_depth_kcal(79) == pytest.approx(0.039)
    assert uff_well_depth_kcal(92) == pytest.approx(0.022)
    assert uff_well_depth_kcal(103) == pytest.approx(0.011)
    assert uff_well_depth_kcal(104) is None


def test_continuous_path_scaling_replaces_discrete_12_13_14_exclusions():
    coordinates_angstrom = np.asarray(
        ((0.0, 0.0, 0.0), (1.54, 0.0, 0.0), (2.80, 0.88, 0.0), (4.10, 0.10, 0.0))
    )
    coordinates = coordinates_angstrom * ANGSTROM_TO_BOHR
    numbers = np.asarray((6, 6, 6, 6), dtype=int)
    scales = continuous_topology_pair_scales(coordinates, numbers, one_four_scale=0.5)

    assert scales[(1, 2)] < 1.0e-6
    assert scales[(1, 3)] < 1.0e-5
    assert scales[(1, 4)] == pytest.approx(0.5, abs=2.0e-4)


def test_continuous_topology_switch_has_complete_analytic_chain_rule():
    coordinates = (
        np.asarray(((0.0, 0.0, 0.0), (1.54, 0.0, 0.0), (2.80, 0.88, 0.0), (4.10, 0.10, 0.0)))
        * ANGSTROM_TO_BOHR
    )
    numbers = np.asarray((6, 6, 6, 6), dtype=int)
    charges = np.asarray((0.2, -0.2, 0.2, -0.2))

    def energy(xyz: np.ndarray) -> float:
        return nonbonded_cartesian_hessian_components(
            xyz,
            numbers,
            (),
            charges=charges,
            electrostatic=True,
            topology_scaling="continuous_erf_paths",
        ).electrostatic_energy

    components = nonbonded_cartesian_hessian_components(
        coordinates,
        numbers,
        ((1, 2),),
        charges=charges,
        electrostatic=True,
        topology_scaling="continuous_erf_paths",
    )
    # The discrete bond list is diagnostic only in continuous mode.
    assert components.electrostatic_energy == pytest.approx(energy(coordinates))
    np.testing.assert_allclose(
        components.electrostatic_gradient,
        _finite_difference_gradient(energy, coordinates, step=2.0e-5),
        atol=2.0e-9,
        rtol=2.0e-6,
    )
    np.testing.assert_allclose(
        components.electrostatic,
        _finite_difference_hessian(energy, coordinates, step=2.0e-4),
        atol=2.0e-7,
        rtol=2.0e-4,
    )
