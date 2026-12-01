from __future__ import annotations

import numpy as np
import pytest


def test_glob_library_contains_the_published_solvent_fits() -> None:
    from matrix_zaff import available_glob_solvents, glob_solvent_model

    assert available_glob_solvents() == (
        "acetonitrile",
        "carbon_tetrachloride",
        "chloroform",
        "dimethyl_sulfoxide",
        "methanol",
        "spc_water",
    )
    assert glob_solvent_model("CHCl3").name == "chloroform"
    assert glob_solvent_model("CCl4").name == "carbon_tetrachloride"
    assert glob_solvent_model("SPC").name == "spc_water"
    dmso = glob_solvent_model("DMSO")
    assert dmso.site_count == 4
    assert not dmso.requires_adaptive_uvdw
    assert dmso.record["force_field"]["name"] == "Bordat-2003-united-atom"
    assert dmso.record["uvdw_policy"]["status"] == "frozen-resident"
    assert len(dmso.record["uvdw"]["source_polynomial_coefficients_ascending"]) == 10


def test_resident_dmso_polynomial_wall_is_available_for_production_use() -> None:
    from matrix_zaff import glob_source_uvdw_kj_per_mol, glob_uvdw_confinement

    assert np.isfinite(glob_source_uvdw_kj_per_mol("DMSO", 1.0))
    wall = glob_uvdw_confinement(
        "DMSO", np.zeros(3), np.full(3, 25.0 / 0.529177210903), np.eye(3)
    )
    assert wall.__class__.__name__ == "PolynomialMolecularUvdwConfinement"


def test_resident_dmso_polynomial_wall_has_analytic_gradient() -> None:
    from matrix_zaff import glob_uvdw_confinement
    from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR

    radius = 25.0 * ANGSTROM_TO_BOHR
    wall = glob_uvdw_confinement(
        "DMSO", np.zeros(3), np.full(3, radius), np.eye(3)
    )
    xyz = np.zeros((1, 4, 3))
    xyz[:, :, 0] = radius - 7.0 * ANGSTROM_TO_BOHR
    analytic = wall.evaluate(xyz)
    epsilon = 1.0e-5
    plus, minus = xyz.copy(), xyz.copy()
    plus[0, 0, 0] += epsilon
    minus[0, 0, 0] -= epsilon
    finite = (wall.energy(plus) - wall.energy(minus)) / (2.0 * epsilon)
    assert analytic.gradient_hartree_per_bohr[0, 0] == pytest.approx(
        finite, rel=2.0e-6, abs=2.0e-9
    )
    assert np.all(np.isfinite(analytic.gradient_hartree_per_bohr))


def test_methanol_profile_can_seed_dmso_confinement() -> None:
    from matrix_zaff import glob_uvdw_confinement_from_profile

    field = glob_uvdw_confinement_from_profile(
        "DMSO", "methanol", np.zeros(3), np.full(3, 100.0), np.eye(3)
    )
    assert field.solvent.name == "dimethyl_sulfoxide"


@pytest.mark.parametrize(
    ("name", "rmse_limit", "maximum_limit"),
    [
        ("chloroform", 0.0011, 0.010),
        ("carbon_tetrachloride", 0.0008, 0.003),
        ("methanol", 0.0002, 0.0011),
        ("acetonitrile", 0.0080, 0.067),
        ("spc_water", 0.0005, 0.006),
    ],
)
def test_morse_gaussian_fits_reproduce_compact_glob_polynomials(
    name: str, rmse_limit: float, maximum_limit: float
) -> None:
    from matrix_zaff import (
        GLOB_UVDW_TYPE,
        glob_solvent_model,
        glob_source_uvdw_kj_per_mol,
        glob_uvdw_confinement,
    )
    from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, KJ_PER_MOL_TO_HARTREE

    model = glob_solvent_model(name)
    cutoff = float(model.record["uvdw"]["compact_cutoff_angstrom"])
    radius_bohr = 25.0 * ANGSTROM_TO_BOHR
    confinement = glob_uvdw_confinement(
        name, np.zeros(3), np.full(3, radius_bohr), np.eye(3)
    )
    distance = np.linspace(1.0e-8, cutoff, 801)
    centers = np.zeros((len(distance), 1, 3))
    centers[:, 0, 0] = radius_bohr - distance * ANGSTROM_TO_BOHR
    fitted = confinement.field.batch_energies(
        centers, (GLOB_UVDW_TYPE,)
    )
    source = (
        glob_source_uvdw_kj_per_mol(name, distance)
        * KJ_PER_MOL_TO_HARTREE
    )
    error = (fitted - source) / KJ_PER_MOL_TO_HARTREE
    assert np.sqrt(np.mean(error**2)) < rmse_limit
    assert np.max(np.abs(error)) < maximum_limit
    assert fitted[-1] == pytest.approx(0.0, abs=1.0e-15)


def test_cm5_binding_and_center_of_mass_derivatives_are_analytic() -> None:
    from matrix_zaff import glob_solvent_model, glob_uvdw_confinement
    from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR

    solvent = glob_solvent_model("methanol")
    force_field = solvent.with_cm5_charges(
        [-0.10, -0.50, 0.05, 0.05, 0.05, 0.45]
    )
    assert np.sum(force_field.cm5_charges_e) == pytest.approx(0.0)
    assert force_field.gaff2_atom_types == ("c3", "oh", "h1", "h1", "h1", "ho")
    resident = solvent.with_cm5_charges()
    assert np.sum(resident.cm5_charges_e) == pytest.approx(0.0, abs=1.0e-12)
    assert resident.provenance["cm5_level"] == "ORACLE L0 PBE0/def2-TZVP"

    radius = 25.0 * ANGSTROM_TO_BOHR
    confinement = glob_uvdw_confinement(
        "methanol", np.zeros(3), np.full(3, radius), np.eye(3)
    )
    xyz = np.zeros((1, solvent.site_count, 3))
    xyz[0, :, 0] = radius - 2.0 * ANGSTROM_TO_BOHR
    xyz[0, :, 1] = np.linspace(-0.2, 0.2, solvent.site_count)
    analytic = confinement.evaluate(xyz)
    epsilon = 1.0e-5
    plus = xyz.copy()
    minus = xyz.copy()
    plus[0, 0, 0] += epsilon
    minus[0, 0, 0] -= epsilon
    finite = (confinement.energy(plus) - confinement.energy(minus)) / (2 * epsilon)
    assert analytic.gradient_hartree_per_bohr[0] == pytest.approx(
        finite, rel=2.0e-7, abs=2.0e-9
    )
    second = confinement.evaluate_with_hessian(xyz)
    assert second.hessian_hartree_per_bohr2.shape == (
        3 * solvent.site_count,
        3 * solvent.site_count,
    )
    population = np.stack((xyz, xyz + np.asarray([[[0.0, 0.01, 0.0]]])))
    np.testing.assert_allclose(
        confinement.batch_energies(population),
        [confinement.energy(member) for member in population],
    )


def test_generic_molecular_wall_supports_arbitrary_site_types_and_constraint() -> None:
    from matrix_zaff import (
        ellipsoidal_molecular_constraint_violation,
        ellipsoidal_repulsive_site_boundary,
    )

    axes = np.asarray((8.0, 7.0, 6.0))
    wall = ellipsoidal_repulsive_site_boundary(
        np.zeros(3),
        axes,
        np.eye(3),
        ("O", "H", "Cl"),
    )
    xyz = np.asarray(((7.5, 0.0, 0.0), (0.0, 6.5, 0.0), (0.0, 0.0, 5.5)))
    result = wall.evaluate(xyz, ("O", "H", "Cl"))
    assert result.energy_hartree > 0.0
    assert np.all(np.isfinite(result.gradient_hartree_per_bohr))
    depths = np.linspace(0.0, wall.layer_depth_bohr, 101)
    values, slopes, _ = wall._radial_derivatives(depths, "O")
    assert np.all(values >= 0.0)
    assert np.all(slopes <= 1.0e-14)
    assert values[0] == pytest.approx(25.0 / 627.5094740631)
    assert values[-1] == pytest.approx(0.0, abs=1.0e-14)
    assert (
        ellipsoidal_molecular_constraint_violation(
            xyz,
            np.zeros(3),
            axes,
            np.eye(3),
        )
        == 0.0
    )
    outside = xyz.copy()
    outside[2, 2] = 6.1
    assert (
        ellipsoidal_molecular_constraint_violation(
            outside,
            np.zeros(3),
            axes,
            np.eye(3),
        )
        > 0.0
    )
    cutoff_point = np.asarray(
        (
            (
                axes[0]
                * (
                    1.0
                    - wall.layer_depth_bohr
                    / wall.volume_equivalent_radius_bohr
                ),
                0.0,
                0.0,
            ),
        )
    )
    cutoff = wall.evaluate_single_type_with_hessian(cutoff_point, "O")
    assert abs(cutoff.energy_hartree) < 1.0e-14
    assert np.max(np.abs(cutoff.gradient_hartree_per_bohr)) < 1.0e-12
    assert np.max(np.abs(cutoff.hessian_hartree_per_bohr2)) < 1.0e-10
    epsilon = 1.0e-5
    inner = cutoff_point.copy()
    outer = cutoff_point.copy()
    inner[0, 0] -= epsilon
    outer[0, 0] += epsilon
    inner_result = wall.evaluate_single_type_with_hessian(inner, "O")
    outer_result = wall.evaluate_single_type_with_hessian(outer, "O")
    assert abs(inner_result.energy_hartree - outer_result.energy_hartree) < 1.0e-12
    assert np.max(
        np.abs(
            inner_result.gradient_hartree_per_bohr
            - outer_result.gradient_hartree_per_bohr
        )
    ) < 1.0e-9
    assert np.max(
        np.abs(
            inner_result.hessian_hartree_per_bohr2
            - outer_result.hessian_hartree_per_bohr2
        )
    ) < 1.0e-6
