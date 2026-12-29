"""Independent scalar, Cartesian-force and virtual-site qualification."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import socket
import sys

import numpy as np
import pytest

from matrix_architect.water_pair_fit import fit_water_referenced_pair
from matrix_zaff.radial import SignedInversePowerPotential
from matrix_zaff.selected_pair import SelectedPairReplacement


def problem():
    factor = 1.4
    radius = 3.0
    depth = .01

    def point(r, label):
        # A conventional LJ expression, independent of the fitting matrices.
        sigma = radius / 2**(1/6)
        e = 4*depth*((sigma/r)**12-(sigma/r)**6)
        g = 24*depth*((sigma/r)**6-2*(sigma/r)**12)/r
        return dict(id=label, pair_distance_bohr=r, pair_derivative_along_scan=.8,
                    QM_energy_hartree=(e+.003/r)/factor,
                    QM_gradient_hartree_bohr=(.8*g-.8*.003/r**2)/factor,
                    remainder_energy_hartree=.003/r,
                    remainder_gradient_hartree_bohr=-.8*.003/r**2)

    parent = SignedInversePowerPotential(3.2, 0., (12., 6.), (.008, -.016))
    return dict(schema="matrix.architect.water_pair_fit.problem.v1",
                units={"energy": "hartree", "distance": "bohr"},
                compute_host=socket.getfqdn(), water_QM_depth_hartree=.01,
                water_MM_depth_hartree=.014, parent=asdict(parent),
                powers=[12., 6.], reference_bohr=3., site_index=0,
                energy_tolerance_hartree=1e-4, gradient_tolerance_hartree_bohr=1e-4,
                training=[point(r, f"T{i}") for i, r in enumerate([2.4, 2.7, 3.2, 4., 6.])],
                controls=[point(r, f"C{i}") for i, r in enumerate([2.5, 2.9, 3.5, 5.])])


def test_saved_energy_gradient_fit_and_immutable_controls():
    request = problem()
    original = deepcopy(request)
    result = fit_water_referenced_pair(request)
    assert request == original
    assert result["accepted"]
    assert result["water_energy_factor"] == pytest.approx(1.4)
    assert result["replacement"]["coefficients"] == pytest.approx([.01, -.02])
    assert not result["water_water_changed"] and not result["charges_changed"]
    assert result["statistics"]["controls"]["gradient_max_hartree_bohr"] < 1e-12
    bad = deepcopy(result)
    bad["replacement"]["coefficients"] = list(bad["replacement"]["coefficients"])
    bad["replacement"]["coefficients"][0] *= 2
    with pytest.raises(ValueError, match="parameters changed"):
        SelectedPairReplacement.from_fit(bad, [1])
    request["controls"][0]["id"] = request["training"][0]["id"]
    with pytest.raises(ValueError, match="identities"):
        fit_water_referenced_pair(request)


def test_pair_replacement_cartesian_forces_and_unselected_sites():
    result = fit_water_referenced_pair(problem())
    term = SelectedPairReplacement.from_fit(result, [2, 4])
    xyz = np.array([[.2, -.1, .3], [9., 9., 9.], [3.1, .4, .5],
                    [-8., 7., 6.], [-2.7, .8, -.4]])
    energy, gradient = term.energy_gradient(xyz)
    assert np.isfinite(energy)
    assert np.max(abs(gradient.sum(axis=0))) < 1e-14
    assert np.array_equal(gradient[[1, 3]], np.zeros((2, 3)))
    h = 1e-5
    numeric = np.zeros_like(xyz)
    for i in range(len(xyz)):
        for j in range(3):
            xp, xm = xyz.copy(), xyz.copy()
            xp[i, j] += h
            xm[i, j] -= h
            numeric[i, j] = (term.energy_gradient(xp)[0]-term.energy_gradient(xm)[0])/(2*h)
    np.testing.assert_allclose(gradient, numeric, atol=1e-10, rtol=1e-7)
    shifted = xyz + [2., -4., 1.]
    assert term.energy_gradient(shifted)[0] == pytest.approx(energy, abs=1e-14)


def test_existing_lone_pair_coordinate_jacobian_with_fitted_potential():
    # Reuse the published-host virtual-site construction and pull its force
    # back to the physical atoms, as the existing pyridine MD runtime does.
    root = Path(__file__).resolve().parents[1] / "examples"
    for folder in ["indole_explicit_solvent", "pyridine_explicit_solvent"]:
        sys.path.insert(0, str(root / folder))
    from fixed_pyridine_water import FixedPyridineWater

    host = FixedPyridineWater.__new__(FixedPyridineWater)
    host.vs = dict(defining_atoms_zero_based=[0, 1, 2], distance_angstrom=.38)
    request = problem()
    request["site_index"] = 3
    result = fit_water_referenced_pair(request)
    term = SelectedPairReplacement.from_fit(result, [4])
    xyz = np.array([[0., 0., 0.], [1., 1.2, 0.], [-1., 1.2, 0.], [.3, -3.4, .2]])

    def evaluate(x):
        site, parents, jacobians = host.virtual_site(x[:3])
        augmented = np.vstack([x[:3], site, x[3:]])
        energy, g = term.energy_gradient(augmented)
        physical = np.vstack([g[:3], g[4:]])
        for parent, jacobian in zip(parents, jacobians):
            physical[parent] += jacobian.T @ g[3]
        return energy, physical

    _, gradient = evaluate(xyz)
    for i in range(len(xyz)):
        for j in range(3):
            xp, xm = xyz.copy(), xyz.copy()
            xp[i, j] += 1e-5
            xm[i, j] -= 1e-5
            numeric = (evaluate(xp)[0]-evaluate(xm)[0])/2e-5
            assert gradient[i, j] == pytest.approx(numeric, abs=1e-10)


def test_failed_controls_never_load_in_the_md_runtime():
    request = problem()
    request["controls"][0]["QM_energy_hartree"] += .1
    result = fit_water_referenced_pair(request)
    assert not result["accepted"]
    with pytest.raises(ValueError, match="unqualified"):
        SelectedPairReplacement.from_fit(result, [1])


def test_C2_reconstruction_reuses_retained_jets_and_preserves_parent_tail():
    request = problem()
    request["representation"] = "C2_inverse_distance"
    factor = 1.4
    for point in request["training"] + request["controls"]:
        radius = point["pair_distance_bohr"]
        # A quadratic in inverse distance is reproduced exactly between
        # nodes; independent excluded rows therefore have known E/G values.
        energy = .02/radius**2 - .03/radius
        gradient = -.04/radius**3 + .03/radius**2
        point["QM_energy_hartree"] = (energy+point["remainder_energy_hartree"])/factor
        point["QM_gradient_hartree_bohr"] = (
            gradient*point["pair_derivative_along_scan"] +
            point["remainder_gradient_hartree_bohr"])/factor
    result = fit_water_referenced_pair(request)
    assert result["accepted"], result
    term = SelectedPairReplacement.from_fit(result, [1])
    assert result["replacement_kind"] == "piecewise_inverse_distance"
    assert result["statistics"]["controls"]["energy_max_hartree"] < 1e-12
    assert result["statistics"]["controls"]["gradient_max_hartree_bohr"] < 1e-12
    # The first six inverse-distance coefficients are inherited exactly;
    # this checks the separated-fragment limit independently of the fit.
    reference = term.replacement.r0
    expected_c6 = .016*3.2**6
    assert term.replacement.coefficients[0][:6] == pytest.approx([0.]*6, abs=1e-20)
    assert term.replacement.coefficients[0][6] == pytest.approx(-expected_c6/reference**6)
    with pytest.raises(ValueError, match="outside qualified"):
        term.replacement.energy(min(p["pair_distance_bohr"] for p in request["training"])*.9)


def test_C2_virtual_site_can_retain_zero_dispersion_tail():
    request = problem()
    request["representation"] = "C2_inverse_distance"
    request["parent"]["coefficients"] = [0., 0.]
    result = fit_water_referenced_pair(request)
    # Even a rejected interpolation must not create artificial C6 on a
    # nondispersive charge site; inspect the saved runtime scalar directly.
    assert result["shape"]["inherited_c6_hartree_bohr6"] == 0.
    assert result["replacement"]["coefficients"][0][:7] == pytest.approx([0.]*7, abs=1e-20)


def test_host_preserves_water_and_coulomb_and_replaces_parent_once():
    root = Path(__file__).resolve().parents[1] / "examples/indole_explicit_solvent"
    sys.path.insert(0, str(root))
    from fixed_indole_water import FixedIndoleWater

    parameters = dict(solute_atoms=[
        dict(charge_e=-.2, rmin_half_angstrom=1.824, epsilon_kcal_mol=.17),
        dict(charge_e=.2, rmin_half_angstrom=.6, epsilon_kcal_mol=.0157)])
    original = FixedIndoleWater(parameters, [30., 30., 30.], 2, require_fmm=False)
    request = problem()
    request["reference_bohr"] = 6.
    rm = float(original.cross_rmin[0, 0])
    ep = float(original.cross_epsilon[0, 0])
    request["parent"] = asdict(SignedInversePowerPotential(
        6., 0., (12., 6.), (ep*(rm/6)**12, -2*ep*(rm/6)**6)))
    for point in request["training"] + request["controls"]:
        radius = point["pair_distance_bohr"] * 2
        point["pair_distance_bohr"] = radius
        energy = .01*((6/radius)**12-2*(6/radius)**6)
        gradient = .12*((6/radius)**6-(6/radius)**12)/radius
        point["QM_energy_hartree"] = (energy+point["remainder_energy_hartree"])/1.4
        point["QM_gradient_hartree_bohr"] = (
            gradient*.8+point["remainder_gradient_hartree_bohr"])/1.4
    result = fit_water_referenced_pair(request)
    assert result["accepted"]
    corrected_parameters = deepcopy(parameters)
    corrected_parameters["water_contact_pair_fits"] = [result]
    corrected = FixedIndoleWater(corrected_parameters, [30., 30., 30.], 2, require_fmm=False)
    water = original.water.reference_geometry_bohr
    xyz = np.vstack([[0., 0., 0.], [0., 1.9, 0.],
                     water+[8., 0., 0.], water+[-7., 1., 1.]])
    ec0, lj0, g0 = original.cross_energy_gradient(xyz)
    ec1, lj1, g1 = corrected.cross_energy_gradient(xyz)
    de, dg = SelectedPairReplacement.from_fit(result, [2, 5]).energy_gradient(xyz)
    assert ec0 == ec1
    assert lj1-lj0 == pytest.approx(de, abs=1e-14)
    np.testing.assert_allclose(g1-g0, dg, atol=1e-14)
    np.testing.assert_array_equal(original.q, corrected.q)
    np.testing.assert_array_equal(original.water.charges, corrected.water.charges)
    assert original.water.sigma_bohr == corrected.water.sigma_bohr
    assert original.water.epsilon_hartree == corrected.water.epsilon_hartree
    oxygens = xyz[[2, 5]]
    assert original.water._oxygen_lj(oxygens)[0] == corrected.water._oxygen_lj(oxygens)[0]
    from matrix_architect.water_pair_validation import verify_water_pair_runtime
    runtime = verify_water_pair_runtime(original, corrected, [xyz, xyz+[1., -2., .5]])
    assert runtime["passed"], runtime
    assert runtime["Cartesian_force_max_error_hartree_bohr"] < 1e-8
    altered = deepcopy(corrected_parameters)
    altered["solute_atoms"][0]["epsilon_kcal_mol"] *= 2
    with pytest.raises(ValueError, match="parent differs"):
        FixedIndoleWater(altered, [30., 30., 30.], 2, require_fmm=False).cross_energy_gradient(xyz)


def test_composed_profile_qualifies_physical_minimum_not_component_shape():
    from types import SimpleNamespace
    from matrix_architect.water_pair_validation import verify_water_pair_profile

    class AnalyticPair:
        def interaction_energy_gradient(self, xyz):
            delta = xyz[1]-xyz[0]
            radius = np.linalg.norm(delta)
            ratio = 6./radius
            energy = .01*(ratio**12-2*ratio**6)
            derivative = .12*(ratio**6-ratio**12)/radius
            gradient = np.vstack([-derivative*delta/radius, derivative*delta/radius])
            return SimpleNamespace(energy_hartree=energy,
                                   gradient_hartree_per_bohr=gradient)

    a2b = 1.8897261254578281
    definition = dict(reference_coordinates_angstrom=[[0., 0., 0.], [3., 0., 0.]],
        moving_atoms_zero_based=[1], contact_atoms_zero_based=[0, 1],
        acquired_interval_angstrom=[2.5, 5.], analytic_tail_check_to_angstrom=10.,
        target_minimum_angstrom=6./a2b, target_energy_hartree=-.01)
    record = verify_water_pair_profile(AnalyticPair(), definition)
    assert record["passed"], record
    assert record["minimum_position_error_angstrom"] < 1e-10
    definition["target_minimum_angstrom"] += .01
    assert not verify_water_pair_profile(AnalyticPair(), definition)["passed"]
