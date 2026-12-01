import numpy as np
import pytest
from matrix_kinetics.master_equation.statistical_inputs import StatisticalInventory


def test_actual_frozen_wl_dvr_rotation_and_thermo_owners_form_one_inventory():
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    from matrix_trinity.hdc_statistical import sample_hdc_windowed_wang_landau
    from matrix_dvr.msr import periodic_rotor_levels

    model = HDCPolynomialEnergy(
        50.0, np.array([100.0]), np.zeros((1, 1)), coordinate_id="ESALC-I:test"
    )
    result = sample_hdc_windowed_wang_landau(
        model,
        temperatures_K=(200.0, 300.0),
        max_total_quanta=4,
        energy_bins=5,
        window_bins=5,
        ladders=4,
        adaptation_steps=100000,
        measurement_steps=100000,
        burn_in_steps=1000,
        block_steps=500,
        target_log_modification_factor=0.001,
        partition_relative_standard_error=0.1,
    )
    assert result["converged"], result["sampling"].diagnostics
    inventory = StatisticalInventory.from_windowed_wang_landau(
        result, electronic_energy_cm=-1000.0, zero_point_cm=50.0, energy_reference="fragments"
    )
    delta = inventory.owner_result["energy_bin_edges_cm"][1]
    shifted = inventory.convolve_spectrum(
        [0.0],
        [1.0],
        sector="LAM",
        zero_point_cm=2 * delta,
        certificate=dict(qualified=True, provenance="analytic single-level support check"),
    )
    np.testing.assert_array_equal(shifted.owner_result["density_of_states"][:2], 0.0)
    assert shifted.state_measure("shifted").energy_cm.min() >= -950.0 + 2 * delta
    rotor = periodic_rotor_levels(3.0, 3, 100.0, basis_size=21)[:4]
    check = periodic_rotor_levels(3.0, 3, 100.0, basis_size=27)[:4]
    error = float(np.max(abs(rotor - check)))
    assert error < 10.0
    certificate = dict(
        qualified=True, provenance="analytic cosine DVR: 21/27 basis comparison", error_cm=error
    )
    completed = inventory.convolve_spectrum(
        rotor - rotor[0],
        np.ones(4),
        sector="LAM",
        zero_point_cm=float(rotor[0]),
        certificate=certificate,
    )
    completed = completed.convolve_spectrum(
        [0.0, 2.0, 6.0],
        [1, 3, 5],
        sector="rotation",
        zero_point_cm=0.0,
        certificate=dict(qualified=True, provenance="finite rigid-rotor spectrum"),
    )
    states = completed.state_measure("complex")
    assert states.sectors == ("SAM", "LAM", "rotation") and states.reference == "fragments"
    beta = 1.438776877 / np.array([200.0, 300.0])
    expected = np.log(np.exp(-beta[:, None] * rotor).sum(axis=1)) + np.log(
        np.exp(-beta[:, None] * np.array([0.0, 2.0, 6.0])) @ np.array([1, 3, 5])
    )
    np.testing.assert_allclose(
        completed.owner_result["log_partition_statistical"] - result["log_partition_vibrational"],
        expected,
        rtol=1e-8,
        atol=1e-8,
    )
    assert not completed.provenance["sampling_diagnostics"]["adaptive_observations_used"]
    with pytest.raises(ValueError, match="already included"):
        completed.convolve_spectrum(
            [0], [1], sector="LAM", zero_point_cm=0, certificate=certificate
        )
    with pytest.raises(ValueError, match="certificate"):
        inventory.convolve_spectrum([0], [1], sector="LAM", zero_point_cm=0, certificate={})


def test_existing_regularized_dvr_table_is_sampled_by_existing_frozen_wl_kernel():
    from matrix_dvr.regularized_modes import regularized_mode_levels
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    from matrix_trinity.hdc_statistical import sample_hdc_windowed_wang_landau
    from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau

    levels = regularized_mode_levels(
        100.0,
        0.0,
        -10.0,
        max_quanta=4,
        grid_points=64,
        half_width=8.0,
        fundamental_anchor_cm=100.0,
        model="handy-gaussian",
        beta=0.02,
    )["excitation_levels_cm"]
    model = HDCPolynomialEnergy(
        50.0, np.array([100.0]), np.array([[-5.0]]), coordinate_id="ESALC-I:regularized"
    )
    result = sample_hdc_windowed_wang_landau(
        model,
        temperatures_K=(200.0, 300.0),
        max_total_quanta=4,
        mode_levels_cm=levels[None, :],
        energy_bins=6,
        window_bins=6,
        ladders=4,
        adaptation_steps=100000,
        measurement_steps=100000,
        burn_in_steps=1000,
        block_steps=500,
        target_log_modification_factor=0.001,
        partition_relative_standard_error=0.1,
    )
    sampled = result["sampling"]
    assert result["converged"], sampled.diagnostics
    assert sampled.diagnostics["diagonal_mode_levels_supplied"]
    from matrix_chem import Phy, get_physical_constants

    c = get_physical_constants()
    beta = c[Phy.PLANCK] * c[Phy.C_LIGHT] / (c[Phy.BOLTZMANN] * np.array([200.0, 300.0]))
    exact = np.exp(-beta[:, None] * levels).sum(axis=1)
    assert np.all(
        abs(sampled.partition_sums - exact)
        < np.maximum(5 * sampled.partition_standard_error, 0.03 * exact)
    )
    changed = levels.copy()
    changed[2] += 1.0
    with pytest.raises(ValueError, match="signature"):
        sample_integer_windowed_wang_landau(
            [100.0],
            [[-5.0]],
            inverse_temperatures=beta,
            max_total_quanta=4,
            mode_levels_cm=changed[None, :],
            energy_bins=6,
            window_bins=6,
            ladders=4,
            adaptation_steps=100000,
            measurement_steps=100000,
            burn_in_steps=1000,
            block_steps=500,
            target_log_modification_factor=0.001,
            partition_relative_standard_error=0.1,
            resume=sampled.checkpoint,
        )
