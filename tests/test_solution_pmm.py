from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import h, c, k

from matrix_trinity.solution_pmm import (
    reference_from_owner, transition_lines, encode_complex, validate_reference,
    observable_channel, complex_array,
)


def reference():
    operator = np.zeros((3, 3, 1))
    operator[0, 1, 0] = operator[1, 0, 0] = 1.
    operator[1, 2, 0] = operator[2, 1, 0] = np.sqrt(2.)
    return reference_from_owner(
        SimpleNamespace(energies_cm=np.array([0., 1000., 2000.]), eigenvectors=np.eye(3)),
        {"mu": operator}, basis_id="qualified-basis", coordinate_model="curvilinear",
        force_field_sha256="f" * 64, kinetic_sha256="a" * 64, producer="TRINITY",
        environment_id="environment", geometry_id="frame-0", nuclear_model="gvpt2+dvr",
        motion_partition=dict(small_amplitude_gvpt2=["stretch"],
                              large_amplitude_quantum={"torsion": "fourier"},
                              classical=["solvent-poses"], stretching_modes=["stretch"]))


def channel():
    return dict(name="IR", operators=["mu"], form=[[1.]], units="dipole-au-squared",
                population_convention="net_absorption")


def perturbation(ref, delta):
    return dict(basis_id=ref["basis_id"], geometry_id=ref["geometry_id"],
                environment_id=ref["environment_id"], delta_hamiltonian_cm=np.asarray(delta).tolist())


def test_finite_temperature_hot_bands_match_independent_boltzmann_populations():
    ref = reference(); t = 300.
    result = transition_lines(ref, channel(), temperature_K=t)
    # TRINITY intentionally preserves its published CODATA-2010 constants.
    q = np.exp(-6.62606957e-34 * (c*100) * 1000 / (1.3806488e-23*t))
    contemporary_q = np.exp(-h*c*100*1000/(k*t))
    assert abs(q/contemporary_q-1) < 3e-7
    p = np.array([1., q, q*q]); p /= p.sum()
    # Positive transitions are 0->1, 0->2 (dark), and 1->2.
    np.testing.assert_allclose(result["wavenumbers_cm"], [1000., 2000., 1000.])
    np.testing.assert_allclose(result["strengths"], [p[0]-p[1], 0., 2*(p[1]-p[2])], rtol=2e-8)
    assert not result["diagnostics"]["infinite_basis_convergence_certified"]


def test_small_matrix_pmm_agrees_with_analytic_two_level_mixing():
    ref = reference()
    ref["hamiltonian_cm"] = [[0., 0.], [0., 1000.]]
    ref["operators"]["mu"] = [[[0.], [1.]], [[1.], [0.]]]
    v = 50.
    result = transition_lines(ref, channel(), temperature_K=0,
                              perturbation=perturbation(ref, [[0., v], [v, 0.]]))
    np.testing.assert_allclose(result["wavenumbers_cm"], [np.sqrt(1000**2+4*v*v)])
    np.testing.assert_allclose(result["strengths"], [1000**2/(1000**2+4*v*v)])


def test_property_phase_and_common_basis_covariance_preserve_signed_observable():
    ref = reference()
    mu = np.asarray(ref["operators"]["mu"]["real"])
    ref["operators"]["m"] = encode_complex(1j*mu)
    signed = dict(name="VCD", operators=["mu", "m"],
                  form=encode_complex([[0., .5j], [-.5j, 0.]]), units="signed-au")
    expected = transition_lines(ref, signed, temperature_K=300.)
    phases = np.diag(np.exp(1j*np.array([.3, -.8, .4])))
    ref["hamiltonian_cm"] = encode_complex(phases.conj().T @ np.diag([0., 1000., 2000.]) @ phases)
    for name, value in (("mu", mu), ("m", 1j*mu)):
        ref["operators"][name] = encode_complex(np.einsum("ai,abx,bj->ijx", phases.conj(), value, phases))
    actual = transition_lines(ref, signed, temperature_K=300.)
    np.testing.assert_allclose(actual["strengths"], expected["strengths"], atol=1e-14)
    assert np.min(actual["strengths"]) < 0


def test_cross_surface_vibronic_operator_retains_thermal_initial_states():
    ref = reference(); final = reference()
    final["basis_id"] = "excited-basis"
    final["hamiltonian_cm"] = np.diag([10000., 11100., 12200.]).tolist()
    ref["final_surface"] = {key: value for key, value in final.items()
                            if key not in {"operators", "schema"}}
    ref["operators"]["mu"] = np.eye(3)[:, :, None].tolist()
    ch = channel(); ch["population_convention"] = "initial"
    lines = transition_lines(ref, ch, temperature_K=300.)
    assert lines["strengths"].sum() == pytest.approx(1.)
    assert lines["wavenumbers_cm"][0] == 10000.
    delta = perturbation(ref, np.zeros((3, 3)))
    delta.update(final_basis_id="excited-basis", delta_final_hamiltonian_cm=np.eye(3).tolist())
    shifted = transition_lines(ref, ch, temperature_K=300., perturbation=delta)
    np.testing.assert_allclose(shifted["wavenumbers_cm"], lines["wavenumbers_cm"]+1.)


@pytest.mark.parametrize("corruption", ["basis", "partition", "stretch", "kinetic", "hermiticity"])
def test_incompatible_or_incomplete_scientific_handoffs_are_rejected(corruption):
    ref = reference()
    if corruption == "basis":
        delta = perturbation(ref, np.zeros((3, 3))); delta["basis_id"] = "other"
        with pytest.raises(ValueError, match="basis"):
            transition_lines(ref, channel(), temperature_K=0, perturbation=delta)
        return
    if corruption == "partition": ref["motion_partition"]["classical"].append("torsion")
    if corruption == "stretch": ref["motion_partition"]["stretching_modes"].append("torsion")
    if corruption == "kinetic": ref["kinetic_sha256"] = ""
    if corruption == "hermiticity": ref["hamiltonian_cm"][0][1] = 1.
    with pytest.raises(ValueError): validate_reference(ref)


def test_explicit_thermal_mass_is_not_renormalized_or_reused_at_another_temperature():
    ref = reference()
    ref.update(thermal_retained_probability=.8, thermal_temperature_K=300.)
    ch = channel(); ch["population_convention"] = "initial"
    result = transition_lines(ref, ch, temperature_K=300.)
    assert result["diagnostics"]["initial_population_retained"] == pytest.approx(.8)
    with pytest.raises(ValueError, match="different temperature"):
        transition_lines(ref, ch, temperature_K=600.)


def test_pdvci_export_requires_essential_small_block_and_external_dressing():
    ref = reference(); ref["nuclear_model"] = "pdvci"
    with pytest.raises(ValueError, match="small P"):
        validate_reference(ref)
    ref["motion_partition"]["variational_policy"] = "essential_resonance_block_with_perturbative_external_dressing"
    validate_reference(ref)


def test_builtin_channels_match_existing_owner_contractions_including_complex_roa():
    from matrix_trinity.chiroptical import vcd_rotatory_strength, roa_scp_backscattering
    from matrix_trinity.vibronic_raman import raman_orientation_invariants
    from matrix_gf.harmonic import CM_PER_HARTREE
    rng = np.random.default_rng(42)
    for kind, size in (("IR", 3), ("VCD", 6), ("Raman", 9), ("ROA", 45)):
        value = rng.normal(size=size)+1j*rng.normal(size=size)
        channel = observable_channel(kind, laser_wavenumber_cm=20000.)
        actual = np.vdot(value, complex_array(channel["form"]) @ value).real
        if kind == "IR": expected = np.vdot(value, value).real
        elif kind == "VCD": expected = vcd_rotatory_strength(value[:3], value[3:])
        elif kind == "Raman": expected = sum(raman_orientation_invariants(value.reshape(3, 3)))
        else:
            expected = roa_scp_backscattering(value[:9].reshape(3, 3), value[9:18].reshape(3, 3),
                value[18:].reshape(3, 3, 3), incident_frequency_au=20000./CM_PER_HARTREE).roa_activity
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_same_raman_photon_factor_and_antisymmetric_tensor_as_existing_sati_owner():
    from matrix_trinity.vibronic_raman import _results
    ref = reference()
    alpha = np.array([[1., 2j, 0.], [-1j, .7, .3], [0., .3, -.5]])
    operator = np.zeros((3, 3, 3, 3), complex)
    operator[1, 0] = alpha
    operator[0, 1] = alpha.conj()
    ref["operators"] = {"polarizability": encode_complex(operator)}
    ch = observable_channel("Raman", laser_wavenumber_cm=20000.)
    lines = transition_lines(ref, ch, temperature_K=0.)
    lower = SimpleNamespace(initial_frequencies_cm=np.array([1000.]), provenance={})
    expected = _results(np.array([20000.]), np.array([[0]]), np.array([[1]]), np.array([0]),
        np.array([0]), np.array([1.]), alpha[None, None, :, :], {}, [lower], "fixture")
    index = np.flatnonzero(lines["wavenumbers_cm"] == 1000.)[0]
    assert lines["strengths"][index] == pytest.approx(expected["isotropic_90deg_total_m2_sr"][0, 0], rel=1e-13)


def test_actual_periodic_dvr_owner_exports_its_eigenbasis_without_reinterpretation():
    from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr
    angles = np.arange(16) * 2*np.pi/16
    owner = solve_periodic_torsion_dvr(20*(1-np.cos(angles)), np.full(16, 5.), level_count=4)
    prop = np.cos(angles)
    metadata = {k: v for k, v in reference().items() if k in {
        "basis_id", "coordinate_model", "force_field_sha256", "kinetic_sha256", "producer",
        "environment_id", "geometry_id", "nuclear_model", "motion_partition"}}
    metadata["motion_partition"] = dict(small_amplitude_gvpt2=[], large_amplitude_quantum={"torsion": "dvr"}, classical=[])
    exported = reference_from_owner(owner, {"mu": np.diag(prop)[:, :, None]}, **metadata)
    expected = owner.eigenvectors.conj().T @ np.diag(prop) @ owner.eigenvectors
    np.testing.assert_allclose(complex_array(exported["operators"]["mu"])[:, :, 0], expected, atol=1e-14)
    lines = transition_lines(exported, channel(), temperature_K=0)
    np.testing.assert_allclose(lines["strengths"], np.r_[abs(expected[1:, 0])**2, np.zeros(3)], atol=1e-14)


def test_actual_small_p_pdvci_exports_dressed_properties_and_keeps_external_space():
    from matrix_pdvci import (harmonic_mode, ProductOperator, ProductTerm,
        DressedSelectionSettings, solve_dressed_selected_vci, dressed_transition_matrix)
    from matrix_trinity.solution_pmm import reference_from_pdvci
    mode = harmonic_mode(800., label="stretch", active_size=2, virtual_size=6)
    hamiltonian = ProductOperator((mode,), (ProductTerm(1., ((0, "h1d_cm"),)), ProductTerm(3., ((0, "q3"),))))
    dipole = ProductOperator((mode,), (ProductTerm(1., ((0, "q"),)),))
    owner = solve_dressed_selected_vci(hamiltonian, tuple((i,) for i in range(6)), ((0,), (1,)),
        settings=DressedSelectionSettings(roots=2, workers=1, energy_score_threshold_cm=1e9,
            wavefunction_weight_threshold=1e9, property_strength_threshold=1e9))
    assert owner.converged and len(owner.variational_indices) == 2 and owner.external_amplitudes.size
    metadata = {k: v for k, v in reference().items() if k in {
        "basis_id", "coordinate_model", "force_field_sha256", "kinetic_sha256", "producer",
        "environment_id", "geometry_id", "motion_partition"}}
    metadata["motion_partition"] = dict(small_amplitude_gvpt2=["stretch"], large_amplitude_quantum={},
        classical=[], stretching_modes=["stretch"],
        variational_policy="essential_resonance_block_with_perturbative_external_dressing")
    exported = reference_from_pdvci(owner, {"mu": [dipole]}, **metadata)
    expected = dressed_transition_matrix(dipole, owner)
    actual = transition_lines(exported, channel(), temperature_K=0)
    np.testing.assert_allclose(actual["strengths"], [abs(expected[1, 0])**2])
    np.testing.assert_allclose(actual["wavenumbers_cm"], [np.diff(owner.energies_cm)[0]])
    assert len(owner.variational_indices) == 2
