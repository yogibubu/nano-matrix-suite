"""Independent stationary limits, retained-space covariance and SATI regression."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_trinity.solution_pmm import reference_from_owner, transition_lines, complex_array, observable_channel
from matrix_trinity.coupled_vibronic import linear_vibronic_hamiltonian, coupled_vibronic_reference, coupled_raman_reference


def fixture(n=2):
    hn = np.diag(np.arange(n)*500.)
    q = np.diag(np.sqrt(np.arange(1, n)/2), 1); q += q.T
    e = np.diag([10000., 10500.])
    g = np.array([[[0., 75.], [75., 0.]]])
    mu = np.zeros((2, n, n, 3), complex)
    mu[0, :, :, 0] = np.eye(n)
    mu[1, :, :, 1] = 2*np.eye(n)
    ref = reference_from_owner(SimpleNamespace(energies_cm=np.diag(hn), eigenvectors=np.eye(n)),
        {"electric_dipole": np.eye(n)[:, :, None]*np.array([1., 0., 0.])}, basis_id="ground",
        coordinate_model="curvilinear", force_field_sha256="f"*64, kinetic_sha256="a"*64,
        producer="analytic retained-model fixture", environment_id="env", geometry_id="ref",
        nuclear_model="gvpt2+dvr", motion_partition=dict(small_amplitude_gvpt2=["stretch"],
            large_amplitude_quantum={}, classical=["solvent"], stretching_modes=["stretch"]))
    meta = {k: deepcopy(ref[k]) for k in ("basis_id", "coordinate_model", "force_field_sha256", "kinetic_sha256",
        "producer", "environment_id", "geometry_id", "nuclear_model", "motion_partition")}
    meta["basis_id"] = "coupled-final"
    return ref, hn, q[None], e, g, mu, meta


def exported(data):
    ref, hn, q, e, g, mu, meta = data
    return coupled_vibronic_reference(ref, hn, q, e, g, {"electric_dipole": mu},
        electronic_labels=["Lb", "La"], nuclear_basis_id="shared-nuclear-space", final_surface_metadata=meta)


def absorption():
    return dict(name="electronic_absorption", operators=["electric_dipole"], form=np.eye(3).tolist(),
        units="electric-dipole atomic-unit squared", population_convention="initial")


def test_uncoupled_limit_recovers_two_independent_surfaces_and_total_strength():
    data = list(fixture()); data[4] = np.zeros_like(data[4])
    result = transition_lines(exported(data), absorption(), temperature_K=0)
    np.testing.assert_allclose(result["wavenumbers_cm"][:4], [10000, 10500, 10500, 11000])
    assert sum(result["strengths"]) == pytest.approx(5.)
    assert np.count_nonzero(result["strengths"]) == 2


def test_coordinate_dependent_coupling_gives_exact_resonant_doublet_and_intensity_borrowing():
    data = list(fixture()); data[5][:] = 0.; data[5][1, 0, 0, 0] = 1.
    result = transition_lines(exported(data), absorption(), temperature_K=0)
    bright = result["strengths"] > 1e-10
    np.testing.assert_allclose(np.asarray(result["wavenumbers_cm"])[bright], 10500+np.array([-1, 1])*75/np.sqrt(2))
    np.testing.assert_allclose(np.asarray(result["strengths"])[bright], [.5, .5])


def test_common_complex_electronic_rotation_preserves_spectrum_and_coherent_raman():
    data = list(fixture()); before = exported(data)
    u = np.array([[1., 1j], [1j, 1.]])/np.sqrt(2)
    data[3] = u.conj().T @ data[3] @ u
    data[4] = np.array([u.conj().T @ v @ u for v in data[4]])
    data[5] = np.einsum("ab,bnix->anix", u.conj().T, data[5])
    after = exported(data)
    a = transition_lines(before, absorption(), temperature_K=350)
    b = transition_lines(after, absorption(), temperature_K=350)
    np.testing.assert_allclose(a["wavenumbers_cm"], b["wavenumbers_cm"], atol=1e-10)
    np.testing.assert_allclose(a["strengths"], b["strengths"], atol=1e-11)
    ra = coupled_raman_reference(before, 10400., 100.)
    rb = coupled_raman_reference(after, 10400., 100.)
    np.testing.assert_allclose(complex_array(ra["operators"]["polarizability"]),
                               complex_array(rb["operators"]["polarizability"]), atol=1e-9)


def test_coupled_raman_matches_independent_matrix_resolvent_with_both_orderings():
    ref = exported(fixture()); hi = complex_array(ref["hamiltonian_cm"])
    he = complex_array(ref["final_surface"]["hamiltonian_cm"])
    mu = complex_array(ref["operators"]["electric_dipole"])
    from matrix_gf.harmonic import CM_PER_HARTREE
    actual = complex_array(coupled_raman_reference(ref, 10200., 130.)["operators"]["polarizability"])
    expected = np.empty_like(actual)
    for f in range(len(hi)):
        for i in range(len(hi)):
            for a in range(3):
                for b in range(3):
                    expected[f, i, a, b] = CM_PER_HARTREE*(
                        mu[:, f, a].conj() @ np.linalg.solve(he-(hi[i,i]+10200.+130j)*np.eye(len(he)), mu[:, i, b])
                        + mu[:, f, b].conj() @ np.linalg.solve(he+(10200.-hi[f,f]+130j)*np.eye(len(he)), mu[:, i, a]))
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-10)


def test_zero_coupling_rr_matches_existing_sati_fc_ht_owner_and_units():
    from matrix_trinity import HarmonicVibronicModel, harmonic_resonance_raman
    data = list(fixture(4)); data[4] = np.zeros_like(data[4])
    models = []
    for a, origin in enumerate([10000., 10500.]):
        mu = np.array([1., .2j, .1])*(a+1)
        gradient = np.array([.05, .02j, -.03])
        data[5][a] = np.eye(4)[:, :, None]*mu + data[2][0, :, :, None]*gradient
        models.append(HarmonicVibronicModel([500.], [500.], [[1.]], [0.], origin, mu, gradient[:, None],
            provenance=dict(initial_normal_basis_sha256="common")))
    old = harmonic_resonance_raman(models, [10200.], gamma_cm=120., include_rayleigh=True,
        maximum_final_quanta=2, maximum_intermediate_quanta=3, workers=1)
    ref = coupled_raman_reference(exported(data), 10200., 120.)
    tensor = complex_array(ref["operators"]["polarizability"])
    for j, quanta in enumerate(old["final_quanta"]):
        np.testing.assert_allclose(tensor[quanta[0], 0], old["polarizability_au"][0, j], rtol=2e-12, atol=1e-10)
    lines = transition_lines(ref, observable_channel("Raman", laser_wavenumber_cm=10200.), temperature_K=0)
    for shift in (500., 1000.):
        selected = np.asarray(lines["wavenumbers_cm"]) == shift
        expected = old["isotropic_90deg_total_m2_sr"][0, old["raman_shifts_cm"] == shift].sum()
        assert np.asarray(lines["strengths"])[selected].sum() == pytest.approx(expected, rel=3e-12)


def test_full_coupled_pmm_perturbation_preserves_offdiagonal_state_response():
    ref = exported(fixture()); channel = absorption()
    base = transition_lines(ref, channel, temperature_K=300.)
    perturbation = dict(basis_id=ref["basis_id"], environment_id=ref["environment_id"], geometry_id=ref["geometry_id"],
        delta_hamiltonian_cm=np.zeros((2, 2)).tolist(), final_basis_id=ref["final_surface"]["basis_id"],
        delta_final_hamiltonian_cm=np.eye(4).tolist())
    shifted = transition_lines(ref, channel, temperature_K=300., perturbation=perturbation)
    np.testing.assert_allclose(shifted["wavenumbers_cm"], np.asarray(base["wavenumbers_cm"])+1)
    np.testing.assert_allclose(shifted["strengths"], base["strengths"])


@pytest.mark.parametrize("problem", ["metric", "shape", "hermiticity", "budget", "width"])
def test_incompatible_inputs_are_rejected(problem):
    data = list(fixture())
    if problem == "metric":
        data[6]["kinetic_sha256"] = ""
    elif problem == "shape":
        data[5] = data[5][:1]
    elif problem == "hermiticity":
        data[4][0, 1, 0] = 0.
    elif problem == "budget":
        with pytest.raises(ValueError, match="budget"):
            linear_vibronic_hamiltonian(data[1], data[2], data[3], data[4], maximum_states=3)
        return
    elif problem == "width":
        with pytest.raises(ValueError, match="HWHM"):
            coupled_raman_reference(exported(data), 10200., 0.)
        return
    with pytest.raises(ValueError):
        exported(data)


def test_coupled_reference_is_consumed_by_registered_keymaker_ensemble(tmp_path):
    import json
    from matrix_gui.keymaker_cli import run
    from matrix_cypher.solution_spectroscopy import prepare_solution_spectroscopy
    plan = prepare_solution_spectroscopy(dict(schema="matrix.cypher.solution_spectroscopy_request.v1",
        scenario="rigid_water", temperature_K=300.,
        environment=dict(ellipsoid_semiaxes_angstrom=[10., 9., 8.], ellipsoid_center_angstrom=[0.,0.,0.],
            ellipsoid_orientation=np.eye(3).tolist(), first_shell_quantum=True),
        clustering=dict(rms_threshold=.5, seed=734),
        conformers=[dict(id="c0", probability=1., descriptors=[[0.],[.1]], frame_ids=["r0","r1"],
            conditional_frame_probabilities=[.5,.5], hydrogen_bond_signatures=[[1],[1]],
            quantum_region_signatures=["shell"]*2,
            sampling=dict(sampler="MD", source_sha256="analytic-fixture", temperature_K=300.))]))
    assert len(plan["groups"]) == 1
    group = plan["groups"][0]; data = list(fixture())
    for metadata in (data[0], data[6]):
        metadata["environment_id"] = group["environment_id"]
        metadata["geometry_id"] = group["representative_frame_id"]
    ref = exported(data)
    frames = {name: dict(basis_id=ref["basis_id"], environment_id=ref["environment_id"],
        geometry_id=ref["geometry_id"], final_basis_id=ref["final_surface"]["basis_id"],
        delta_hamiltonian_cm=np.zeros((2,2)).tolist(), delta_final_hamiltonian_cm=np.zeros((4,4)).tolist())
        for name in group["frame_ids"]}
    request = dict(schema="matrix.seraph.solution_protocol_request.v1", stage="assemble", payload=dict(
        stage="assemble", plan=plan, references={group["id"]: dict(reference=ref, perturbations=frames,
            plan_sha256=plan["plan_sha256"])}, axis_cm=np.linspace(8000.,12000.,401).tolist(),
        hwhm_cm=15., channels=[absorption()]))
    source=tmp_path/"request.json"; destination=tmp_path/"result.json"
    source.write_text(json.dumps(request))
    assert run(["--solution-spectroscopy",str(source),"--solution-output",str(destination)]) == 0
    result=json.loads(destination.read_text())["result"]
    assert result["status"] == "assembled_finite_model"
    profile=result["channels"]["electronic_absorption"]
    np.testing.assert_allclose(profile["fluctuation"],0,atol=1e-14)
    assert max(profile["total"]) > 0
