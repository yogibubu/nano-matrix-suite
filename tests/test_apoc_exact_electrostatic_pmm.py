"""Independent exact Coulomb, spatial response and frozen-reference checks."""
import numpy as np
import pytest

from matrix_apoc.electrostatic_pmm import (
    coulomb_ao_operator, diagonalize_pmm, project_tda_one_body, project_ground_and_tda_one_body,
    relaxed_local_excitation_change,
    cached_coulomb_ao_operator, evaluate_exact_pmm_ensemble,
)


def test_exact_coulomb_has_electron_sign_and_matches_independent_rinv(monkeypatch):
    pyscf = pytest.importorskip('pyscf')
    def forbidden(*args, **kwargs):
        raise AssertionError('No SCF calculation is permitted by the integral-only path')
    monkeypatch.setattr(pyscf.scf.hf.SCF, 'kernel', forbidden)
    mol = pyscf.gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    points = np.array([[.2, .4, 3.], [1., -2., 4.], [-3., 1., 2.]])
    charges = np.array([.4, -.7, .3])
    expected = np.zeros((mol.nao, mol.nao))
    for q, point in zip(charges, points):
        with mol.with_rinv_origin(point):
            expected -= q*mol.intor('int1e_rinv')
    for batch in [1, 2, 64]:
        np.testing.assert_allclose(coulomb_ao_operator(mol, points, charges, batch_size=batch),
                                   expected, atol=3e-13, rtol=0)
    assert coulomb_ao_operator(mol, points[:1], np.ones(1))[0, 0] < 0


def test_projection_matches_explicit_slater_condon_and_preserves_phase():
    rng = np.random.default_rng(16)
    c = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    a = rng.normal(size=(6, 6)); op = a+a.T
    occupied = np.repeat([0, 1], 3); virtual = np.tile([2, 3, 4], 2)
    x = np.linalg.qr(rng.normal(size=(6, 3)))[0].T
    mo = c.T @ op @ c
    configuration = np.array([[
        (mo[a, b] if i == j else 0)-(mo[j, i] if a == b else 0)
        for j, b in zip(occupied, virtual)] for i, a in zip(occupied, virtual)])
    actual = project_tda_one_body(op, c, x, occupied, virtual)
    np.testing.assert_allclose(actual, x @ configuration @ x.T, atol=5e-15, rtol=0)
    np.testing.assert_allclose(project_tda_one_body(op+7*np.eye(6), c, x, occupied, virtual),
                               actual, atol=2e-14, rtol=0)
    energy = np.array([.15, .20, .28])
    e, u = diagonalize_pmm(energy, actual*.001)
    phase = np.diag([-1., 1., -1.])
    ep, _ = diagonalize_pmm(energy, phase @ actual @ phase*.001)
    np.testing.assert_allclose(e, ep, atol=2e-16, rtol=0)
    np.testing.assert_allclose((np.diag(energy)+actual*.001) @ u, u*e, atol=2e-16)


def test_exact_operator_recovers_out_of_plane_response_missing_from_monopoles():
    pyscf = pytest.importorskip('pyscf')
    mol = pyscf.gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    s = mol.intor('int1e_ovlp')
    eigenvalues, vectors = np.linalg.eigh(s)
    c = (vectors/np.sqrt(eigenvalues)) @ vectors.T
    # One occupied s, with a second s and pz as virtual orbitals on one atom.
    occupied = np.array([0, 0]); virtual = np.array([1, 4]); x = np.eye(2)
    position = mol.intor('int1e_r', comp=3, hermi=1)
    z = project_tda_one_body(position[2], c, x, occupied, virtual)
    assert abs(z[0, 1]) > .1
    r = 10000.
    exact = project_tda_one_body(coulomb_ao_operator(mol, [[0, 0, r]], [1.]),
                                c, x, occupied, virtual)
    np.testing.assert_allclose(exact[0, 1]*r*r, -z[0, 1], atol=2e-8, rtol=0)
    # All AO centers have z=0. An atom-potential monopole representation has
    # only a spatially constant AO operator and therefore zero excitation effect.
    monopole = project_tda_one_body(-s/r, c, x, occupied, virtual)
    np.testing.assert_allclose(monopole, 0, atol=2e-19, rtol=0)


def test_public_exact_cli_uses_saved_orbitals_and_integrals_only(tmp_path, monkeypatch):
    pyscf = pytest.importorskip('pyscf')
    from matrix_apoc.cli import main
    mol = pyscf.gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    s = mol.intor('int1e_ovlp'); v, u = np.linalg.eigh(s)
    c = (u/np.sqrt(v)) @ u.T
    def forbidden(*args, **kwargs):
        raise AssertionError('The public PMM command must not launch SCF')
    monkeypatch.setattr(pyscf.scf.hf.SCF, 'kernel', forbidden)
    (tmp_path/'molecule.json').write_text(mol.dumps())
    np.savez(tmp_path/'reference.npz', coefficients=c, amplitudes=np.ones((1, 1)),
             occupied=np.array([0]), virtual=np.array([1]), excitation_energies_hartree=[.2])
    points = np.array([[0., 0., 3.], [1., 2., -4.]])
    q = np.array([.4, -.4])
    np.savez(tmp_path/'frames.npz', point_charge_frames_bohr=points[None], point_charges_electron=q)
    assert main(['pmm', '--model', 'exact-coulomb', '--molecule', str(tmp_path/'molecule.json'),
                 '--reference', str(tmp_path/'reference.npz'), '--frames', str(tmp_path/'frames.npz'),
                 '--output', str(tmp_path/'result.npz')]) == 0
    op = np.zeros_like(s)
    for charge, point in zip(q, points):
        with mol.with_rinv_origin(point):
            op -= charge*mol.intor('int1e_rinv')
    expected = .2+c[:, 1] @ op @ c[:, 1]-c[:, 0] @ op @ c[:, 0]
    with np.load(tmp_path/'result.npz') as data:
        np.testing.assert_allclose(data['excitation_energies_hartree'], [[expected]], atol=2e-14, rtol=0)
        assert str(data['electrostatic_model']) == 'exact-coulomb'
    assert main(['pmm', '--model', 'exact-coulomb', '--include-ground-state',
                 '--molecule', str(tmp_path/'molecule.json'),
                 '--reference', str(tmp_path/'reference.npz'), '--frames', str(tmp_path/'frames.npz'),
                 '--output', str(tmp_path/'ground_result.npz')]) == 0
    expected_gap = np.sqrt(expected**2+8*(c[:, 0] @ op @ c[:, 1])**2)
    with np.load(tmp_path/'ground_result.npz') as data:
        np.testing.assert_allclose(data['excitation_energies_hartree'], [[expected_gap]], atol=2e-14, rtol=0)
        assert bool(data['include_ground_state'])
        assert data['ground_eigenvalue_hartree'][0] < 0


def test_singlet_ground_coupling_and_perturbed_ground_subtraction():
    # One spatial singlet excitation. The exact two-state gap is analytically
    # sqrt((Delta + V11 - V00)^2 + 4 |sqrt(2) V_ov|^2).
    c = np.eye(2); x = np.ones((1, 1)); oi, va = np.array([0]), np.array([1])
    op = np.array([[-.1, .02], [.02, .03]])
    v = project_ground_and_tda_one_body(op, c, x, oi, va)
    np.testing.assert_allclose(v, [[0., np.sqrt(2.)*.02], [np.sqrt(2.)*.02, .13]], atol=2e-17)
    e, u = diagonalize_pmm([0., .2], v)
    assert e[0] < 0
    np.testing.assert_allclose(e[1]-e[0], np.sqrt(.33**2+8*.02**2), atol=1e-16)
    assert abs((e[1]-e[0])-e[1]) > .001
    vp = project_ground_and_tda_one_body(op, c, -x, oi, va)
    ep, _ = diagonalize_pmm([0., .2], vp)
    np.testing.assert_allclose(e, ep, atol=1e-16)
    np.testing.assert_allclose(project_ground_and_tda_one_body(op+3*np.eye(2), c, x, oi, va),
                               v, atol=4e-16)


def test_relaxed_local_density_is_the_energy_derivative_and_is_gauge_invariant():
    # Independent analytic two-state energy. Both states are stationary relaxed
    # eigenvectors at the representative field. No SCF job is used.
    h0 = np.array([[-.7, .03], [.03, -.2]])
    operator = np.array([[.4, .11], [.11, -.2]])
    field = .3
    energies, vectors = np.linalg.eigh(h0+field*operator)
    ground = np.outer(vectors[:, 0], vectors[:, 0])
    excited = np.outer(vectors[:, 1], vectors[:, 1])[None]
    delta = 1e-5
    predicted = relaxed_local_excitation_change(delta*operator, ground, excited, np.eye(2))[0]
    ep = np.linalg.eigvalsh(h0+(field+delta)*operator)
    em = np.linalg.eigvalsh(h0+(field-delta)*operator)
    derivative_times_delta = ((ep[1]-ep[0])-(em[1]-em[0]))/2
    np.testing.assert_allclose(predicted, derivative_times_delta, atol=3e-15, rtol=0)
    np.testing.assert_allclose(relaxed_local_excitation_change(
        delta*operator+7*np.eye(2), ground, excited, np.eye(2)), [predicted], atol=2e-15, rtol=0)
    np.testing.assert_array_equal(relaxed_local_excitation_change(np.zeros((2, 2)),
        ground, excited, np.eye(2)), [0.])
    assert energies[0] < energies[1]


def test_link_import_requires_relaxed_ci_density_and_never_uses_rho1(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from matrix_link.electronic_pmm import read_gdv_relaxed_density
    from matrix_gaussian import scf_checkpoint
    p = tmp_path/'saved.faf'; p.write_bytes(b'qualified-test-record')
    expected = np.array([[1.2, .08], [.08, .8]])
    def read(path, *, labels):
        assert labels == ['ALPHA CI DENSITY MATRIX']
        return {labels[0]:SimpleNamespace(values=np.array([.6, .04, .4]))}
    monkeypatch.setattr(scf_checkpoint, 'read_gaussian_binary_arrays', read)
    actual, report = read_gdv_relaxed_density(p, np.eye(2), 2)
    np.testing.assert_array_equal(actual, expected)
    assert report['density_kind'].startswith('relaxed')
    def missing(*args, **kwargs):
        raise scf_checkpoint.GaussianSCFCheckpointError('only unrelaxed CIS RHO(1) exists')
    monkeypatch.setattr(scf_checkpoint, 'read_gaussian_binary_arrays', missing)
    with pytest.raises(ValueError, match='not a substitute'):
        read_gdv_relaxed_density(p, np.eye(2), 2)


@pytest.mark.parametrize('size', [9, 17, 25])
def test_large_pmm_assignment_is_global_not_greedy(size):
    from matrix_apoc.pmm import assign_pmm_roots
    score = np.eye(size)
    score[:2, :2] = [[.8, .7], [.9, .1]]
    order = assign_pmm_roots(score)
    np.testing.assert_array_equal(order, np.r_[1, 0, np.arange(2, size)])


def test_raw_ao_cache_reuses_integrals_after_changing_response_density(tmp_path, monkeypatch):
    pyscf = pytest.importorskip('pyscf')
    import matrix_apoc.electrostatic_pmm as module
    mol = pyscf.gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    points = np.array([[0., 0., 3.], [1., 2., -4.]])
    q = np.array([.4, -.4])
    op, key = cached_coulomb_ao_operator(mol, points, q, tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError('raw AO cache must not evaluate new integrals')
    monkeypatch.setattr(module, 'coulomb_ao_operator', forbidden)
    same, key2 = cached_coulomb_ao_operator(mol, points, q, tmp_path)
    np.testing.assert_array_equal(same, op)
    assert key == key2
    for density in [np.eye(mol.nao), np.diag(np.arange(mol.nao))]:
        np.testing.assert_allclose(np.trace(same @ density), np.trace(op @ density))
    with pytest.raises(ValueError):
        cached_coulomb_ao_operator(mol, points.ravel(), q, tmp_path)


def test_relaxed_full_pmm_requires_all_densities_and_subtracts_reference_field():
    pyscf = pytest.importorskip('pyscf')
    mol = pyscf.gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    s = mol.intor('int1e_ovlp'); v, u = np.linalg.eigh(s)
    c = (u/np.sqrt(v)) @ u.T
    ground = 2*np.outer(c[:, 0], c[:, 0])
    excited = (np.outer(c[:, 0], c[:, 0])+np.outer(c[:, 1], c[:, 1])
               +.04*(np.outer(c[:, 0], c[:, 1])+np.outer(c[:, 1], c[:, 0])))
    points = np.array([[0., 0., 3.], [1., 2., -4.]])
    q = np.array([.4, -.4]); field = coulomb_ao_operator(mol, points, q)
    ref = dict(coefficients=c, amplitudes=np.ones((1, 1)), occupied=np.array([0]),
        virtual=np.array([1]), excitation_energies_hartree=np.array([.2]),
        ground_density_ao=ground, excited_relaxed_densities_ao=excited[None],
        reference_ao_potential=field, reference_kind='cluster', coordinates_bohr=mol.atom_coords(),
        relaxed_density_source_sha256=np.array(['a'*64]),
        relaxed_density_native_label='ALPHA CI DENSITY MATRIX', electron_number=2)
    result = evaluate_exact_pmm_ensemble(ref, mol, points[None], q,
        include_ground_state=True, use_relaxed_densities=True)
    np.testing.assert_allclose(result['excitation_energies_hartree'], [[.2]], atol=2e-16)
    np.testing.assert_allclose(result['ground_eigenvalue_hartree'], [0.], atol=2e-16)
    bad = dict(ref); del bad['excited_relaxed_densities_ao']
    with pytest.raises(ValueError, match='complete qualified'):
        evaluate_exact_pmm_ensemble(bad, mol, points[None], q,
            include_ground_state=True, use_relaxed_densities=True)
    bad = dict(ref, reference_kind='vacuum')
    with pytest.raises(ValueError, match='must be zero'):
        evaluate_exact_pmm_ensemble(bad, mol, points[None], q,
            include_ground_state=True, use_relaxed_densities=True)
