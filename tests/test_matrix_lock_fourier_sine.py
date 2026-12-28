"""Independent box/rotor and weak-form controls for LOCK Fourier--sine."""
from dataclasses import replace

import numpy as np
import pytest

from matrix_rovib.lam_fourier_sine import fourier_sine_lam_surface
from matrix_rovib.lam_rotation import (
    solve_lam_basis, solve_lam_rotation, write_lam_rotation_surface, read_lam_rotation_surface,
    _contracted_lam_operators,
)


def surface(*, mixed=False, counts=(5, 4), quadratures=(15, 12)):
    def metric(q):
        f = np.broadcast_to(np.diag([2., 3.]), (len(q), 2, 2)).copy()
        if mixed:
            f[:, 0, 1] = f[:, 1, 0] = .2 * np.cos(3 * q[:, 0])
            f[:, 1, 1] += .1 * np.cos(3 * q[:, 0])
        return f
    return fourier_sine_lam_surface(
        bounds=((0., 2*np.pi), (-1., 1.)), basis_counts=counts,
        quadrature_counts=quadratures, periodic=(True, False), symmetry_orders=(3, 1),
        fields={
            "potential_MHz": lambda q: .1 * (1-np.cos(3*q[:, 0])) * q[:, 1] if mixed else np.zeros(len(q)),
            "F_MHz": metric,
            "rho": lambda q: np.zeros((len(q), 3, 2)),
            "R_MHz": lambda q: np.broadcast_to(np.diag([10., 8., 6.]), (len(q), 3, 3)),
        })


def test_exact_separable_rotor_box_and_pruning():
    s = surface()
    basis = solve_lam_basis(s, state_count=8)
    exact = np.sort([2*m*m+3*(k*np.pi/2)**2 for m in range(-2, 3) for k in range(1, 5)])
    np.testing.assert_allclose(basis.energies_MHz[:8], exact[:8], atol=1e-10)
    np.testing.assert_allclose(basis.vectors.conj().T @ basis.vectors, np.eye(len(basis.energies_MHz)), atol=1e-12)
    pruned = solve_lam_basis(s, state_count=8, cut_product_count=4)
    np.testing.assert_allclose(pruned.energies_MHz[:8], exact[:8], atol=1e-10)
    result = solve_lam_rotation(s, j_values=[0, 1], lam_state_count=8)
    rot = solve_lam_rotation(s, j_values=[0, 1], lam_state_count=8, cut_product_count=4)
    for j in result.blocks:
        np.testing.assert_allclose(rot.blocks[j].energies_MHz, result.blocks[j].energies_MHz, atol=1e-9)


def test_mixed_metric_is_positive_and_quadrature_converges():
    a = surface(mixed=True, quadratures=(21, 18))
    b = surface(mixed=True, quadratures=(27, 24))
    ea = solve_lam_basis(a, state_count=9).energies_MHz
    eb = solve_lam_basis(b, state_count=9).energies_MHz
    assert min(ea) > 0
    np.testing.assert_allclose(ea, eb, atol=1e-10)


def test_variable_rho_weak_contraction_matches_explicit_integrals():
    s = surface(mixed=True)
    rho = np.zeros_like(s.rho)
    rho[..., 0, 0] = .07
    rho[..., 1, 1] = .04
    s = replace(s, rho=rho)
    b = solve_lam_basis(s, state_count=8)
    c = _contracted_lam_operators(s, b)
    u, p = b.vectors, b.quadrature_momenta
    for a in range(3):
        expected = np.zeros_like(c["linear"][a])
        for mu in range(2):
            f = np.sum(s.F_MHz[..., mu, :] * rho[..., a, :], axis=-1).ravel()
            term = p[mu].conj().T @ (f[:, None] * u)
            expected -= term + term.conj().T
        forbidden = np.asarray(b.symmetry_sectors)[:, None] != np.asarray(b.symmetry_sectors)[None, :]
        expected[forbidden] = 0
        np.testing.assert_allclose(c["linear"][a], expected, atol=1e-12)
    plain = solve_lam_rotation(s, j_values=[0, 1, 2], lam_state_count=8)
    reused = solve_lam_rotation(s, j_values=[0, 1, 2], lam_state_count=8, reuse_conjugate_sectors=True)
    for j in plain.blocks:
        np.testing.assert_allclose(plain.blocks[j].energies_MHz, reused.blocks[j].energies_MHz, atol=1e-9)


def test_roundtrip_and_stale_basis_are_checked(tmp_path):
    s = surface(mixed=True)
    path = write_lam_rotation_surface(tmp_path/"surface.npz", s)
    loaded = read_lam_rotation_surface(path)
    a = solve_lam_basis(s, state_count=6)
    b = solve_lam_basis(loaded, state_count=6)
    np.testing.assert_allclose(a.energies_MHz, b.energies_MHz, atol=1e-12)
    with pytest.raises(ValueError, match="surface changed"):
        solve_lam_rotation(replace(s, potential_MHz=s.potential_MHz+.1),
                           j_values=[0], lam_state_count=6, lam_basis=a)
    with pytest.raises(ValueError, match="counts"):
        solve_lam_basis(s, state_count=6, primitive_basis="dvr")
    with pytest.raises(ValueError, match="geometric-potential"):
        solve_lam_rotation(s, j_values=[0], lam_state_count=6, lam_basis=a,
                           include_geometric_potential=False)


def test_confined_only_has_exact_box_energy():
    s = fourier_sine_lam_surface(
        bounds=((-1., 1.),), basis_counts=(5,), quadrature_counts=(16,),
        periodic=(False,), fields={
            "potential_MHz": lambda q: np.zeros(len(q)),
            "F_MHz": lambda q: np.ones((len(q), 1, 1))*3,
            "rho": lambda q: np.zeros((len(q), 3, 1)),
            "R_MHz": lambda q: np.broadcast_to(np.eye(3), (len(q), 3, 3)),
        })
    b = solve_lam_basis(s, state_count=5)
    np.testing.assert_allclose(b.energies_MHz, 3*(np.arange(1, 6)*np.pi/2)**2, atol=1e-10)


def test_workflow_cli_representation_and_schema(tmp_path):
    import json
    from pathlib import Path
    from jsonschema import Draft202012Validator
    from matrix_rovib import LOCKWorkflowRequest, run_lock_workflow
    s = surface(mixed=True)
    path = write_lam_rotation_surface(tmp_path/"weak.npz", s)
    result = run_lock_workflow(LOCKWorkflowRequest(
        path, tmp_path/"result", j_max=1, lam_states=6, levels_per_j=8,
        primitive_basis="fourier-sine"))
    record = json.loads(result.manifest.read_text())
    schema = json.loads((Path(__file__).parents[1]/"docs/schemas/matrix.lock.workflow.v1.json").read_text())
    Draft202012Validator(schema).validate(record)
    assert record["primitive_basis"] == "fourier-sine"


def test_artifact_identifies_the_weak_kinetic_convention(tmp_path):
    import json
    from matrix_rovib.lam_rotation import write_lam_rotation_result
    result = solve_lam_rotation(surface(), j_values=[0], lam_state_count=6)
    filename = write_lam_rotation_result(tmp_path/"result.json", result)
    data = json.loads(filename.read_text())
    assert data["kinetic_convention"] == "matrix.lock.fourier_sine_weak.v1"
    assert data["lam_basis"]["primitive_representation"] == "fourier-sine"


def test_sector_assembly_matches_full_weak_form_with_quartic_metric(monkeypatch):
    from matrix_rovib import lam_fourier_sine as owner
    s = surface(mixed=True, counts=(11, 5), quadratures=(24, 18))
    quartic = np.broadcast_to([.003, .002], s.grid_shape + (2,)).copy()
    s = replace(s, lam_quartic_kinetic_MHz=quartic)
    axes = owner._axes(s.metadata['bounds'], (11,5), (24,18), s.periodic, s.symmetry_orders)
    u = owner._products(axes)
    p = tuple(owner._products(axes, 'momentum', i) for i in range(2))
    h = u.conj().T @ (s.potential_MHz.reshape(-1,1)*u)
    for mu in range(2):
        for nu in range(2):
            h += p[mu].conj().T @ (s.F_MHz[...,mu,nu].reshape(-1,1)*p[nu])
        second = owner._products(axes, 'second', mu)
        h += second.conj().T @ (quartic[...,mu].reshape(-1,1)*second)
    sectors = np.repeat(axes[0]['sectors'], 5)
    expected = np.sort(np.concatenate([np.linalg.eigvalsh(h[np.ix_(sectors==i,sectors==i)])
                                      for i in range(3)]))
    shapes = []
    solve = owner.diagonalize_hermitian
    def record(matrix, **kwargs):
        shapes.append(matrix.shape)
        return solve(matrix, **kwargs)
    monkeypatch.setattr(owner, 'diagonalize_hermitian', record)
    actual = solve_lam_basis(s, state_count=55)
    np.testing.assert_allclose(actual.energies_MHz, expected, atol=2e-10, rtol=1e-12)
    assert max(shape[0] for shape in shapes) == 20  # Full product has 55 columns.
    assert actual.diagnostics['assembly'] == 'translation-sector-weak-form'
    # Original-Hamiltonian residual verifies the returned states and derivatives.
    coefficients = u.conj().T @ actual.vectors
    np.testing.assert_allclose(h @ coefficients, coefficients*actual.energies_MHz, atol=3e-10)
    for mu in range(2):
        np.testing.assert_allclose(actual.quadrature_momenta[mu], p[mu]@coefficients, atol=1e-10)
        second = owner._products(axes, 'second', mu)
        np.testing.assert_allclose(actual.quadrature_second_momenta[mu], second@coefficients, atol=1e-10)


def test_two_cyclic_axes_keep_combined_translation_sectors():
    s = fourier_sine_lam_surface(
        bounds=((0.,2*np.pi),(0.,2*np.pi),(-1.,1.)),
        basis_counts=(7,5,2), quadrature_counts=(18,15,24),
        periodic=(True,True,False), symmetry_orders=(3,5,1),
        fields={'potential_MHz': lambda q: np.zeros(len(q)),
                'F_MHz': lambda q: np.broadcast_to(np.diag([2.,3.,4.]),(len(q),3,3)),
                'rho': lambda q: np.zeros((len(q),3,3)),
                'R_MHz': lambda q: np.broadcast_to(np.eye(3),(len(q),3,3))})
    b = solve_lam_basis(s, state_count=70)
    exact = np.sort([2*m*m+3*n*n+4*(k*np.pi/2)**2
                     for m in range(-3,4) for n in range(-2,3) for k in (1,2)])
    np.testing.assert_allclose(b.energies_MHz, exact, atol=2e-10)
    assert b.diagnostics['primitive_sector_dimensions'] == [6]*5+[4]*10
    assert len(set(b.symmetry_sectors)) == 15


def test_sector_contractions_preserve_all_typed_operator_fields():
    s = surface(mixed=True)
    grid = s.grid_shape
    modulation = 1+.1*np.cos(3*s.coordinates[0])[:,None]
    extra = np.broadcast_to(np.eye(3), grid+(2,3,3)).copy()
    extra *= modulation[...,None,None,None]*.002
    cubic = np.ones(grid+(2,3))*.003*modulation[...,None,None]
    s = replace(s, p2_rotational_metric_MHz=extra,
                p_rotational_cubic_MHz=cubic,
                p_rotational_anticommutator_MHz=extra*.2,
                quartic_distortion_MHz=np.ones(grid+(5,))*.004,
                sextic_distortion_MHz=np.ones(grid+(7,))*.0001)
    b = solve_lam_basis(s, state_count=8)
    actual = _contracted_lam_operators(s,b)
    u=b.vectors
    forbidden=np.asarray(b.symmetry_sectors)[:,None] != np.asarray(b.symmetry_sectors)[None,:]
    def expected(left,field,hermitian=False):
        value=left.conj().T@(field.reshape(-1,1)*u)
        if hermitian: value=(value+value.conj().T)/2
        value[forbidden]=0
        return value
    for key,field in [('p2_rotational',s.p2_rotational_metric_MHz),
                      ('p_rotational_cubic',s.p_rotational_cubic_MHz),
                      ('p_rotational_anticommutator',s.p_rotational_anticommutator_MHz)]:
        derivatives=b.quadrature_second_momenta if key=='p2_rotational' else b.quadrature_momenta
        for index in np.ndindex(field.shape[len(grid):]):
            ref=expected(derivatives[index[0]],field[(slice(None),)*len(grid)+index],True)
            np.testing.assert_allclose(actual[key][index],ref,atol=1e-12)
    for i,field in enumerate([*np.moveaxis(s.quartic_distortion_MHz,-1,0),
                              *np.moveaxis(s.sextic_distortion_MHz,-1,0)]):
        np.testing.assert_allclose(actual['distortion'][i],expected(u,field),atol=1e-12)


@pytest.mark.parametrize('invariant',[True,False])
def test_dipole_projection_preserves_explicit_diagonal_strengths(monkeypatch,invariant):
    from matrix_rovib import lam_rotation as owner
    s=surface(mixed=True)
    q,x=np.meshgrid(*s.coordinates,indexing='ij')
    mu=np.stack((.6+.03*np.cos(3*q),.2+.04*x,.1*np.sin(3*q)),axis=-1)
    if not invariant: mu[...,0] += .1*np.cos(q)
    s=replace(s,dipole_au=mu)
    result=solve_lam_rotation(s,j_values=[0,1,2],lam_state_count=8)
    actual=owner.lam_rotation_transitions(s,result,temperature_K=20.,include_level_indices=True)
    u=result.basis.vectors
    reference=tuple(u.conj().T@np.diag(mu[...,a].ravel())@u for a in range(3))
    monkeypatch.setattr(owner,'_contract_lam_dipole_values',lambda *args,**kwargs:reference)
    expected=owner.lam_rotation_transitions(s,result,temperature_K=20.,include_level_indices=True)
    assert len(actual)==len(expected)>0
    for left,right in zip(actual,expected,strict=True):
        assert left['lower_level_index']==right['lower_level_index']
        assert left['upper_level_index']==right['upper_level_index']
        for key in ('Frequency (MHz)','Line strength','Intensity'):
            assert left[key]==pytest.approx(right[key],rel=2e-10,abs=1e-13)
    if not invariant:
        assert any(row['symmetry_sector_l']!=row['symmetry_sector_u'] for row in actual)


def test_direct_potential_moments_match_sampled_mixed_tensor(tmp_path):
    # V=(0.6+0.4 cos(3q)+0.2 sin(3q))(1+0.5 cos(theta_x))(1-0.3 cos(theta_y)).
    def sampled_potential(points):
        q, x, y = points.T
        return ((.6+.4*np.cos(3*q)+.2*np.sin(3*q))
                * (1+.5*np.cos(np.pi*(x+1)/2))
                * (1-.3*np.cos(np.pi*(y+1)/2)))

    moments = np.multiply.outer(
        np.array([.2+.1j, .6, .2-.1j]),
        np.multiply.outer([2., .5, 0., 0., 0.], [2., -.3, 0., 0., 0.]),
    )
    options = dict(
        bounds=((0., 2*np.pi), (-1., 1.), (-1., 1.)), basis_counts=(5, 2, 2),
        quadrature_counts=(15, 12, 12), periodic=(True, False, False),
        symmetry_orders=(3, 1, 1),
    )
    fields = {
        "F_MHz": lambda q: np.broadcast_to(np.diag([2., 3., 4.]), (len(q), 3, 3)),
        "rho": lambda q: np.zeros((len(q), 3, 3)),
        "R_MHz": lambda q: np.broadcast_to(np.diag([10., 8., 6.]), (len(q), 3, 3)),
        "geometric_potential_MHz": lambda q: np.full(len(q), .17),
    }
    sampled = fourier_sine_lam_surface(
        **options, fields={**fields, "potential_MHz": sampled_potential},
    )
    direct = fourier_sine_lam_surface(**options, fields=fields, potential_moments_MHz=moments)
    path = write_lam_rotation_surface(tmp_path/"moments.npz", direct)
    with np.load(path) as payload:
        assert payload["schema"].item() == "matrix.lock.lam_rotation_surface.v6"
    loaded = read_lam_rotation_surface(path)
    np.testing.assert_array_equal(loaded.potential_moments_MHz, moments)
    assert not loaded.potential_moments_MHz.flags.writeable
    expected = solve_lam_rotation(sampled, j_values=[0, 1], lam_state_count=8)
    actual = solve_lam_rotation(loaded, j_values=[0, 1], lam_state_count=8)
    for j in expected.blocks:
        np.testing.assert_allclose(actual.blocks[j].energies_MHz,
                                   expected.blocks[j].energies_MHz, atol=1e-10)
    without_scalar = solve_lam_basis(loaded, state_count=8, include_geometric_potential=False)
    np.testing.assert_allclose(actual.basis.energies_MHz - without_scalar.energies_MHz,
                               .17, atol=1e-10)
    altered = replace(loaded, potential_moments_MHz=moments*1.1)
    with pytest.raises(ValueError, match="changed"):
        solve_lam_rotation(altered, j_values=[0], lam_state_count=8, lam_basis=actual.basis)
    with pytest.raises(ValueError, match="cut pruning requires sampled"):
        solve_lam_basis(loaded, state_count=4, cut_product_count=3)


def test_direct_potential_moments_reject_invalid_input():
    sampled = surface()
    with pytest.raises(ValueError, match="finite with shape"):
        replace(sampled, potential_moments_MHz=np.zeros((3, 3)))
    moments = np.zeros((3, 9), complex)
    moments[2, 0] = 1j
    with pytest.raises(ValueError, match="conjugate symmetry"):
        replace(sampled, potential_moments_MHz=moments)
    with pytest.raises(ValueError, match="either sampled"):
        replace(sampled, potential_MHz=np.ones(sampled.grid_shape),
                potential_moments_MHz=np.zeros((3, 9)))
