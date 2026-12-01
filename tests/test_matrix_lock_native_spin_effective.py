from dataclasses import replace
import json

import numpy as np
import pytest

from matrix_rovib import (
    ElectronSpin, NuclearSpin, NuclearSpinSpinCoupling, SpinHyperfineModel,
    LAMRotationSurface, solve_lam_rotation, solve_spin_hyperfine_lam_rotation,
)
from matrix_rovib.native_spin_effective import (
    build_native_lam_spin_operator, native_spin_effective_hamiltonian, native_spin_n_values,
)


def problem(two_S=2):
    q = np.arange(5)*2*np.pi/5
    tensor = (.03, -.01, -.02, .004, .002, .006)
    model = SpinHyperfineModel(
        electron=ElectronSpin(two_S=two_S,
            isotropic_spin_rotation_MHz=.04 if two_S else 0.,
            anisotropic_spin_rotation_tensor_MHz=tensor if two_S else (0.,)*6,
            zero_field_splitting_tensor_MHz=tensor if two_S >= 2 else (0.,)*6,
            spin_lam_momentum_vectors_MHz=((.01, .02, .03),) if two_S else ()),
        nuclei=(NuclearSpin('N', 2, quadrupole_tensor_MHz=tensor,
            fermi_contact_MHz=.1 if two_S else 0., isotropic_nuclear_spin_rotation_MHz=.01,
            electron_nuclear_dipolar_tensor_MHz=tensor if two_S else (0.,)*6),
            NuclearSpin('H', 1, fermi_contact_MHz=.03 if two_S else 0.)),
        nuclear_spin_spin=(NuclearSpinSpinCoupling('N', 'H', isotropic_MHz=.02,
                                                 dipolar_tensor_MHz=tensor),))
    fields = {'nucleus:N.quadrupole_tensor_MHz': (1+.1*np.cos(q))[:, None]*tensor,
              'pair:N|H.isotropic_MHz': .02+.001*np.cos(q)}
    if two_S:
        fields['electron.isotropic_spin_rotation_MHz'] = .04+.002*np.cos(q)
        fields['nucleus:N.fermi_contact_MHz'] = .1+.003*np.cos(q)
    surface = LAMRotationSurface(coordinates=(q,), periodic=(True,), potential_MHz=5000*(1-np.cos(q)),
        F_MHz=np.full((5, 1, 1), 100.), rho=np.full((5, 3, 1), .01),
        R_MHz=np.broadcast_to(np.diag([100., 80., 60.]), (5, 3, 3)),
        spin_tensor_surfaces_MHz=fields)
    lam = solve_lam_rotation(surface, j_values=[0, 1, 2], lam_state_count=2,
                            diagonalizer_backend='numpy')
    return surface, lam, model


@pytest.mark.parametrize('two_S', [0, 1, 2])
def test_automatic_operator_is_identical_to_native_wigner_solver(two_S):
    surface, lam, model = problem(two_S)
    reference = solve_spin_hyperfine_lam_rotation(surface, lam, model, f_max=1.5,
        assembly_backend='python', diagonalizer_backend='numpy')
    for block in reference.blocks:
        automatic = build_native_lam_spin_operator(surface, lam, model, two_F=block.two_F)
        assert automatic.basis == block.basis
        assert np.linalg.eigvalsh(automatic.hamiltonian_MHz) == pytest.approx(block.energies_MHz, abs=1e-8)
        residual = automatic.hamiltonian_MHz@block.vectors-block.vectors*block.energies_MHz
        assert np.max(abs(residual)) < 1e-8
        # Fully retained model: neither spin nor N couplings may be lost.
        reduced = native_spin_effective_hamiltonian(surface, lam, model, two_F=block.two_F,
            active_levels={N:list(range(len(b.energies_MHz))) for N,b in lam.blocks.items()}, maximum_order=2)
        assert np.linalg.eigvalsh(reduced.hamiltonian()) == pytest.approx(block.energies_MHz, abs=1e-8)


def test_native_operators_keep_N_changing_terms_and_reduce_only_external_manifold():
    surface, lam, model = problem()
    active = {N:[i for i,l in enumerate(b.levels) if l.torsional_state == 0] for N,b in lam.blocks.items()}
    reduced = native_spin_effective_hamiltonian(surface, lam, model, two_F=3,
                                               active_levels=active, maximum_order=4)
    h = reduced.block.hamiltonian_MHz
    n = np.array([b.N for b in reduced.block.basis])
    assert np.max(abs(h[n[:, None] != n[None, :]])) > 1e-5
    assert reduced.reduction.external_states
    embedding = reduced.embedding()
    assert embedding.conj().T@embedding == pytest.approx(np.eye(embedding.shape[1]), abs=1e-12)
    assert embedding.conj().T@h@embedding == pytest.approx(reduced.hamiltonian(), abs=1e-8)
    values, vectors = np.linalg.eigh(reduced.hamiltonian())
    physical = embedding@vectors
    assert np.max(abs(h@physical-physical*values)) < 1e-7
    report = json.loads(json.dumps(reduced.to_dict()))
    assert report['two_F'] == 3 and report['maximum_coupling_order'] == 4
    assert 'maximum_rotation_order' not in report
    assert all('rotation_word' not in t for t in report['coefficients'])
    assert reduced.to_dict() == report


def test_spin_only_QH_Q_and_PH_P_enter_the_reference_exactly():
    surface, lam, model = problem(1)
    active = {N:[0] for N in lam.blocks}
    result = native_spin_effective_hamiltonian(surface, lam, model, two_F=2,
                                              active_levels=active, maximum_order=2)
    p = result.requested_basis_indices
    expected = np.linalg.eigvalsh(result.block.hamiltonian_MHz[np.ix_(p,p)])
    assert np.linalg.eigvalsh(result.hamiltonian(coupling_scale=0.)) == pytest.approx(expected, abs=1e-9)


def test_native_spin_memory_check_precedes_contraction(monkeypatch):
    surface, lam, model = problem()
    import matrix_rovib.spin_hyperfine as native
    monkeypatch.setattr(native, '_lam_f_block_operator_terms', lambda *a:pytest.fail('memory guard must run first'))
    with pytest.raises(MemoryError):
        build_native_lam_spin_operator(surface, lam, model, two_F=3, memory_budget_bytes=1)


def test_native_spin_model_validation_is_not_bypassed():
    surface, lam, model = problem()
    for two_F in (-1, True, 1.5, 100):
        with pytest.raises(ValueError):
            build_native_lam_spin_operator(surface, lam, model, two_F=two_F)
    bad = replace(surface, spin_tensor_surfaces_MHz={'nucleus:X.fermi_contact_MHz': np.zeros(5)})
    with pytest.raises(ValueError, match='do not match'):
        build_native_lam_spin_operator(bad, lam, model, two_F=3)
    with pytest.raises(ValueError, match='outside'):
        native_spin_effective_hamiltonian(surface, lam, model, two_F=3, active_levels={0:[100]})


def test_native_spin_operator_is_invariant_to_lam_eigenvector_phase():
    surface, lam, model = problem()
    phases = np.exp(1j*np.array([.4, -.7]))
    changed = replace(lam, basis=replace(lam.basis, vectors=lam.basis.vectors*phases),
        blocks={N:replace(block, vectors=(np.repeat(phases.conj(), 2*N+1)[:, None]*block.vectors))
                for N,block in lam.blocks.items()})
    original = build_native_lam_spin_operator(surface, lam, model, two_F=3)
    transformed = build_native_lam_spin_operator(surface, changed, model, two_F=3)
    assert original.hamiltonian_MHz == pytest.approx(transformed.hamiltonian_MHz, abs=1e-10)


def test_automatic_entry_point_closes_all_allowed_N_without_tensor_builder():
    from matrix_rovib import lam_ordered_effective_hamiltonian, api
    import matrix_rovib
    assert matrix_rovib.native_spin_effective_hamiltonian is native_spin_effective_hamiltonian
    assert api.build_native_lam_spin_operator is build_native_lam_spin_operator
    surface, _, model = problem()
    ns = native_spin_n_values(model, 3)
    assert ns == (0, 1, 2, 3, 4)
    result = lam_ordered_effective_hamiltonian(surface, dict(lam_states=2), spin_model=model,
        two_F=3, active_states=[0, 1], maximum_order=2)
    assert sorted({b.N for b in result.block.basis}) == list(ns)
    reference = solve_lam_rotation(surface, j_values=ns, lam_state_count=2, diagonalizer_backend='numpy')
    physical = build_native_lam_spin_operator(surface, reference, model, two_F=3)
    assert np.linalg.eigvalsh(result.hamiltonian()) == pytest.approx(np.linalg.eigvalsh(physical.hamiltonian_MHz), abs=1e-8)
    # No-spin and half-integer parity endpoints follow the same triangle rules.
    assert native_spin_n_values(SpinHyperfineModel(), 4) == (2,)
    with pytest.raises(ValueError, match='incompatible'):
        native_spin_n_values(SpinHyperfineModel(), 3)
