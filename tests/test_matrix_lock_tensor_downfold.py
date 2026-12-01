from dataclasses import replace

import numpy as np
import pytest

from matrix_rovib.operator_engine import CompiledOperatorModel, FactorizedOperatorTerm, OperatorSpace, _term_matrix
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.tensor_downfold import downfold_tensor_operator_model


def problem():
    identity = np.eye(2)
    x = np.array([[0, 1], [1, 0]], complex)
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1., -1.])
    spaces = (OperatorSpace('LAM', 2), OperatorSpace('electron', 2),
              OperatorSpace('nucleus:H', 2), OperatorSpace('nucleus:N', 3))
    terms = (
        FactorizedOperatorTerm('vibration', (('LAM', np.diag([0., 100.])),)),
        FactorizedOperatorTerm('contact', (('electron', z), ('nucleus:H', z)), coefficient=.04),
        FactorizedOperatorTerm('quadrupole', (('nucleus:N', np.diag([1., -2., 1.])),), coefficient=.02),
        FactorizedOperatorTerm('LAM-spin-rotation', (('LAM', x), ('electron', y)), coefficient=2.),
        FactorizedOperatorTerm('LAM-nuclear-rotation', (('LAM', x), ('nucleus:H', x)), coefficient=.7),
        FactorizedOperatorTerm('rotor', (('LAM', identity),), coefficient=3.),
    )
    words = {'LAM-spin-rotation': (0,), 'LAM-nuclear-rotation': (1,), 'rotor': (2, 2)}
    return CompiledOperatorModel(spaces, terms, {}), words


def exact(model, words, scale, J):
    angular = angular_momentum_operators(J)
    out = np.zeros((model.dimension*(2*J+1),)*2, complex)
    for term in model.terms:
        word = words.get(term.label, ())
        rot = np.eye(2*J+1, dtype=complex)
        for axis in word:
            rot = rot@angular[axis]
        raw = replace(term, adjoint_symmetrized=False)
        matrix = term.coefficient*np.kron(_term_matrix(model, raw), rot)*scale**len(word)
        out += .5*(matrix+matrix.conj().T) if term.adjoint_symmetrized else matrix
    return out


def test_explicit_multi_spin_reduction_matches_direct_spectrum_and_keeps_mixed_sources():
    model, words = problem()
    reduced = downfold_tensor_operator_model(model, words, range(12), maximum_order=4)
    assert len(reduced.reduction.active_states) == 12
    assert reduced.reduction.minimum_external_gap_MHz > 99
    assert any('LAM-spin-rotation' in sources and 'LAM-nuclear-rotation' in sources
               for word, sources in reduced.reduction.coefficients)
    for scale in (.1, .05):
        h = reduced.hamiltonian(1, scale=scale)
        assert h == pytest.approx(h.conj().T)
        e = np.linalg.eigvalsh(exact(model, words, scale, 1))[:len(h)]
        assert np.max(abs(np.linalg.eigvalsh(h)-e)) < 1e-7
    report = reduced.to_dict()
    assert len(report['internal_spaces']) == 4
    assert report['reference_vectors']['imag']


def test_spin_only_terms_enter_reference_and_degenerate_partners_close():
    model, words = problem()
    reduced = downfold_tensor_operator_model(model, words, [0], include_gap_MHz=.2)
    assert len(reduced.reduction.active_states) == 12
    expected = np.linalg.eigvalsh(exact(model, words, 0., 0))[:12]
    assert np.linalg.eigvalsh(reduced.hamiltonian(0)) == pytest.approx(expected)


def test_tensor_reduction_is_covariant_under_electron_basis_change():
    model, words = problem()
    u = np.array([[1, 1j], [1j, 1]])/np.sqrt(2)
    terms = tuple(replace(t, factors=tuple((name, u.conj().T@m@u if name == 'electron' else m)
        for name, m in t.factors)) for t in model.terms)
    other = replace(model, terms=terms)
    a = downfold_tensor_operator_model(model, words, range(12), maximum_order=2)
    b = downfold_tensor_operator_model(other, words, range(12), maximum_order=2)
    assert np.linalg.eigvalsh(a.hamiltonian(2)) == pytest.approx(np.linalg.eigvalsh(b.hamiltonian(2)), abs=1e-9)


def test_tensor_ordered_adjoint_reverses_both_spaces_and_word():
    model, words = problem()
    t = FactorizedOperatorTerm('ordered', (('LAM', np.array([[0., 1.], [0., 0.]])),), coefficient=2.)
    model = replace(model, terms=model.terms+(t,))
    words = dict(words, ordered=(0, 1))
    reduced = downfold_tensor_operator_model(model, words, range(24), maximum_order=2)
    assert np.linalg.eigvalsh(reduced.hamiltonian(1)) == pytest.approx(np.linalg.eigvalsh(exact(model, words, 1., 1)))


def test_spin_reduction_rejects_ambiguous_registry_and_limits_memory():
    model, words = problem()
    with pytest.raises(ValueError, match='known'):
        downfold_tensor_operator_model(model, {'unknown': (0,)}, [0])
    with pytest.raises(MemoryError):
        downfold_tensor_operator_model(model, words, [0], memory_budget_bytes=1)
    with pytest.raises(ValueError, match='Cartesian'):
        downfold_tensor_operator_model(model, {'rotor': (3,)}, [0])


def test_native_lam_adapter_contracts_spin_terms_in_its_own_production_basis():
    from matrix_rovib import LAMRotationSurface, NativeRotorParameters, rotational_hamiltonian
    from matrix_rovib.ordered_downfold import lam_ordered_effective_hamiltonian
    q = np.arange(5)*2*np.pi/5
    field = 0.2*np.cos(q)
    surface = LAMRotationSurface(coordinates=(q,), periodic=(True,), potential_MHz=1-np.cos(q),
        F_MHz=np.full((5, 1, 1), 10.), rho=np.zeros((5, 3, 1)),
        R_MHz=np.broadcast_to(np.diag([100., 90., 80.]), (5, 3, 3)),
        spin_tensor_surfaces_MHz={'nucleus:H.fermi_contact_MHz': field})
    reference = []
    def spin_builder(fitted, basis):
        projected = basis.vectors.conj().T@(fitted.spin_tensor_surfaces_MHz['nucleus:H.fermi_contact_MHz'][:, None]*basis.vectors)
        pauli = (np.array([[0., 1.], [1., 0.]]), np.array([[0., -1j], [1j, 0.]]), np.diag([1., -1.]))
        terms = tuple(FactorizedOperatorTerm(f'contact:{a}',
            (('LAM', projected), ('S', p/2), ('I', p/2))) for a, p in enumerate(pauli))
        from matrix_rovib.operator_engine import assemble_operator
        model = CompiledOperatorModel((OperatorSpace('LAM', 5), OperatorSpace('S', 2), OperatorSpace('I', 2)), terms, {})
        reference.append(np.kron(np.diag(basis.energies_MHz), np.eye(4))+assemble_operator(model))
        return model, {}
    result = lam_ordered_effective_hamiltonian(surface, dict(lam_states=5),
        active_states=range(20), maximum_order=2, spin_operator_builder=spin_builder)
    exact = np.kron(reference[0], np.eye(3))+np.kron(np.eye(20), rotational_hamiltonian(NativeRotorParameters(100., 90., 80.), 1))
    assert np.linalg.eigvalsh(result.hamiltonian(1)) == pytest.approx(np.linalg.eigvalsh(exact), abs=1e-9)
