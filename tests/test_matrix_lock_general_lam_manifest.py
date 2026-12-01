"""Independent algebra and gradient checks for the general LAM fit path."""
from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from matrix_rovib.general_lam_operator import (
    GeneralLAMOperatorManifest, GeneralLAMOperatorTerm,
    compile_general_lam_model, contract_general_lam_operators,
)
from matrix_rovib.lam_rotation import solve_lam_basis, solve_lam_rotation
from matrix_rovib.lam_fit import _lam_operator_response_jacobian, LAMLevelSelector
from matrix_rovib.multi_lam import InternalRotorLAM, MultiTopRAMParameters, ram_multi_top_surface
from matrix_rovib.operator_engine import (
    assemble_operator, operator_derivatives, hellmann_feynman_factorized_jacobian,
)


def test_ordered_words_and_batched_hellmann_feynman_match_dense_reference():
    from matrix_rovib.lam_rotation import _rotational_operators

    surface = ram_multi_top_surface(MultiTopRAMParameters(
        10000., 6000., 4000.,
        (InternalRotorLAM('q1', 100000., (0.1, 0.02, 0.), 200000.),
         InternalRotorLAM('q2', 90000., (0.04, -0.03, 0.), 150000.)),
    ), grid_sizes=(9, 9))
    basis = solve_lam_basis(surface, state_count=18)
    manifest = GeneralLAMOperatorManifest({'x': 2.3}, (
        GeneralLAMOperatorTerm('ordered', 'x', harmonics=(3, 3),
            functions=('cos', 'sin'), momentum_axes=(1, 0, 1), rotation_word=(0, 1, 2)),
    ))
    contraction = contract_general_lam_operators(surface, basis, manifest)
    for representation in ('Ir', 'IIr', 'Il'):
        model = contraction.compile(2, representation=representation)
        field = (np.cos(3*surface.coordinates[0])[:, None]
                 * np.sin(3*surface.coordinates[1])[None, :]).reshape(-1)
        from matrix_rovib.lam_rotation import primitive_momentum_operators
        p = primitive_momentum_operators(surface)
        lam = basis.vectors.conj().T @ (field[:, None] * (p[1] @ p[0] @ p[1] @ basis.vectors))
        j = _rotational_operators(2, representation)
        ordered = np.kron(lam, j[0] @ j[1] @ j[2])
        expected = 2.3 * 0.5 * (ordered + ordered.conj().T)
        np.testing.assert_allclose(assemble_operator(model), expected, atol=1e-9)
        rng = np.random.default_rng(483)
        vectors, _ = np.linalg.qr(rng.normal(size=(model.dimension, 8)) + 1j*rng.normal(size=(model.dimension, 8)))
        names, gradient = hellmann_feynman_factorized_jacobian(model, vectors)
        derivative = operator_derivatives(model)['x']
        assert names == ('x',)
        reference = np.einsum('ij,ij->j', vectors.conj(), derivative @ vectors).real
        np.testing.assert_allclose(gradient[:, 0], reference, atol=1e-9)


def test_surface_basis_response_includes_manifest_operators():

    surface = ram_multi_top_surface(MultiTopRAMParameters(
        10000., 6000., 4000.,
        (InternalRotorLAM('q', 100000., (0., 0., 0.), 200000.),),
    ), grid_sizes=9)
    manifest = GeneralLAMOperatorManifest({'x': 5000.}, (
        GeneralLAMOperatorTerm('fourier-Ja2', 'x', harmonics=(3,), functions=('cos',), rotation_word=(0, 0)),
    ))
    with threadpool_limits(limits=1):
        solved = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=3, operator_manifest=manifest)
        observations = [{'lower': LAMLevelSelector(J=0, reference_index=0),
                         'upper': LAMLevelSelector(J=1, reference_index=index)}
                        for index in range(len(solved.blocks[1].energies_MHz))]
        variable = {'path': 'potential.cos.3', 'multiplier': 1.0}
        gradient = _lam_operator_response_jacobian(
            surface, solved, (variable,), np.asarray([0.]), observations, {},
            operator_manifest=manifest, operator_parameters_MHz=None,
            response_states=9, workers=1,
        )[:, 0]
        plus = replace(surface, potential_MHz=surface.potential_MHz + 0.1*np.cos(3*surface.coordinates[0]))
        minus = replace(surface, potential_MHz=surface.potential_MHz - 0.1*np.cos(3*surface.coordinates[0]))
        results = [solve_lam_rotation(s, j_values=(0, 1), lam_state_count=3, operator_manifest=manifest) for s in (plus, minus)]
        finite = ((results[0].blocks[1].energies_MHz - results[0].blocks[0].energies_MHz[0])
                  - (results[1].blocks[1].energies_MHz - results[1].blocks[0].energies_MHz[0])) / 0.2
        np.testing.assert_allclose(gradient, finite, atol=5e-5, rtol=5e-4)


def test_sector_fit_derivatives_equal_full_operator_derivatives():
    surface = ram_multi_top_surface(MultiTopRAMParameters(
        10000., 6000., 4000.,
        (InternalRotorLAM('q1', 100000., (0.1, 0.02, 0.), 200000.),
         InternalRotorLAM('q2', 90000., (0.04, -0.03, 0.), 150000.)),
    ), grid_sizes=(9, 9))
    manifest = GeneralLAMOperatorManifest({'a': 5., 'b': 2.}, (
        GeneralLAMOperatorTerm('p1-Ja', 'a', harmonics=(0, 0), functions=('constant', 'constant'), momentum_axes=(0,), rotation_word=(0,)),
        GeneralLAMOperatorTerm('V-Jb2', 'b', harmonics=(3, 0), functions=('cos', 'constant'), rotation_word=(1, 1)),
    ))
    with threadpool_limits(limits=1):
        solved = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=18, operator_manifest=manifest)
        observations = [{'lower': LAMLevelSelector(J=0, reference_index=0),
                         'upper': LAMLevelSelector(J=1, reference_index=index)}
                        for index in range(len(solved.blocks[1].energies_MHz))]
        variables = ({'path': 'operator.a', 'multiplier': 1.0},
                     {'path': 'operator.b', 'multiplier': 0.5})
        actual = _lam_operator_response_jacobian(
            surface, solved, variables, np.asarray([5., 4.]), observations, {},
            operator_manifest=manifest, operator_parameters_MHz=None,
            response_states=0, workers=1,
        )
        expected = []
        for J in (0, 1):
            model = compile_general_lam_model(surface, solved.basis, J, manifest)
            _names, gradient = hellmann_feynman_factorized_jacobian(
                model, solved.blocks[J].vectors,
                parameter_combinations={'a': {'a': 1.}, 'b': {'b': 0.5}},
            )
            expected.append(gradient)
        np.testing.assert_allclose(actual, expected[1] - expected[0][0], atol=1e-10)


def test_adaptive_sector_root_counts_match_complete_dense_spectrum():
    surface = ram_multi_top_surface(MultiTopRAMParameters(
        10000., 6000., 4000.,
        (InternalRotorLAM('q1', 100000., (0.1, 0.02, 0.), 200000.),
         InternalRotorLAM('q2', 90000., (0.04, -0.03, 0.), 150000.)),
    ), grid_sizes=(9, 9))
    with threadpool_limits(limits=1):
        full = solve_lam_rotation(surface, j_values=(2,), lam_state_count=27)
        partial = solve_lam_rotation(surface, j_values=(2,), lam_state_count=27,
                                     lam_basis=full.basis, level_count=20)
    actual = partial.blocks[2].energies_MHz
    np.testing.assert_allclose(actual, full.blocks[2].energies_MHz[:len(actual)], atol=1e-7)


def test_cross_gram_tracking_matches_primitive_wavefunction_overlaps():
    from matrix_rovib.lam_fit import track_lam_rotation_states, _overlap_mappings, _primitive_lam_vectors

    surface = ram_multi_top_surface(MultiTopRAMParameters(
        10000., 6000., 4000.,
        (InternalRotorLAM('q1', 100000., (0.1, 0.02, 0.), 200000.),
         InternalRotorLAM('q2', 90000., (0.04, -0.03, 0.), 150000.)),
    ), grid_sizes=(9, 9))
    with threadpool_limits(limits=1):
        left = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=18, level_count=25)
        right = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=36, level_count=25)
        actual, diagnostic = track_lam_rotation_states(left, right)
        expected, reference_diagnostic = _overlap_mappings(_primitive_lam_vectors(left), _primitive_lam_vectors(right))
    assert actual == expected
    for key in diagnostic:
        np.testing.assert_allclose(diagnostic[key], reference_diagnostic[key], atol=1e-10)


def test_workspace_reuses_contractions_and_rejects_changed_geometric_core(monkeypatch):
    import pytest
    import matrix_rovib.lam_rotation as module

    surface = ram_multi_top_surface(MultiTopRAMParameters(
        10000., 6000., 4000.,
        (InternalRotorLAM('q', 100000., (0.1, 0.02, 0.), 200000.),),
    ), grid_sizes=9)
    manifest = GeneralLAMOperatorManifest({'x': 3.}, (
        GeneralLAMOperatorTerm('q-Ja2', 'x', harmonics=(3,), functions=('cos',), rotation_word=(0, 0)),
    ))
    with threadpool_limits(limits=1):
        expected = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=6,
            operator_manifest=manifest, operator_parameters_MHz={'x': 4.})
        workspace = module.prepare_lam_rotation_workspace(surface, lam_state_count=6, operator_manifest=manifest)
        def no_contraction(*_args, **_kwargs):
            raise AssertionError('workspace must reuse the geometric contractions')
        monkeypatch.setattr(module, '_contracted_lam_operators', no_contraction)
        actual = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=6,
            operator_manifest=manifest, operator_parameters_MHz={'x': 4.}, workspace=workspace)
        for J in (0, 1):
            np.testing.assert_allclose(actual.blocks[J].energies_MHz, expected.blocks[J].energies_MHz, atol=1e-8)
        changed = replace(surface, potential_MHz=surface.potential_MHz + 1.)
        with pytest.raises(ValueError, match='workspace does not match'):
            solve_lam_rotation(changed, j_values=(0,), lam_state_count=6,
                operator_manifest=manifest, workspace=workspace)
