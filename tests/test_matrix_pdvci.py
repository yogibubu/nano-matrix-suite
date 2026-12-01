from __future__ import annotations

import numpy as np

from matrix_pdvci import (
    canonical_wave_operator,
    DressedSelectionSettings,
    ProductOperator,
    ProductTerm,
    CurvilinearMetricExpansion,
    contracted_dvr_mode,
    curvilinear_metric_terms,
    dressed_transition_matrix,
    feshbach_self_energy,
    harmonic_mode,
    load_mode_archive,
    lam_sam_quadratic_terms,
    product_states,
    quasiparticle_weight,
    save_mode_archive,
    second_order_effective_property,
    second_order_transition_property,
    solve_dressed_selected_vci,
)


def test_dvr_integrals_are_contracted_and_round_trip(tmp_path):
    grid = np.linspace(-3.0, 3.0, 31)
    spacing = grid[1] - grid[0]
    kinetic = (np.diag(np.full(len(grid), 2.0))
               + np.diag(np.full(len(grid) - 1, -1.0), 1)
               + np.diag(np.full(len(grid) - 1, -1.0), -1)) / spacing**2
    mode = contracted_dvr_mode(
        grid, kinetic, 0.5 * grid**2,
        label="torsion", active_size=3, virtual_size=7,
        property_values={"dipole": np.cos(grid)},
    )
    assert mode.primitive_dimension == 31
    assert mode.dimension == 7
    np.testing.assert_allclose(mode.operators["q2"], mode.operators["q2"].T, atol=1e-14)
    archive = save_mode_archive(tmp_path / "torsion.npz", mode)
    loaded = load_mode_archive(archive)
    assert loaded.active_size == 3
    assert loaded.virtual_size == 7
    for name in mode.operators:
        np.testing.assert_allclose(loaded.operators[name], mode.operators[name])


def _two_mode_problem():
    modes = (
        harmonic_mode(900.0, label="q1", active_size=2, virtual_size=5),
        harmonic_mode(1100.0, label="q2", active_size=2, virtual_size=5),
    )
    terms = (
        ProductTerm(1.0, ((0, "h1d_cm"),)),
        ProductTerm(1.0, ((1, "h1d_cm"),)),
        ProductTerm(120.0, ((0, "q"), (1, "q"))),
        ProductTerm(12.0, ((0, "q2"), (1, "q2"))),
    )
    return modes, ProductOperator(modes, terms)


def test_lam_sam_quadratic_coupling_uses_offdiagonal_force_constant_once():
    modes = (
        harmonic_mode(500.0, label="LAM", active_size=2, virtual_size=4),
        harmonic_mode(900.0, label="SAM", active_size=2, virtual_size=4),
    )
    terms = lam_sam_quadratic_terms(
        np.array([[30.0, -7.0], [-7.0, 45.0]]),
        np.array([2.0, 3.0]), (0,))
    assert len(terms) == 1
    operator = ProductOperator(modes, terms)
    np.testing.assert_allclose(
        operator.element((0, 0), (1, 1)),
        -42.0 * modes[0].operators["q"][0, 1]
        * modes[1].operators["q"][0, 1], atol=1e-12)


def test_backward_selection_converges_to_full_product_space():
    modes, hamiltonian = _two_mode_problem()
    states = product_states(modes, use_virtual_space=True, energy_cutoff_cm=5000.0)
    exact = np.linalg.eigvalsh(hamiltonian.matrix(states))[:4]
    result = solve_dressed_selected_vci(
        hamiltonian, states, ((0, 0), (1, 0), (0, 1)),
        settings=DressedSelectionSettings(
            roots=3, promotion_batch=3, energy_score_threshold_cm=0.0,
            wavefunction_weight_threshold=0.0, energy_convergence_cm=1e-10,
        ),
    )
    assert result.converged
    np.testing.assert_allclose(result.energies_cm, exact[:3], atol=1e-9)
    assert len(result.variational_indices) == len(states)


def test_dressed_property_uses_external_wavefunction_amplitudes():
    modes, hamiltonian = _two_mode_problem()
    states = product_states(modes, use_virtual_space=True, energy_cutoff_cm=4200.0)
    dipole = ProductOperator(modes, (
        ProductTerm(1.0, ((0, "q"),)),
        ProductTerm(0.4, ((1, "q"),)),
    ))
    result = solve_dressed_selected_vci(
        hamiltonian, states, ((0, 0), (1, 0), (0, 1)),
        settings=DressedSelectionSettings(
            roots=3, promotion_batch=1, energy_score_threshold_cm=1e9,
            wavefunction_weight_threshold=1e9,
        ),
    )
    assert result.external_amplitudes.size
    dressed = dressed_transition_matrix(dipole, result)
    bare = dipole.matrix(tuple(states[index] for index in result.variational_indices))
    bare = result.variational_eigenvectors.conjugate().T @ bare @ result.variational_eigenvectors
    assert np.max(abs(dressed - bare)) > 1e-8


def test_complete_second_order_property_has_cubic_residual_error():
    diagonal = np.diag([0.0, 1.3, 4.2, 5.5, 7.1])
    coupling = np.array([
        [0.0, 0.18, 0.31, -0.22, 0.11],
        [0.18, 0.0, -0.27, 0.19, 0.24],
        [0.31, -0.27, 0.0, 0.23, -0.17],
        [-0.22, 0.19, 0.23, 0.0, 0.29],
        [0.11, 0.24, -0.17, 0.29, 0.0],
    ])
    property_matrix = np.array([
        [0.2, 0.7, -0.4, 0.1, 0.3],
        [0.7, -0.1, 0.2, -0.5, 0.1],
        [-0.4, 0.2, 0.4, 0.3, -0.2],
        [0.1, -0.5, 0.3, 0.0, 0.6],
        [0.3, 0.1, -0.2, 0.6, -0.3],
    ])
    errors = []
    for strength in (0.08, 0.04, 0.02):
        hamiltonian = diagonal + strength * coupling
        selected = np.array([0, 1])
        external = np.array([2, 3, 4])
        wave = canonical_wave_operator(
            hamiltonian, selected, external, denominator_floor=1e-12,
        )
        effective_property = second_order_effective_property(property_matrix, wave)
        h_pp = hamiltonian[np.ix_(selected, selected)].astype(complex)
        p_energies = np.diag(hamiltonian)[selected]
        q_energies = np.diag(hamiltonian)[external]
        for alpha, q_energy in zip(external, q_energies):
            vector = hamiltonian[selected, alpha]
            denominator = p_energies - q_energy
            h_pp += 0.5 * np.outer(vector, vector) * (
                1.0 / denominator[:, None] + 1.0 / denominator[None, :]
            )
        _effective_energies, effective_vectors = np.linalg.eigh(h_pp)
        effective_moments = (
            effective_vectors.T @ effective_property @ effective_vectors
        )
        exact_energies, exact_vectors = np.linalg.eigh(hamiltonian)
        order = np.argsort(exact_energies)[:2]
        exact_vectors = exact_vectors[:, order]
        exact_moment = exact_vectors[:, 0].T @ property_matrix @ exact_vectors[:, 1]
        errors.append(abs(abs(effective_moments[0, 1]) ** 2 - abs(exact_moment) ** 2))
    assert errors[0] / errors[1] > 6.0
    assert errors[1] / errors[2] > 6.0


def test_independently_dressed_initial_and_final_spaces_are_second_order():
    diagonal = np.diag([0.0, 1.4, 4.0, 5.3])
    coupling = np.array([
        [0.0, 0.15, 0.28, -0.19],
        [0.15, 0.0, -0.24, 0.21],
        [0.28, -0.24, 0.0, 0.18],
        [-0.19, 0.21, 0.18, 0.0],
    ])
    property_matrix = np.array([
        [0.1, 0.8, -0.3, 0.2],
        [0.8, -0.2, 0.25, -0.4],
        [-0.3, 0.25, 0.3, 0.1],
        [0.2, -0.4, 0.1, -0.1],
    ])
    errors = []
    for strength in (0.08, 0.04, 0.02):
        hamiltonian = diagonal + strength * coupling
        initial = canonical_wave_operator(
            hamiltonian, np.array([0]), np.array([1, 2, 3]),
            denominator_floor=1e-12,
        )
        final = canonical_wave_operator(
            hamiltonian, np.array([1]), np.array([0, 2, 3]),
            denominator_floor=1e-12,
        )
        transformed = second_order_transition_property(
            property_matrix, final, initial,
        )[0, 0]
        _energies, vectors = np.linalg.eigh(hamiltonian)
        exact = vectors[:, 1].T @ property_matrix @ vectors[:, 0]
        errors.append(abs(abs(transformed) ** 2 - abs(exact) ** 2))
    assert errors[0] / errors[1] > 6.0
    assert errors[1] / errors[2] > 6.0


def test_property_strength_can_drive_state_promotion():
    modes, hamiltonian = _two_mode_problem()
    states = product_states(modes, use_virtual_space=True, energy_cutoff_cm=4200.0)
    dipole = ProductOperator(modes, (
        ProductTerm(1.0, ((0, "q"),)),
        ProductTerm(0.4, ((1, "q"),)),
    ))
    result = solve_dressed_selected_vci(
        hamiltonian,
        states,
        ((0, 0), (1, 0), (0, 1)),
        selection_properties=(dipole,),
        settings=DressedSelectionSettings(
            roots=3,
            promotion_batch=1,
            energy_score_threshold_cm=1e12,
            wavefunction_weight_threshold=1e12,
            property_strength_threshold=1e-14,
        ),
    )
    assert result.iterations[0].maximum_external_property_strength > 1e-14
    assert result.iterations[0].promoted_states


def test_feshbach_self_energy_reproduces_exact_projected_root():
    hamiltonian = np.array([
        [0.0, 0.2, 0.3, -0.1],
        [0.2, 1.1, -0.25, 0.18],
        [0.3, -0.25, 4.0, 0.35],
        [-0.1, 0.18, 0.35, 5.2],
    ])
    selected = np.array([0, 1])
    external = np.array([2, 3])
    energies, vectors = np.linalg.eigh(hamiltonian)
    energy = energies[0]
    projected = vectors[selected, 0]
    evaluation = feshbach_self_energy(
        hamiltonian, selected, external, energy,
    )
    effective = (
        hamiltonian[np.ix_(selected, selected)] + evaluation.sigma
    )
    np.testing.assert_allclose(effective @ projected, energy * projected, atol=1e-12)
    weight = quasiparticle_weight(evaluation.derivative, projected)
    np.testing.assert_allclose(weight, np.vdot(projected, projected).real, atol=1e-12)


def test_selection_preserves_complex_hermitian_couplings():
    modes, base = _two_mode_problem()
    hamiltonian = ProductOperator(
        modes,
        base.terms + (ProductTerm(5.0, ((0, "p"),)),),
    )
    states = product_states(modes, use_virtual_space=True, energy_cutoff_cm=3300.0)
    result = solve_dressed_selected_vci(
        hamiltonian,
        states,
        ((0, 0), (1, 0), (0, 1)),
        settings=DressedSelectionSettings(
            roots=3,
            promotion_batch=1,
            energy_score_threshold_cm=1e9,
            wavefunction_weight_threshold=1e9,
        ),
    )
    assert np.max(abs(np.imag(result.approximate_wavefunctions))) > 0.0
    np.testing.assert_allclose(
        result.approximate_wavefunctions.conjugate().T
        @ result.approximate_wavefunctions,
        np.eye(3),
        atol=1e-12,
    )


def test_curvilinear_metric_stops_at_g2_and_preserves_operator_order():
    modes = (
        harmonic_mode(800.0, label="bend", active_size=2, virtual_size=5),
        harmonic_mode(1200.0, label="stretch", active_size=2, virtual_size=5),
    )
    g0 = np.eye(2)
    g1 = np.zeros((2, 2, 2))
    g2 = np.zeros((2, 2, 2, 2))
    g1[0, 1, 0] = g1[1, 0, 0] = 0.03
    g2[0, 1, 0, 1] = g2[1, 0, 1, 0] = 0.01
    terms = curvilinear_metric_terms(
        modes, CurvilinearMetricExpansion(g0, g1, g2), residual_only=True,
    )
    assert terms
    assert any("p_q" in name or "q_p" in name for term in terms for _mode, name in term.factors)
    matrix = ProductOperator(modes, terms).matrix(((0, 0), (1, 0), (0, 1), (1, 1)))
    np.testing.assert_allclose(matrix, matrix.conjugate().T)


def test_large_amplitude_metric_dependence_must_be_tabulated():
    mode = harmonic_mode(100.0, label="torsion", active_size=2, virtual_size=4)
    g1 = np.ones((1, 1, 1))
    with np.testing.assert_raises_regex(ValueError, "DVR operator"):
        curvilinear_metric_terms(
            (mode,), CurvilinearMetricExpansion(
                np.ones((1, 1)), g1, np.zeros((1, 1, 1, 1)), (0,),
            ),
        )


def test_incremental_scores_match_full_reconstruction_complex_multicomponent():
    from matrix_pdvci import external_property_strength_scores
    rng = np.random.default_rng(682)
    for psize, qsize in ((1, 0), (1, 1), (4, 9)):
        n = psize + qsize
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        h = np.diag(np.arange(n) * 9.0) + 0.04 * (a + a.conj().T)
        props = []
        for _ in range(3):
            a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            props.append(a + a.conj().T)
        p = np.arange(psize)
        q = np.arange(psize, n)
        c, _ = np.linalg.qr(rng.normal(size=(psize, psize))
                            + 1j * rng.normal(size=(psize, psize)))
        c = c[:, :min(3, psize)]
        def strength(external):
            w = canonical_wave_operator(h, p, external, denominator_floor=1e-8)
            return sum(abs(c.conj().T @ second_order_effective_property(o, w) @ c)**2
                       for o in props)
        full = strength(q)
        reference = np.array([np.max(abs(full - strength(np.delete(q, i))))
                              for i in range(qsize)])
        actual = external_property_strength_scores(
            h, tuple(props), p, q, c, denominator_floor=1e-8)
        np.testing.assert_allclose(actual, reference, atol=2e-13, rtol=1e-10)


def test_sparse_connections_and_second_order_properties_match_dense():
    from matrix_pdvci.effective import external_property_strength_scores
    modes, h = _two_mode_problem()
    states = product_states(modes, use_virtual_space=True)
    dense = h.matrix(states)
    sparse = h.sparse_matrix(states)
    np.testing.assert_allclose(sparse.toarray(), dense, atol=1e-12)
    p = np.arange(4); q = np.arange(4, len(states))
    wd = canonical_wave_operator(dense, p, q, denominator_floor=1e-8)
    ws = canonical_wave_operator(sparse, p, q, denominator_floor=1e-8)
    np.testing.assert_allclose(ws.first, wd.first, atol=1e-13)
    np.testing.assert_allclose(ws.second, wd.second, atol=1e-13)
    prop = ProductOperator(modes, (ProductTerm(1., ((0, 'q1'),)),))
    pd = prop.matrix(states); ps = prop.sparse_matrix(states)
    np.testing.assert_allclose(second_order_effective_property(ps, ws),
                               second_order_effective_property(pd, wd), atol=1e-13)
    c = np.eye(4)[:, :3]
    np.testing.assert_allclose(external_property_strength_scores(sparse,(ps,),p,q,c,denominator_floor=1e-8),
        external_property_strength_scores(dense,(pd,),p,q,c,denominator_floor=1e-8),atol=1e-13)


def test_selected_solver_never_calls_dense_product_matrix(monkeypatch):
    modes, h = _two_mode_problem()
    states = product_states(modes, use_virtual_space=True, energy_cutoff_cm=4000.)
    prop = ProductOperator(modes, (ProductTerm(1., ((0, 'q1'),)),))
    def forbidden(*args):
        raise AssertionError('dense product matrix called')
    monkeypatch.setattr(ProductOperator, 'matrix', forbidden)
    result = solve_dressed_selected_vci(h,states,states[:3],selection_properties=(prop,))
    assert result.converged
    from matrix_pdvci.selection import dressed_transition_matrix
    assert np.isfinite(dressed_transition_matrix(prop,result)).all()


def test_parallel_native_scores_match_serial_and_independent_reconstruction():
    from scipy.sparse import csr_matrix
    from matrix_pdvci.effective import external_property_strength_scores
    rng = np.random.default_rng(741)
    psize, qsize = 5, 19
    n = psize+qsize
    a=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    h=np.diag(np.arange(n)*7.)+.03*(a+a.conj().T)
    props=[]
    for _ in range(3):
        a=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        props.append(a+a.conj().T)
    p=np.arange(psize); q=np.arange(psize,n)
    c=np.linalg.qr(rng.normal(size=(psize,psize))+1j*rng.normal(size=(psize,psize)))[0][:,:3]
    def strength(ext):
        wave=canonical_wave_operator(h,p,ext,denominator_floor=1e-8)
        return sum(abs(c.conj().T@second_order_effective_property(o,wave)@c)**2 for o in props)
    full=strength(q)
    expected=np.array([np.max(abs(full-strength(np.delete(q,i)))) for i in range(qsize)])
    from numba import get_num_threads
    original_threads = get_num_threads()
    results=[external_property_strength_scores(csr_matrix(h),tuple(csr_matrix(o) for o in props),
             p,q,c,denominator_floor=1e-8,workers=w) for w in (1,2,4)]
    assert get_num_threads() == original_threads
    for actual in results:
        np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-10)
    np.testing.assert_array_equal(results[0],results[1])
    np.testing.assert_array_equal(results[1],results[2])


def test_intruder_states_cannot_create_false_low_roots():
    from matrix_pdvci.basis import ContractedModeBasis
    # A high pair straddles P/Q with a tiny denominator. The uncoupled low
    # target must remain the ground state, even with loose observable scores.
    a = np.diag([0., 1000., 1000.000001, 3000.])
    a[1,2] = a[2,1] = 10.
    mode = ContractedModeBasis('intruder','fixture',np.diag(a),4,4,4,
        {'identity':np.eye(4),'h':a})
    h = ProductOperator((mode,), (ProductTerm(1.,((0,'h'),)),))
    states = tuple((i,) for i in range(4))
    result = solve_dressed_selected_vci(h,states,states[:2],settings=DressedSelectionSettings(
        roots=2, energy_score_threshold_cm=1e20, wavefunction_weight_threshold=1e20,
        property_strength_threshold=1e20))
    np.testing.assert_allclose(result.energies_cm,np.linalg.eigvalsh(a)[:2],atol=1e-10)
    assert result.variational_indices == (0,1,2)
    assert result.converged


def test_target_guard_does_not_follow_an_irrelevant_high_energy_chain():
    from matrix_pdvci.basis import ContractedModeBasis
    a=np.diag([0.,100.,1000.,1000.000001,1000.000002,3000.])
    a[0,1]=a[1,0]=.01
    a[2,3]=a[3,2]=10.; a[3,4]=a[4,3]=10.
    mode=ContractedModeBasis('chain','fixture',np.diag(a),6,6,6,
        {'identity':np.eye(6),'h':a})
    h=ProductOperator((mode,),(ProductTerm(1.,((0,'h'),)),))
    states=tuple((i,) for i in range(6))
    result=solve_dressed_selected_vci(h,states,((0,),(2,)),
        settings=DressedSelectionSettings(roots=1,energy_score_threshold_cm=1e-4,
            wavefunction_weight_threshold=1e-6))
    assert result.converged
    assert result.variational_indices == (0,2)
    np.testing.assert_allclose(result.energies_cm,np.linalg.eigvalsh(a)[:1],atol=1e-10)


def test_target_dressing_and_scores_match_independent_rotated_canonical_transform():
    from scipy.sparse import csr_matrix
    from matrix_pdvci.targeted import target_problem
    rng=np.random.default_rng(4382)
    n,np_,nr=13,5,3
    v=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    h=np.diag(np.arange(n)*7.)+.015*(v+v.conj().T)
    props=[]
    for _ in range(3):
        p=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));props.append(p+p.conj().T)
    selected=np.arange(np_);external=np.arange(np_,n)
    settings=DressedSelectionSettings(roots=nr,workers=1)
    actual,unsafe=target_problem(csr_matrix(h),tuple(csr_matrix(p) for p in props),
        selected,external,((1,),)*n,settings)
    assert not len(unsafe)
    values,vectors,wave,_,_,scores,_=actual
    ep,u=np.linalg.eigh(h[:np_,:np_])
    transform=np.eye(n,dtype=complex);transform[:np_,:np_]=u
    rotated=transform.conj().T@h@transform
    operators=[transform.conj().T@p@transform for p in props]
    p=np.arange(nr);q=np.arange(nr,n)
    c=u[:,:nr].conj().T@vectors
    def strength(q_indices):
        w=canonical_wave_operator(rotated,p,q_indices,denominator_floor=settings.denominator_floor_cm)
        return sum(abs(c.conj().T@second_order_effective_property(op,w)@c)**2 for op in operators)
    expected=strength(q)
    measured=sum(abs(vectors.conj().T@second_order_effective_property(op,wave)@vectors)**2 for op in props)
    np.testing.assert_allclose(measured,expected,atol=1e-12)
    expected_scores=np.array([np.max(abs(expected-strength(q[q!=i]))) for i in external])
    np.testing.assert_allclose(scores,expected_scores,atol=2e-12,rtol=1e-9)
    parallel,_=target_problem(csr_matrix(h),tuple(csr_matrix(p) for p in props),
        selected,external,((1,),)*n,DressedSelectionSettings(roots=nr,workers=4))
    np.testing.assert_array_equal(scores,parallel[5])


def test_symmetry_blocks_keep_allowed_cross_sector_properties_and_hot_lines():
    from matrix_pdvci import ProductSymmetry
    from matrix_pdvci.symmetry import block_eigh
    modes=tuple(harmonic_mode(w,label=f'q{i}',active_size=3,virtual_size=3)
                for i,w in enumerate((800.,1100.)))
    h=ProductOperator(modes,tuple(ProductTerm(1.,((i,'h1d_cm'),)) for i in range(2)))
    prop=ProductOperator(modes,(ProductTerm(1.,((0,'q'),)),))
    symmetry=ProductSymmetry((tuple(((-1)**n,1) for n in range(3)),
                              tuple((1,(-1)**n) for n in range(3))),((-1,1),))
    states=product_states(modes,use_virtual_space=True)
    result=solve_dressed_selected_vci(h,states,states[:5],selection_properties=(prop,),
        settings=DressedSelectionSettings(roots=5),symmetry=symmetry)
    moment=dressed_transition_matrix(prop,result,character=(-1,1))
    labels=np.asarray(result.root_symmetries)
    allowed=np.all(labels[:,None,:]*labels[None,:,:]==(-1,1),axis=2)
    assert np.max(abs(moment[~allowed]),initial=0)==0
    assert abs(moment[0,1])>.5
    assert abs(moment[1,3])>.5  # first excited oscillator to its overtone
    e,u,_=block_eigh(h.sparse_matrix(states),symmetry.labels(states))
    expected=u[:,:5].conj().T@prop.sparse_matrix(states)@u[:,:5]
    np.testing.assert_allclose(abs(moment),abs(expected),atol=1e-12)


def test_symmetry_projection_rejects_physical_leakage():
    import pytest
    from scipy.sparse import csr_matrix
    from matrix_pdvci import ProductSymmetry
    symmetry=ProductSymmetry((((1,),(-1,)),),hamiltonian_tolerance_cm=1e-8)
    labels=symmetry.labels(((0,),(1,)))
    with pytest.raises(ValueError,match='forbidden symmetry'):
        symmetry.project(csr_matrix([[0.,.1],[.1,1.]]),labels)
    matrix,residual=symmetry.project(csr_matrix([[0.,1e-10],[1e-10,1.]]),labels)
    assert residual==1e-10
    assert matrix[0,1]==0


def test_saved_irreps_reuse_smith_table_without_symmetry_detection(monkeypatch):
    from matrix_pdvci import ProductSymmetry
    import matrix_smith.symmetry_labels as smith
    original=smith.irrep_characters_for_operations
    calls=[]
    def table(*args,**kwargs):
        calls.append(args)
        return original(*args,**kwargs)
    monkeypatch.setattr(smith,'irrep_characters_for_operations',table)
    sym=ProductSymmetry.from_smith_irreps(point_group='C2v',
        operation_labels=('E','C2z','sigma_xz','sigma_yz'),
        mode_irreps=('B1','B1','B2'),modal_dimensions=(3,3,3),
        property_irreps=('B1','B2','A1'))
    labels=sym.labels(((0,0,0),(1,1,0),(1,0,1)))
    assert len(calls)==1
    assert labels[0]==labels[1]  # B1 x B1 = A1, never a set of labels
    assert labels[2]==(1,1,-1,-1)  # B1 x B2 = A2
    assert sym.property_characters[2]==(1,1,1,1)


def test_product_domain_has_independent_quantum_and_energy_bounds():
    import pytest
    modes = tuple(harmonic_mode(w, label=str(i), active_size=5, virtual_size=6)
                  for i,w in enumerate((100.,250.,400.)))
    states = product_states(modes, use_virtual_space=True,
        maximum_quanta_per_mode=(3,2,1), maximum_total_quanta=3,
        energy_interval_cm=(250.,700.))
    import itertools
    expected = [s for s in itertools.product(range(4),range(3),range(2))
                if sum(s)<=3 and 250<=sum(n*w for n,w in zip(s,(100,250,400)))<=700]
    assert set(states)==set(expected)
    with pytest.raises(ValueError,match='exceeds'):
        product_states(modes,use_virtual_space=True,maximum_quanta_per_mode=6)
    with pytest.raises(ValueError,match='nonnegative integer'):
        product_states(modes,use_virtual_space=True,maximum_total_quanta=2.5)
    # Strong pruning: the untruncated product has 6**20 configurations.
    big = product_states(modes[:1]*20,use_virtual_space=True,maximum_total_quanta=1)
    assert len(big)==21


def _grouped_fixture():
    from matrix_pdvci import ProductSymmetry
    modes,h = _two_mode_problem()
    sym = ProductSymmetry(tuple(tuple(((-1)**n,) for n in range(m.dimension)) for m in modes),
                          property_characters=((-1,),))
    mu = ProductOperator(modes,(ProductTerm(1.,((0,'q'),)),ProductTerm(.3,((1,'q'),))))
    states = product_states(modes,use_virtual_space=True,maximum_total_quanta=4)
    return h,mu,states,sym


def test_grouped_spaces_reproduce_full_vci_and_cross_symmetry_hot_moments():
    from matrix_pdvci import solve_grouped_selected_vci, grouped_transition_matrix, GroupedSelectionSettings
    h,mu,states,sym = _grouped_fixture()
    e,u = np.linalg.eigh(h.matrix(states)); e=e[:6];u=u[:,:6]
    exact = abs(u.conj().T@mu.matrix(states)@u)**2
    for policy in (GroupedSelectionSettings(), GroupedSelectionSettings(grouping='state'),
                   GroupedSelectionSettings(grouping='energy',energy_windows_cm=((-100,1400),(1400,6000)))):
        r=solve_grouped_selected_vci(h,states,states[:10],symmetry=sym,selection_properties=(mu,),
            settings=DressedSelectionSettings(roots=6,energy_score_threshold_cm=0.,promotion_batch=20),
            grouping=policy)
        assert r.converged
        np.testing.assert_allclose(r.energies_cm,e,atol=1e-9)
        np.testing.assert_allclose(abs(grouped_transition_matrix(mu,r,character=(-1,)))**2,exact,atol=1e-11)
        for space in r.spaces:
            assert all(sym.labels(states)[i]==space.symmetry_character
                       for i in space.result.variational_indices)
    assert len(r.spaces)>=2


def test_cross_group_incremental_scores_match_explicit_removal():
    from dataclasses import replace
    from matrix_pdvci import CanonicalWaveOperator, solve_grouped_selected_vci
    from matrix_pdvci.grouped import _cross_scores, _moments, _components
    from matrix_pdvci.targeted import target_problem
    h,mu,states,sym = _grouped_fixture()
    settings=DressedSelectionSettings(roots=4,energy_score_threshold_cm=1e9,
        wavefunction_weight_threshold=1e9,property_strength_threshold=1e9,maximum_external_amplitude=.99)
    r=solve_grouped_selected_vci(h,states,states[:6],settings=settings,symmetry=sym,selection_properties=(mu,))
    hs=h.sparse_matrix(states);op=mu.sparse_matrix(states)
    labels=sym.labels(states)
    # Reconstruct details with the same fixed requested root indices.
    for leftspace in r.spaces:
        left=leftspace.result
        for rightspace in r.spaces:
            if rightspace is leftspace:continue
            right=rightspace.result
            p=np.array(left.wave_operator.selected);q=np.array(left.wave_operator.external)
            _,_,d=target_problem(hs,(op,),p,q,labels,replace(settings,roots=len(left.energies_cm)),
                                return_details=True)
            actual=_cross_scores((op,),left,right,d)
            full=_moments(op,_components(left,len(states)),_components(right,len(states)))
            expected=[]
            for a in range(len(q)):
                keep=np.array([j for j in range(len(q)) if j!=a],dtype=int)
                x=d['x'][keep]
                y=(d['vqq'][np.ix_(keep,keep)]@x)/d['den'][keep]
                pc=(d['pcq'][:,keep]@x)/d['pcden']
                w=CanonicalWaveOperator(tuple(p),tuple(q[keep]),x@d['ur'].conj().T,
                    y@d['ur'].conj().T,d['uc']@pc@d['ur'].conj().T)
                reduced=replace(left,wave_operator=w)
                moment=_moments(op,_components(reduced,len(states)),_components(right,len(states)))
                expected.append(np.max(abs(abs(full)**2-abs(moment)**2)))
            np.testing.assert_allclose(actual,expected,atol=1e-13,rtol=1e-10)


def test_energy_groups_merge_degenerate_same_symmetry_targets():
    from matrix_pdvci import solve_grouped_selected_vci, GroupedSelectionSettings
    modes=(harmonic_mode(100.,label='q',active_size=3,virtual_size=3),)
    from dataclasses import replace
    operators=dict(modes[0].operators);operators['test']=np.diag([0.,100.,100.+1e-6])
    modes=(replace(modes[0],operators=operators),)
    h=ProductOperator(modes,(ProductTerm(1.,((0,'test'),)),))
    states=((0,),(1,),(2,))
    r=solve_grouped_selected_vci(h,states,states,settings=DressedSelectionSettings(roots=3),
        grouping=GroupedSelectionSettings(grouping='state'))
    assert len(r.spaces)==2
    assert r.merges==((1,2),)
    np.testing.assert_allclose(r.energies_cm,[0,100,100+1e-6])


def test_target_window_does_not_cut_candidate_intermediates():
    from matrix_pdvci import solve_grouped_selected_vci, GroupedSelectionSettings
    h,mu,states,sym=_grouped_fixture()
    r=solve_grouped_selected_vci(h,states,states[:10],symmetry=sym,
        grouping=GroupedSelectionSettings(target_energy_interval_cm=(800.,1400.)),
        settings=DressedSelectionSettings(energy_score_threshold_cm=0,promotion_batch=20))
    assert len(r.energies_cm)==2
    assert len(r.states)==len(states)
    assert len(r.spaces)==1
    assert any(sum(states[i])==3 for i in r.spaces[0].result.variational_indices)


def test_general_solver_automatically_guards_root_crossing():
    from dataclasses import replace
    from matrix_pdvci import solve_grouped_selected_vci, GroupedSelectionSettings
    mode=harmonic_mode(100.,label='crossing',active_size=4,virtual_size=4)
    ops=dict(mode.operators)
    ops['crossing']=np.array([[0.,0.,0.,0.],[0.,100.,0.,0.],
                              [0.,0.,101.,90.],[0.,0.,90.,200.]])
    mode=replace(mode,operators=ops)
    h=ProductOperator((mode,),(ProductTerm(1.,((0,'crossing'),)),))
    states=((0,),(1,),(2,),(3,))
    r=solve_grouped_selected_vci(h,states,states[:3],
        settings=DressedSelectionSettings(roots=2,energy_score_threshold_cm=0.,
            wavefunction_weight_threshold=0.,promotion_batch=4),
        grouping=GroupedSelectionSettings(grouping='state'))
    assert len(r.target_energies_cm)==3  # guarded neighbor inside the solver
    assert len(r.energies_cm)==2
    np.testing.assert_allclose(r.energies_cm,np.linalg.eigvalsh(ops['crossing'])[:2],atol=1e-9)
    assert r.reported_indices==(0,2)


def test_multistate_modal_contraction_lowers_variational_energy_and_preserves_properties():
    from matrix_pdvci import state_averaged_mcscf, ModalMCSCFSettings
    modes,h=_two_mode_problem()
    dipole=ProductOperator(modes,(ProductTerm(1.,((0,'q'),)),
                                   ProductTerm(.3,((1,'q'),))))
    initial_states=tuple((i,j) for i in range(3) for j in range(3))
    before=np.linalg.eigvalsh(h.matrix(initial_states))[:3]
    result=state_averaged_mcscf(h,(3,3),target_root_indices=(0,1,2),
        properties=(dipole,),settings=ModalMCSCFSettings(maximum_iterations=500,
            gradient_tolerance_cm=1e-6))
    assert result.converged
    assert result.history[-1].gradient_norm_cm <= 1e-6
    assert np.mean(result.target_energies_cm)<np.mean(before)
    assert np.max(np.diff([step.weighted_energy_cm for step in result.history]),
                  initial=0.) <= 1e-9
    all_states=tuple((i,j) for i in range(5) for j in range(5))
    transform=np.kron(*result.modal_transforms)
    np.testing.assert_allclose(result.hamiltonian.matrix(initial_states),
        transform.conj().T@h.matrix(all_states)@transform,atol=1e-10)
    np.testing.assert_allclose(result.properties[0].matrix(initial_states),
        transform.conj().T@dipole.matrix(all_states)@transform,atol=1e-10)
    assert np.max(abs(result.target_energies_cm-
        np.linalg.eigvalsh(result.hamiltonian.matrix(initial_states))[:3]))<1e-10


def test_mcscf_uses_saved_modal_symmetries_and_energy_window():
    from matrix_pdvci import state_averaged_mcscf,ModalMCSCFSettings,ProductSymmetry
    modes,h=_two_mode_problem()
    sym=ProductSymmetry(tuple(tuple(((-1)**n,) for n in range(m.dimension)) for m in modes))
    result=state_averaged_mcscf(h,(3,3),target_energy_interval_cm=(0.,1500.),
        symmetry=sym,settings=ModalMCSCFSettings(maximum_iterations=500))
    assert result.converged
    assert result.symmetry is not None
    for i,u in enumerate(result.modal_transforms):
        old=np.array(sym.modal_characters[i])[:,0]
        new=np.array(result.symmetry.modal_characters[i])[:,0]
        assert np.max(abs(u[old[:,None]!=new[None,:]]))<1e-12
    assert len(result.target_energies_cm)>=2


def test_mcscf_rejects_an_unconverged_basis_by_default():
    import pytest
    from matrix_pdvci import state_averaged_mcscf,ModalMCSCFSettings
    modes,h=_two_mode_problem()
    # A nonquadratic mixed term avoids an accidentally stationary natural
    # modal start after correcting the projected harmonic integrals.
    h = ProductOperator(modes, h.terms + (ProductTerm(60., ((0, 'q3'), (1, 'q'))),))
    with pytest.raises(RuntimeError,match='exceeds tolerance'):
        state_averaged_mcscf(h,(3,3),target_root_indices=(0,1,2),
            settings=ModalMCSCFSettings(maximum_iterations=1,
                gradient_tolerance_cm=1e-12))


def test_multiconfigurational_modal_gradient_matches_three_mode_finite_difference():
    from matrix_pdvci.mcscf import _gradient,_orthonormal,_projected
    modes=tuple(harmonic_mode(w,label=f'q{i}',active_size=3,virtual_size=3)
                for i,w in enumerate((500.,700.,900.)))
    h=ProductOperator(modes,tuple([ProductTerm(1.,((i,'h1d_cm'),)) for i in range(3)]
        +[ProductTerm(35.,((0,'q'),(1,'q'))),
          ProductTerm(22.,((1,'q'),(2,'q')))]))
    states=tuple(__import__('itertools').product(range(3),repeat=3))
    matrix=h.sparse_matrix(states)
    rng=np.random.default_rng(77)
    u=tuple(_orthonormal(rng.standard_normal((3,2))) for _ in range(3))
    roots=(0,1,2);weights=np.array([.2,.3,.5]);e,c=_projected(matrix,u,roots)
    grad=_gradient(matrix,u,c,roots,weights,(None,)*3)
    d=tuple(g/_ for g,_ in zip(grad,(np.linalg.norm(grad[0]),)*3))
    d=tuple(a-x@(x.conj().T@a) for x,a in zip(u,d))
    epsilon=2e-6
    def objective(sign):
        t=tuple(_orthonormal(x+sign*epsilon*a) for x,a in zip(u,d))
        return float(np.dot(weights,_projected(matrix,t,roots)[0]))
    numerical=(objective(1)-objective(-1))/(2*epsilon)
    analytic=sum(np.vdot(g,a).real for g,a in zip(grad,d))
    np.testing.assert_allclose(numerical,analytic,rtol=1e-5,atol=1e-5)
