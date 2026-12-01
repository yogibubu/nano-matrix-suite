"""Representation, truncation and J,K contraction checks independent of molecules."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from threadpoolctl import threadpool_limits

from matrix_rovib.lam_rotation import (
    LAMRotationSurface, solve_lam_basis, solve_lam_rotation,
    _apply_lam_hamiltonian, lam_rotation_transitions, write_lam_rotation_result,
)
from matrix_rovib.lam_fourier import FourierLAMSpace
from matrix_rovib.general_lam_operator import GeneralLAMOperatorManifest, GeneralLAMOperatorTerm


@pytest.fixture(autouse=True)
def single_blas_thread():
    with threadpool_limits(limits=1):
        yield


def surface_model(shape=(9, 8), orders=None, periodic=None):
    d = len(shape)
    periodic = (True,)*d if periodic is None else periodic
    orders = (1,)*d if orders is None else orders
    coordinates = tuple(-.37 + np.arange(n)*2*np.pi/n if p else np.linspace(-.8,.9,n)
                        for n,p in zip(shape,periodic))
    mesh = np.meshgrid(*coordinates,indexing='ij')
    fields = [np.cos(order*q) if p else q*q for q,p,order in zip(mesh,periodic,orders)]
    potential = sum(20*(i+1)*(1-field) for i,field in enumerate(fields))
    F = np.broadcast_to(np.diag(np.arange(d)+120.),shape+(d,d)).copy()
    for i in range(d):
        F[...,i,i] += 2*fields[i]
        for j in range(i): F[...,i,j] = F[...,j,i] = .2*fields[i]*fields[j]
    rho = np.zeros(shape+(3,d))
    for i in range(d): rho[...,0,i] = .08+.01*fields[i]
    return LAMRotationSurface(coordinates,potential,F,rho,
        np.broadcast_to(np.diag((1000.,600.,400.)),shape+(3,3)),periodic,
        lam_symmetry_orders=orders,geometric_potential_MHz=.3*fields[0],
        lam_quartic_kinetic_MHz=np.broadcast_to(np.full(d,.005),shape+(d,)))


@pytest.mark.parametrize('shape,orders', [((12,),(3,)),((9,8),(3,2)),((5,5,5),(1,1,1)),((3,3,3,3),(1,1,1,1))])
@pytest.mark.parametrize('geometric',[True,False])
def test_fourier_matches_dvr_variable_metric_quartic_and_shifted_origin(shape, orders, geometric):
    surface = surface_model(shape,orders)
    count = min(18,np.prod(shape))
    fourier = solve_lam_basis(surface,state_count=count,include_geometric_potential=geometric)
    # Full dense reference also includes every member of any cutoff multiplet.
    dense = solve_lam_basis(surface,state_count=int(np.prod(shape)),primitive_basis='dvr',include_geometric_potential=geometric)
    np.testing.assert_allclose(fourier.energies_MHz,dense.energies_MHz[:len(fourier.energies_MHz)],atol=1e-8,rtol=0)
    potential = surface.potential_MHz.reshape(-1).copy()
    if geometric: potential += surface.geometric_potential_MHz.reshape(-1)
    residual = _apply_lam_hamiltonian(surface,fourier.vectors,potential=potential)-fourier.vectors*fourier.energies_MHz
    assert np.max(np.linalg.norm(residual,axis=0)) < 1e-8
    np.testing.assert_allclose(fourier.vectors.conj().T@fourier.vectors,np.eye(len(fourier.energies_MHz)),atol=1e-10)
    assert fourier.primitive_representation == 'fourier'


def test_hybrid_matches_dvr_and_preserves_nonperiodic_boundary_flux():
    surface = surface_model((8,7),(2,1),(True,False))
    reference = solve_lam_basis(surface,state_count=56,primitive_basis='dvr')
    actual = solve_lam_basis(surface,state_count=12)
    np.testing.assert_allclose(actual.energies_MHz,reference.energies_MHz[:len(actual.energies_MHz)],atol=1e-8)
    assert actual.primitive_representation == 'fourier-dvr'
    nonperiodic = surface_model((7,),(1,),(False,))
    assert solve_lam_basis(nonperiodic,state_count=4).primitive_representation == 'dvr'


def test_independent_fourier_cutoffs_are_exact_variational_projection():
    surface = surface_model((15,12),(3,2))
    space = FourierLAMSpace.from_surface(surface,(4,3))
    assert space.dimension == 9*7
    transform = space.to_grid(np.eye(space.dimension))
    potential = (surface.potential_MHz+surface.geometric_potential_MHz).reshape(-1)
    projected = transform.conj().T@_apply_lam_hamiltonian(surface,transform,potential=potential)
    expected = np.linalg.eigvalsh(projected)
    actual = solve_lam_basis(surface,state_count=space.dimension,fourier_cutoffs=(4,3))
    np.testing.assert_allclose(actual.energies_MHz,expected,atol=1e-8)
    np.testing.assert_allclose(space.from_grid(transform),np.eye(space.dimension),atol=1e-12)
    larger = solve_lam_basis(surface,state_count=9,fourier_cutoffs=(6,5))
    assert np.all(larger.energies_MHz <= actual.energies_MHz[:len(larger.energies_MHz)]+1e-9)


def test_free_rotor_completes_boundary_degeneracy():
    surface = surface_model((15,))
    surface = replace(surface,potential_MHz=np.zeros(15),F_MHz=np.full((15,1,1),100.),
        geometric_potential_MHz=None,lam_quartic_kinetic_MHz=None)
    actual = solve_lam_basis(surface,state_count=2)
    np.testing.assert_allclose(actual.energies_MHz,[0.,100.,100.],atol=1e-10)
    assert actual.diagnostics['root_cutoff_certified']


def test_invalid_symmetry_and_cutoffs_are_rejected():
    surface = surface_model((12,),(3,))
    with pytest.raises(ValueError,match='does not preserve'):
        solve_lam_basis(replace(surface,potential_MHz=surface.potential_MHz+np.cos(surface.coordinates[0])),state_count=3)
    for cutoffs in ((1.2,), (True,), (-1,), (7,), (2,2)):
        with pytest.raises(ValueError): solve_lam_basis(surface,state_count=3,fourier_cutoffs=cutoffs)
    with pytest.raises(ValueError,match='selected Fourier'):
        solve_lam_basis(surface,state_count=4,fourier_cutoffs=(1,))
    with pytest.raises(ValueError,match='require a Fourier'):
        solve_lam_basis(surface,state_count=3,primitive_basis='dvr',fourier_cutoffs=(2,))
    with pytest.raises(ValueError,match='requires a periodic'):
        solve_lam_basis(surface_model((7,),(1,),(False,)),state_count=3,primitive_basis='fourier')


def test_large_fourier_sector_uses_matrix_free_fft():
    surface = surface_model((513,))
    result = solve_lam_basis(surface,state_count=5)
    assert result.diagonalizer_backend == 'scipy-arpack'
    assert result.diagnostics['dense_block_bytes'] == 0
    potential = (surface.potential_MHz+surface.geometric_potential_MHz).reshape(-1)
    residual = _apply_lam_hamiltonian(surface,result.vectors,potential=potential)-result.vectors*result.energies_MHz
    assert np.max(np.linalg.norm(residual,axis=0)) < 1e-4


def general_manifest():
    return GeneralLAMOperatorManifest({'a':3.,'b':.03,'c':.2},(
        GeneralLAMOperatorTerm('sine-p-J','a',harmonics=(3,2),functions=('sin','cos'),momentum_axes=(0,),rotation_word=(1,)),
        GeneralLAMOperatorTerm('p2-J4','b',harmonics=(0,0),functions=('constant','constant'),momentum_axes=(1,1),rotation_word=(0,0,1,1)),
        GeneralLAMOperatorTerm('V-J2','c',harmonics=(3,0),functions=('one_minus_cos','constant'),rotation_word=(0,0)),
    ))


@pytest.mark.parametrize('representation',['Ir','IIr','Il'])
def test_complete_k_contraction_is_a_unitary_change_for_general_words(representation):
    surface = surface_model((9,8),(3,2))
    manifest = general_manifest()
    reference = solve_lam_rotation(surface,j_values=(0,1,2),lam_state_count=30,operator_manifest=manifest,representation=representation)
    reduced = solve_lam_rotation(surface,j_values=(0,1,2),lam_state_count=30,
        lam_basis=reference.basis,operator_manifest=manifest,representation=representation,k_contraction_states=72)
    for J in reference.blocks:
        np.testing.assert_allclose(reduced.blocks[J].energies_MHz,reference.blocks[J].energies_MHz,atol=1e-8)
        np.testing.assert_allclose(reduced.blocks[J].vectors.conj().T@reduced.blocks[J].vectors,np.eye(len(reduced.blocks[J].energies_MHz)),atol=1e-10)


def test_k_contraction_variational_limit_frozen_reuse_and_artifact(tmp_path):
    surface = surface_model((12,9),(3,3)); manifest=GeneralLAMOperatorManifest({'x':3.},(
        GeneralLAMOperatorTerm('p1-Ja','x',harmonics=(0,0),functions=('constant','constant'),momentum_axes=(0,),rotation_word=(0,)),))
    reference = solve_lam_rotation(surface,j_values=(1,),lam_state_count=54,level_count=12,operator_manifest=manifest)
    outputs=[]
    for count in (1,2,6):
        outputs.append(solve_lam_rotation(surface,j_values=(1,),lam_state_count=54,level_count=12,
            lam_basis=reference.basis,operator_manifest=manifest,k_contraction_states=count))
    for left,right in zip(outputs,outputs[1:]):
        assert np.all(right.blocks[1].energies_MHz <= left.blocks[1].energies_MHz+1e-8)
    np.testing.assert_allclose(outputs[-1].blocks[1].energies_MHz,reference.blocks[1].energies_MHz,atol=1e-8)
    reduced=outputs[1]
    reused=solve_lam_rotation(surface,j_values=(1,),lam_state_count=54,level_count=12,
        lam_basis=reference.basis,operator_manifest=manifest,k_contraction_states=2,
        k_contractions=reduced.k_contractions,operator_parameters_MHz={'x':4.})
    assert reused.k_contractions[1] is reduced.k_contractions[1]
    assert reused.k_contractions[1].dimension < len(reference.basis.energies_MHz)*3
    target=write_lam_rotation_result(tmp_path/'result.json',reused)
    schema=json.loads((Path(__file__).parents[1]/'docs/schemas/matrix.lock.lam_rotation_result.v1.json').read_text())
    Draft202012Validator(schema).validate(json.loads(target.read_text()))
    with pytest.raises(ValueError,match='does not match'):
        solve_lam_rotation(surface,j_values=(1,),lam_state_count=54,lam_basis=reference.basis,
            operator_manifest=manifest,k_contraction_states=3,k_contractions=reduced.k_contractions)


def test_k_contraction_closes_nonabelian_molecular_action():
    from matrix_rovib import FiniteMolecularSymmetryGroup, MolecularSymmetryIrrep, LAMRotationSymmetry
    permutations=((0,1,2),(1,2,0),(2,0,1),(1,0,2),(0,2,1),(2,1,0))
    lookup={row:i for i,row in enumerate(permutations)}
    table=tuple(tuple(lookup[tuple(a[b[i]] for i in range(3))] for b in permutations) for a in permutations)
    group=FiniteMolecularSymmetryGroup('S3',('E','r','r2','s1','s2','s3'),table,(
        MolecularSymmetryIrrep('A1',1,(1,1,1,1,1,1)),MolecularSymmetryIrrep('A2',1,(1,1,1,-1,-1,-1)),
        MolecularSymmetryIrrep('E',2,(2,-1,-1,0,0,0))))
    surface=surface_model((3,3)); surface=replace(surface,potential_MHz=np.zeros((3,3)),
        F_MHz=np.broadcast_to(np.diag((100.,70.)),(3,3,2,2)),rho=np.zeros((3,3,3,2)),
        geometric_potential_MHz=None,lam_quartic_kinetic_MHz=None)
    operations=[]
    for permutation in permutations:
        matrix=np.zeros((3,3));matrix[list(permutation),np.arange(3)]=1.
        operations.append(np.kron(matrix,np.eye(3)))
    symmetry=LAMRotationSymmetry(group,tuple(operations),{0:tuple(np.ones((1,1)) for _ in permutations)})
    actual=solve_lam_rotation(surface,j_values=(0,),lam_state_count=9,rovibrational_symmetry=symmetry,k_contraction_states=4)
    assert actual.k_contractions[0].diagnostics['group_closed']
    assert {level.rovibrational_irrep for level in actual.blocks[0].levels} == {'A1','E'}


def test_analytic_fit_uses_fixed_k_subspace_and_qm_predicate():
    from matrix_rovib import fit_lam_assigned_spectrum
    surface=surface_model((9,8),(3,2))
    manifest=GeneralLAMOperatorManifest({'x':1.},(
        GeneralLAMOperatorTerm('Ja2','x',harmonics=(0,0),functions=('constant','constant'),rotation_word=(0,0)),))
    truth=solve_lam_rotation(surface,j_values=(0,1),lam_state_count=24,level_count=8,operator_manifest=manifest,
        operator_parameters_MHz={'x':2.},k_contraction_states=2)
    request={'schema':'matrix.lock.lam_spectral_fit.v1','lam_states':24,'levels_per_j':8,
        'operator_manifest':manifest.to_dict(),
        'variables':[{'path':'operator.x','initial':1.,'scale':1.,'lower':0.,'upper':4.}],
        'predicates':[{'path':'operator.x','value':2.,'sigma':.5,'source':'synthetic QM'}],
        'observations':[{'frequency_MHz':float(e-truth.blocks[0].energies_MHz[0]),'uncertainty_MHz':.01,
            'lower':{'J':0,'reference_index':0},'upper':{'J':1,'reference_index':i}}
            for i,e in enumerate(truth.blocks[1].energies_MHz[:6])],
        'options':{'jacobian_scheme':'analytic','max_nfev':30,'k_contraction_states':2,'fourier_cutoffs':[4,3]}}
    result=fit_lam_assigned_spectrum(surface,request).payload
    assert result['success']
    assert result['variables'][0]['value'] == pytest.approx(2.,abs=2e-6)
    assert result['numerical_basis']['k_contraction_frozen']


def test_frozen_k_hellmann_feynman_matches_parameter_differences():
    from matrix_rovib.general_lam_operator import compile_general_lam_model
    from matrix_rovib.operator_engine import hellmann_feynman_factorized_jacobian
    surface=surface_model((9,8),(3,2)); manifest=general_manifest()
    reference=solve_lam_rotation(surface,j_values=(2,),lam_state_count=30,level_count=12,
        operator_manifest=manifest,k_contraction_states=2)
    model=compile_general_lam_model(surface,reference.basis,2,manifest)
    names,analytic=hellmann_feynman_factorized_jacobian(model,reference.blocks[2].vectors)
    for column,name in enumerate(names):
        results=[]; step=.001
        for sign in (1,-1):
            results.append(solve_lam_rotation(surface,j_values=(2,),lam_state_count=30,level_count=12,
                lam_basis=reference.basis,operator_manifest=manifest,
                operator_parameters_MHz={name:manifest.parameters_MHz[name]+sign*step},
                k_contraction_states=2,k_contractions=reference.k_contractions))
        finite=(results[0].blocks[2].energies_MHz-results[1].blocks[2].energies_MHz)/(2*step)
        np.testing.assert_allclose(analytic[:,column],finite,atol=2e-6,rtol=2e-5)


def test_fit_reconstructs_frozen_k_reference_after_restart():
    from matrix_rovib import fit_lam_assigned_spectrum
    surface=surface_model((9,8),(3,2))
    manifest=GeneralLAMOperatorManifest({'x':1.},(
        GeneralLAMOperatorTerm('p1-Jb','x',harmonics=(0,0),functions=('constant','constant'),momentum_axes=(0,),rotation_word=(1,)),))
    frozen=solve_lam_rotation(surface,j_values=(0,1),lam_state_count=24,level_count=8,
        operator_manifest=manifest,k_contraction_states=2)
    truth=solve_lam_rotation(surface,j_values=(0,1),lam_state_count=24,level_count=8,lam_basis=frozen.basis,
        operator_manifest=manifest,operator_parameters_MHz={'x':2.},k_contraction_states=2,k_contractions=frozen.k_contractions)
    request={'schema':'matrix.lock.lam_spectral_fit.v1','lam_states':24,'levels_per_j':8,
        'operator_manifest':manifest.to_dict(),'variables':[{'path':'operator.x','initial':1.8,'scale':1.}],
        'predicates':[{'path':'operator.x','value':2.,'sigma':10.,'source':'synthetic QM'}],
        'observations':[{'frequency_MHz':float(e-truth.blocks[0].energies_MHz[0]),'uncertainty_MHz':.001,
            'lower':{'J':0,'reference_index':0},'upper':{'J':1,'reference_index':i}}
            for i,e in enumerate(truth.blocks[1].energies_MHz[:6])],
        'options':{'jacobian_scheme':'analytic','max_nfev':30,'k_contraction_states':2,'k_contraction_reference_values':[1.]}}
    result=fit_lam_assigned_spectrum(surface,request).payload
    assert result['success']
    assert result['variables'][0]['value'] == pytest.approx(2.,abs=2e-6)
    assert result['numerical_basis']['k_contraction_reference_values'] == [1.]


def test_cli_passes_fourier_and_k_controls_to_production_solver(tmp_path,capsys):
    from matrix_core.cli import matrix_main
    from matrix_rovib import write_lam_rotation_surface
    surface=surface_model((9,8),(3,2)); source=write_lam_rotation_surface(tmp_path/'surface.npz',surface)
    output=tmp_path/'result.json'
    assert matrix_main(['lock','lam-rotation',str(source),'--out',str(output),'--j-max','1',
        '--lam-states','12','--levels-per-j','8','--primitive-basis','fourier',
        '--fourier-cutoffs','4','3','--k-contraction-states','2']) == 0
    result=json.loads(output.read_text())
    assert result['lam_basis']['fourier_cutoffs'] == [4,3]
    assert result['jk_contraction']['1']['states_per_k_per_sector'] == 2


def test_moving_k_contraction_analytic_matches_numerical_derivatives(tmp_path):
    from matrix_rovib import fit_lam_assigned_spectrum
    surface=surface_model((9,))
    request={'schema':'matrix.lock.lam_spectral_fit.v1','lam_states':6,
        'variables':[{'path':'potential.cos.1','initial':1.,'scale':1.}],
        'observations':[{'frequency_MHz':100.,'uncertainty_MHz':.01,
            'lower':{'J':0,'reference_index':0},'upper':{'J':0,'reference_index':1}}],
        'options':{'jacobian_scheme':'analytic','k_contraction_states':3}}
    request['options'].update(max_nfev=1,basis_response_states=9,linearization_path=str(tmp_path/'analytic.npz'))
    analytic=fit_lam_assigned_spectrum(surface,request).to_dict()
    request['options'].update(jacobian_scheme='central',linearization_path=str(tmp_path/'central.npz'))
    numerical=fit_lam_assigned_spectrum(surface,request).to_dict()
    with np.load(analytic['linearization']['path']) as a, np.load(numerical['linearization']['path']) as b:
        np.testing.assert_allclose(a['jacobian'],b['jacobian'],rtol=1.e-4,atol=1.e-5)


@pytest.mark.parametrize('seed',[7,19,341])
def test_complement_check_recovers_omitted_degenerate_roots_with_zero_residual(seed):
    from matrix_rovib._iterative_roots import complete_lowest_ritz_subspace
    rng=np.random.default_rng(seed)
    u,_=np.linalg.qr(rng.normal(size=(12,12))+1j*rng.normal(size=(12,12)))
    eigenvalues=np.array([-10.,-10.,-10.,-2.,0.,1.,2.,3.,4.,5.,6.,7.])
    matrix=(u*eigenvalues)@u.conj().T
    indices=[0,3,4]
    # These three exact eigenvectors have zero residual but omit two low roots.
    values,vectors=complete_lowest_ritz_subspace(lambda x:matrix@x,eigenvalues[indices],u[:,indices],
        spectral_bound=np.linalg.norm(matrix,1),seed=seed)
    np.testing.assert_allclose(values,eigenvalues[:3],atol=1e-10)
    np.testing.assert_allclose(matrix@vectors,vectors*values,atol=1e-10)
    np.testing.assert_allclose(vectors.conj().T@vectors,np.eye(3),atol=1e-12)


def test_workflow_records_fourier_controls_and_validates_artifacts(tmp_path):
    from matrix_rovib import write_lam_rotation_surface, LOCKWorkflowRequest, run_lock_workflow
    surface=surface_model((9,8),(3,2)); source=write_lam_rotation_surface(tmp_path/'surface.npz',surface)
    result=run_lock_workflow(LOCKWorkflowRequest(source,tmp_path/'run',j_max=1,lam_states=12,
        levels_per_j=8,primitive_basis='fourier',fourier_cutoffs=(4,3),k_contraction_states=2))
    manifest=json.loads(result.manifest.read_text())
    assert manifest['primitive_basis'] == 'fourier'
    assert manifest['fourier_cutoffs'] == [4,3]
    assert manifest['k_contraction_states'] == 2
    schema=json.loads((Path(__file__).parents[1]/'docs/schemas/matrix.lock.workflow.v1.json').read_text())
    Draft202012Validator(schema).validate(manifest)


@pytest.mark.parametrize("periodic,shape,orders", [
    ((True, False), (9, 7), (3, 1)),
    ((False, False), (7, 7), (1, 1)),
    ((True, True, False), (9, 6, 5), (3, 2, 1)),
    ((True, False, False, False), (9, 3, 3, 3), (3, 1, 1, 1)),
])
def test_cut_products_reproduce_separable_spectrum(periodic, shape, orders):
    surface = surface_model(shape, orders, periodic)
    metric = np.asarray(surface.F_MHz).copy()
    for a in range(surface.dimension):
        for b in range(a):
            metric[..., a, b] = metric[..., b, a] = 0
    surface = replace(surface, F_MHz=metric)
    reference = solve_lam_basis(surface, state_count=5)
    pruned = solve_lam_basis(surface, state_count=5, cut_product_count=6)
    assert sum(pruned.diagnostics["cut_product_sector_dimensions"]) < np.prod(shape)
    np.testing.assert_allclose(pruned.energies_MHz, reference.energies_MHz, atol=1.e-8, rtol=0)
    np.testing.assert_allclose(pruned.vectors.conj().T @ pruned.vectors,
                               np.eye(len(pruned.energies_MHz)), atol=1.e-10)


def test_coupled_cut_projection_and_verified_time_reversal():
    surface = surface_model((15, 7), (3, 1), (True, False))
    reference = solve_lam_basis(surface, state_count=9)
    pruned = solve_lam_basis(surface, state_count=9, cut_product_count=8)
    assert all(e >= ref - 1.e-8 for e, ref in zip(
        pruned.energies_MHz, reference.energies_MHz,
    ))
    opts = dict(j_values=range(3), lam_state_count=9, lam_basis=pruned,
                level_count=11, assembly_backend="python")
    explicit = solve_lam_rotation(surface, **opts)
    optimized = solve_lam_rotation(surface, reuse_conjugate_sectors=True, **opts)
    assert any("time-reversed" in name for name in optimized.assembly_backends)
    for j, left in explicit.blocks.items():
        right = optimized.blocks[j]
        np.testing.assert_allclose(
            [s.energy_MHz for s in left.levels], [s.energy_MHz for s in right.levels],
            atol=1.e-7, rtol=0,
        )
    def lines(result):
        return sorted((round(row["Frequency (MHz)"], 6), row["Line strength"])
                      for row in lam_rotation_transitions(surface, result, dipole_au=(1., .2, .1))
                      if row["Line strength"] > 1.e-9)
    assert lines(explicit)
    np.testing.assert_allclose(lines(explicit), lines(optimized), atol=1.e-7, rtol=0)


def test_cut_product_budget_must_cover_requested_states():
    surface = surface_model(periodic=(True, False))
    with pytest.raises(ValueError, match="too few product functions"):
        solve_lam_basis(surface, state_count=7, cut_product_count=2)



def test_time_reversal_falls_back_for_incompatible_sector_contractions():
    surface = surface_model((15, 7), (3, 1), (True, False))
    basis = solve_lam_basis(surface, state_count=9, cut_product_count=8)
    energies = basis.energies_MHz.copy()
    energies[np.asarray(basis.symmetry_sectors) == 2] += 0.05
    basis = replace(basis, energies_MHz=energies)
    opts = dict(j_values=(1,), lam_state_count=9, lam_basis=basis)
    explicit = solve_lam_rotation(surface, **opts)
    guarded = solve_lam_rotation(surface, reuse_conjugate_sectors=True, **opts)
    assert all("time-reversed" not in name for name in guarded.assembly_backends)
    np.testing.assert_array_equal(
        [s.energy_MHz for s in explicit.blocks[1].levels],
        [s.energy_MHz for s in guarded.blocks[1].levels],
    )


def test_keymaker_cut_pruning_protocol_resumes_frozen_checkpoints(tmp_path, monkeypatch):
    from matrix_core.manifest import sha256_file
    from matrix_core.protocol_library import resolve_keymaker_protocol
    from matrix_rovib import lam_pruning_protocol as protocol
    from matrix_rovib.lam_rotation import write_lam_rotation_surface

    contract = resolve_keymaker_protocol("lock-lam-cut-pruning.v1")
    assert contract.action == "run_lam_cut_pruning_protocol"
    surface = surface_model((9, 7), (3, 1), (True, False))
    f = np.asarray(surface.F_MHz).copy()
    f[..., 0, 1] = f[..., 1, 0] = 0.0
    path = write_lam_rotation_surface(tmp_path/"surface.npz", replace(surface, F_MHz=f))
    request = tmp_path/"request.json"
    plan = {
        "schema": protocol.REQUEST_SCHEMA, "surface": path.name,
        "surface_sha256": sha256_file(path), "expected_compute_host": "test-host",
        "max_grid_points": 63, "cut_product_counts": [5, 8], "lam_state_count": 6,
        "j_values": [0], "rotation_tolerance_kHz": .001,
        "observables": [{"name": "gap", "tolerance_kHz": .01, "terms": [
            {"coefficient": 1, "level": {"J": 0, "Ka": 0, "Kc": 0, "lam_symmetry": "E+"}},
            {"coefficient": -1, "level": {"J": 0, "Ka": 0, "Kc": 0, "lam_symmetry": "A"}},
        ]}],
    }
    request.write_text(json.dumps(plan))
    monkeypatch.setattr(protocol.socket, "getfqdn", lambda: "test-host")
    outdir = tmp_path/"run"
    result = protocol.run_lam_cut_pruning_protocol(request, outdir=outdir)
    assert result["passed"] and result["accepted_cut_product_count"] == 5
    def unexpected(*args, **kwargs):
        pytest.fail("a completed numerical stage was restarted")
    monkeypatch.setattr(protocol, "solve_lam_basis", unexpected)
    assert protocol.run_lam_cut_pruning_protocol(request, outdir=outdir) == result
    plan["rotation_tolerance_kHz"] = .002
    request.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="checkpoint"):
        protocol.run_lam_cut_pruning_protocol(request, outdir=outdir)
