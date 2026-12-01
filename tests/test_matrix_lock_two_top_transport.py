"""Independent two-top Hamiltonian and exact discrete body-frame transport."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from matrix_chem import MolecularGeometry, analyze_molecular_symmetry, build_permutation_inversion_symmetry
from matrix_dvr import lam_rotation_surface_from_cartesian_grid
from matrix_rovib import (
    solve_lam_rotation, transport_lam_rotation_surface, lam_rotation_grid_wavefunctions,
    write_lam_rotation_surface, read_lam_rotation_surface,
)
from matrix_rovib.lam_rotation import primitive_momentum_operators
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.pi_symmetry import _body_rotation_matrices, PIGridLAMRotationSymmetry
from matrix_chem import PermutationInversionGridAction


@pytest.fixture(autouse=True)
def bounded_blas():
    with threadpool_limits(limits=1):
        yield


def two_top_fixture(n=9):
    q = np.arange(n)*2*np.pi/n
    axes = np.array([[np.sin(.95),0,np.cos(.95)],[-np.sin(.95),0,np.cos(.95)]])
    centers = 1.43*axes
    frames = np.zeros((n,n,9,3)); frames[:,:,1:3] = centers
    for top,axis in enumerate(axes):
        radial = (-1 if top else 1)*np.array([axis[2],0,-axis[0]])
        normal = np.cross(axis,radial)
        for i,a in enumerate(np.arange(3)*2*np.pi/3):
            for k in range(n):
                angle = a+q[k]
                pos = centers[top]+.36*axis+np.cos(angle)*radial+np.sin(angle)*normal
                if top == 0:
                    frames[k,:,3+i] = pos
                else:
                    frames[:,k,6+i] = pos
    geometry = MolecularGeometry(('O','C','C')+('H',)*6,frames[0,0])
    symmetry = analyze_molecular_symmetry(geometry,distance_tolerance=1e-6,inertia_tolerance=1e-6,max_rotation_order=6)
    edges = {(0,1):'SINGLE',(0,2):'SINGLE',**{(1,i):'SINGLE' for i in range(3,6)},**{(2,i):'SINGLE' for i in range(6,9)}}
    contract = build_permutation_inversion_symmetry(geometry,symmetry,bonds=tuple(edges),edge_labels=edges)
    potential = 200*(2-np.cos(3*q[:,None])-np.cos(3*q[None,:]))+30*(1-np.cos(3*(q[:,None]+q[None,:])))
    return q, frames, potential, contract, edges


def two_top_surface(n=9, align=False):
    q, frames, potential, contract, _ = two_top_fixture(n)
    return lam_rotation_surface_from_cartesian_grid((q,q),potential,contract.nuclear_masses_amu(),frames,
        periodic=(True,True),align=align,permutation_inversion_contract=contract)


def independent_hamiltonian(surface,J):
    """Direct grid flux form Q_mu† F_mu,nu Q_nu + J_a R_ab J_b + V.

    Does not use the production contracted coefficients or coupled assembler.
    """
    size = int(np.prod(surface.grid_shape)); d = surface.dimension; nr = 2*J+1
    rot = angular_momentum_operators(J,'Ir')
    rho = surface.rho.reshape(size,3,d); F = surface.F_MHz.reshape(size,d,d)
    R = surface.R_MHz.reshape(size,3,3)
    Q = [np.kron(p,np.eye(nr))-sum(np.kron(np.diag(rho[:,a,mu]),rot[a]) for a in range(3))
         for mu,p in enumerate(primitive_momentum_operators(surface))]
    H = sum(Q[mu].conj().T @ (np.repeat(F[:,mu,nu],nr)[:,None]*Q[nu]) for mu in range(d) for nu in range(d))
    H += sum(np.kron(np.diag(R[:,a,b]),rot[a]@rot[b]) for a in range(3) for b in range(3))
    V = surface.potential_MHz.copy()
    if surface.geometric_potential_MHz is not None:
        V += surface.geometric_potential_MHz
    return H+np.diag(np.repeat(V.reshape(-1),nr))


def test_two_top_production_against_independent_flux_assembly():
    surface = two_top_surface()
    action = PermutationInversionGridAction.from_dict(surface.metadata['oracle_pi_grid_action'])
    assert action.contract.order == 36
    assert any(op.permutation[1] == 2 for op in action.contract.operations)
    assert np.max(abs(surface.F_MHz[:,:,0,1])) > 1
    assert np.max(abs(surface.rho)) > .01
    result = solve_lam_rotation(surface,j_values=(0,1,2),lam_state_count=81)
    for J in (0,1,2):
        H = independent_hamiltonian(surface,J)
        direct = np.linalg.eigvalsh(H)
        np.testing.assert_allclose(result.blocks[J].energies_MHz,direct,rtol=0,atol=2e-7)
        states = lam_rotation_grid_wavefunctions(surface,result,J).reshape(len(H),-1)
        np.testing.assert_allclose(H@states,states*result.blocks[J].energies_MHz,rtol=0,atol=3e-7)


def test_transport_spectrum_contracted_basis_and_kinetic_covariance(tmp_path):
    surface = two_top_surface()
    q1,q2 = np.meshgrid(*surface.coordinates,indexing='ij')
    rotations = Rotation.from_rotvec(np.stack([.2*np.sin(q1),.3*np.cos(q2),.1*np.sin(q1+q2)],axis=-1).reshape(-1,3)).as_matrix()
    moved = transport_lam_rotation_surface(surface,rotations)
    moved = read_lam_rotation_surface(write_lam_rotation_surface(tmp_path/'transport.npz',moved))
    from jsonschema import Draft202012Validator
    import json
    from pathlib import Path
    schema = json.loads((Path(__file__).parents[1]/'docs/schemas/matrix.lock.body_frame_transport.v1.json').read_text())
    Draft202012Validator(schema).validate(moved.metadata['body_frame_transport'])
    for count in (9,81):
        original = solve_lam_rotation(surface,j_values=(1,),lam_state_count=count)
        result = solve_lam_rotation(moved,j_values=(1,),lam_state_count=count)
        np.testing.assert_allclose(result.blocks[1].energies_MHz,original.blocks[1].energies_MHz,atol=2e-7,rtol=0)
        W = block_diag(*_body_rotation_matrices(rotations,1,'Ir'))
        expanded = lam_rotation_grid_wavefunctions(moved,result,1).reshape(243,-1)
        basis = W@np.kron(result.basis.vectors,np.eye(3))
        np.testing.assert_allclose(expanded,basis@result.blocks[1].vectors,atol=2e-14)
        H = independent_hamiltonian(surface,1)
        transported_H = W@H@W.conj().T
        projected = basis.conj().T@transported_H@basis
        np.testing.assert_allclose(np.linalg.eigvalsh(projected),result.blocks[1].energies_MHz,atol=2e-7,rtol=0)
        action = PIGridLAMRotationSymmetry(PermutationInversionGridAction.from_dict(moved.metadata['oracle_pi_grid_action']))
        full_action = action.contracted_action(np.eye(81),1)
        for i in full_action.generator_indices:
            U = full_action.operations[i]
            assert np.linalg.norm(transported_H@U-U@transported_H)/np.linalg.norm(H) < 1e-12
    back = transport_lam_rotation_surface(moved,rotations.swapaxes(-1,-2))
    np.testing.assert_allclose(back.metadata['body_frame_transport']['rotations'],np.broadcast_to(np.eye(3),(81,3,3)),atol=1e-14)
    with pytest.raises(ValueError,match=r'SO\(3\)'):
        transport_lam_rotation_surface(surface,-rotations)


def test_kabsch_transport_uses_the_same_discretization():
    original, aligned = two_top_surface(), two_top_surface(align=True)
    assert 'body_frame_transport' in aligned.metadata
    np.testing.assert_array_equal(original.F_MHz,aligned.F_MHz)
    direct = solve_lam_rotation(original,j_values=(1,),lam_state_count=9)
    moved = solve_lam_rotation(aligned,j_values=(1,),lam_state_count=9)
    np.testing.assert_allclose(moved.blocks[1].energies_MHz,direct.blocks[1].energies_MHz,rtol=0,atol=2e-7)
    # No unknown transport schema or malformed field is silently ignored.
    bad = replace(original,metadata={'body_frame_transport':{'schema':'unknown'}})
    with pytest.raises(ValueError,match='transport contract'):
        solve_lam_rotation(bad,j_values=(1,))


def test_grid_contraction_and_global_orientation_convergence():
    results = {}
    for n,count in ((9,9),(9,25),(9,81),(15,25),(21,25)):
        result = solve_lam_rotation(two_top_surface(n),j_values=(0,1),lam_state_count=count,level_count=9)
        results[n,count] = result.blocks[1].energies_MHz[:9]
    # Rayleigh-Ritz convergence for nested low-energy LAM subspaces.
    assert np.max(results[9,25]-results[9,9]) < 2e-7
    assert np.max(results[9,81]-results[9,25]) < 2e-7
    assert np.max(abs(results[15,25]-results[21,25])) < 2e-7
    assert np.max(abs(results[9,25]-results[9,81])) < 5e-4
    q,frames,potential,contract,_ = two_top_fixture()
    rotation = Rotation.from_rotvec([.6,-.3,.2]).as_matrix()
    rotated = lam_rotation_surface_from_cartesian_grid((q,q),potential,contract.nuclear_masses_amu(),frames@rotation,
        periodic=(True,True),align=False,permutation_inversion_contract=contract)
    other = solve_lam_rotation(rotated,j_values=(0,1),lam_state_count=25,level_count=9)
    np.testing.assert_allclose(other.blocks[1].energies_MHz[:9],results[9,25],atol=2e-7,rtol=0)
