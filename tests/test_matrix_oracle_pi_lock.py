"""General PI algebra, embedding covariance and the production LOCK handoff."""
from dataclasses import replace
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from matrix_chem import (
    MolecularGeometry, analyze_molecular_symmetry, build_permutation_inversion_symmetry,
    complete_permutation_inversion_from_geometry_grid,
    derive_permutation_inversion_grid_action, OraclePermutationInversion,
    PermutationInversionGridAction, preprocess_to_enriched_xyz,
    read_permutation_inversion_symmetry, PermutationInversionOperation,
)
from matrix_dvr import lam_rotation_surface_from_cartesian_grid
from matrix_rovib import solve_lam_rotation, write_lam_rotation_surface, read_lam_rotation_surface
from matrix_rovib.pi_symmetry import (
    molecular_group_from_oracle_pi, PIGridLAMRotationSymmetry, _body_rotation_matrices,
)
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.lock_workflow import LOCKWorkflowRequest, run_lock_workflow


def methyl_fixture(n=15):
    angles = np.arange(3) * 2*np.pi/3
    xyz = np.array([[0,0,0],[0,0,1.43],[.9,0,1.8]] +
                   [[np.cos(a),np.sin(a),-.36] for a in angles])
    geometry = MolecularGeometry(('C','O','H','H','H','H'), xyz)
    symmetry = analyze_molecular_symmetry(geometry, distance_tolerance=1e-6,
                                         inertia_tolerance=1e-6, max_rotation_order=6)
    edges = {(0,1):'SINGLE',(1,2):'SINGLE',(0,3):'SINGLE',(0,4):'SINGLE',(0,5):'SINGLE'}
    contract = build_permutation_inversion_symmetry(geometry, symmetry, bonds=tuple(edges), edge_labels=edges)
    q = np.arange(n) * 2*np.pi/n
    frames = np.tile(xyz, (n,1,1))
    for k, a in enumerate(q):
        frames[k,3:,0] = np.cos(angles+a)
        frames[k,3:,1] = np.sin(angles+a)
    masses = np.array([12.,15.99491462,1.007825037,1.007825037,1.007825037,1.007825037])
    return geometry, symmetry, edges, contract, q, frames, masses


def test_oracle_automatic_extension_and_shared_serialization(tmp_path):
    geometry, _, _, contract, _, _, _ = methyl_fixture()
    assert contract.point_group == 'Cs'
    assert contract.order == 6
    assert [(r.axis, r.order) for r in contract.rotors] == [((1,0),3)]
    assert any(op.inverted for op in contract.operations)
    shared = OraclePermutationInversion.from_dict(json.loads(json.dumps(contract.to_dict())))
    assert shared == contract
    from jsonschema import Draft202012Validator
    schema = json.loads((Path(__file__).parents[1]/'docs/schemas/matrix.oracle.permutation_inversion.v1.json').read_text())
    Draft202012Validator(schema).validate(json.loads(json.dumps(contract.to_dict())))
    source, target = tmp_path/'input.xyz', tmp_path/'oracle.xyzin'
    source.write_text('\n'.join(geometry.xyz_lines())+'\n')
    preprocess_to_enriched_xyz(source,target,source_kind='xyz')
    frozen = read_permutation_inversion_symmetry(target)
    assert frozen.order == 6
    text = target.read_text().replace('1.43000000', '1.44000000')
    # Force an actual geometry change even after principal-axis orientation.
    lines = text.splitlines()
    row = lines[2].split(); row[1] = str(float(row[1]) + .01); lines[2] = ' '.join(row)
    target.write_text('\n'.join(lines)+'\n')
    with pytest.raises(ValueError, match='stale'):
        read_permutation_inversion_symmetry(target)


def test_isotope_breaking_and_finite_group_characters():
    geometry, symmetry, edges, contract, _, _, _ = methyl_fixture()
    labelled = list(contract.nuclear_labels); labelled[3] = 'H:2'
    isotope = build_permutation_inversion_symmetry(geometry,symmetry,bonds=tuple(edges),edge_labels=edges,nuclear_labels=labelled)
    assert isotope.order == 2
    assert not isotope.rotors
    group = molecular_group_from_oracle_pi(contract)
    assert sorted(irrep.dimension for irrep in group.irreps) == [1,1,2]
    # C3 has genuinely complex irreps. Use the pure-permutation subgroup.
    proper = replace(symmetry,operations=tuple(op for op in symmetry.operations if op.label=='E'))
    cyclic = build_permutation_inversion_symmetry(geometry,proper,bonds=tuple(edges),edge_labels=edges)
    characters = np.array([row.characters for row in molecular_group_from_oracle_pi(cyclic).irreps])
    assert cyclic.order == 3
    assert np.max(abs(characters.imag)) > .8
    np.testing.assert_allclose(characters.conj() @ characters.T / 3, np.eye(3), atol=1e-12)


def test_two_top_closure_is_derived_not_a_named_group():
    angles = np.arange(3)*2*np.pi/3
    xyz = np.array([[0,0,-.76],[0,0,.76]] +
                   [[np.cos(a),np.sin(a),-1.12] for a in angles] +
                   [[np.cos(a+np.pi/3),np.sin(a+np.pi/3),1.12] for a in angles])
    geometry = MolecularGeometry(('C','C')+('H',)*6,xyz)
    symmetry = analyze_molecular_symmetry(geometry,distance_tolerance=1e-6,inertia_tolerance=1e-6,max_rotation_order=6)
    edges = {(0,1):'SINGLE', **{(0,i):'SINGLE' for i in range(2,5)}, **{(1,i):'SINGLE' for i in range(5,8)}}
    contract = build_permutation_inversion_symmetry(geometry,symmetry,bonds=tuple(edges),edge_labels=edges)
    assert contract.order == 36
    assert sorted(row.dimension for row in molecular_group_from_oracle_pi(contract).irreps) == [1,1,1,1,2,2,2,2,4]
    compact = build_permutation_inversion_symmetry(geometry,symmetry,bonds=tuple(edges),edge_labels=edges,max_operations=10)
    assert compact.order is None and not compact.operations
    assert compact.expand(max_operations=36)[0] == contract.operations


def test_complete_geometry_grid_recovers_nonabelian_group_without_name():
    # These two operations generate a group isomorphic to C6v.  They are used
    # only to construct an exact anonymous geometry orbit; the inference sees
    # neither generators nor a group label.
    a = PermutationInversionOperation((0, 1, 3, 4, 2, 6, 5))
    b = PermutationInversionOperation((0, 1, 2, 4, 3, 6, 5), True)
    from matrix_chem.permutation_inversion import _closure

    expected, _ = _closure(7, (a, b), 12)
    assert len(expected) == 12
    seed_xyz = np.array(
        [
            [-0.41, 0.17, -0.23],
            [0.28, -0.36, 1.31],
            [0.94, 0.13, -0.71],
            [-0.17, 1.08, -0.44],
            [-0.83, -0.62, -0.19],
            [0.79, 0.43, 1.79],
            [-0.31, -0.91, 1.67],
        ]
    )
    frames = np.asarray([operation.apply(seed_xyz) for operation in expected])
    atoms = ("C", "N", "H", "H", "H", "H", "H")
    labels = ("C:12", "N:14") + ("H:1",) * 5
    bonds = (
        (0, 1, "SINGLE"),
        (0, 2, "SINGLE"),
        (0, 3, "SINGLE"),
        (0, 4, "SINGLE"),
        (1, 5, "SINGLE"),
        (1, 6, "SINGLE"),
    )
    identity = PermutationInversionOperation(tuple(range(7)))
    anonymous = OraclePermutationInversion(
        atoms=atoms,
        nuclear_labels=labels,
        geometry_sha256="0" * 64,
        point_group="UNDECLARED",
        generators=(),
        generator_sources=(),
        operations=(identity,),
        words=((),),
        rotors=(),
        rotor_diagnostics=(),
        tolerance_angstrom=1.0e-8,
        labelled_bonds=bonds,
    )
    masses = np.array([12.0, 14.003074004, *([1.007825032] * 5)])
    inferred, action = complete_permutation_inversion_from_geometry_grid(
        anonymous, frames, masses, tolerance_angstrom=1.0e-8
    )
    assert inferred.order == 12
    from jsonschema import Draft202012Validator

    schema = json.loads(
        (Path(__file__).parents[1] / "docs/schemas/matrix.oracle.permutation_inversion.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(json.loads(json.dumps(inferred.to_dict())))
    table = np.asarray(inferred.multiplication_table())
    assert not np.array_equal(table, table.T)
    group = molecular_group_from_oracle_pi(inferred)
    assert sorted(irrep.dimension for irrep in group.irreps) == [1, 1, 1, 1, 2, 2]
    assert sorted(len(spin_set.permutations[0]) for spin_set in group.nuclear_spin_sets) == [1, 1, 2, 3]
    spin_decomposition = group.nuclear_spin_decomposition()
    assert sum(group.irrep(label).dimension * count for label, count in spin_decomposition.items()) == 96
    assert action.targets.shape == (12, 12)
    assert action.maximum_rmsd_angstrom < 1.0e-12
    state_action = PIGridLAMRotationSymmetry(action).contracted_action(np.eye(12), 0)
    blocks = state_action.diagonalize(np.eye(12))
    assert {block.irrep for block in blocks} == set(group.labels)
    assert sum(block.hamiltonian.shape[0] for block in blocks) == 12


@pytest.mark.parametrize('representation',['Ir','IIr','IIIr','Il','IIl','IIIl'])
def test_body_rotations_and_rigid_tensor_covariance(representation):
    c1,c2 = Rotation.from_rotvec([[.3,-.4,.7],[-.6,.1,.2]]).as_matrix()
    tensor = np.diag([100.,70.,40.])
    for J in (0,1,3):
        u1,u2,product = _body_rotation_matrices(np.array([c1,c2,c1@c2]),J,representation)
        np.testing.assert_allclose(product,u2@u1,atol=2e-14)
        axes = angular_momentum_operators(J,representation)
        def h(t):
            return sum(t[a,b]*(axes[a]@axes[b]+axes[b]@axes[a])/2 for a in range(3) for b in range(3))
        np.testing.assert_allclose(u1@h(tensor)@u1.conj().T,h(c1.T@tensor@c1),atol=2e-11)


def test_geometry_dependent_rotations_and_contraction():
    _, _, _, contract, q, frames, masses = methyl_fixture()
    gauge = Rotation.from_rotvec(np.column_stack([.15*np.sin(q),.2*np.cos(q),.12*np.sin(2*q)])).as_matrix()
    original = derive_permutation_inversion_grid_action(contract,frames,masses)
    transformed = derive_permutation_inversion_grid_action(contract,frames@gauge,masses)
    assert np.ptp(transformed.compensating_rotations[1:],axis=1).max() > .01
    parsed = PermutationInversionGridAction.from_dict(json.loads(json.dumps(transformed.to_dict())))
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource
    schemas = Path(__file__).parents[1]/'docs/schemas'
    contract_schema = json.loads((schemas/'matrix.oracle.permutation_inversion.v1.json').read_text())
    grid_schema = json.loads((schemas/'matrix.oracle.pi_geometry_grid.v1.json').read_text())
    registry = Registry().with_resource(contract_schema['$id'],Resource.from_contents(contract_schema))
    Draft202012Validator(grid_schema,registry=registry).validate(json.loads(json.dumps(transformed.to_dict())))
    for J in (0,1,2):
        old = PIGridLAMRotationSymmetry(original).contracted_action(np.eye(len(q)),J)
        new = PIGridLAMRotationSymmetry(parsed).contracted_action(np.eye(len(q)),J)
        basis = block_diag(*_body_rotation_matrices(gauge,J,'Ir'))
        for a,b in zip(old.operations,new.operations,strict=True):
            np.testing.assert_allclose(b,basis@a@basis.conj().T,atol=2e-13)
    # A random one-dimensional retained subspace is not invariant.
    vector = np.random.default_rng(9).normal(size=(len(q),1)); vector /= np.linalg.norm(vector)
    with pytest.raises(ValueError,match='not closed'):
        PIGridLAMRotationSymmetry(original).contracted_action(vector,1)
    with pytest.raises(ValueError,match='matches'):
        derive_permutation_inversion_grid_action(contract,frames[:-1],masses)
    with pytest.raises(ValueError,match='matches'):
        derive_permutation_inversion_grid_action(contract,np.concatenate([frames,frames[:1]]),masses)


def test_production_spectrum_artifact_and_workflow(tmp_path):
    _, _, _, contract, q, frames, masses = methyl_fixture()
    arguments = ((q,),100*(1-np.cos(3*q)),masses,frames)
    baseline = lam_rotation_surface_from_cartesian_grid(*arguments,periodic=(True,),align=False,include_geometric_potential=False)
    surface = lam_rotation_surface_from_cartesian_grid(*arguments,periodic=(True,),align=False,include_geometric_potential=False,permutation_inversion_contract=contract)
    path = write_lam_rotation_surface(tmp_path/'surface.npz',surface)
    restored = read_lam_rotation_surface(path)
    direct = solve_lam_rotation(baseline,j_values=(0,1,2),lam_state_count=len(q))
    blocked = solve_lam_rotation(restored,j_values=(0,1,2),lam_state_count=len(q),workers=2)
    for J in (0,1,2):
        error = np.max(abs(blocked.blocks[J].energies_MHz-direct.blocks[J].energies_MHz))
        assert error / np.max(abs(direct.blocks[J].energies_MHz)) < 100*np.finfo(float).eps
        assert all(level.rovibrational_irrep for level in blocked.blocks[J].levels)
    workflow = run_lock_workflow(LOCKWorkflowRequest(path,tmp_path/'output',j_max=2,lam_states=len(q),levels_per_j=None))
    assert workflow.levels.is_file()
    payload = json.loads(workflow.levels.read_text())
    assert all(row['rovibrational_irrep'] for rows in payload['blocks'].values() for row in rows)
    contracted = solve_lam_rotation(restored,j_values=(0,1),lam_state_count=5)
    assert contracted.basis.vectors.shape[1] == 5
    bad = replace(restored,potential_MHz=restored.potential_MHz+30*np.sin(q))
    with pytest.raises(ValueError,match='not invariant'):
        solve_lam_rotation(bad,j_values=(1,),lam_state_count=len(q))


def test_automatic_smith_handoff_sorted_grid(tmp_path):
    from matrix_rovib import build_lock_surface_from_esalc_scan
    geometry, _, _, _, q, frames, _ = methyl_fixture()
    source,target = tmp_path/'input.xyz',tmp_path/'oracle.xyzin'
    source.write_text('\n'.join(geometry.xyz_lines())+'\n')
    preprocess_to_enriched_xyz(source,target,source_kind='xyz')
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin
    write_oracle_sonic_contract_from_xyzin(target)
    from matrix_chem import write_validation_section
    write_validation_section(target)
    permutation = np.random.default_rng(47).permutation(len(q))
    xyz = tmp_path/'scan.xyz'; csv_path = tmp_path/'surface.csv'
    xyz.write_text(''.join('6\nprecision scan\n' + ''.join(
        f'{atom} {x:.16g} {y:.16g} {z:.16g}\n' for atom,(x,y,z) in zip(geometry.atoms,frames[i],strict=True)
    ) for i in permutation))
    with csv_path.open('w') as handle:
        writer = csv.writer(handle); writer.writerow(['energy_hartree'])
        writer.writerows([float(1e-4*(1-np.cos(3*q[i])))] for i in permutation)
    surface = build_lock_surface_from_esalc_scan(csv_path,xyz,oracle_geometry_xyz=target,include_geometric_potential=False)
    assert 'oracle_pi_grid_action' in surface.metadata
    solved = solve_lam_rotation(surface,j_values=(0,1),lam_state_count=len(q))
    assert 'symmetry-blocked' in solved.diagonalizer_backends
