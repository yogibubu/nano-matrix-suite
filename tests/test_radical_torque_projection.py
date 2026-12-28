"""Independent finite-rotation checks for Cartesian-to-torsional gradients."""
import importlib.util
from pathlib import Path
import numpy as np
from matrix_switch.rdkit_fallback import rdkit_reference_modules
Chem, AllChem, _descriptors = rdkit_reference_modules()
import pytest
from matrix_chem import Primitive,eval_primitives

spec=importlib.util.spec_from_file_location('radical_torque_benchmark',
    Path(__file__).resolve().parents[1]/'tools/benchmarks/fit_radical_gradient_scans.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_torque_matches_independent_rdkit_rotations():
    mol=Chem.AddHs(Chem.MolFromSmiles('CCCC'))
    assert AllChem.EmbedMolecule(mol,randomSeed=741)==0
    quad=(0,1,2,3);xyz=mol.GetConformer().GetPositions()
    tangent=module.torsion_tangent(mol,quad,xyz)
    gradient=np.random.default_rng(17).normal(size=xyz.shape)
    center=AllChem.GetDihedralRad(mol.GetConformer(),*quad)
    energies=[];phases=[];primitives=[Primitive('dihedral',quad)]
    for step in (-1e-6,1e-6):
        moved=Chem.Mol(mol);AllChem.SetDihedralRad(moved.GetConformer(),*quad,center+step)
        r=moved.GetConformer().GetPositions()
        energies.append(float(np.sum(gradient*r)))
        phases.append(float(eval_primitives(primitives,r)[0]))
    delta=np.arctan2(np.sin(phases[1]-phases[0]),np.cos(phases[1]-phases[0]))
    assert np.sum(gradient*tangent)==pytest.approx((energies[1]-energies[0])/delta,rel=1e-7)


def test_ring_rotation_rejected():
    mol=Chem.AddHs(Chem.MolFromSmiles('C1CCCCC1'))
    assert AllChem.EmbedMolecule(mol,randomSeed=741)==0
    with pytest.raises(ValueError,match='bridge'):
        module.torsion_tangent(mol,(0,1,2,3),mol.GetConformer().GetPositions())
