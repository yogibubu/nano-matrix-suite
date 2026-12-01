"""Checks for reusing an identical contracted product under finite controls."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct

path=Path(__file__).resolve().parents[1]/'benchmarks/sati_4pyrone_composite/control_joint_native_block.py'
spec=importlib.util.spec_from_file_location('joint_controls_fixture',path)
fixture=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)
representation_path=path.with_name('control_joint_native_representation.py')
representation_spec=importlib.util.spec_from_file_location('joint_representation_fixture',representation_path)
representation=importlib.util.module_from_spec(representation_spec)
representation_spec.loader.exec_module(representation)
accuracy_spec=importlib.util.spec_from_file_location('joint_accuracy_fixture',path.with_name('control_joint_native_accuracy.py'))
accuracy=importlib.util.module_from_spec(accuracy_spec)
accuracy_spec.loader.exec_module(accuracy)


def test_accuracy_controls_separate_quadrature_raw_basis_and_energy():
    assert accuracy.accuracy_specification('energy')==(6,8,36000.)
    assert accuracy.accuracy_specification('quadrature')==(6,10,35000.)
    assert accuracy.accuracy_specification('basis')==(8,10,35000.)
    with pytest.raises(ValueError):accuracy.accuracy_specification('combined')


def test_retained_level_controls_are_ordered_and_bounded_by_raw_basis():
    assert representation.retained_level_specifications([24,26,28])==(24,26,28)
    assert representation.retained_level_specifications([18,21,24])==(18,21,24)
    for invalid in ([24,24,28],[26,24,28],[24,26,29],[7,26,28],[24,28]):
        with pytest.raises(ValueError):representation.retained_level_specifications(invalid)


def test_nested_product_rows_preserve_full_embedding():
    rng=np.random.default_rng(1031)
    vectors=np.linalg.qr(rng.normal(size=(5,5))+1j*rng.normal(size=(5,5)))[0]
    energies=np.arange(5)*100.+50.
    parent=ContractedModeProduct(energies,vectors,np.array([25.,175.,300.]),650.)
    child=ContractedModeProduct(energies,vectors,np.array([25.,175.]),400.)
    rows=fixture.nested_rows(parent,child)
    expected=np.zeros((parent.full_size,child.size),complex)
    expected[:child.full_size]=child.lift(np.eye(child.size))
    np.testing.assert_allclose(parent.lift(np.eye(parent.size))[:,rows],expected,atol=1e-15)
    np.testing.assert_array_equal(rows,[0,1,2,3,5,6])


def test_product_mapping_rejects_different_states_and_nonnesting():
    energies=np.arange(5)*100.+50.;vectors=np.eye(5)
    parent=ContractedModeProduct(energies,vectors,np.array([25.,175.]),400.)
    larger=ContractedModeProduct(energies,vectors,np.array([25.,175.]),650.)
    with pytest.raises(ValueError):fixture.nested_rows(parent,larger)
    changed=ContractedModeProduct(energies,vectors,np.array([26.,175.]),400.)
    with pytest.raises(ValueError):fixture.nested_rows(parent,changed)
    changed=ContractedModeProduct(energies,-vectors,np.array([25.,175.]),400.)
    with pytest.raises(ValueError):fixture.nested_rows(parent,changed)


def test_common_ho_embedding_preserves_complex_state_and_packet_phase():
    rng=np.random.default_rng(190)
    source=np.array([[0,0],[1,0],[0,1]])
    target=np.array([[1,1],[0,1],[2,0],[0,0],[1,0],[0,2]])
    vectors=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))[0]
    actual=representation.embed_block_vectors(source,vectors,target)
    np.testing.assert_allclose(actual.conj().T@actual,np.eye(3),atol=8e-16)
    raw=rng.normal(size=(6,4))+1j*rng.normal(size=(6,4))
    np.testing.assert_allclose(actual.conj().T@raw,vectors.conj().T@raw[[3,4,1]],atol=8e-16)
    with pytest.raises(ValueError):representation.embed_block_vectors(source,vectors,target[:3])
