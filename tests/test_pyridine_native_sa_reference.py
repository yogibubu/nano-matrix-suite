"""Independent determinant-symmetry checks for the native CAS reference."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('pyridine_native_sa',
    Path(__file__).parents[1]/'examples/pyridine_vibronic/native_sa_reference.py')
owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)


def test_closed_shell_and_spin_adapted_excitations():
    # One electron of each spin in A1/B1/B2 orbitals. Symmetric open-shell
    # singlets have the product irrep independently of their CI phase.
    strings=np.array([1,2,4]);labels=['A1','B1','B2']
    ground=np.zeros((3,3));ground[0,0]=1
    assert owner.ci_symmetry_probabilities(ground,strings,labels)['A1']==1
    for i,j,expected in [(0,1,'B1'),(0,2,'B2'),(1,2,'A2')]:
        ci=np.zeros((3,3));ci[i,j]=ci[j,i]=1/np.sqrt(2)
        result=owner.ci_symmetry_probabilities(ci,strings,labels)
        assert result[expected]==pytest.approx(1)
        assert owner.ci_symmetry_probabilities(-ci,strings,labels)==result


def test_symmetry_mixing_is_not_hidden_by_root_assignment():
    ci=np.zeros((2,2));ci[0,0]=np.sqrt(.6)
    ci[0,1]=ci[1,0]=np.sqrt(.2)
    p=owner.ci_symmetry_probabilities(ci,np.array([1,2]),['A1','B1'])
    assert p['A1']==pytest.approx(.6)
    assert p['B1']==pytest.approx(.4)


def test_native_orbital_count_is_required():
    text='Orbital symmetries:\n Occupied (A1) (B1)\n Virtual (A2)\nThe electronic state is 1-A1.'
    assert owner.native_orbital_irreps(text,3)==['A1','B1','A2']
    with pytest.raises(ValueError):owner.native_orbital_irreps(text,4)
