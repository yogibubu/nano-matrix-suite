"""Spin recoupling, fermionic order and native printed-phase evidence."""
import itertools
import numpy as np
import pytest
from matrix_apoc.genealogical_ci import (singlet_csf_expansion,
    gaussian_guga_singlet_phases,project_ci_onto_singlet_csfs,qualify_printed_guga_phase)
from matrix_gaussian.multiconfigurational import read_printed_guga_ci


def test_complete_singlet_basis_is_orthonormal_and_has_zero_spin():
    from pyscf import fci
    configurations=[]
    for symbols in itertools.product('01ab',repeat=4):
        if sum(2 if x=='1' else 1 if x in 'ab' else 0 for x in symbols)!=4:continue
        try:singlet_csf_expansion(''.join(symbols))
        except ValueError:continue
        configurations.append(''.join(symbols))
    strings=fci.cistring.make_strings(range(4),2);where={int(s):i for i,s in enumerate(strings)}
    basis=[]
    for configuration in configurations:
        ci=np.zeros((len(strings),len(strings)))
        for a,b,c in singlet_csf_expansion(configuration):ci[where[a],where[b]]=c
        assert fci.spin_op.spin_square(ci,4,(2,2))[0]==pytest.approx(0.,abs=1e-12)
        basis.append(ci.ravel())
    assert len(basis)==20
    np.testing.assert_allclose(np.array(basis)@np.array(basis).T,np.eye(20),atol=1e-12)
    np.testing.assert_allclose(project_ci_onto_singlet_csfs(basis[7].reshape(6,6),strings,configurations),np.eye(20)[7],atol=1e-12)


def test_native_phase_uses_every_printed_coefficient_not_only_the_largest():
    configurations=['11','ab'];projected=np.array([.8,.6])
    phase=qualify_printed_guga_phase(projected,configurations,[0,1],[-.8,-.6])
    assert phase['phase']==-1.
    with pytest.raises(ValueError,match='every printed'):
        qualify_printed_guga_phase(projected,configurations,[0,1],[-.8,.6])
    np.testing.assert_equal(gaussian_guga_singlet_phases(['111ab00','1a1b100','1aa1b0b','1ab1a0b']),[1,-1,-1,1])


def test_native_reader_retains_root_energy_and_rounded_coefficient_subset(tmp_path):
    path=tmp_path/'native.log'
    path.write_text('Configuration 1 Symmetry 1 11\nConfiguration 2 Symmetry 1 ab\n'
        'EIGENVALUES AND  EIGENVECTORS OF CI MATRIX\n'
        ' ( 1) EIGENVALUE -1.0000000\n ( 1) 0.8000000 ( 2) 0.6000000\n\n'
        ' ( 2) EIGENVALUE -0.9000000 2.7211 eV\n ( 2) 0.8000000 ( 1)-0.6000000\n\n')
    configurations,roots=read_printed_guga_ci(path)
    assert configurations==('11','ab')
    assert roots[1]['state_id']==2
    assert roots[1]['energy_hartree']==-.9
    np.testing.assert_equal(roots[1]['indices'],[1,0])
