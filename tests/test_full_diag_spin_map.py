"""FullDiag export uses CSF labels and exact spin coupling, never log weights."""
from pathlib import Path
import numpy as np
import pytest
from matrix_apoc.genealogical_ci import write_gaussian_full_diag_spin_map


def test_native_minimal_spin_map_is_complete_orthonormal_and_immutable(tmp_path):
    log=tmp_path/'source.log'
    configurations=['110','1ab','101','a1b','ab1','011']
    log.write_text('\n'.join(f'Configuration {i} Symmetry 1 {c}' for i,c in enumerate(configurations,1)))
    output=tmp_path/'matrix_mc_guga_map.dat'
    audit=write_gaussian_full_diag_spin_map(log,output,electrons=4,orbitals=3)
    assert audit['configurations']==6 and not audit['printed_coefficients_used']
    lines=output.read_text().splitlines();assert list(map(int,lines[0].split()))==[3,2,6,9]
    strings=[3,5,6];position={value:i for i,value in enumerate(strings)}
    transform=np.zeros((9,6))
    for line in lines[1:]:
        c,a,b,w=line.split();transform[3*position[int(a)]+position[int(b)],int(c)-1]+=float(w)
    np.testing.assert_allclose(transform.T@transform,np.eye(6),atol=5e-16,rtol=0)
    output.write_text('different map')
    with pytest.raises(ValueError,match='never replace'):
        write_gaussian_full_diag_spin_map(log,output,electrons=4,orbitals=3)


def test_native_spin_map_rejects_mismatched_cas_and_ambiguous_sources(tmp_path):
    log=tmp_path/'source.log';log.write_text('Configuration 1 Symmetry 1 110\n')
    with pytest.raises(ValueError,match='declared singlet'):
        write_gaussian_full_diag_spin_map(log,tmp_path/'map',electrons=2,orbitals=3)
    log.write_text('Configuration 1 Symmetry 1 110\nConfiguration 1 Symmetry 1 101\n')
    with pytest.raises(ValueError,match='ambiguous'):
        write_gaussian_full_diag_spin_map(log,tmp_path/'map',electrons=4,orbitals=3)
