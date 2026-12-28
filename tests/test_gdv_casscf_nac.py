"""Native response tables retain signs, units and completion requirements."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('casscf_nac',Path(__file__).parents[1]/
    'packages/matrix-gaussian/src/matrix_gaussian/casscf_nac.py')
owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)


def log(tmp_path,tail='Normal termination of Gaussian DV',table=None):
    p=tmp_path/'native.log'
    p.write_text('10/10=103005,28=4/3;\nDerivative Coupling\n'+
        (' 0.0001000000 -0.0002000000 0.0000000000\n -0.0003000000 0.0004000000 -0.0005000000\n'
         if table is None else table)+'Gradient of iOther State\n'+tail+'\n')
    return p


def test_signed_energy_weighted_vector(tmp_path):
    r=owner.read_gdv_casscf_energy_weighted_nac(log(tmp_path),atom_count=2,native_iop10=103005,selected_state=4)
    np.testing.assert_array_equal(r['energy_weighted_cartesian_hartree_per_bohr'],
        [[.0001,-.0002,0],[-.0003,.0004,-.0005]])
    assert r['units']=='hartree/bohr'and r['energy_gap_division_applied']is False


@pytest.mark.parametrize('tail',['','Error termination','CP-MCSCF equations will not be solved\nNormal termination of Gaussian DV'])
def test_unfinished_or_approximate_response_is_rejected(tmp_path,tail):
    with pytest.raises(ValueError):
        owner.read_gdv_casscf_energy_weighted_nac(log(tmp_path,tail),atom_count=2,native_iop10=103005,selected_state=4)


def test_missing_atoms_and_wrong_request_are_rejected(tmp_path):
    p=log(tmp_path,table=' 0.001 0.002 0.003\n')
    with pytest.raises(ValueError):owner.read_gdv_casscf_energy_weighted_nac(p,atom_count=2,native_iop10=103005,selected_state=4)
    with pytest.raises(ValueError):owner.read_gdv_casscf_energy_weighted_nac(p,atom_count=1,native_iop10=103006,selected_state=4)
