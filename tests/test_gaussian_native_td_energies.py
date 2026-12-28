"""Native state energies must not inherit rounded log gaps or excited zeros."""
import numpy as np
import pytest
from matrix_gaussian.td_tracking import read_native_td_excitation_energies,read_td_ao_fingerprints,REPRESENTATION


def test_native_table_uses_the_scf_zero_and_preserves_tracking_identities(tmp_path):
    native=tmp_path/'states.fchk'
    states=np.zeros((3,16));states[:,0]=[-99.80000123,-99.79988765,-99.75000123]
    native.write_text('SCF Energy R -100.000000000000\nTotal Energy R -99.80000123\n'
        'ETran scalars I N= 5\n3 16 1 10 1\nETran state values R N= 48\n'+
        '\n'.join(' '.join(f'{x:.12e}' for x in row) for row in states)+'\n')
    np.testing.assert_allclose(read_native_td_excitation_energies(native,[3,1,2]),
        [.24999877,.19999877,.20011235],atol=2e-14,rtol=0)
    packet=tmp_path/'fingerprints.npz'
    np.savez(packet,state_ids=[1,2,3],vectors=np.eye(3),representation=[REPRESENTATION],
        state_source_file=[str(native)],excitation_energies_hartree=[.2,.2,.25])
    old=read_td_ao_fingerprints(packet,ground_energy_hartree=-100.)
    new=read_td_ao_fingerprints(packet,ground_energy_hartree=-100.,native_checkpoint_energies=True)
    assert old[0].energy_hartree==old[1].energy_hartree
    assert new[0].energy_hartree!=new[1].energy_hartree
    for i,record in enumerate(new):
        assert record.energy_hartree==pytest.approx(states[i,0],abs=1e-12)
        np.testing.assert_array_equal(record.vector,old[i].vector)
    with pytest.raises(ValueError,match='identities'):
        read_native_td_excitation_energies(native,[4])
