import numpy as np
import pytest

from matrix_orca import read_orca_soc_transition_properties


def block(values, states, correction=2, gauge='Length'):
    text = ('$RPA_Absorption_Spectrum\n &GeometryIndex 1\n'
        f' &RelCorrection [&Type "Integer"] {correction}\n'
        f' &Representation [&Type "String"] "{gauge}"\n')
    for name, array in [('ExcitationEnergies', values), ('States', states)]:
        rows, columns = array.shape
        text += f' &{name} [&Type "ArrayOfDoubles", &Dim ({rows},{columns})]\n'
        for first in range(0, columns, 8):
            ids = list(range(first, min(first+8, columns)))
            text += ' '.join(map(str, ids))+'\n\n'
            for row in range(rows):
                text += str(row)+' '+' '.join(f'{array[row,i]:.16e}' for i in ids)+'\n'
    return text+'$End\n'


def test_complex_soc_properties_keep_weak_dipoles_and_state_ids(tmp_path):
    dipoles = np.array([[1e-6+2e-6j, 0, 3e-6j], [0, 1e-9, 0]])
    values = np.zeros((2, 11)); values[:, 1] = [21000, 21002]
    values[:, 4] = np.sum(abs(dipoles)**2, axis=1)
    values[1, 4] = 0  # ORCA's printed scalar can round a tiny norm to zero.
    values[:, 5:8] = dipoles.real; values[:, 8:11] = dipoles.imag
    states = np.array([[0, -1, 1, -1], [0, -1, 3, -1]])
    p = tmp_path/'soc.property.txt'
    p.write_text(block(values, states, correction=1)+block(values, states, gauge='Velocity')+block(values, states))
    result = read_orca_soc_transition_properties(p)
    assert result['dipoles_au'] == pytest.approx(dipoles)
    assert result['strengths_au2'] == pytest.approx([1.4e-11, 1e-18], abs=1e-25)
    assert result['final_state_ids'].tolist() == [1, 3]
    assert not result['diagnostics']['populations_assumed']
    p.write_text(block(values, states)*2)
    with pytest.raises(ValueError, match='one identified'):
        read_orca_soc_transition_properties(p)


def test_soc_property_import_rejects_inconsistent_strengths(tmp_path):
    values = np.zeros((1, 11)); values[0, 1] = 22000; values[0, 4] = 1.
    p = tmp_path/'invalid.property.txt'; p.write_text(block(values, np.array([[0, -1, 1, -1]])))
    with pytest.raises(ValueError, match='disagree'):
        read_orca_soc_transition_properties(p)
