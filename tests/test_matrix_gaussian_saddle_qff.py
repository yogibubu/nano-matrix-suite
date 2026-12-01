"""Real saddle adapter: physical units, arbitrary H/A ordering and strict gates."""
from itertools import permutations

import numpy as np
import pytest

from matrix_gaussian.fchk import BOHR_TO_ANGSTROM
from matrix_gaussian.saddle_qff import read_gaussian_saddle_qff
from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import TransitionStateField


def fixture(path):
    wa = [-600., 900., 400.]
    scales = HESSIAN_EIGENVALUE_TO_CM / np.sqrt(CM_PER_HARTREE*np.abs(wa))
    rows = ['Input/Output information', '(H) | 1 | 2 | 3 |', '(A) | 3 | 1 | 2 |',
            'QUADRATIC FORCE CONSTANTS IN NORMAL MODES']
    rows += [f'{i} {i} {w} 1.0 1.0' for i,w in enumerate(wa,1)]
    values = {3:[((1,1,1), -12.),((2,1,1),8.),((3,2,1),-7.)],
              4:[((2,2,1,1),-9.),((2,1,1,1),-4.),((1,1,1,1),3.)]}
    for degree, heading in ((3,'CUBIC'),(4,'QUARTIC')):
        rows.append(heading+' FORCE CONSTANTS IN NORMAL MODES')
        for ids, value in values[degree]:
            K = value/(CM_PER_HARTREE*np.prod(scales[np.array(ids)-1]))
            k = K * 4.3597447222071 / BOHR_TO_ANGSTROM**degree
            flag = ' Im.Val.' if ids.count(1)%2 else ''
            rows.append(' '.join(map(str,ids))+f' {abs(value):.10E} {k:.10E} {K:.10E}'+flag)
        rows.append(f'Num. of {degree}rd derivatives larger than 0.371D-04: 3 over 15')
    rows.append('Normal termination of Gaussian DV')
    path.write_text('\n'.join(rows)+'\n')
    return values


def read(path):
    return read_gaussian_saddle_qff(path,omitted_terms='printed_threshold_model',quartic_coverage='semidiagonal_model')


def test_real_derivatives_and_explicit_harmonic_mapping(tmp_path):
    path=tmp_path/'saddle.log'; values=fixture(path); field=read(path)
    np.testing.assert_array_equal(field.signed_frequencies_cm,[400.,-600.,900.])
    a_to_h={1:1,2:2,3:0}
    for degree, array in ((3,field.cubic_cm),(4,field.quartic_cm)):
        for ids,value in values[degree]:
            for key in set(permutations(a_to_h[i] for i in ids)):
                assert array[key] == value
    native=TransitionStateField.from_gaussian_anharmonic(path,omitted_terms='printed_threshold_model',quartic_coverage='semidiagonal_model')
    assert native.reaction_mode==1
    assert native.basis_id==field.diagnostics['source_sha256']
    np.testing.assert_array_equal(native.cubic_cm,field.cubic_cm)


@pytest.mark.parametrize('old,new,message',[
    ('(A) | 3 | 1 | 2 |','(A) | 3 | 1 | 1 |','equivalence'),
    (' Im.Val.','','parity'),
    ('Normal termination of Gaussian DV','Error termination','terminated'),
    ('1.2000000000E+01','2.4000000000E+01','modulus'),
])
def test_rejects_invalid_input(tmp_path,old,new,message):
    path=tmp_path/'saddle.log';fixture(path);path.write_text(path.read_text().replace(old,new))
    with pytest.raises(ValueError,match=message):read(path)


def test_declared_model_required(tmp_path):
    path=tmp_path/'saddle.log';fixture(path)
    with pytest.raises(ValueError,match='omission'):
        read_gaussian_saddle_qff(path,omitted_terms='exact_zeros',quartic_coverage='semidiagonal_model')
    with pytest.raises(ValueError,match='semidiagonal'):
        read_gaussian_saddle_qff(path,omitted_terms='printed_threshold_model',quartic_coverage='complete')
