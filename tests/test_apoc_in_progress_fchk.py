"""An incomplete native method label must not discard current CAS orbitals."""
from pathlib import Path
import numpy as np
from matrix_apoc.state import electronic_state_from_gaussian_fchk


def test_missing_method_metadata_preserves_every_numeric_orbital_field(tmp_path):
    source=Path(__file__).parent/'fixtures/gf/h2o.fchk'
    text=source.read_text();lines=text.splitlines(keepends=True)
    original=electronic_state_from_gaussian_fchk(source)
    candidate=tmp_path/'current.fchk'
    frozen=lines[0]+'SP\n'+''.join(lines[2:]);candidate.write_text(frozen)
    current=electronic_state_from_gaussian_fchk(candidate)
    np.testing.assert_array_equal(current.mo_coefficients,original.mo_coefficients)
    assert candidate.read_text()==frozen
