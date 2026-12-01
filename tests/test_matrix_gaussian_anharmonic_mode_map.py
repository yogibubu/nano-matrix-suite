import pytest

from matrix_gaussian.anharmonic_cubic import _harmonic_to_anharmonic_order


@pytest.mark.parametrize("size", [3, 12, 27, 108])
def test_equivalence_table_accumulates_all_print_blocks(size):
    permutation = list(range(size, 0, -1))
    lines = ["Input/Output information"]
    for start in range(0, size, 9):
        lines += ["(H) |" + "|".join(map(str, range(start + 1, min(start + 9, size) + 1))) + "|",
                  "(A) |" + "|".join(map(str, permutation[start:start + 9])) + "|", ""]
    assert _harmonic_to_anharmonic_order(lines, size) == tuple(permutation)


@pytest.mark.parametrize("rows", [
    ["(H) |1|2|", "(A) |3|2|"],
    ["(H) |1|2|3|", "(A) |3|2|2|"],
    ["(H) |1|2|3|", "(A) |3|2|4|"],
    ["(H) |1|2|3|", "(A) |3|2|"],
    ["(H) |1|2|3|", "missing A row"],
    [],
])
def test_present_but_invalid_table_never_falls_back_to_identity(rows):
    with pytest.raises(ValueError, match="mode table|equivalence table"):
        _harmonic_to_anharmonic_order(["Input/Output information", *rows], 3)


def test_absent_equivalence_table_retains_legacy_order():
    assert _harmonic_to_anharmonic_order([], 3) == (1, 2, 3)


def test_public_cubic_and_quartic_readers_use_same_multiblock_order(tmp_path):
    from matrix_gaussian.anharmonic_cubic import read_gaussian_anharmonic_normal_cubic
    from matrix_gaussian.normal_qff import read_gaussian_reduced_normal_qff
    permutation = [9, 7, 12, 4, 11, 3, 6, 2, 5, 1, 10, 8]
    lines = ['Input/Output information']
    for start in (0, 9):
        lines += ['(H) |' + '|'.join(map(str, range(start + 1, min(start + 9, 12) + 1))) + '|',
                  '(A) |' + '|'.join(map(str, permutation[start:start + 9])) + '|']
    lines += ['QUADRATIC FORCE CONSTANTS IN NORMAL MODES']
    inverse = {a: h for h, a in enumerate(permutation, 1)}
    lines += [f'{a} {a} {inverse[a] * 100.} 0.0 0.0' for a in range(1, 13)]
    lines += ['CUBIC FORCE CONSTANTS IN NORMAL MODES',
              '9 7 12 1.25 2.5 3.75', 'Num. of 3rd derivatives',
              'QUARTIC FORCE CONSTANTS IN NORMAL MODES',
              '9 7 12 4 4.5 5.0 6.0', 'Num. of 4th derivatives']
    path = tmp_path / 'multiblock.log'
    path.write_text('\n'.join(lines))
    cubic = read_gaussian_anharmonic_normal_cubic(path)
    reduced = read_gaussian_reduced_normal_qff(path)
    assert tuple(cubic.harmonic_frequencies_cm1) == tuple(range(100, 1201, 100))
    assert reduced.harmonic_frequencies_cm == tuple(range(100, 1201, 100))
    assert cubic.cubic_qmw_hartree_amu32_bohr3[0, 1, 2] == 3.75
    assert reduced.cubic_cm[(0, 1, 2)] == 1.25
    assert reduced.quartic_cm[(0, 1, 2, 3)] == 4.5
