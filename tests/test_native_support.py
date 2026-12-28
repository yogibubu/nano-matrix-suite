import pytest
from matrix_architect.native_support import summarize_native_support


def term(indices, value=1.):
    return dict(indices=indices, coefficient_cm=value)


def test_support_counts_primitives_not_polynomial_degree():
    result = summarize_native_support([term([4,4,4,4]), term([4,4,5,6]),
                                      term([4,5,6,7])])
    assert result['sectors']['1']['products'] == 1
    assert result['sectors']['3']['products'] == 1
    assert result['sectors']['4']['products'] == 1
    assert not result['explicit_support_within_zaff3']
    assert not result['physical_field_qualification_inferred']


def test_counts_products_separately_from_primitive_groups_and_zeros():
    result = summarize_native_support([term([0,1,2]), term([0,0,1,2]),
                                      term([0,1,2,3],0.)])
    assert result['sectors']['3']['nonzero_products'] == 2
    assert result['sectors']['3']['nonzero_primitive_groups'] == 1
    assert result['sectors']['4']['products'] == 1
    assert result['explicit_support_within_zaff3']


def test_relabelling_and_reordering_do_not_change_classification():
    a = summarize_native_support([term([0,0,1,2]), term([1,2,3,4])])
    b = summarize_native_support([term([9,7,5,5]), term([6,4,7,9])])
    assert a == b


@pytest.mark.parametrize('records', [
    [term([0,1,2]), term([2,0,1])], [term([-1,0])],
    [term([True,0])], [term([0,1],float('nan'))], [term([0])],
])
def test_invalid_or_duplicate_records_are_rejected(records):
    with pytest.raises(ValueError):
        summarize_native_support(records)
