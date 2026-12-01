import numpy as np
import pytest
from matrix_architect.capture_refit import crisci_reference_radii
from matrix_kinetics import reference_corrected_vrc_energies


def test_published_carbon_hydrogen_reference_interval_and_nodes():
    # Table 4 and normalized-distance recipe of DOI 10.1021/acs.jctc.4c01076.
    np.testing.assert_allclose(crisci_reference_radii([.73, .31], [1.70, 1.10]),
        [1.768, 2.5344, 3.3008, 4.0672, 5.6], atol=1.e-12)


def test_missing_or_inconsistent_oracle_radius_record_is_rejected():
    with pytest.raises(ValueError, match='positive finite'):
        crisci_reference_radii([.73, np.nan], [1.7, 1.1])
    with pytest.raises(ValueError, match='positive width'):
        crisci_reference_radii([2., 2.], [.5, .5])


def test_high_reference_is_preserved_without_counting_relaxation_twice():
    ll = np.array([-.01, -.002, 0.])
    hl = np.array([-.012, -.003, 0.])
    relaxation = np.array([-.002, -.0001, 0.])
    result = reference_corrected_vrc_energies(ll, ll, hl,
        common_energy_origin='separated-fragments', relaxation_hartree=relaxation,
        reference_relaxation_hartree=relaxation)
    np.testing.assert_allclose(result, hl, atol=1.e-18)
    assert result[-1] == 0.


def test_off_reference_anisotropy_and_relaxation_are_retained():
    ll = np.array([[-.01, -.008], [-.002, -.001]])
    ref = ll[:, :1]
    hl = np.array([[-.012], [-.003]])
    dz = np.array([[-.002, -.0015], [-.0001, -.0003]])
    out = reference_corrected_vrc_energies(ll, ref, hl,
        common_energy_origin='separated-fragments', relaxation_hartree=dz,
        reference_relaxation_hartree=dz[:, :1])
    np.testing.assert_allclose(out[:, 0], hl[:, 0], atol=1.e-18)
    np.testing.assert_allclose(np.diff(out, axis=1),
        np.diff(ll, axis=1)+np.diff(dz, axis=1), atol=1.e-18)


def test_single_relaxation_array_is_rejected_instead_of_double_counted():
    with pytest.raises(ValueError, match='supplied together'):
        reference_corrected_vrc_energies(-.01, -.01, -.012,
            common_energy_origin='separated-fragments', relaxation_hartree=-.001)
