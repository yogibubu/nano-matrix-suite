"""Small contract checks, independent of any electronic program."""
import numpy as np
import pytest

from matrix_apoc import DysonOrbital, ElectronicState, read_gdv_ept_dysons


def state():
    return ElectronicState(
        atomic_numbers=np.array([2]), coordinates_bohr=np.zeros((1, 3)),
        overlap_ao=np.eye(3), mo_coefficients=(np.eye(3),),
        mo_occupations=(np.array([2., 0., 0.]),),
        mo_energies_hartree=(np.array([-2., -.5, .3]),),
    )


def test_signed_norm_preserved():
    dyson = DysonOrbital.from_mo(
        state(), [0., -.8, .1], pole_strength=.65,
        ionization_energy_ev=12., channel="1:1", method="NR2", source="fixture",
    )
    np.testing.assert_array_equal(dyson.coefficients_ao, [0., -.8, .1])
    assert dyson.norm_squared == pytest.approx(.65)
    with pytest.raises(ValueError):
        dyson.coefficients_ao[1] = 1.
    with pytest.raises(ValueError, match="differs"):
        DysonOrbital.from_mo(state(), [0., 1., 0.], pole_strength=.65,
                            ionization_energy_ev=12., channel="1", method="NR2", source="fixture")


def test_gdv_complete_export(tmp_path):
    path = tmp_path / "job.log"
    content = """SPARKS_EPT_DYSON_V1 1 1 2 1 1
SPARKS_EPT_POLE -12.0 0.65
SPARKS_EPT_COMPONENT 1 1 -0.5 -0.8
SPARKS_EPT_COMPONENT 2 1 0.3 0.1
SPARKS_EPT_END
"""
    path.write_text(content)
    result, = read_gdv_ept_dysons(path, state(), frozen_core=1, method="NR2")
    np.testing.assert_array_equal(result.coefficients_ao, [0., -.8, .1])
    assert result.ionization_energy_ev == 12.
    path.write_text(content.replace("0.3 0.1", "0.4 0.1"))
    with pytest.raises(ValueError, match="energies"):
        read_gdv_ept_dysons(path, state(), frozen_core=1, method="NR2")
    path.write_text(content.replace("SPARKS_EPT_END\n", ""))
    with pytest.raises(ValueError, match="Truncated"):
        read_gdv_ept_dysons(path, state(), frozen_core=1, method="NR2")
    path.write_text(content.replace("2 1 0.3", "1 1 0.3"))
    with pytest.raises(ValueError, match="duplicated"):
        read_gdv_ept_dysons(path, state(), frozen_core=1, method="NR2")
    path.write_text("Pole strength 0.65\n")
    with pytest.raises(ValueError, match="No complete"):
        read_gdv_ept_dysons(path, state(), frozen_core=1, method="NR2")
