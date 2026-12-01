from __future__ import annotations

from pathlib import Path

from matrix_smith import (
    gaussian_gic_lines_from_xyzin,
    write_sonic_build_sections_from_cartesian,
)


IMIDAZOLE_WATER_DONOR = """12
imidazole water donor fallback pseudobond
C   0.42040369   1.05658705   0.04705170
C   0.32733903  -1.07586552   0.04450798
C   1.65000775  -0.76372945  -0.05237912
N   1.70247723   0.60931876  -0.05018751
H   2.52462095   1.17833803  -0.10874726
H   0.17622164   2.10549619   0.06984622
H  -0.12028619  -2.05333835   0.07343014
H   2.53866554  -1.36742532  -0.12108216
N  -0.43876731   0.06933868   0.10650750
O  -2.92625491   0.02065150  -0.08996752
H  -2.05826036  -0.04945860  -0.60514639
H  -2.74492212  -0.24168501   0.87026017
"""


def test_atlas_without_stable_open_contact_uses_declared_pose_fallback(
    tmp_path: Path,
) -> None:
    source = tmp_path / "imidazole_water_donor.xyz"
    source.write_text(IMIDAZOLE_WATER_DONOR, encoding="utf-8")
    xyzin = tmp_path / "imidazole_water_donor.xyzin"
    definition = write_sonic_build_sections_from_cartesian(
        source,
        xyzin,
        symmetrize=True,
        fragment_context="minimum",
    )

    assert definition.rank == definition.target_rank == 30
    from matrix_chem.coordinate_atlas_contract import read_oracle_coordinate_atlas_contract

    contract = read_oracle_coordinate_atlas_contract(xyzin)
    assert contract.interactions == ()
    assert definition.pseudo_bonds == ()
    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    assert {gic.family for gic in definition.gics} >= {
        "FRAG_TRANSLATION", "FRAG_ORIENTATION", "FRAG_DISTANCE",
    }
    assert not any(primitive.family.startswith("PSEUDO_BOND") for primitive in definition.primitives)
    assert not any(line.startswith("APBDi") for line in gaussian_gic_lines_from_xyzin(xyzin, freeze_non_total=False))
