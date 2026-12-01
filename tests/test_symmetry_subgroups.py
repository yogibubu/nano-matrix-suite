from __future__ import annotations

from matrix_chem import read_molecular_symmetry, restrict_molecular_symmetry
from matrix_gaussian import (
    validate_gaussian_readallgic_input,
    write_gicforge_gaussian_input,
)
from matrix_link.optimizer import (
    GeometryEvaluationService,
    OptimizerSettings,
    coordinate_model_from_xyzin,
)
from matrix_smith.standalone import write_smith_build_sections_from_input


_FE4S4_C3V = """12
C3v Fe4S4 regression geometry
Fe    0.000000000000      1.527307000000     -0.663886000000
Fe    1.322686000000     -0.763653000000     -0.663886000000
Fe    0.000000000000      0.000000000000      1.874610000000
Fe   -1.322686000000     -0.763653000000     -0.663886000000
S    -1.804839000000      1.042024000000      0.867610000000
S     1.804839000000      1.042024000000      0.867610000000
S     0.000000000000      0.000000000000     -2.488839000000
S     0.000000000000     -2.084049000000      0.867610000000
Cl    0.000000000000      0.000000000000      4.223819000000
Cl    0.000000000000      3.839767000000     -1.405990000000
Cl    3.325336000000     -1.919883000000     -1.405990000000
Cl   -3.325336000000     -1.919883000000     -1.405990000000

#SMITH
symmetrize = true
symmetry_group = C3
"""


def test_smith_accepts_c3_subgroup_from_c3v_geometry(tmp_path):
    source = tmp_path / "fe4s4_c3.xyz"
    target = tmp_path / "fe4s4_c3.xyzin"
    source.write_text(_FE4S4_C3V, encoding="utf-8")

    definition = write_smith_build_sections_from_input(source, target)
    assert definition.point_group == "C3"
    assert definition.symmetrize is True

    symmetry = read_molecular_symmetry(target)
    assert symmetry.point_group == "C3v"
    assert {"C1", "C3", "C3V", "Cs"}.issubset(symmetry.supported_subgroups)
    assert [operation.label for operation in symmetry.operations if operation.label.startswith("C3")] == [
        "C3z^1",
        "C3z^2",
    ]


def test_smith_accepts_every_certified_c3v_subgroup(tmp_path):
    expected_operation_counts = {"C1": 1, "Cs": 2, "C3": 3, "C3v": 6}
    for group, operation_count in expected_operation_counts.items():
        source = tmp_path / f"fe4s4_{group}.xyz"
        target = tmp_path / f"fe4s4_{group}.xyzin"
        source.write_text(_FE4S4_C3V.replace("symmetry_group = C3", f"symmetry_group = {group}"), encoding="utf-8")
        definition = write_smith_build_sections_from_input(source, target)
        assert definition.point_group.casefold() == group.casefold()
        symmetry = read_molecular_symmetry(target)
        assert len(restrict_molecular_symmetry(symmetry, group).operations) == operation_count


def test_link_uses_requested_c3_subgroup_for_frozen_projector(tmp_path):
    expected_operation_counts = {"C1": 1, "Cs": 2, "C3": 3, "C3v": 6}
    for group, operation_count in expected_operation_counts.items():
        source = tmp_path / f"fe4s4_{group}.xyz"
        target = tmp_path / f"fe4s4_{group}.xyzin"
        source.write_text(
            _FE4S4_C3V.replace("symmetry_group = C3", f"symmetry_group = {group}"),
            encoding="utf-8",
        )
        write_smith_build_sections_from_input(source, target)

        model = coordinate_model_from_xyzin(
            target,
            kind="sonic",
            task_regime="MINIMUM",
            symmetry_group=group,
        )
        service = GeometryEvaluationService(
            xyzin_path=target,
            run_dir=tmp_path / f"run-{group}",
            coordinate_model=model,
            settings=OptimizerSettings(),
        )
        assert model.sonic_definition is not None
        assert model.sonic_definition.point_group.casefold() == group.casefold()
        if group == "C1":
            assert service._assigned_cartesian_symmetry is None
        else:
            assert service._assigned_cartesian_symmetry.point_group.casefold() == group.casefold()
            assert len(service._assigned_cartesian_symmetry.operations) == operation_count


def test_gaussian_export_leaves_symmetry_detection_to_gdv(tmp_path):
    """ReadAllGIC must not override GDV's stepwise symmetry detection."""

    for group in ("C1", "Cs", "C3", "C3v"):
        source = tmp_path / f"fe4s4_gaussian_{group}.xyz"
        xyzin = tmp_path / f"fe4s4_gaussian_{group}.xyzin"
        gjf = tmp_path / f"fe4s4_gaussian_{group}.gjf"
        source.write_text(
            _FE4S4_C3V.replace(
                "symmetry_group = C3",
                f"symmetry_group = {group}",
            ),
            encoding="utf-8",
        )
        write_smith_build_sections_from_input(source, xyzin)
        write_gicforge_gaussian_input(xyzin, gjf)

        route = gjf.read_text(encoding="utf-8").splitlines()[0]
        assert "PG=" not in route
        assert "NoSymm" not in route
        assert "Symmetry=" not in route
        assert "Symm=" not in route
        validate_gaussian_readallgic_input(gjf, reference_xyzin=xyzin)
