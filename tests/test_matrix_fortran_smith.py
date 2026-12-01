from __future__ import annotations

import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    preprocess_to_enriched_xyz,
    read_enriched_xyz,
    write_validation_section,
)
from matrix_engines import (
    gicforge_fortran_layout,
    run_gicforge_reference,
)
from matrix_fragments import write_fragment_build_section
from matrix_smith import (
    DEFAULT_FORTRAN_AUDIT_MOLECULES,
    GICForgeFortranAudit,
    GICForgeFortranAuditResult,
    audit_gicforge_fortran_corpus,
    format_gicforge_fortran_audit_cases,
    format_gicforge_fortran_audit_summary,
    write_gicforge_build_sections,
)
from matrix_smith.runtime.gicforge_python import (
    _LOCAL_COORDINATION_TEMPLATES,
    _local_coordination_match,
    build_gicforge_python_model,
    compare_gicforge_python_to_fortran,
)
from matrix_smith.coordinate_kernel.pipeline import b_matrix_analytic


def _test_molecule_path(name: str) -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "test_molecules"
        / "molecules"
        / name
    )


def _generic_coordination_geometry(coordination: int, radius: float = 1.9) -> np.ndarray:
    directions = []
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    for index in range(coordination):
        z_coord = 1.0 - 2.0 * (index + 0.5) / coordination
        radial = np.sqrt(max(0.0, 1.0 - z_coord * z_coord))
        theta = index * golden_angle + 0.17
        directions.append((radial * np.cos(theta), radial * np.sin(theta), z_coord))
    return np.vstack((np.zeros((1, 3)), radius * np.asarray(directions, dtype=float)))


GOLDEN_CORPUS = (
    Path(__file__).resolve().parent / "fixtures" / "golden_corpus" / "smith_gic_golden.json"
)


def _row_space_basis(matrix: np.ndarray) -> tuple[np.ndarray, int]:
    singular_values: np.ndarray
    _u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * float(singular_values[0]) * np.finfo(float).eps * 10.0
    rank = int(np.sum(singular_values > tolerance))
    return vh[:rank], rank


def _row_space_residual(left: np.ndarray, right: np.ndarray) -> float:
    left_basis, left_rank = _row_space_basis(left)
    right_basis, right_rank = _row_space_basis(right)
    if left_rank != right_rank:
        return float("inf")
    projected = left_basis @ right_basis.T @ right_basis
    return float(np.linalg.norm(left_basis - projected) / np.sqrt(float(left_rank)))


def test_fortran_audit_report_includes_projector_diagnostics(tmp_path):
    audit = GICForgeFortranAudit(
        root=tmp_path,
        workdir=tmp_path / "audit",
        tolerance=2.0e-8,
        results=(
            GICForgeFortranAuditResult(
                molecule="case.inp",
                source=tmp_path / "case.inp",
                status="PASS",
                oracle_rank=6,
                fortran_rank=6,
                oracle_row_rank=6,
                fortran_row_rank=6,
                row_space_residual=1.0e-12,
                projector_status="POINT_GROUP_PROJECTOR",
                symmetry_group_count=4,
                special_symmetry_group_count=1,
                mixed_symmetry_group_count=0,
                total_symmetric_gic_count=2,
                salc_coefficient_gic_count=3,
                salc_coefficient_max_norm_error=2.0e-16,
            ),
        ),
    )

    summary = "\n".join(format_gicforge_fortran_audit_summary(audit))
    cases = "\n".join(format_gicforge_fortran_audit_cases(audit))

    assert "MIXED_SYMMETRY_GROUPS 0" in summary
    assert "SALC_COEFFICIENT_GICS 3" in summary
    assert "MAX_SALC_COEFFICIENT_NORM_ERROR 2e-16" in summary
    assert "projector_status=POINT_GROUP_PROJECTOR" in cases
    assert "symmetry_groups=4" in cases
    assert "special_symmetry_groups=1" in cases
    assert "total_symmetric_gics=2" in cases
    assert "salc_coefficient_gics=3" in cases
    assert "salc_norm_error=2e-16" in cases


def test_default_fortran_audit_covers_official_golden_parity_roles():
    registry = json.loads(GOLDEN_CORPUS.read_text(encoding="utf-8"))
    by_role = {
        role: {Path(entry["path"]).name for entry in registry["entries"] if role in entry["roles"]}
        for role in {
            "ring",
            "fused_ring",
            "bridged_ring",
            "spiro_ring",
            "python_fortran_parity",
        }
    }
    default = set(DEFAULT_FORTRAN_AUDIT_MOLECULES)

    assert by_role["python_fortran_parity"] <= default
    assert by_role["fused_ring"] <= default
    assert by_role["bridged_ring"] <= default
    assert by_role["spiro_ring"] <= default
    assert {"benzene.inp", "pyrrole.inp"} <= default
    assert {
        "azulene.inp",
        "pyrene.inp",
        "norbornane.inp",
        "norbornene.inp",
        "norbornadiene.inp",
        "norcamphor.inp",
        "thujone.inp",
        "ribose.inp",
        "cubane.inp",
        "ferrocene.inp",
        "ferrocene_staggered.inp",
        "progly1_nohbond.inp",
        "sf6_octahedral.inp",
        "spiro.inp",
        "cyclottane.inp",
    } <= default


@pytest.mark.parametrize(
    "ring_model",
    ("triangular_flap", "local_out_of_plane", "endocyclic_dihedral", "charm"),
)
def test_python_fortran_ring_coordinate_policy_parity(tmp_path, ring_model):
    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    if shutil.which("gfortran") is None and not layout.reference_executable.is_file():
        pytest.skip("gfortran is not available")

    source = _test_molecule_path("cyclohexane.inp")
    xyzin = tmp_path / f"cyclohexane-{ring_model}.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    geometry = read_enriched_xyz(xyzin)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        comparison = compare_gicforge_python_to_fortran(
            geometry.atoms,
            geometry.coordinates_angstrom,
            workdir=tmp_path / f"compare-{ring_model}",
            ring_puckering_model=ring_model,
        )

    assert comparison["target_rank"] == 48
    assert comparison["python_gic_count"] == comparison["fortran_gic_count"] == 48
    assert comparison["b_row_space_residual"] is not None
    assert comparison["b_row_space_residual"] < 2.0e-7


def test_python_fortran_gaussian_u_convention_agrees_for_asymmetric_pyramid(tmp_path):
    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    if shutil.which("gfortran") is None and not layout.reference_executable.is_file():
        pytest.skip("gfortran is not available")
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.05, 0.08, 0.03], [-0.32, 1.20, 0.11], [-0.25, -0.42, 1.31]],
        dtype=float,
    )
    comparison = compare_gicforge_python_to_fortran(
        ("N", "H", "F", "Cl"),
        coordinates,
        workdir=tmp_path / "asymmetric-u",
    )
    assert comparison["passed"]
    assert comparison["same_ordered_primitives"]
    assert comparison["python_kind_counts"]["out_of_plane"] == 1
    assert comparison["b_max_abs_diff"] is not None
    assert comparison["b_max_abs_diff"] < 2.0e-8


def test_python_atlas_hbond_chart_supersedes_legacy_fortran_switch(tmp_path):
    root = Path(__file__).resolve().parents[1]
    legacy = root / "engines" / "fortran" / "gicforge" / "reference_backend"
    mkprim = (legacy / "mkprim.f").read_text(encoding="utf-8")
    mkcyc = (legacy / "mkcyc.f").read_text(encoding="utf-8")
    coord = (legacy / "coord.f").read_text(encoding="utf-8")
    source = tmp_path / "formic_acid_water.xyz"
    source.write_text(
        "\n".join(
            [
                "8",
                "formic acid-water non-covalent probe",
                "6    -1.171727   -0.018999   -0.001370",
                "1    -2.256869    0.130369   -0.015107",
                "8    -0.651376   -1.113045    0.004964",
                "8    -0.533544    1.143228    0.007603",
                "1     0.435203    0.960633    0.019343",
                "8     1.930145   -0.025976   -0.052269",
                "1     2.594643   -0.128917    0.633345",
                "1     1.351317   -0.802634    0.008831",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "formic_acid_water.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin)
    assert definition.fragment_mode == "PSEUDO_BONDS"
    assert definition.pseudo_bonds
    assert any(
        gic.family == "PSEUDO_BOND_DISTANCE"
        for gic in definition.gics
    )

    assert "Subroutine FindHBnd" in mkprim
    assert "Subroutine MkHBnd" in mkprim
    assert "BDPCS3_HB_ANGLE_MIN" in mkprim
    assert "NBond(JAt)=NBond(JAt)+1" in mkprim
    assert "IBond(NBond(JAt),JAt)=KAt" in mkprim
    assert "IBond(NBond(KAt),KAt)=JAt" in mkprim
    assert "pseudo-cycles exactly like rings: N distances, N-3 angles, N-3" in mkprim
    assert "No unconditional long-range closure is added here" in mkprim
    assert "when they" in mkcyc
    assert "form a chemically accepted pseudo-cycle" in mkcyc
    assert "CyGNA gives N-3 angle combinations" in mkcyc
    assert "signed incidence angles between adjacent faces" in mkcyc
    assert "IRingMode=1 retains the U-Fourier construction" in mkcyc
    assert "IRingMode=2 retains endocyclic Fourier dihedrals as legacy/deprecated" in mkcyc
    assert "IRingMode=3 is the generic CHARM chart" in mkcyc
    assert "Subroutine CyGNH" in mkcyc
    assert "Subroutine DBHeight" in mkprim
    assert "DoHBnd = KWd(17)" in coord


def test_local_salc_python_fortran_contract_for_tetrahedral_center(tmp_path):
    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    if shutil.which("gfortran") is None and not layout.reference_executable.is_file():
        pytest.skip("gfortran is not available")
    scale = 1.0 / np.sqrt(3.0)
    coords = np.array(
        [
            (0.0, 0.0, 0.0),
            (scale, scale, scale),
            (-scale, -scale, scale),
            (-scale, scale, -scale),
            (scale, -scale, -scale),
        ],
        dtype=float,
    )

    comparison = compare_gicforge_python_to_fortran(
        ("C", "H", "H", "H", "H"),
        coords,
        workdir=tmp_path / "local-salc",
        local_salc=True,
    )
    run = run_gicforge_reference(
        tmp_path / "local-salc-output",
        atoms=("C", "H", "H", "H", "H"),
        coordinates_angstrom=coords,
        keywords=("GNIC", "BMAT", "LOCSALC"),
        repo_root=root,
    )

    assert comparison["python_kind_counts"] == comparison["fortran_kind_counts"]
    assert comparison["same_ordered_primitives"] is True
    frame = np.asarray(run.eckart_coordinates_angstrom or coords, dtype=float)
    python_definition = build_gicforge_python_model(
        ("C", "H", "H", "H", "H"), frame, local_salc=True
    ).to_definition()
    python_b = python_definition.u_matrix.T @ b_matrix_analytic(
        python_definition.primitives, frame
    )
    fortran_b = np.asarray(run.b_matrix_rows, dtype=float)
    assert _row_space_residual(python_b, fortran_b) < 2.0e-7
    assert "GROUP=Td" in run.provout
    assert "A1_FIRST=YES" in run.provout


def test_fortran_local_salc_detects_c3v_methyl_domain_inside_c1_molecule(tmp_path):
    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    if shutil.which("gfortran") is None and not layout.reference_executable.is_file():
        pytest.skip("gfortran is not available")
    coords = np.array(
        [
            (0.0, 0.0, 0.0),
            (-0.629312, 0.629312, 0.629312),
            (-0.629312, -0.629312, 0.629312),
            (-0.629312, 0.0, -0.889982),
            (1.54, 0.0, 0.0),
            (2.14, 1.05, 0.11),
            (2.31, -0.87, 0.34),
            (2.95, -0.78, 0.95),
        ],
        dtype=float,
    )
    run = run_gicforge_reference(
        tmp_path / "c1-methyl-local-salc",
        atoms=("C", "H", "H", "H", "C", "F", "O", "H"),
        coordinates_angstrom=coords,
        point_group="C1",
        keywords=("GNIC", "BMAT", "LOCSALC"),
        repo_root=root,
    )

    assert len(run.gic_labels) == 18
    assert run.final_counts == (7, 9, 0, 2, 0, 18)
    assert "DOMAIN=CENTER:   1 KIND=STRETCH CLASS=  1 GROUP=C3v" in run.provout
    assert "DOMAIN=CENTER:   1 KIND=ANGLE CLASS=  1  1 GROUP=C3v" in run.provout
    assert run.provout.count("GROUP=C3v") >= 3
    assert run.provout.count("A1_FIRST=YES") >= 3
    assert "CANONICAL_CATALOG=NO FALLBACK=ACTUAL_GEOMETRY_SVD" in run.provout


def test_fortran_onedih_is_single_term_and_recognizes_xy3_periodicity(tmp_path):
    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    if shutil.which("gfortran") is None and not layout.reference_executable.is_file():
        pytest.skip("gfortran is not available")
    bond = 1.54
    ch_projection = 0.77
    radial = float(np.sqrt(1.09**2 - ch_projection**2))
    coordinates = [[0.0, 0.0, 0.0], [bond, 0.0, 0.0]]
    for phase, x_value in ((0.0, -ch_projection), (np.pi / 3.0, bond + ch_projection)):
        for index in range(3):
            azimuth = phase + 2.0 * np.pi * index / 3.0
            coordinates.append([x_value, radial * np.cos(azimuth), radial * np.sin(azimuth)])

    run = run_gicforge_reference(
        tmp_path / "ethane-onedih",
        atoms=("C", "C", "H", "H", "H", "H", "H", "H"),
        coordinates_angstrom=np.asarray(coordinates, dtype=float),
        point_group="C1",
        keywords=("GNIC", "BMAT", "ONEDIH"),
        repo_root=root,
    )

    onedih_rows = [line for line in run.provout.splitlines() if "ONEDIH DOMAIN=BOND:" in line]
    assert onedih_rows
    assert all("TERMS=1" in line for line in onedih_rows)
    assert any("PERIODICITY= 3" in line for line in onedih_rows)
    assert "orbit-closed representative" not in run.provout


def test_fortran_xy3_uses_collective_rotor_and_local_c3v_bending_salc(tmp_path):
    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    if shutil.which("gfortran") is None and not layout.reference_executable.is_file():
        pytest.skip("gfortran is not available")
    bond = 1.54
    ch_projection = 0.77
    radial = float(np.sqrt(1.09**2 - ch_projection**2))
    coordinates = [[0.0, 0.0, 0.0], [bond, 0.0, 0.0]]
    for phase, x_value in ((0.0, -ch_projection), (np.pi / 3.0, bond + ch_projection)):
        for index in range(3):
            azimuth = phase + 2.0 * np.pi * index / 3.0
            coordinates.append([x_value, radial * np.cos(azimuth), radial * np.sin(azimuth)])

    run = run_gicforge_reference(
        tmp_path / "ethane-xy3",
        atoms=("C", "C", "H", "H", "H", "H", "H", "H"),
        coordinates_angstrom=np.asarray(coordinates, dtype=float),
        point_group="C1",
        keywords=("GNIC", "BMAT", "XY3"),
        repo_root=root,
    )

    assert "XY3       : Collective normalized XY3 rotor coordinates" in run.provout
    assert "XY3 KIND=COLLECTIVE_TORSION" in run.provout
    assert "TERMS=  9" in run.provout
    assert "PERIODICITY= 3" in run.provout
    assert run.provout.count(
        "LOCAL_SALC KIND=XY3_ANGLE DOMAIN=CENTER:"
    ) == 2
    assert "BASIS=A1_PLUS_2E NORMALIZATION=ORTHONORMAL" in run.provout


def test_fortran_xy2_uses_collective_rotor_only_for_acyclic_center(tmp_path):
    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    if shutil.which("gfortran") is None and not layout.reference_executable.is_file():
        pytest.skip("gfortran is not available")
    coords = np.asarray(
        [
            (0.0, 0.0, 0.0),
            (1.47, 0.0, 0.0),
            (1.90, 0.82, 0.42),
            (-0.55, 0.88, 0.0),
            (-0.55, -0.44, 0.76),
            (-0.55, -0.44, -0.76),
            (1.90, -0.82, 0.42),
        ],
        dtype=float,
    )
    run = run_gicforge_reference(
        tmp_path / "methylamine-xy2",
        atoms=("C", "N", "H", "H", "H", "H", "H"),
        coordinates_angstrom=coords,
        point_group="C1",
        keywords=("GNIC", "BMAT", "XY2"),
        repo_root=root,
    )

    assert "XY2       : Collective normalized acyclic XY2 rotor coordinates" in run.provout
    assert "XY2 KIND=COLLECTIVE_TORSION" in run.provout
    assert "TERMS=  6" in run.provout
    assert "PERIODICITY=2" in run.provout.replace(" ", "")


def test_python_fortran_xy3_domain_has_identical_canonical_chart(tmp_path):
    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    if shutil.which("gfortran") is None and not layout.reference_executable.is_file():
        pytest.skip("gfortran is not available")
    bond = 1.54
    projection = 0.77
    radial = float(np.sqrt(1.09**2 - projection**2))
    coordinates = [[0.0, 0.0, 0.0], [bond, 0.0, 0.0]]
    for phase, x_value in ((0.0, -projection), (np.pi / 3.0, bond + projection)):
        for index in range(3):
            azimuth = phase + 2.0 * np.pi * index / 3.0
            coordinates.append([x_value, radial * np.cos(azimuth), radial * np.sin(azimuth)])

    comparison = compare_gicforge_python_to_fortran(
        ("C", "C", "H", "H", "H", "H", "H", "H"),
        np.asarray(coordinates, dtype=float),
        workdir=tmp_path / "ethane-xy3-parity",
        xy3_torsions=True,
    )

    assert comparison["passed"]
    assert comparison["same_ordered_primitives"]
    assert comparison["b_max_abs_diff"] is not None
    assert comparison["b_row_space_residual"] is not None
    assert comparison["b_row_space_residual"] < 2.0e-7


@pytest.mark.parametrize(
    ("coordination", "template_index", "expected_group"),
    (
        (4, 0, "Td"),
        (4, 1, "D4h"),
        (5, 0, "D3h"),
        (5, 1, "C4v"),
        (6, 0, "Oh"),
        (6, 1, "D3h"),
        (7, 0, "D5h"),
        (7, 1, "C3v"),
        (8, 0, "D4d"),
        (8, 1, "D2d"),
        (9, 0, "D3h"),
        (9, 1, "C4v"),
        (10, 0, "D4d"),
        (10, 1, "D2d"),
        (11, 0, "C5v"),
        (11, 1, "C2v"),
        (12, 0, "Ih"),
        (12, 1, "Oh"),
        (12, 2, "D6h"),
        (12, 3, "D3h"),
        (13, 0, "C3v"),
        (14, 0, "D6d"),
    ),
)
@pytest.mark.parametrize("distorted", (False, True))
def test_fortran_local_salc_high_coordination_templates_close_rank(
    tmp_path,
    coordination,
    template_index,
    expected_group,
    distorted,
):
    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    if shutil.which("gfortran") is None and not layout.reference_executable.is_file():
        pytest.skip("gfortran is not available")
    template = _LOCAL_COORDINATION_TEMPLATES[coordination][template_index]
    directions = np.asarray(template.directions, dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    if distorted:
        distortion = 0.002 if coordination == 11 else 0.025
        directions[0] += distortion * np.array((1.0, -0.6, 0.4), dtype=float)
        directions[0] /= np.linalg.norm(directions[0])
    coords = np.vstack((np.zeros((1, 3), dtype=float), 1.6 * directions))
    run = run_gicforge_reference(
        tmp_path / f"cn{coordination}-template{template_index}-distorted{int(distorted)}",
        atoms=("Fe",) + ("H",) * coordination,
        coordinates_angstrom=coords,
        point_group="C1",
        keywords=("GNIC", "BMAT", "LOCSALC"),
        repo_root=root,
    )
    angle_diagnostics = "\n".join(
        line
        for line in run.provout.splitlines()
        if "LOCAL_SALC DOMAIN=CENTER:" in line and "KIND=ANGLE" in line
    )

    assert run.final_counts[-1] == 3 * coordination - 3
    assert len(run.gic_labels) == run.final_counts[-1]
    assert f"GROUP={expected_group}" in angle_diagnostics
    assert "CANONICAL_CATALOG=YES" in angle_diagnostics
    assert "CATALOG_SOURCE=IDEAL_TEMPLATE_GRAM" in angle_diagnostics
    assert " L(" not in run.provout
    if coordination == 4 and template_index == 1:
        assert "KIND=OUT_OF_PLANE GROUP=D4h TEMPLATE=SQUARE_PLANAR" in run.provout
        assert run.provout.count("*H(") == 8
        assert "OopH" in run.provout
        if not distorted:
            mean_plane_row = np.asarray(run.b_matrix_rows[-2], dtype=float).reshape((-1, 3))
            expected = np.zeros_like(mean_plane_row)
            expected[0, 2] = -4.0
            expected[1:, 2] = 1.0
            np.testing.assert_allclose(mean_plane_row, expected, atol=2.0e-12)


@pytest.mark.parametrize("coordination", (10, 12))
def test_fortran_local_salc_generic_fallback_extends_beyond_template_range(
    tmp_path, coordination
):
    root = Path(__file__).resolve().parents[1]
    coords = _generic_coordination_geometry(coordination)
    run = run_gicforge_reference(
        tmp_path / f"generic-cn{coordination}",
        atoms=("Fe",) + ("F",) * coordination,
        coordinates_angstrom=coords,
        point_group="C1",
        keywords=("GNIC", "BMAT", "LOCSALC"),
        repo_root=root,
    )

    assert run.final_counts[-1] == 3 * coordination - 3
    assert len(run.gic_labels) == run.final_counts[-1]
    assert "template GEN" in run.provout
    assert "CANONICAL_CATALOG=NO" in run.provout
    assert "FALLBACK=ACTUAL_GEOMETRY_SVD" in run.provout


@pytest.mark.parametrize(
    ("coordination", "template_index"),
    tuple(
        (coordination, template_index)
        for coordination, templates in _LOCAL_COORDINATION_TEMPLATES.items()
        for template_index, _template in enumerate(templates)
    )
    + ((10, None),),
)
def test_python_fortran_coordination_catalog_cartesian_subspaces_agree(
    tmp_path, coordination, template_index
):
    root = Path(__file__).resolve().parents[1]
    if template_index is not None:
        directions = np.asarray(
            _LOCAL_COORDINATION_TEMPLATES[coordination][template_index].directions,
            dtype=float,
        )
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        coords = np.vstack((np.zeros((1, 3)), 1.6 * directions))
    else:
        coords = _generic_coordination_geometry(coordination)
    # Ideal catalog fixtures must isolate the central coordination domain.
    # Fluorine radii can make close high-CN ligand vertices appear mutually
    # bonded to the legacy topology reader (notably bicapped dodecahedral
    # CN10), which tests ligand--ligand perception instead of catalog parity.
    # The generic fallback intentionally retains the established Fe/F case.
    ligand = "H" if template_index is not None else "F"
    atoms = ("Fe",) + (ligand,) * coordination
    run = run_gicforge_reference(
        tmp_path / f"subspace-cn{coordination}",
        atoms=atoms,
        coordinates_angstrom=coords,
        point_group="C1",
        keywords=("GNIC", "BMAT", "LOCSALC"),
        repo_root=root,
    )
    frame = np.asarray(run.eckart_coordinates_angstrom or coords, dtype=float)
    python_model = build_gicforge_python_model(atoms, frame, local_salc=True)
    python_definition = python_model.to_definition()
    python_b = python_definition.u_matrix.T @ b_matrix_analytic(
        python_definition.primitives,
        frame,
    )
    fortran_b = np.asarray(run.b_matrix_rows, dtype=float)

    assert _row_space_residual(python_b, fortran_b) < 2.0e-7


def test_fortran_near_template_tie_outside_acceptance_uses_generic_fallback(tmp_path):
    root = Path(__file__).resolve().parents[1]
    left, right = (
        np.asarray(template.directions, dtype=float)
        for template in _LOCAL_COORDINATION_TEMPLATES[6]
    )
    candidates = []
    for fraction in np.linspace(0.0, 1.0, 201):
        directions = (1.0 - fraction) * left + fraction * right
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        coords = np.vstack((np.zeros((1, 3)), 1.9 * directions))
        match = _local_coordination_match(
            0,
            list(range(1, 7)),
            coords=coords,
            max_rms_cosine_error=1.0,
            min_score_margin=0.0,
        )
        candidates.append((match.margin, coords))
    _margin, coords = min(candidates, key=lambda item: item[0])
    run = run_gicforge_reference(
        tmp_path / "ambiguous-cn6",
        atoms=("Fe",) + ("F",) * 6,
        coordinates_angstrom=coords,
        point_group="C1",
        keywords=("GNIC", "BMAT", "LOCSALC"),
        repo_root=root,
    )

    assert "template GEN" in run.provout
    assert run.final_counts[-1] == 15


@pytest.mark.parametrize(
    ("molecule", "expected_rank"),
    [
        ("c2h2.inp", 7),
        ("c4s.inp", 10),
        ("thujone.inp", 75),
        ("ribose.inp", 51),
        ("cubane.inp", 42),
        ("sf6_octahedral.inp", 15),
        ("cyclottane.inp", 66),
    ],
)
def test_fortran_audit_handles_added_gic_regressions(
    tmp_path,
    molecule,
    expected_rank,
):
    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    if shutil.which("gfortran") is None and not layout.reference_executable.is_file():
        pytest.skip("gfortran is not available")

    audit = audit_gicforge_fortran_corpus(
        root=_test_molecule_path("benzene.inp").parent,
        molecules=(molecule,),
        workdir=tmp_path / "audit",
        repo_root=root,
    )
    result = audit.results[0]

    assert result.status == "PASS", result.message
    assert result.oracle_rank == expected_rank
    assert result.fortran_rank == expected_rank
    assert result.oracle_row_rank == expected_rank
    assert result.fortran_row_rank == expected_rank


def test_fortran_fragment_tric_bmat_compiles_and_runs(tmp_path):
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        pytest.skip("gfortran is not available")

    root = Path(__file__).resolve().parents[1]
    source = root / "engines" / "fortran" / "gicforge" / "frag_tric_bmat.f"
    driver = tmp_path / "driver.f"
    executable = tmp_path / "driver"
    driver.write_text(
        """
      Program TFRAG
      Implicit Real*8(A-H,O-Z)
      Integer FAT(3),RAT(3),IPROT(3),ISEL(3)
      Dimension C(3,6),B(18),BMAT(3,3),Q(3,3),WORK(3)
      Data FAT /4,5,6/
      Data RAT /1,2,3/
C
      Do 10 I=1,18
       B(I)=0.0D0
   10 Continue
      Do 20 I=1,6
       Do 30 J=1,3
        C(J,I)=0.0D0
   30  Continue
   20 Continue
C
      C(1,1)=0.00D0
      C(2,1)=0.00D0
      C(3,1)=0.00D0
      C(1,2)=0.96D0
      C(2,2)=0.00D0
      C(3,2)=0.00D0
      C(1,3)=-0.24D0
      C(2,3)=0.93D0
      C(3,3)=0.00D0
      C(1,4)=0.00D0
      C(2,4)=0.00D0
      C(3,4)=3.20D0
      C(1,5)=0.96D0
      C(2,5)=0.00D0
      C(3,5)=3.20D0
      C(1,6)=-0.24D0
      C(2,6)=0.93D0
      C(3,6)=3.20D0
C
      Call ORCFTRN(6,3,FAT,3,RAT,1,B)
      If(DAbs(B(10)-1.0D0/3.0D0).gt.1.0D-10) Stop 1
      If(DAbs(B(1)+1.0D0/3.0D0).gt.1.0D-10) Stop 2
C
      Call ORCFCDI(6,3,FAT,3,RAT,C,B,VAL,IFAIL)
      If(IFAIL.ne.0) Stop 3
      If(DAbs(VAL-3.20D0).gt.1.0D-10) Stop 4
      If(DAbs(B(12)-1.0D0/3.0D0).gt.1.0D-10) Stop 5
      If(DAbs(B(3)+1.0D0/3.0D0).gt.1.0D-10) Stop 6
C
      Call ORCFROT(6,3,FAT,3,RAT,5,6,2,3,1,C,B,VAL,IFAIL)
      If(IFAIL.ne.0) Stop 7
      If(DAbs(VAL).gt.1.0D-10) Stop 8
      SUM=0.0D0
      Do 40 I=1,18
       If(B(I).ne.B(I)) Stop 9
       SUM=SUM+DAbs(B(I))
   40 Continue
      If(SUM.le.1.0D-8) Stop 10
C
      Call ORCGSPC('FRAG_DISTANCE',ISPEC)
      If(ISPEC.ne.1) Stop 11
      Call ORCGSPC('CENTER_ATOM_DISTANCE',ISPEC)
      If(ISPEC.ne.1) Stop 12
      Call ORCGSPC('STRETCH',ISPEC)
      If(ISPEC.ne.0) Stop 13
C
      Do 50 I=1,3
       IPROT(I)=0
       ISEL(I)=0
       WORK(I)=0.0D0
       Do 60 J=1,3
        BMAT(J,I)=0.0D0
        Q(J,I)=0.0D0
   60  Continue
   50 Continue
      BMAT(1,1)=1.0D0
      BMAT(1,2)=1.0D0
      BMAT(2,3)=1.0D0
      IPROT(2)=1
      Call ORCGSEL(3,3,BMAT,IPROT,1,1.0D-7,ISEL,NSEL,IRANK,
     $  Q,WORK,IFAIL)
      If(IFAIL.ne.0) Stop 14
      If(NSEL.ne.1) Stop 15
      If(IRANK.ne.1) Stop 16
      If(ISEL(1).ne.2) Stop 17
C
      IPROT(1)=1
      IPROT(2)=1
      IPROT(3)=0
      BMAT(1,1)=1.0D0
      BMAT(2,1)=0.0D0
      BMAT(3,1)=0.0D0
      BMAT(1,2)=0.0D0
      BMAT(2,2)=1.0D0
      BMAT(3,2)=0.0D0
      BMAT(1,3)=0.0D0
      BMAT(2,3)=0.0D0
      BMAT(3,3)=1.0D0
      Call ORCGSEL(3,3,BMAT,IPROT,1,1.0D-7,ISEL,NSEL,IRANK,
     $  Q,WORK,IFAIL)
      If(IFAIL.ne.2) Stop 18
      End
""",
        encoding="ascii",
    )

    subprocess.run(
        [
            gfortran,
            "-std=legacy",
            "-Wall",
            "-Wextra",
            "-fcheck=all",
            str(source),
            str(driver),
            "-o",
            str(executable),
        ],
        check=True,
        cwd=root,
    )
    subprocess.run([str(executable)], check=True, cwd=root)


def test_fortran_local_equivalence_kernel_compiles_and_runs(tmp_path):
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        pytest.skip("gfortran is not available")

    root = Path(__file__).resolve().parents[1]
    source = root / "engines" / "fortran" / "gicforge" / "local_equiv.f"
    driver = tmp_path / "driver_local_equiv.f"
    executable = tmp_path / "driver_local_equiv"
    driver.write_text(
        """
      Program TLOCEQ
      Implicit Real*8(A-H,O-Z)
      Integer IAT(4),JAT(4),BCLS(4),NEI(6),LCLS(6)
      Dimension C(3,7),ZEFF(7)
      Data IAT /1,1,1,1/
      Data JAT /2,3,4,5/
      Data NEI /2,3,4,5,6,7/
C
      Do 10 I=1,7
       ZEFF(I)=1.0D0
       Do 20 J=1,3
        C(J,I)=0.0D0
   20  Continue
   10 Continue
      ZEFF(1)=16.0D0
      C(1,2)= 1.0D0
      C(1,3)=-1.0D0
      C(2,4)= 1.2D0
      C(2,5)=-1.2D0
      C(3,6)= 1.0D0
      C(3,7)=-1.0D0
C
      Call ORCLBND(4,IAT,JAT,C,ZEFF,BCLS,NBC)
      If(NBC.ne.2) Stop 1
      If(BCLS(1).ne.BCLS(2)) Stop 2
      If(BCLS(3).ne.BCLS(4)) Stop 3
      If(BCLS(1).eq.BCLS(3)) Stop 4
C
      Call ORCLLIG(1,6,NEI,C,ZEFF,LCLS,NLC)
      If(NLC.ne.2) Stop 5
C
      C(1,2)= 1.0D0
      C(2,2)= 0.0D0
      C(3,2)= 0.0D0
      C(1,3)=-1.0D0
      C(2,3)= 0.0D0
      C(3,3)= 0.0D0
      C(1,4)= 0.0D0
      C(2,4)= 1.0D0
      C(3,4)= 0.0D0
      C(1,5)= 0.0D0
      C(2,5)=-1.0D0
      C(3,5)= 0.0D0
      C(1,6)= 0.0D0
      C(2,6)= 0.0D0
      C(3,6)= 1.0D0
      C(1,7)= 0.0D0
      C(2,7)= 0.0D0
      C(3,7)=-1.0D0
      Call ORCLTPL(1,6,NEI,C,ITPL,SCORE)
      If(ITPL.ne.1) Stop 6
      If(SCORE.gt.1.0D-12) Stop 7
      End
""",
        encoding="ascii",
    )

    subprocess.run(
        [
            gfortran,
            "-std=legacy",
            "-Wall",
            "-Wextra",
            "-fcheck=all",
            str(source),
            str(driver),
            "-o",
            str(executable),
        ],
        check=True,
        cwd=root,
    )
    subprocess.run([str(executable)], check=True, cwd=root)


def test_gicforge_reference_build_links_local_equivalence_kernel():
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        pytest.skip("gfortran is not available")

    root = Path(__file__).resolve().parents[1]
    layout = gicforge_fortran_layout(root)
    subprocess.run(
        [str(layout.reference_compile_script)],
        check=True,
        cwd=layout.root,
        capture_output=True,
        text=True,
    )
    assert layout.reference_executable.is_file()


def test_gicforge_reference_calls_matrix_local_equivalence_kernel():
    root = Path(__file__).resolve().parents[1]
    legacy = root / "engines" / "fortran" / "gicforge" / "reference_backend"
    dina25 = (legacy / "dina25.f").read_text(encoding="utf-8")
    mksalc = (legacy / "mksalc.f").read_text(encoding="utf-8")
    symang = (legacy / "symang.f").read_text(encoding="utf-8")

    assert "Call ORCLBND" in dina25
    assert "Call ORCLLIG" in mksalc
    assert "Call ORCLLIG" in symang
    assert "Call ORCLTPL" in symang
    assert "PCls1" in symang
    assert "LocSVDJacobi(MxLoc,NBlock" in symang
