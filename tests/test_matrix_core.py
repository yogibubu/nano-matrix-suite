from __future__ import annotations

import matrix_core

from matrix_core import (
    MATRIX_MANIFEST_FRAMEWORK,
    ORACLE_MANIFEST_SCHEMA,
    PLANNED_FRAMEWORK_EXPANSION,
    PLANNED_FRAMEWORK_NAME,
    BasicSection,
    build_run_manifest,
    ensure_workspace,
    read_basic_section,
    replace_section,
    replace_xyz_block,
    section_content,
    tool_contract,
    tool_contract_markdown_table,
    tool_contract_readiness,
    tool_contracts,
    write_basic_section,
)
from matrix_chem import (
    ORACLE_XYZ_ISOTOPOLOGUES_SCHEMA,
    XyzinIsotopologueRecord,
    aligned_cartesian_displacement,
    kabsch_align,
    principal_axis_frame,
    principal_axis_orientation,
    RotationChart,
    rotation_composition_jacobian,
    rotation_matrix_from_vector,
    rotation_vector_from_matrix,
    parse_xyzin_isotopologue_records,
    validate_xyzin_isotopologue_records,
    xyzin_isotopologue_section_lines,
)
from matrix_numerics import (
    available_diagonalizer_backends,
    diagonalize_hermitian,
    eigh_arrays,
    eigvalsh_array,
)

import numpy as np


def test_matrix_core_public_facade_is_complete_and_unique():
    assert len(matrix_core.__all__) == len(set(matrix_core.__all__))
    assert all(hasattr(matrix_core, name) for name in matrix_core.__all__)
    assert {
        "ATOMIC_HANDOFF_SCHEMA",
        "commit_validated_handoff",
        "promote_verified_download",
        "UNIT_COHERENCE_SCHEMA",
        "convert_value",
        "validate_unit_handoff",
    } <= set(matrix_core.__all__)


def test_workspace_layout(tmp_path):
    layout = ensure_workspace(tmp_path / "project")
    for name in ("inputs", "runs", "outputs", "reports", "cache", "logs"):
        assert (layout.root / name).is_dir()


def test_kabsch_alignment_removes_only_rigid_frame_motion():
    reference = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.1, 0.9, 0.3]], dtype=float)
    angle = np.deg2rad(63.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    moving = reference @ rotation + np.array([4.2, -1.7, 0.8])

    aligned = kabsch_align(moving, reference)
    displacement = aligned_cartesian_displacement(reference, moving)

    assert np.allclose(aligned, reference, atol=1.0e-12)
    assert np.allclose(displacement, 0.0, atol=1.0e-12)


def test_cartesian_hessian_rotation_matches_row_vector_geometry_convention():
    from matrix_chem import kabsch_rotation, rotate_cartesian_derivatives

    reference = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.1, -0.2], [-0.3, 1.1, 0.4]],
        dtype=float,
    )
    rotation = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    moving = reference @ rotation.T
    gradient = np.arange(9, dtype=float) / 10.0
    hessian = np.diag(np.arange(1.0, 10.0))
    recovered_rotation = kabsch_rotation(moving, reference)
    rotated_gradient, rotated_hessian = rotate_cartesian_derivatives(
        gradient,
        recovered_rotation,
        hessian,
    )
    expected_gradient = gradient.reshape(-1, 3) @ recovered_rotation
    transform = np.kron(np.eye(3), recovered_rotation.T)
    expected_hessian = transform @ hessian @ transform.T
    assert np.allclose(rotated_gradient, expected_gradient.reshape(-1))
    assert rotated_hessian is not None
    assert np.allclose(rotated_hessian, expected_hessian)


def test_aligned_cartesian_displacement_preserves_internal_distortion():
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    distorted = reference.copy()
    distorted[1, 0] += 0.1

    displacement = aligned_cartesian_displacement(reference, distorted)

    assert np.linalg.norm(displacement) > 0.0
    assert np.sqrt(np.mean(np.sum(displacement * displacement, axis=1))) < 0.1


def test_principal_axis_orientation_centers_and_diagonalizes_inertia():
    coordinates = np.asarray([[1.2, -0.7, 0.4], [2.1, 0.3, -0.2], [-0.5, 1.4, 0.8]])
    weights = np.asarray([16.0, 1.0, 2.0])
    oriented = principal_axis_orientation(coordinates, weights)

    assert np.allclose(np.average(oriented, axis=0, weights=weights), 0.0, atol=1.0e-12)
    inertia = sum(
        weight * (np.dot(row, row) * np.eye(3) - np.outer(row, row))
        for weight, row in zip(weights, oriented, strict=True)
    )
    assert np.allclose(inertia - np.diag(np.diag(inertia)), 0.0, atol=1.0e-12)
    assert np.all(np.diff(np.diag(inertia)) >= -1.0e-12)


def test_principal_axis_frame_returns_consistent_proper_rotation():
    coordinates = np.asarray([[0.2, 0.1, -0.3], [1.4, -0.2, 0.5], [-0.4, 1.1, 0.2]])
    weights = np.asarray([8.0, 1.0, 1.0])
    oriented, rotation = principal_axis_frame(coordinates, weights)
    center = np.average(coordinates, axis=0, weights=weights)

    assert np.isclose(np.linalg.det(rotation), 1.0)
    assert np.allclose((coordinates - center) @ rotation, oriented)


def test_rotation_chart_rebase_preserves_value_and_local_tangent():
    base = np.asarray([0.8, -0.35, 0.55])
    assert np.allclose(
        rotation_vector_from_matrix(rotation_matrix_from_vector(base)),
        base,
        atol=1.0e-12,
    )
    chart = RotationChart.identity().rebase(base)
    assert np.allclose(chart.value(np.zeros(3)), base, atol=1.0e-12)

    local = np.asarray([2.0e-5, -3.0e-5, 1.0e-5])
    composed = rotation_vector_from_matrix(
        rotation_matrix_from_vector(local) @ rotation_matrix_from_vector(base)
    )
    assert np.allclose(chart.value(local), composed, atol=2.0e-9)


def test_analytic_rotation_composition_jacobian_matches_diagnostic_difference():
    base = np.asarray([0.8, -0.35, 0.55])
    analytic = rotation_composition_jacobian(base)
    diagnostic = np.zeros((3, 3), dtype=float)
    base_matrix = rotation_matrix_from_vector(base)
    step = 1.0e-6
    for axis in range(3):
        delta = np.zeros(3, dtype=float)
        delta[axis] = step
        plus = rotation_vector_from_matrix(rotation_matrix_from_vector(delta) @ base_matrix)
        minus = rotation_vector_from_matrix(rotation_matrix_from_vector(-delta) @ base_matrix)
        diagnostic[:, axis] = (plus - minus) / (2.0 * step)

    assert np.max(np.abs(analytic - diagnostic)) < 2.0e-10


def test_single_atom_alignment_keeps_physical_translation():
    before = np.array([[0.0, 0.0, 0.0]])
    after = np.array([[0.2, -0.1, 0.3]])

    assert np.allclose(aligned_cartesian_displacement(before, after), after - before)


def test_manifest_schema(tmp_path):
    manifest = build_run_manifest(workflow="smoke", status="completed", run_dir=tmp_path)
    assert manifest.schema_version == ORACLE_MANIFEST_SCHEMA
    assert manifest.framework == MATRIX_MANIFEST_FRAMEWORK
    assert manifest.matrix_version
    assert manifest.to_dict()["workflow"] == "smoke"


def test_run_manifest_records_command_version_and_xyzin_sections(tmp_path):
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0 0 0",
                "",
                "#BASIC",
                "SCHEMA oracle.xyz.basic.v1",
                "",
                "#GIC",
                "SCHEMA oracle.xyz.gic.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = build_run_manifest(
        workflow="smith",
        status="completed",
        run_dir=tmp_path,
        inputs={"xyzin": xyzin},
        command=("matrix", "smith", "build", str(xyzin)),
        backend={"executable": "/usr/bin/gicforge"},
    ).to_dict()

    assert manifest["framework"] == "MATRIX"
    assert manifest["matrix_version"]
    assert manifest["command"] == ["matrix", "smith", "build", str(xyzin)]
    assert manifest["xyzin_sections"] == {"xyzin": ["BASIC", "GIC"]}
    assert manifest["external_backends"]["executable"] == "/usr/bin/gicforge"


def test_tool_contract_registry_records_standalone_sections_and_future_names():
    contracts = {contract.key: contract for contract in tool_contracts()}

    assert PLANNED_FRAMEWORK_NAME == "MATRIX"
    assert PLANNED_FRAMEWORK_EXPANSION == (
        "Molecular Analysis Toolkit for Reusable Integrated eXperiments"
    )
    assert contracts["import"].display_name == "ORACLE import adapters"
    assert contracts["import"].planned_name == "ORACLE import"
    assert contracts["link"].display_name == "LINK"
    assert contracts["link"].expanded_name == (
        "Level-aware Internal-coordinate Network for Kinetics and optimization"
    )
    assert contracts["oracle"].display_name == "ORACLE perception"
    assert contracts["oracle"].owned_sections == (
        "SYMMETRY",
        "TOPOLOGY",
        "AROMATICITY",
        "SYNTHONS",
        "PRIMITIVES",
        "ACCURACY_LADDER_REFINEMENT",
    )
    assert "PIC_SOURCE" in contracts["oracle"].owned_capabilities
    assert "GEOMETRY_CORRECTIONS" in contracts["oracle"].owned_capabilities
    assert contracts["qm_adapters"].display_name == "QM adapters"
    assert "CARTESIAN_HESSIAN" in contracts["qm_adapters"].owned_sections
    assert "PROPERTIES" in contracts["qm_adapters"].owned_sections
    assert contracts["gicforge"].planned_name == "SMITH"
    assert contracts["gicforge"].expanded_name == (
        "Symmetry-Mapped Internal-coordinate Template Handler"
    )
    assert contracts["gicforge"].produced_sections == ("GIC", "SYCART")
    assert contracts["gicforge"].consumed_artifacts == ("matrix.xyz.primitives.v2",)
    assert "SONIC_VISUALIZATION" in contracts["gicforge"].owned_capabilities
    assert "COORDINATE_MOTION" not in contracts["gicforge"].owned_capabilities
    assert contracts["architect"].current_package == "matrix-architect / matrix-zaff"
    assert "matrix.zaff.force_field.v1" in contracts["architect"].produced_artifacts
    assert "ZAFF_RUNTIME_HANDOFF" in contracts["architect"].owned_capabilities
    assert "FORCE_FIELD_EGH_RUNTIME" not in contracts["architect"].owned_capabilities
    assert "B_MATRIX_FIRST_DERIVATIVE" in contracts["architect"].owned_capabilities
    assert "HESSIAN_COORDINATE_TRANSFORMATION" in contracts["architect"].owned_capabilities
    assert "matrix.zaff.force_field.v1" in contracts["link"].consumed_artifacts
    assert "SENTINEL_EVALUATION_BRIDGE" in contracts["link"].owned_capabilities
    assert "TRANSITION_STATE_OPTIMIZATION" in contracts["link"].owned_capabilities
    assert "GENETIC_PES_SELECTION" in contracts["sentinel"].owned_capabilities
    assert "MONTE_CARLO_PES_SELECTION" in contracts["sentinel"].owned_capabilities
    assert "ARCHITECT_ZAFF_FIELD_PROJECTION" in contracts["trinity"].owned_capabilities
    assert "INTERNAL_TO_CARTESIAN_REALIZATION" in contracts["link"].owned_capabilities
    assert "SENTINEL_ORCHESTRATION" not in contracts["trinity"].owned_capabilities
    assert contracts["gui"].display_name == "MATRIX desktop"
    assert contracts["gui"].planned_name == "MATRIX desktop"
    assert contracts["gui"].current_package == "matrix-gui"
    assert contracts["trinity"].status == "partly-implemented"
    assert contracts["trinity"].produced_sections == ("GF_PED", "DVR", "VPT2_VCI")
    assert contracts["link"].status == "implemented"
    assert contracts["link"].owned_sections == ("LINK",)
    assert contracts["link"].produced_sections == ("LINK",)
    assert "ROTATIONAL_SPECTRUM" in contracts["rovib"].produced_sections
    assert contracts["kinetics"].status == "single-reaction"
    assert contracts["kinetics"].produced_sections == ("KINETICS",)
    assert tool_contract("babel").key == "import"
    assert tool_contract("preprocess").key == "import"
    assert tool_contract("gaussian").key == "qm_adapters"
    assert tool_contract("qm-jobs").key == "qm_adapters"
    assert tool_contract("properties").key == "qm_adapters"
    assert tool_contract("SMITH").key == "gicforge"
    assert tool_contract("SMITH").key == "gicforge"
    assert tool_contract("ORACLE").key == "oracle"
    assert tool_contract("ZAFF").key == "architect"
    assert tool_contract("ARCHITECT").key == "architect"
    assert "TRINITY" in tool_contract_markdown_table()


def test_nano_matrix_scientific_contract_is_global_and_explicit():
    from matrix_core import nano_matrix_scientific_contract

    contract = nano_matrix_scientific_contract()
    assert contract["schema"] == "nano-matrix.scientific-contract.v1"
    keys = {item["key"] for item in contract["invariants"]}
    assert {
        "CONTINUOUS_PHYSICS",
        "ASYMPTOTIC_CORRECTNESS",
        "NO_TOPOLOGICAL_DISCONTINUITIES",
        "SINGLE_SCIENTIFIC_OWNER",
        "BACKEND_EQUIVALENCE",
    } <= keys


def test_architect_is_the_unique_zaff_constructor_and_serializer():
    contracts = tool_contracts()

    artifact_producers = [
        contract.key
        for contract in contracts
        if "matrix.zaff.force_field.v1" in contract.produced_artifacts
    ]
    construction_owners = [
        contract.key
        for contract in contracts
        if "ZAFF_FORCE_FIELD_CONSTRUCTION" in contract.owned_capabilities
    ]

    assert artifact_producers == ["architect"]
    assert construction_owners == ["architect"]


def test_tool_contract_readiness_checks_required_xyzin_sections(tmp_path):
    path = tmp_path / "molecule.xyzin"
    path.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0.0 0.0 0.0",
                "",
                "#BASIC",
                "SCHEMA oracle.xyz.basic.v1",
                "",
                "#ROTATIONAL",
                "SCHEMA oracle.xyz.rotational.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    thermo = tool_contract_readiness(path, "thermo")
    gf = tool_contract_readiness(path, "gf")

    assert thermo.ready
    assert thermo.missing_required_sections == ()
    assert not gf.ready
    assert gf.missing_required_sections == ("GIC", "CARTESIAN_HESSIAN")


def test_shared_diagonalizer_solves_symmetric_matrices_and_subsets():
    import numpy as np

    matrix = np.array([[2.0, 0.25], [0.25, 3.0]], dtype=float)

    result = diagonalize_hermitian(matrix, backend="numpy")
    values, vectors = eigh_arrays(matrix, backend="numpy")
    subset = eigvalsh_array(matrix, backend="numpy", subset_by_index=(0, 0))

    expected_values, _expected_vectors = np.linalg.eigh(matrix)
    assert result.backend == "numpy"
    assert result.device == "cpu"
    assert np.allclose(result.eigenvalues, expected_values)
    assert np.allclose(values, expected_values)
    assert np.allclose(matrix @ vectors, vectors @ np.diag(values))
    assert np.allclose(subset, expected_values[:1])
    assert any(
        backend.name == "numpy" and backend.available
        for backend in available_diagonalizer_backends()
    )


def test_diagonalizer_auto_avoids_gpu_probe_for_small_matrices(monkeypatch):
    from matrix_numerics import diagonalizer

    seen = []

    def fake_backend_by_name(name):
        seen.append(name)
        available = name in {"scipy", "numpy"}
        return diagonalizer.DiagonalizerBackend(name, available, device="cpu")

    monkeypatch.delenv("MATRIX_DIAGONALIZER_BACKEND", raising=False)
    monkeypatch.setenv("MATRIX_DIAGONALIZER_GPU_MIN_SIZE", "128")
    monkeypatch.setattr(diagonalizer, "_backend_by_name", fake_backend_by_name)

    backend = diagonalizer.best_diagonalizer_backend((2, 2))

    assert backend.name == "numpy"
    assert seen == ["numpy"]


def test_basic_section_writer_preserves_other_sections(tmp_path):
    path = tmp_path / "molecule.xyzin"
    path.write_text("1\nh\nH 0 0 0\n\n#GIC\nSCHEMA oracle.xyz.gic.v1\n", encoding="utf-8")

    write_basic_section(path, BasicSection(charge=1, multiplicity=2, point_group="C1"))
    lines = path.read_text(encoding="utf-8").splitlines()
    parsed = read_basic_section(path)

    assert parsed.charge == 1
    assert parsed.multiplicity == 2
    assert section_content(lines, "GIC")[0] == "SCHEMA oracle.xyz.gic.v1"


def test_section_replacement_preserves_other_sections(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0 0 0",
                "H 0 0 1",
                "H 0 1 0",
                "",
                "#TOPOLOGY",
                "SCHEMA oracle.xyz.topology.v1",
                "BOND 1 2",
                "",
                "#GIC",
                "SCHEMA oracle.xyz.gic.v1",
                "OLD true",
                "",
                "#MORPHEUS",
                "SCHEMA oracle.xyz.morpheus.v1",
                "STATUS draft",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    replace_section(path, "GIC", ["SCHEMA oracle.xyz.gic.v1", "UPDATED true"])
    lines = path.read_text(encoding="utf-8").splitlines()

    assert section_content(lines, "TOPOLOGY") == [
        "SCHEMA oracle.xyz.topology.v1",
        "BOND 1 2",
        "",
    ]
    assert section_content(lines, "GIC") == [
        "SCHEMA oracle.xyz.gic.v1",
        "UPDATED true",
    ]
    assert section_content(lines, "MORPHEUS") == [
        "SCHEMA oracle.xyz.morpheus.v1",
        "STATUS draft",
    ]


def test_isotopologue_records_write_oracle_schema_and_validate():
    records = (
        XyzinIsotopologueRecord(
            label="parent",
            rotational_MHz=(1000.0, 800.0, 600.0),
        ),
        XyzinIsotopologueRecord(
            label="D2",
            substitutions={2: 2},
            rotational_MHz=(990.0, 790.0, 590.0),
            deltavib_MHz=(0.1, 0.2, 0.3),
        ),
    )

    lines = xyzin_isotopologue_section_lines(records)
    assert lines[0] == f"SCHEMA {ORACLE_XYZ_ISOTOPOLOGUES_SCHEMA}"
    parsed = parse_xyzin_isotopologue_records(lines)

    assert parsed == records
    assert validate_xyzin_isotopologue_records(parsed, atom_count=3, require_rotational=True) == ()


def test_replace_xyz_block_preserves_sections_after_avogadro_edit(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "2",
                "old",
                "H 0 0 0",
                "H 0 0 1",
                "",
                "#SMILES",
                "[H][H]",
                "",
                "#TOPOLOGY",
                "SCHEMA oracle.xyz.topology.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    replace_xyz_block(path, ["2", "edited in Avogadro", "H 0 0 0", "H 0 0 2"])
    lines = path.read_text(encoding="utf-8").splitlines()

    assert lines[:4] == ["2", "edited in Avogadro", "H 0 0 0", "H 0 0 2"]
    assert section_content(lines, "SMILES") == ["[H][H]", ""]
    assert section_content(lines, "TOPOLOGY") == ["SCHEMA oracle.xyz.topology.v1"]
