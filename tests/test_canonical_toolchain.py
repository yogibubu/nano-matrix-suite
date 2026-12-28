from __future__ import annotations

from pathlib import Path
import json
import shutil

import numpy as np

import pytest

from matrix_core import (
    build_toolchain_plan,
    record_toolchain_stage,
    toolchain_artifact,
    toolchain_readiness,
    validate_toolchain_plan,
)


def test_toolchain_binds_installed_protocols_and_rejects_changed_source(tmp_path: Path) -> None:
    source = tmp_path / "water.xyz"
    source.write_text("3\nwater\nO 0 0 0\nH 0 1 0\nH 1 0 0\n")
    plan = build_toolchain_plan([
        toolchain_artifact(source, schema="matrix.keymaker.source.v1", owner="KEYMAKER")
    ])
    assert toolchain_readiness(plan)["next_protocol"] == "switch-source-normalization.v1"

    seed = tmp_path / "seed.xyz"
    seed.write_text(source.read_text())
    updated = record_toolchain_stage(plan, [
        toolchain_artifact(seed, schema="matrix.geometry.seed.v1", owner="SWITCH")
    ])
    assert toolchain_readiness(updated)["next_protocol"] == "oracle-perception.v1"
    seed.write_text("changed\n")
    with pytest.raises(ValueError, match="identity changed"):
        validate_toolchain_plan(updated)


def test_additive_keymaker_protocol_keeps_prior_frozen_plan_valid(tmp_path: Path) -> None:
    from matrix_core.canonical_toolchain import _digest

    source = tmp_path / "water.xyz"
    source.write_text("3\nwater\nO 0 0 0\nH 0 1 0\nH 1 0 0\n")
    plan = build_toolchain_plan([
        toolchain_artifact(source, schema="matrix.keymaker.source.v1", owner="KEYMAKER")
    ])
    plan["library_sha256"] = "180f2547d3150e71484dabc78bd2b744466a3c013d4d336bb1f87bc195e9855c"
    plan["plan_sha256"] = _digest({key: value for key, value in plan.items() if key not in {"records", "plan_sha256"}})
    assert validate_toolchain_plan(plan)["library_sha256"] == plan["library_sha256"]


def test_toolchain_rejects_forged_protocol_and_missing_stage_inputs(tmp_path: Path) -> None:
    source = tmp_path / "water.xyz"
    source.write_text("3\nwater\nO 0 0 0\nH 0 1 0\nH 1 0 0\n")
    plan = build_toolchain_plan([
        toolchain_artifact(source, schema="matrix.keymaker.source.v1", owner="KEYMAKER")
    ])
    plan["stages"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="plan identity changed"):
        validate_toolchain_plan(plan)

    valid = build_toolchain_plan([
        toolchain_artifact(source, schema="matrix.keymaker.source.v1", owner="KEYMAKER")
    ])
    with pytest.raises(ValueError, match="required outputs"):
        record_toolchain_stage(valid, [])


def test_real_switch_oracle_smith_handoff_and_keymaker_resident_evaluators(tmp_path: Path) -> None:
    from matrix_chem import read_geometry, read_oracle_coordinate_atlas_contract, read_oracle_sonic_contract
    from matrix_gui.keymaker_cli import run
    from matrix_oracle.keymaker_handoff import analyze_and_freeze
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.definition import write_gicforge_build_sections
    from matrix_switch.keymaker_handoff import normalize_source

    source = tmp_path / "water.xyz"
    source.write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    seed = normalize_source(source, tmp_path / "seed.xyz")
    xyzin = analyze_and_freeze(seed, tmp_path / "water.xyzin")
    assert read_oracle_sonic_contract(xyzin).schema == "matrix.oracle_sonic_contract.v2"
    assert read_oracle_coordinate_atlas_contract(xyzin).schema == "matrix.oracle.coordinate_atlas.v3"

    plan = build_toolchain_plan([
        toolchain_artifact(source, schema="matrix.keymaker.source.v1", owner="KEYMAKER")
    ])
    plan = record_toolchain_stage(plan, [
        toolchain_artifact(seed, schema="matrix.geometry.seed.v1", owner="SWITCH")
    ])
    plan = record_toolchain_stage(plan, [
        toolchain_artifact(xyzin, schema="matrix.oracle.contract.v1", owner="ORACLE"),
        toolchain_artifact(xyzin, schema="matrix.oracle.enriched_xyzin.v1", owner="ORACLE"),
        toolchain_artifact(xyzin, schema="oracle.sonic.contract.v2", owner="ORACLE"),
    ])
    smith_xyzin = tmp_path / "smith.xyzin"
    shutil.copy2(xyzin, smith_xyzin)
    write_gicforge_build_sections(smith_xyzin, symmetrize=True)
    assert read_gic_definition_from_xyzin(smith_xyzin).contract_schema_version == "oracle.xyz.gic.v1"
    plan = record_toolchain_stage(plan, [
        toolchain_artifact(smith_xyzin, schema="matrix.smith.definition.v1", owner="SMITH")
    ])
    assert toolchain_readiness(plan)["next_protocol"] == "link-minimum-optimization.v1"

    fast = tmp_path / "fast.json"
    assert run([
        "--fast-xtb-evaluate", "--resident-input", str(seed),
        "--resident-output", str(fast),
    ]) == 0
    result = json.loads(fast.read_text())
    assert result["calculator"] == "matrix_gfn2.GFN2Calculator"
    assert result["converged"] is True
    assert np.isfinite(result["energy_hartree"])
    assert np.asarray(result["gradient_hartree_per_bohr"]).shape == (3, 3)
    assert result["charge_model"] == "GFN2-SCC"
    assert "APOC" in result["observable_source"]
    assert np.asarray(result["bond_orders"]).shape == (3, 3)
    from matrix_gfn2 import GFN2Calculator

    native = GFN2Calculator(("O", "H", "H")).evaluate(read_geometry(seed).coordinates_angstrom)
    np.testing.assert_allclose(result["charges_electron"], native.charges_electron)
    np.testing.assert_allclose(result["bond_orders"], np.asarray(native.bond_orders))
    assert "cm5_charges" not in result

    sf_tda = tmp_path / "sf-tda.json"
    assert run([
        "--sf-tda-evaluate", "--resident-input", str(seed),
        "--resident-output", str(sf_tda), "--resident-charge", "1",
        "--resident-multiplicity", "2", "--sf-tda-roots", "2",
    ]) == 0
    excited = json.loads(sf_tda.read_text())
    assert excited["converged"] is True
    assert len(excited["total_energies_hartree"]) == 2
    assert len(excited["scientific_contract_sha256"]) == 64

    optimized = tmp_path / "sf-tda-optimization.json"
    assert run([
        "--sf-tda-optimize", "--resident-input", str(smith_xyzin),
        "--resident-output", str(optimized), "--resident-charge", "1",
        "--resident-multiplicity", "2", "--sf-tda-roots", "3",
        "--sf-tda-max-steps", "1",
    ]) == 0
    optimization = json.loads(optimized.read_text())
    assert optimization["keymaker_protocol"]["protocol_id"] == "link-sf-tda-optimization.v1"
    assert len(optimization["scientific_contract_sha256"]) == 64


def test_keymaker_runs_canonical_foundation_with_immutable_stage_files(tmp_path: Path) -> None:
    from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline

    source = tmp_path / "water.xyz"
    source.write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    pipeline = KeymakerPipeline(tmp_path / "project")
    pipeline.prepare_canonical_toolchain(molecular_source=source)
    status = pipeline.run_canonical_foundation()
    assert status["next_protocol"] == "link-minimum-optimization.v1"
    assert pipeline.run_canonical_foundation() == status
    plan = validate_toolchain_plan(json.loads(pipeline.canonical_toolchain_path.read_text()))
    assert [item["protocol_id"] for item in plan["records"]] == [
        "switch-source-normalization.v1",
        "oracle-perception.v1",
        "sonic-soop-default.v1",
    ]
    assert plan["records"][1]["outputs"][0]["path"] != plan["records"][2]["outputs"][0]["path"]


def test_keymaker_cli_exposes_canonical_foundation_and_status(tmp_path: Path, capsys) -> None:
    from matrix_gui.keymaker_cli import run

    source = tmp_path / "water.xyz"
    source.write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    project = tmp_path / "project"
    assert run([
        "--canonical-foundation", "--project-root", str(project),
        "--structure", str(source),
    ]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["next_protocol"] == "link-minimum-optimization.v1"
    assert run(["--canonical-status", "--project-root", str(project)]) == 0
    assert json.loads(capsys.readouterr().out) == first
    assert run([
        "--canonical-foundation", "--project-root", str(project),
        "--structure", str(source),
    ]) == 0
    assert json.loads(capsys.readouterr().out) == first
    another = tmp_path / "another.xyz"
    another.write_text("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n")
    assert run([
        "--canonical-foundation", "--project-root", str(project),
        "--structure", str(another),
    ]) == 1
    assert "already frozen" in capsys.readouterr().out
    assert run(["--canonical-link-minimum", "--project-root", str(project)]) == 0
    linked = json.loads(capsys.readouterr().out)
    assert linked["next_protocol"] == "apoc-electronic-analysis.v1"
    assert linked["missing"] == ["matrix.qm.apoc_source.v1"]
    plan = validate_toolchain_plan(json.loads((project / "state" / "keymaker-canonical-toolchain.json").read_text()))
    output = json.loads(Path(plan["records"][3]["outputs"][1]["path"]).read_text())
    assert output["optimizer"]["converged"] is True
    assert output["native_observables"]["charge_model"] == "GFN2-SCC"
    assert np.asarray(output["native_observables"]["bond_orders"]).shape == (3, 3)


def test_keymaker_explains_native_gfn2_observable_policy(capsys) -> None:
    from matrix_gui.keymaker_cli import run

    assert run(["--explain-protocol", "fast_xtb"]) == 0
    policy = json.loads(capsys.readouterr().out)["backend_policy"]
    assert "SCC charges" in policy
    assert "native bond orders" in policy
    assert "without APOC/CM5 recomputation" in policy


def test_canonical_apoc_uses_separate_frozen_qm_source(tmp_path: Path, capsys) -> None:
    pytest.importorskip("pyscf")
    from matrix_apoc.service import analyze_source
    from matrix_chem import write_xyz
    from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline

    fchk = Path(__file__).parent / "fixtures" / "gf" / "h2o.fchk"
    reference = analyze_source(fchk)
    source = write_xyz(
        tmp_path / "water.xyz", reference.geometry.atoms,
        reference.geometry.coordinates_angstrom, comment="FCHK water", precision=15,
    )
    pipeline = KeymakerPipeline(tmp_path / "project")
    pipeline.prepare_canonical_toolchain(
        molecular_source=source,
        external_artifacts=[
            toolchain_artifact(fchk, schema="matrix.qm.apoc_source.v1", owner="QM"),
            toolchain_artifact(fchk, schema="matrix.qm.hessian.v1", owner="QM"),
        ],
    )
    pipeline.run_canonical_foundation()
    pipeline.run_canonical_link_minimum()
    status = pipeline.run_canonical_apoc()
    assert status["next_protocol"] == "trinity-harmonic-field.v1"
    plan = validate_toolchain_plan(json.loads(pipeline.canonical_toolchain_path.read_text()))
    apoc = json.loads(Path(plan["records"][4]["outputs"][0]["path"]).read_text())
    assert apoc["backend"] == "Gaussian FCHK/APOC"
    assert apoc["charge_model"] == "CM5"
    linked = json.loads(Path(plan["records"][3]["outputs"][1]["path"]).read_text())
    assert linked["native_observables"]["charge_model"] == "GFN2-SCC"
    fake_harmonic = tmp_path / "fake-harmonic.json"
    fake_harmonic.write_text(json.dumps({"schema": "matrix.trinity.harmonic_field.v1"}))
    with pytest.raises(ValueError, match="TRINITY harmonic field"):
        record_toolchain_stage(plan, [toolchain_artifact(
            fake_harmonic, schema="matrix.trinity.harmonic_field.v1", owner="TRINITY"
        )])
    from matrix_gui.keymaker_cli import run

    assert run([
        "--canonical-trinity-harmonic", "--project-root", str(tmp_path / "project")
    ]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["next_protocol"] == "trinity-selective-anharmonic-field.v1"
    plan = validate_toolchain_plan(json.loads(pipeline.canonical_toolchain_path.read_text()))
    harmonic = json.loads(Path(plan["records"][5]["outputs"][0]["path"]).read_text())
    assert harmonic["primitive_rank"] == harmonic["vibrational_rank"] == 3
    assert harmonic["roundtrip_max_abs_hartree_per_bohr2"] < 1.0e-6
    Path(plan["records"][5]["outputs"][0]["path"]).write_text(
        json.dumps({**harmonic, "primitive_rank": 2})
    )
    with pytest.raises(ValueError, match="identity changed"):
        validate_toolchain_plan(plan)


@pytest.mark.parametrize("architect_model", [None, "gfn2_residual"])
def test_canonical_cached_msr_route_reaches_morpheus_without_claiming_anharmonic_field(
    tmp_path: Path, capsys, architect_model: str | None,
) -> None:
    pytest.importorskip("pyscf")
    from matrix_apoc.service import analyze_source
    from matrix_chem import write_xyz
    from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline

    fchk = Path(__file__).parent / "fixtures" / "gf" / "h2o.fchk"
    geometry = analyze_source(fchk).geometry
    source = write_xyz(
        tmp_path / "water.xyz", geometry.atoms, geometry.coordinates_angstrom,
        comment="frozen FCHK water", precision=15,
    )
    msr = tmp_path / "water.msr"
    lines = ["#m coordinate=cartesian structure=re source=DPCS3", "#d niso=3", ""]
    lines.extend(
        f"{atom} {x:.12f} {y:.12f} {z:.12f}"
        for atom, (x, y, z) in zip(
            geometry.atoms, geometry.coordinates_angstrom, strict=True
        )
    )
    lines.extend([
        "", "1", "16", "1", "", "2", "16", "1", "", "1", "16", "2", "",
        "bexp",
        "822180.189172425 437776.592728178 285669.514220614",
        "694359.880378719 273873.309148471 196405.824791153",
        "694235.688276868 273922.302455036 196421.080030022",
        "", "dbvib", "0 0 0", "0 0 0", "0 0 0",
        "", "weights", "1 1 1", "1 1 1", "1 1 1", "",
    ])
    msr.write_text("\n".join(lines), encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path / "project")
    pipeline.prepare_canonical_toolchain(
        molecular_source=source,
        external_artifacts=[
            toolchain_artifact(fchk, schema="matrix.qm.apoc_source.v1", owner="QM"),
            toolchain_artifact(fchk, schema="matrix.qm.hessian.v1", owner="QM"),
            toolchain_artifact(msr, schema="matrix.morpheus.msr_input.v1", owner="MORPHEUS"),
        ],
        include_architect=architect_model or False,
        cached_msr=True,
    )
    pipeline.run_canonical_foundation()
    pipeline.run_canonical_link_minimum()
    if architect_model == "gfn2_residual":
        assert pipeline.run_canonical_architect()["next_protocol"] == "trinity-harmonic-field.v1"
    else:
        pipeline.run_canonical_apoc()
    pipeline.run_canonical_trinity_harmonic()
    pending = validate_toolchain_plan(json.loads(pipeline.canonical_toolchain_path.read_text()))
    fake_reliability = tmp_path / "fake-reliability.json"
    fake_reliability.write_text(json.dumps({"schema": "matrix.morpheus.reliability.v1"}))
    with pytest.raises(ValueError, match="MORPHEUS cached refinement"):
        record_toolchain_stage(pending, [
            toolchain_artifact(source, schema="matrix.morpheus.refined_structure.v1", owner="MORPHEUS"),
            toolchain_artifact(fake_reliability, schema="matrix.morpheus.reliability.v1", owner="MORPHEUS"),
        ])
    from matrix_gui.keymaker_cli import run

    assert run([
        "--canonical-morpheus-msr-cached", "--project-root", str(tmp_path / "project")
    ]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["complete"] is True
    assert status["scientific_status"] == "REVIEW_REQUIRED"
    plan = validate_toolchain_plan(json.loads(pipeline.canonical_toolchain_path.read_text()))
    assert [record["protocol_id"] for record in plan["records"]][-2:] == [
        "trinity-harmonic-field.v1", "morpheus-msr-cached-refinement.v1"
    ]
    reliability = json.loads(Path(plan["records"][-1]["outputs"][1]["path"]).read_text())
    assert reliability["safety"]["policy"] == "parameter_review_required"


def test_keymaker_computed_trinity_to_morpheus_water_route(tmp_path: Path) -> None:
    """Technical handoff using one resident GFN2 E/G/H source at every stencil point."""

    pytest.importorskip("pyscf")
    from matrix_apoc.service import analyze_source
    from matrix_chem import BOHR_TO_ANGSTROM, write_xyz
    from matrix_gfn2 import GFN2Calculator
    from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline
    from matrix_oracle.keymaker_handoff import analyze_and_freeze
    from matrix_qm import CartesianHessianSection, hessian_input_from_engine, write_cartesian_hessian_section
    from matrix_smith import build_gic_b_matrix, read_gic_definition_from_xyzin
    from matrix_smith.definition import write_gicforge_build_sections
    from matrix_switch.keymaker_handoff import normalize_source
    from matrix_trinity.computed_cubic_job import (
        acquire_computed_cubic_job,
        write_computed_cubic_job,
    )
    from matrix_vpt2_vci import NormalModeQFFFitConfig

    fchk = Path(__file__).parent / "fixtures" / "gf" / "h2o.fchk"
    geometry = analyze_source(fchk).geometry
    reference = hessian_input_from_engine("gaussian", fchk)
    xyz = np.asarray(geometry.coordinates_angstrom, dtype=float)
    source = write_xyz(tmp_path / "water.xyz", geometry.atoms, xyz, precision=15)
    seed = normalize_source(source, tmp_path / "pre-seed.xyz")
    oracle = analyze_and_freeze(seed, tmp_path / "pre-oracle.xyzin")
    smith_path = tmp_path / "pre-smith.xyzin"
    shutil.copy2(oracle, smith_path)
    write_gicforge_build_sections(smith_path, symmetrize=True)
    smith = read_gic_definition_from_xyzin(smith_path)

    def b_matrix(at_xyz):
        return np.asarray(
            build_gic_b_matrix(smith, coordinates_angstrom=at_xyz).rows,
            dtype=float,
        ) * BOHR_TO_ANGSTROM

    b = b_matrix(xyz)
    assert b.shape == (3, 9)
    step_bohr = 1e-3
    b_prime = np.empty((3, 9, 9), dtype=float)
    for column in range(9):
        plus = xyz.copy().reshape(-1)
        minus = xyz.copy().reshape(-1)
        plus[column] += step_bohr * BOHR_TO_ANGSTROM
        minus[column] -= step_bohr * BOHR_TO_ANGSTROM
        b_prime[:, :, column] = (
            b_matrix(plus.reshape((3, 3))) - b_matrix(minus.reshape((3, 3)))
        ) / (2 * step_bohr)
    b_prime = 0.5 * (b_prime + b_prime.transpose(0, 2, 1))

    calculator = GFN2Calculator(geometry.atoms)
    native = calculator.evaluate(
        xyz, compute_cm5=False, compute_bond_orders=False, retain_orbitals=True
    )
    hessian = calculator.ground_state_hessian(native.orbital_state).hessian_hartree_per_bohr2

    def evaluate(at_xyz):
        row = calculator.evaluate(at_xyz, compute_cm5=False, compute_bond_orders=False)
        return row.energy_hartree, row.gradient_hartree_per_bohr

    job, qff = acquire_computed_cubic_job(
        symbols=tuple(geometry.atoms), coordinates_angstrom=xyz,
        masses_amu=reference.masses_amu, cartesian_hessian=hessian,
        b_matrix_per_bohr=b, b_prime_per_bohr2=b_prime, evaluator=evaluate,
        config=NormalModeQFFFitConfig(workers=1),
    )
    hessian_source = tmp_path / "gfn2-hessian.xyzin"
    shutil.copy2(oracle, hessian_source)
    write_cartesian_hessian_section(
        hessian_source,
        CartesianHessianSection(
            atomic_numbers=tuple(int(value) for value in reference.atomic_numbers),
            cartesian_coordinates_bohr=xyz / BOHR_TO_ANGSTROM,
            masses_amu=tuple(float(value) for value in reference.masses_amu),
            cartesian_hessian=hessian,
            source="resident MATRIX-GFN2 analytic Hessian",
        ),
    )
    hessian_artifact = toolchain_artifact(
        hessian_source, schema="matrix.qm.hessian.v1", owner="QM"
    )
    cubic_source = tmp_path / "gfn2-computed-f2-f3.json"
    write_computed_cubic_job(
        cubic_source,
        job,
        method="resident MATRIX-GFN2 analytic E/G/H",
        method_artifact_sha256=hessian_artifact["sha256"],
        hessian_sha256=hessian_artifact["sha256"],
        qff_result=qff,
    )
    msr = tmp_path / "water.msr"
    lines = ["#m coordinate=cartesian structure=re source=DPCS3", "#d niso=3", ""]
    lines.extend(
        f"{atom} {x:.12f} {y:.12f} {z:.12f}"
        for atom, (x, y, z) in zip(geometry.atoms, xyz, strict=True)
    )
    lines.extend([
        "", "1", "16", "1", "", "2", "16", "1", "", "1", "16", "2", "",
        "bexp",
        "822180.189172425 437776.592728178 285669.514220614",
        "694359.880378719 273873.309148471 196405.824791153",
        "694235.688276868 273922.302455036 196421.080030022",
        "", "dbvib", "0 0 0", "0 0 0", "0 0 0",
        "", "weights", "1 1 1", "1 1 1", "1 1 1", "",
    ])
    msr.write_text("\n".join(lines), encoding="utf-8")

    pipeline = KeymakerPipeline(tmp_path / "project")
    from matrix_gui.keymaker_cli import run

    assert run([
        "--canonical-foundation", "--project-root", str(pipeline.root),
        "--structure", str(source),
        "--canonical-apoc-source", str(fchk),
        "--canonical-hessian-source", str(hessian_source),
        "--canonical-msr-source", str(msr),
        "--canonical-msr-computed",
        "--canonical-computed-cubic-job", str(cubic_source),
    ]) == 0
    pipeline.run_canonical_link_minimum()
    pipeline.run_canonical_apoc()
    pipeline.run_canonical_trinity_harmonic()
    assert run(["--canonical-trinity-selective", "--project-root", str(pipeline.root)]) == 0
    assert pipeline.canonical_toolchain_status()["next_protocol"] == "morpheus-semiexperimental-refinement.v1"
    assert run(["--canonical-morpheus-computed", "--project-root", str(pipeline.root)]) == 0
    status = pipeline.canonical_toolchain_status()
    assert status["complete"] is True
    plan = validate_toolchain_plan(json.loads(pipeline.canonical_toolchain_path.read_text()))
    reliability = json.loads(Path(plan["records"][-1]["outputs"][1]["path"]).read_text())
    assert reliability["computed_field_sha256"] == plan["records"][-2]["outputs"][0]["sha256"]
    assert reliability["status"] in {"CERTIFIED", "REVIEW_REQUIRED"}
    from matrix_morpheus import read_observations

    corrected = read_observations(Path(reliability["corrected_observations"]["path"]))
    assert len(corrected) == 3
    assert all("TRINITY" in row.correction.source for row in corrected)
    assert all(any(abs(value) > 1.0 for value in row.correction.as_tuple()) for row in corrected)


def test_canonical_architect_installs_fitted_geminal_field(tmp_path: Path) -> None:
    pytest.importorskip("pyscf")
    from matrix_apoc.service import analyze_source
    from matrix_architect.model import load_force_field
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_chem import write_xyz
    from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline

    fchk = Path(__file__).parent / "fixtures" / "gf" / "h2o.fchk"
    analysis = analyze_source(fchk)
    source = write_xyz(
        tmp_path / "water.xyz", analysis.geometry.atoms,
        analysis.geometry.coordinates_angstrom, precision=15,
    )
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps(compile_zaff_seed_model(
        analysis.geometry.atoms, analysis.geometry.coordinates_angstrom,
        analysis.observables.cm5_charges,
    )))
    assert [item["force_constant_hartree_per_bohr2"] for item in json.loads(seed.read_text())["geminal_xh_couplings"]] == [0.0]
    pipeline = KeymakerPipeline(tmp_path / "project")
    pipeline.prepare_canonical_toolchain(
        molecular_source=source,
        external_artifacts=[
            toolchain_artifact(fchk, schema="matrix.qm.apoc_source.v1", owner="QM"),
            toolchain_artifact(fchk, schema="matrix.qm.hessian.v1", owner="QM"),
            toolchain_artifact(seed, schema="matrix.zaff.field.v1", owner="ARCHITECT"),
        ],
        include_architect=True,
    )
    pipeline.run_canonical_foundation()
    pipeline.run_canonical_link_minimum()
    pipeline.run_canonical_apoc()
    status = pipeline.run_canonical_architect()
    assert status["next_protocol"] == "trinity-harmonic-field.v1"
    plan = validate_toolchain_plan(json.loads(pipeline.canonical_toolchain_path.read_text()))
    outputs = plan["records"][5]["outputs"]
    assert {item["schema"] for item in outputs} == {
        "matrix.architect.zaff_geminal_coupled_harmonic_fit.v1",
        "matrix.zaff.force_field.v1",
    }
    field = load_force_field(next(item["path"] for item in outputs if item["schema"] == "matrix.zaff.force_field.v1"))
    assert len(field.geminal_xh_couplings) == 1


def test_architect_diagonal_fit_accepts_molecular_primitive_rank(tmp_path: Path) -> None:
    pytest.importorskip("pyscf")
    from matrix_apoc.service import analyze_source
    from matrix_architect.diagonal_harmonic import (
        DiagonalHarmonicFitRequest, fit_diagonal_harmonic_zaff,
    )
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_core import load_keymaker_protocol_library

    fchk = Path(__file__).parent / "fixtures" / "gf" / "h2o.fchk"
    analysis = analyze_source(fchk)
    primitive = tmp_path / "primitive.json"
    primitive.write_text(json.dumps({
        "coordinates": {"R": [[1, 2], [2, 3]], "A": [[1, 2, 3]], "SOOP": []}
    }))
    charges = tmp_path / "cm5.json"
    charges.write_text(json.dumps({
        "raw_cm5_charges_e": analysis.observables.cm5_charges.tolist()
    }))
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps(compile_zaff_seed_model(
        analysis.geometry.atoms, analysis.geometry.coordinates_angstrom,
        analysis.observables.cm5_charges,
    )))
    protocol = load_keymaker_protocol_library().resolve("zaff-diagonal-harmonic-fit.v1")
    result = fit_diagonal_harmonic_zaff(DiagonalHarmonicFitRequest(
        hessian_path=fchk, primitive_manifest_path=primitive, cm5_path=charges,
        zaff_seed_path=seed, output_path=tmp_path / "fit.json",
        protocol_manifest=protocol.to_dict(), protocol_sha256=protocol.sha256,
        engine="gaussian",
    ))
    assert result["status"] == "COMPLETED"
    assert result["primitive_count"] == result["primitive_rank"] == 3
    assert result["excluded_large_amplitude_modes"] == []
    from matrix_core.canonical_toolchain import _verify_architect_fit

    assert result["pareto"]["acceptance_reached"] is False
    with pytest.raises(ValueError, match="not eligible"):
        _verify_architect_fit(tmp_path / "fit.json", protocol.sha256)


@pytest.mark.parametrize('seed_source', ('canonical', 'archived_19040caa5'))
def test_architect_water_mp2_reference_keeps_bending_mode_in_fit(tmp_path: Path, seed_source: str) -> None:
    from matrix_architect.diagonal_harmonic import (
        DiagonalHarmonicFitRequest, _normal_modes, fit_diagonal_harmonic_zaff,
    )
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_chem import write_xyz
    from matrix_core import load_keymaker_protocol_library
    from matrix_qm import CartesianHessianSection, write_cartesian_hessian_section
    from matrix_trinity import transform_cartesian_hessian
    from matrix_zaff.seed_runtime import BOHR_TO_ANGSTROM

    root = Path(__file__).resolve().parents[1]
    reference = json.loads((root / "data/lcb26/harmonic/MP2_def2-TZVP/water.json").read_text())
    electronic = json.loads((root / "data/lcb26/enriched/PCS2/water.cm5_mayer.json").read_text())
    assert reference["atoms"] == electronic["atoms"] == ["H", "O", "H"]
    coordinates = np.asarray(reference["mp2_optimized_coordinates_angstrom_in_lcb26_frame"])
    masses = np.asarray(reference["masses_amu"])
    hessian = np.asarray(reference["cartesian_hessian"]["values"]).reshape(9, 9)
    manifest = {"coordinates": {"R": [[1, 2], [2, 3]], "A": [[1, 2, 3]], "SOOP": []}}
    transformed = transform_cartesian_hessian(
        hessian, coordinates / BOHR_TO_ANGSTROM, masses, manifest,
    )
    frequencies, modes = _normal_modes(
        hessian, masses, transformed.redundant_hessian.vibrational_basis,
    )
    np.testing.assert_allclose(frequencies, reference["harmonic_frequencies_cm-1"], atol=0.02)
    internal = transformed.b_matrix @ (modes / np.sqrt(np.repeat(masses, 3))[:, None])
    assert abs(internal[2, 0]) > 10 * max(abs(internal[0, 0]), abs(internal[1, 0]))
    assert internal[0, 1] * internal[1, 1] > 0  # symmetric stretch
    assert internal[0, 2] * internal[1, 2] < 0  # antisymmetric stretch

    xyzin = write_xyz(tmp_path / "water.xyzin", reference["atoms"], coordinates)
    write_cartesian_hessian_section(xyzin, CartesianHessianSection(
        atomic_numbers=(1, 8, 1),
        cartesian_coordinates_bohr=coordinates / BOHR_TO_ANGSTROM,
        masses_amu=tuple(masses), cartesian_hessian=hessian,
        harmonic_frequencies_cm=tuple(reference["harmonic_frequencies_cm-1"]),
        source="LCB26 MP2/def2-TZVP",
    ))
    primitive = tmp_path / "primitive.json"
    primitive.write_text(json.dumps(manifest))
    charges = np.asarray(electronic["cm5_raw_e"])
    cm5 = tmp_path / "cm5.json"
    cm5.write_text(json.dumps({"raw_cm5_charges_e": charges.tolist()}))
    seed = tmp_path / "seed.json"
    if seed_source == 'archived_19040caa5':
        seed.write_bytes((root/'tests/fixtures/zaff/water-legacy-seed-19040caa5.json').read_bytes())
        diagonal_reference, coupling_reference = 49.8194688, -0.01700307
    else:
        seed.write_text(json.dumps(compile_zaff_seed_model(reference["atoms"], coordinates, charges)))
        diagonal_reference, coupling_reference = 47.866680287557095, -0.01633603435011309
    stationarity_geometry = write_xyz(
        tmp_path / "water_stationarity.xyzin",
        reference["atoms"],
        coordinates + np.array([[0.001, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -0.001]]),
    )
    protocol = load_keymaker_protocol_library().resolve("zaff-diagonal-harmonic-fit.v1")
    fit = fit_diagonal_harmonic_zaff(DiagonalHarmonicFitRequest(
        hessian_path=xyzin, primitive_manifest_path=primitive, cm5_path=cm5,
        zaff_seed_path=seed, output_path=tmp_path / "fit.json",
        stationarity_geometry_path=stationarity_geometry,
        protocol_manifest=protocol.to_dict(), protocol_sha256=protocol.sha256,
        engine="xyzin",
    ))
    assert fit["excluded_large_amplitude_modes"] == []
    assert fit["ordinary_mode_metrics"]["rms_error_cm-1"] == pytest.approx(diagonal_reference, abs=0.01)
    assert fit["mode_overlap"]["mean_assigned_overlap"] == pytest.approx(0.9988614, abs=0.001)
    assert fit["pareto"]["acceptance_reached"] is False
    assert fit["stationarity"]["geometry"] == str(stationarity_geometry)
    assert fit["stationarity"]["total_gradient_maximum_hartree_per_bohr"] < 1.0e-8

    from matrix_gui.keymaker_cli import run

    coupled = tmp_path / "coupled.json"
    assert run([
        "--fit-validate-zaff", "--zaff-model", "geminal-coupled",
        "--zaff-engine", "xyzin", "--zaff-hessian", str(xyzin),
        "--zaff-primitive-manifest", str(primitive),
        "--zaff-cm5", str(cm5), "--zaff-seed", str(seed),
        "--zaff-fit-output", str(coupled),
    ]) == 0
    coupled_fit = json.loads(coupled.read_text())
    assert coupled_fit["accepted"] is True
    assert coupled_fit["all_modes_included"] is True
    assert coupled_fit["frequency_rms_error_cm-1"] < 1.0e-6
    assert coupled_fit["mean_assigned_mode_overlap"] > 0.99
    assert len(coupled_fit["geminal_xh_couplings"]) == 1
    assert coupled_fit["geminal_xh_couplings"][0]["force_constant_hartree_per_bohr2"] == pytest.approx(coupling_reference, abs=1.0e-5)
    from matrix_architect.model import load_force_field
    fitted_field = load_force_field(coupled_fit["fitted_field"])
    assert len(fitted_field.geminal_xh_couplings) == 1
    assert fitted_field.geminal_xh_couplings[0].force_constant_hartree_per_bohr2 == pytest.approx(coupling_reference, abs=1.0e-5)
    from matrix_core.canonical_toolchain import _verify_geminal_coupled_fit

    _verify_geminal_coupled_fit(coupled, coupled_fit["protocol"]["sha256"])
    plan = build_toolchain_plan([
        toolchain_artifact(xyzin, schema="matrix.keymaker.source.v1", owner="KEYMAKER"),
    ], include_architect="geminal_coupled")
    assert plan["stages"][5]["protocol_id"] == "zaff-geminal-coupled-harmonic-fit.v1"


def test_architect_diagonal_overlap_is_advisory_after_all_mode_frequency_pass(tmp_path: Path) -> None:
    from matrix_core.canonical_toolchain import _verify_architect_fit

    protocol = "a" * 64
    result = tmp_path / "saccharin-fit.json"
    result.write_text(json.dumps({
        "schema": "matrix.architect.zaff_diagonal_harmonic_fit.v1",
        "status": "COMPLETED",
        "protocol": {"sha256": protocol},
        "excluded_large_amplitude_modes": [],
        "ordinary_mode_metrics": {"rms_error_cm-1": 7.000113, "accepted": True},
        "mode_overlap": {"mean_assigned_overlap": 0.783564, "accepted": False},
        "pareto": {"acceptance_reached": False},
    }))
    _verify_architect_fit(result, protocol)


def test_reproducible_smith_gf_trinity_lock_contract_chain(tmp_path: Path) -> None:
    """A compact cross-tool chain preserves labels, bytes and eigenvalues."""
    from hashlib import sha256

    from matrix_gf import transform_cartesian_hessian
    from matrix_rovib import read_contracted_rovib_model, solve_contracted_rovib
    from matrix_rovib.lock_contracted import build_lock_contracted_model
    from matrix_rovib.contracted_rovib import write_contracted_rovib_model
    from matrix_trinity import SonicGVPT2Result, SonicRovibrationalConstants

    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.80, 0.0, 0.0], [-0.45, 1.74, 0.0]], dtype=float
    )
    masses = np.asarray([15.9949, 1.0078, 1.0078])
    oracle_manifest = {
        "coordinates": {"R": [[1, 2], [1, 3]], "A": [[2, 1, 3]], "SOOP": []}
    }
    harmonic = transform_cartesian_hessian(
        np.eye(9) * 0.2, coordinates, masses, oracle_manifest
    )
    assert harmonic.primitive_labels == ("R(1,2)", "R(1,3)", "A(2,1,3)")

    gvpt2 = SonicGVPT2Result(
        frequencies_cm=np.asarray([100.0]), states=((0,), (1,)),
        deperturbed_cm=np.asarray([0.0, 100.0]),
        energies_cm=np.linalg.eigvalsh([[0.0, 2.0], [2.0, 100.0]]),
        fundamentals_cm=np.asarray([100.0]), resonances=(),
        blocks=({"indices": (0, 1), "hamiltonian_cm": np.asarray([[0.0, 2.0], [2.0, 100.0]]),
                 "eigenvalues_cm": np.linalg.eigvalsh([[0.0, 2.0], [2.0, 100.0]]),
                 "eigenvectors": np.eye(2), "basis_to_root": np.asarray([0, 1])},),
        zero_point_cm=50.0, report="deterministic contract chain",
    )
    rovib = SonicRovibrationalConstants(
        equilibrium_b_cm=np.asarray([1.005, 0.805, 0.605]),
        ground_b_cm=np.asarray([1.0, 0.8, 0.6]), delta_b_cm=np.asarray([-0.005] * 3),
        alpha_cm=np.asarray([[0.01, 0.02, 0.03]]),
        delta_components_cm=np.zeros((1, 3)), tau_cm=np.zeros((3, 3, 3, 3)),
        tau_prime_cm=np.zeros((3, 3)), metric_first_cm=np.zeros((3, 3, 1)),
        metric_second_diagonal_cm=np.zeros((3, 3, 1)), mode_frequencies_cm=np.asarray([100.0]),
    )
    model = build_lock_contracted_model(gvpt2, rovib)
    first = write_contracted_rovib_model(tmp_path / "first.json", model)
    second = write_contracted_rovib_model(tmp_path / "second.json", model)
    assert sha256(first.read_bytes()).digest() == sha256(second.read_bytes()).digest()
    restored = read_contracted_rovib_model(first)
    levels_a = solve_contracted_rovib(model, j_values=(0, 1))
    levels_b = solve_contracted_rovib(restored, j_values=(0, 1))
    assert tuple(state.label for state in restored.states) == ("0", "v=1")
    for left, right in zip(levels_a.blocks, levels_b.blocks, strict=True):
        np.testing.assert_array_equal(left.energies_MHz, right.energies_MHz)
