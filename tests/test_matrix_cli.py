from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_core import cli as matrix_cli
from matrix_gf import read_gf_ped_section
from tools import matrix_run


ROOT = Path(__file__).resolve().parents[1]
GIC_CORPUS = ROOT / "tests" / "fixtures" / "test_molecules" / "molecules"


def _fake_gf_report(text: str, source: Path, *, xyzin: Path | None = None) -> SimpleNamespace:
    result = SimpleNamespace(
        frequencies_cm=(123.4,),
        ped=SimpleNamespace(values=((100.0,),)),
        gic_labels=("R(1,2)",),
        gic_names=("A1Str001",),
        gic_irreps=("A1",),
        block_labels=("A1",),
        scaling_factors=None,
        coordinate_source="xyzin-frozen-gic:C1",
        point_group="C1",
        symmetrized_gics=True,
        matrix_model="FULL+IRREP_BLOCKS",
        hessian_correction="NONE",
        force_threshold=None,
    )
    return SimpleNamespace(
        text=text,
        result=result,
        fchk_path=source,
        xyzin_path=xyzin,
        hessian_source=f"FAKE {source}",
    )


def test_matrix_installed_entrypoint_prints_help(capsys):
    with pytest.raises(SystemExit, match="0"):
        matrix_cli.matrix_main(["--help"])

    output = capsys.readouterr().out
    assert "MATRIX workflow CLI" in output
    assert "link" in output
    assert "babel" in output
    assert "gicforge" in output
    assert "gui" in output


def test_link_typed_onic_alias_forwards_the_frozen_coordinate_kind(tmp_path, monkeypatch):
    from matrix_cli.commands.acquisition import dispatch
    from matrix_cli.parser import build_parser

    artifact = tmp_path / "typed.xyzin"
    forwarded: list[str] = []

    def fake_main(arguments):
        forwarded.extend(arguments)
        return 17

    monkeypatch.setattr("matrix_cli.cli.main", fake_main)
    parser = build_parser(repo_root=ROOT)
    args = parser.parse_args(["link", "typed-onic", str(artifact), "--backend", "xtb"])

    assert dispatch(args, parser, ROOT) == 17
    assert forwarded == [
        "link",
        "optimize",
        str(artifact),
        "--backend",
        "xtb",
        "--coordinate-kind",
        "typed_onic",
    ]


def test_link_parser_accepts_the_frozen_l2_mp2_g16_selector(tmp_path):
    from matrix_cli.parser import build_parser

    xyzin = tmp_path / "water.xyzin"
    parsed = build_parser(repo_root=ROOT).parse_args(
        [
            "link",
            "optimize",
            str(xyzin),
            "--run-dir",
            str(tmp_path / "run"),
            "--backend",
            "l2-mp2-g16",
        ]
    )

    assert parsed.backend == "l2-mp2-g16"


def test_cartesian_preoptimization_is_reserved_for_matrix_gfn2():
    from matrix_cli.commands.link import _allow_cartesian_matrix_gfn2_preoptimization

    assert _allow_cartesian_matrix_gfn2_preoptimization(
        "cartesian", SimpleNamespace(name="matrix-gfn2")
    )
    assert not _allow_cartesian_matrix_gfn2_preoptimization(
        "cartesian", SimpleNamespace(name="xtb")
    )
    assert not _allow_cartesian_matrix_gfn2_preoptimization(
        "sonic", SimpleNamespace(name="matrix-gfn2")
    )


def test_link_geometry_correction_only_resolves_explicit_requests(tmp_path, monkeypatch):
    from matrix_cli.commands import link

    package = tmp_path / "matrix_neo"
    bundled = package / "models"
    bundled.mkdir(parents=True)
    (bundled / "manifest.json").touch()
    selected = SimpleNamespace(
        backend="matrix-gfn2", stationary_point="minimum", alpb_solvent=None,
        geometry_correction_model=None, geometry_correction=False,
    )
    monkeypatch.setattr(link, "find_spec", lambda name: pytest.fail("optional package lookup"))
    assert link._select_geometry_correction_model(selected) is None
    selected.alpb_solvent = "water"
    assert link._select_geometry_correction_model(selected) is None
    selected.geometry_correction = True
    with pytest.raises(ValueError, match="gas-phase"):
        link._select_geometry_correction_model(selected)
    selected.alpb_solvent = None
    selected.stationary_point = "transition-state"
    with pytest.raises(ValueError, match="minimum"):
        link._select_geometry_correction_model(selected)
    selected.stationary_point = "minimum"

    monkeypatch.setattr(link, "find_spec", lambda name: None)
    with pytest.raises(ModuleNotFoundError, match="requires matrix-neo"):
        link._select_geometry_correction_model(selected)
    monkeypatch.setattr(link, "find_spec", lambda name: SimpleNamespace(origin=package / "__init__.py"))
    assert link._select_geometry_correction_model(selected) == bundled
    selected.geometry_correction = False
    selected.geometry_correction_model = tmp_path / "alternative"
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        link._select_geometry_correction_model(selected)
    selected.geometry_correction_model.mkdir()
    (selected.geometry_correction_model / "manifest.json").touch()
    assert link._select_geometry_correction_model(selected) == selected.geometry_correction_model


def test_link_parser_accepts_geometry_correction_opt_out(tmp_path):
    from matrix_cli.parser import build_parser

    parsed = build_parser(repo_root=ROOT).parse_args(
        [
            "link",
            "optimize",
            str(tmp_path / "water.xyz"),
            "--run-dir",
            str(tmp_path / "run"),
            "--backend",
            "matrix-gfn2",
            "--no-geometry-correction",
        ]
    )
    assert parsed.no_geometry_correction is True


def test_link_parser_accepts_geometry_correction_opt_in(tmp_path):
    from matrix_cli.parser import build_parser

    parser = build_parser(repo_root=ROOT)
    command = ["link", "optimize", str(tmp_path / "water.xyz"), "--run-dir", str(tmp_path / "run")]
    assert not parser.parse_args(command).geometry_correction
    assert parser.parse_args([*command, "--geometry-correction"]).geometry_correction
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args([*command, "--geometry-correction", "--no-geometry-correction"])


def test_link_parser_accepts_explicit_minimum_recovery_policy(tmp_path):
    from matrix_cli.parser import build_parser

    xyzin = tmp_path / "water.xyzin"
    parsed = build_parser(repo_root=ROOT).parse_args(
        [
            "link",
            "optimize",
            str(xyzin),
            "--run-dir",
            str(tmp_path / "run"),
            "--backend",
            "xtb",
            "--minimum-recovery",
            "--allow-symmetry-lowering",
            "--minimum-recovery-displacement",
            "0.03",
            "--minimum-recovery-frequency-cutoff",
            "-5.0",
            "--minimum-recovery-mode-degeneracy-tolerance",
            "7.5",
        ]
    )

    assert parsed.minimum_recovery is True
    assert parsed.allow_symmetry_lowering is True
    assert parsed.minimum_recovery_displacement == pytest.approx(0.03)
    assert parsed.minimum_recovery_frequency_cutoff == pytest.approx(-5.0)
    assert parsed.minimum_recovery_mode_degeneracy_tolerance == pytest.approx(7.5)


def test_minimum_recovery_symmetry_consent_does_not_require_imported_mode():
    from types import SimpleNamespace

    from matrix_cli.commands.link import _initial_symmetry_breaking_mode_displacement

    args = SimpleNamespace(
        initial_hessian_symmetry_breaking_mode=None,
        allow_symmetry_lowering=True,
        minimum_recovery=True,
    )

    assert _initial_symmetry_breaking_mode_displacement(args) is None


def test_link_parser_accepts_automatic_transition_state_branching(tmp_path):
    from matrix_cli.parser import build_parser

    parsed = build_parser(repo_root=ROOT).parse_args(
        [
            "link",
            "optimize",
            str(tmp_path / "ts.xyzin"),
            "--run-dir",
            str(tmp_path / "run"),
            "--backend",
            "xtb",
            "--stationary-point",
            "transition-state",
            "--transition-state-branching",
            "--allow-symmetry-lowering",
            "--ts-branch-displacement",
            "0.04",
            "--ts-mode-degeneracy-tolerance",
            "7.5",
        ]
    )

    assert parsed.transition_state_branching is True
    assert parsed.allow_symmetry_lowering is True
    assert parsed.ts_branch_displacement == pytest.approx(0.04)
    assert parsed.ts_mode_degeneracy_tolerance == pytest.approx(7.5)


def test_matrix_help_parser_does_not_import_scientific_packages():
    package_src = ROOT / "packages" / "matrix-cli" / "src"
    code = f"""
import json
import sys
sys.path.insert(0, {str(package_src)!r})
before = set(sys.modules)
from matrix_cli.parser import build_parser
build_parser()
loaded = sorted(
    name
    for name in set(sys.modules) - before
    if name.startswith("matrix_") and not name.startswith("matrix_cli")
)
print(json.dumps(loaded))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(result.stdout) == []


def test_matrix_gui_subcommand_has_headless_help(capsys):
    with pytest.raises(SystemExit, match="0"):
        matrix_cli.matrix_main(["gui", "--help"])

    output = capsys.readouterr().out
    assert "Launch the MATRIX desktop" in output
    assert "--workdir" in output


def test_matrix_dynamics_exposes_executable_bias_workflow():
    parser = matrix_cli.build_parser()
    args = parser.parse_args(
        [
            "dynamics",
            "run",
            "initial.npz",
            "trajectory.npz",
            "--config",
            "metadynamics.json",
            "--evaluator-factory",
            "my_backend:build_evaluator",
            "--resume",
        ]
    )
    assert args.command == "dynamics"
    assert args.dynamics_command == "run"
    assert args.evaluator_factory == "my_backend:build_evaluator"
    assert args.resume


def test_optimize_chain_can_detach_complete_workflow(tmp_path, monkeypatch, capsys):
    calls = {}

    class FakeProcess:
        pid = 4321

    def fake_popen(command, **kwargs):
        calls["command"] = command
        calls["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(matrix_cli.subprocess, "Popen", fake_popen)
    run_dir = tmp_path / "chain"
    rc = matrix_cli.main(
        [
            "link",
            "optimize-chain",
            "--smiles",
            "O",
            "--run-dir",
            str(run_dir),
            "--level",
            '{"name":"hf","backend":"gaussian"}',
            "--background",
        ],
        repo_root=ROOT,
    )

    assert rc == 0
    assert "--background" not in calls["command"]
    assert calls["kwargs"]["start_new_session"] is True
    status = json.loads((run_dir / "matrix_background.json").read_text(encoding="utf-8"))
    assert status["pid"] == 4321
    assert status["schema"] == "matrix.background_job.v1"
    assert "background_pid: 4321" in capsys.readouterr().out


def test_optimize_chain_accepts_xyz_without_smiles():
    parser = matrix_cli.build_parser()

    args = parser.parse_args(
        [
            "link",
            "optimize-chain",
            "--xyz",
            "molecule.xyz",
            "--run-dir",
            "chain",
            "--level",
            '{"name":"gfnff","backend":"xtb","route":"--gfnff"}',
        ]
    )

    assert args.xyz == Path("molecule.xyz")
    assert args.smiles is None


def test_legacy_oracle_module_entrypoint_is_removed():
    assert not (ROOT / "oracle").exists()


def test_validate_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyz"

    def fake_validate(target, *, require_fragments=False):
        calls["target"] = target
        calls["require_fragments"] = require_fragments
        return SimpleNamespace(status="PASS")

    monkeypatch.setattr("matrix_chem.write_validation_section", fake_validate)

    rc = matrix_run.main(["validate", str(path), "--require-fragments"])

    assert rc == 0
    assert calls == {"target": path, "require_fragments": True}
    assert "(PASS)" in capsys.readouterr().out


def test_lcb25_fetch_cli_calls_sync(tmp_path, monkeypatch, capsys):
    calls = {}

    def fake_sync(root, *, datasets=None, force=False):
        calls["root"] = root
        calls["datasets"] = datasets
        calls["force"] = force
        return Path(root) / "manifest.json"

    monkeypatch.setattr("matrix_link.sync_lcb25_library", fake_sync)

    rc = matrix_run.main(
        ["lcb25", "fetch", "--root", str(tmp_path / "cache"), "--dataset", "se", "--force"]
    )

    assert rc == 0
    assert calls == {"root": tmp_path / "cache", "datasets": ["se"], "force": True}
    assert "Synced LCB25 library" in capsys.readouterr().out


def test_lcb25_resolve_cli_uses_canonical_cache_resolver(tmp_path, monkeypatch, capsys):
    expected = tmp_path / "xyz/PCS2/PCS2/water.xyz"

    def fake_resolve(root, identifier, *, dataset):
        assert root == tmp_path
        assert identifier == "water"
        assert dataset == "PCS2"
        return expected

    monkeypatch.setattr("matrix_link.resolve_lcb25_geometry", fake_resolve)
    rc = matrix_run.main(
        ["lcb25", "resolve", "water", "--root", str(tmp_path), "--dataset", "PCS2"]
    )

    assert rc == 0
    assert capsys.readouterr().out.strip() == str(expected)


def test_contracts_cli_lists_standalone_tool_registry(capsys):
    rc = matrix_run.main(["contracts", "--tool", "SMITH"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "gicforge: SMITH / SONIC" in out
    assert "planned_name: SMITH" in out
    assert "expanded_name: Symmetry-Mapped Internal-coordinate Template Handler" in out
    assert "produced: GIC, SYCART" in out


def test_contracts_cli_json_can_omit_gui(capsys):
    rc = matrix_run.main(["contracts", "--format", "json", "--no-gui"])
    out = capsys.readouterr().out

    assert rc == 0
    assert '"key": "gicforge"' in out
    assert '"planned_name": "SMITH"' in out
    assert '"key": "gui"' not in out


def test_contracts_cli_prints_framework_acronym(capsys):
    rc = matrix_run.main(["contracts", "--framework"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "framework: MATRIX" in out
    assert "Molecular Analysis Toolkit for Reusable Integrated eXperiments" in out


def test_matrix_cli_alias_prints_framework_acronym(capsys):
    rc = matrix_cli.matrix_main(["contracts", "--framework"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "framework: MATRIX" in out


def test_contracts_cli_checks_xyzin_readiness(tmp_path, capsys):
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text(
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

    rc = matrix_run.main(["contracts", "--tool", "thermo", "--check-xyzin", str(xyzin)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "thermo: ready=1 missing=none" in out

    rc = matrix_run.main(["contracts", "--tool", "gf", "--check-xyzin", str(xyzin)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "gf: ready=0 missing=GIC, CARTESIAN_HESSIAN" in out


def test_help_cli_lists_manuals_and_xyzin_completion_guidance(tmp_path, capsys):
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0.0 0.0 0.0",
                "",
                "#BASIC",
                "SCHEMA oracle.xyz.basic.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = matrix_run.main(["help", "gf", "--xyzin", str(xyzin)])
    out = capsys.readouterr().out

    assert rc == 0
    assert "gf: TRINITY harmonic" in out
    assert "docs/manuals/gf_manual.pdf" in out
    assert "missing=GIC, CARTESIAN_HESSIAN" in out
    assert "#GIC: use SMITH / SONIC -> Build GICs" in out
    assert "#CARTESIAN_HESSIAN: use QM Jobs -> Promote Gaussian FCHK" in out


def test_help_cli_maps_qm_adapter_aliases(capsys):
    rc = matrix_run.main(["help", "gaussian"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "qm_adapters: QM adapters" in out
    assert "matrix gaussian promote-fchk" in out
    assert "docs/architecture/ADR-0003-UNIFIED-GEOMETRY-AND-QM-PARSERS.md" in out


def test_manuals_cli_alias_emits_json_help(capsys):
    rc = matrix_run.main(["manuals", "SMITH", "--format", "json"])
    out = capsys.readouterr().out

    assert rc == 0
    assert '"key": "gicforge"' in out
    assert '"manual_paths"' in out
    assert '"docs/manuals/gicforge_manual.pdf"' in out


def test_link_preprocess_cli_calls_shared_pipeline(tmp_path, monkeypatch, capsys):
    calls = {}
    source = tmp_path / "source.inp"
    output = tmp_path / "molecule.xyzin"

    def fake_preprocess(target_source, target_output, *, source_kind="auto", symmetry_thresholds):
        calls["source"] = target_source
        calls["output"] = target_output
        calls["source_kind"] = source_kind
        calls["thresholds"] = symmetry_thresholds
        return SimpleNamespace(
            path=target_output,
            geometry=SimpleNamespace(natoms=3),
            point_group="C1",
            topology_bond_count=2,
            ring_count=0,
        )

    monkeypatch.setattr("matrix_chem.preprocess_to_enriched_xyz", fake_preprocess)

    rc = matrix_run.main(
        [
            "link",
            "preprocess",
            str(source),
            str(output),
            "--source-kind",
            "auto",
            "--symmetry-distance",
            "0.002",
            "--symmetry-inertia",
            "0.003",
            "--max-rotation-order",
            "8",
        ]
    )

    assert rc == 0
    assert calls["source"] == source
    assert calls["output"] == output
    assert calls["source_kind"] == "auto"
    assert calls["thresholds"].distance_angstrom == 0.002
    assert calls["thresholds"].inertia_relative == 0.003
    assert calls["thresholds"].max_rotation_order == 8
    assert "Preprocessed ORACLE-import molecule" in capsys.readouterr().out


def test_babel_preprocess_cli_remains_compatibility_alias(tmp_path, monkeypatch, capsys):
    calls = {}
    source = tmp_path / "source.inp"
    output = tmp_path / "molecule.xyzin"

    def fake_preprocess(target_source, target_output, *, source_kind="auto", symmetry_thresholds):
        calls["source"] = target_source
        calls["output"] = target_output
        calls["source_kind"] = source_kind
        calls["thresholds"] = symmetry_thresholds
        return SimpleNamespace(
            path=target_output,
            geometry=SimpleNamespace(natoms=1),
            point_group="C1",
            topology_bond_count=0,
            ring_count=0,
        )

    monkeypatch.setattr("matrix_chem.preprocess_to_enriched_xyz", fake_preprocess)

    rc = matrix_run.main(["babel", "preprocess", str(source), str(output)])

    assert rc == 0
    assert calls["source"] == source
    assert calls["output"] == output
    assert calls["source_kind"] == "auto"
    assert "Preprocessed ORACLE-import molecule" in capsys.readouterr().out


def test_link_console_alias_calls_preprocess(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.inp"
    output = tmp_path / "molecule.xyzin"

    def fake_preprocess(target_source, target_output, *, source_kind="auto", symmetry_thresholds):
        return SimpleNamespace(
            path=target_output,
            geometry=SimpleNamespace(natoms=2),
            point_group="Cs",
            topology_bond_count=1,
            ring_count=0,
        )

    monkeypatch.setattr("matrix_chem.preprocess_to_enriched_xyz", fake_preprocess)

    rc = matrix_cli.link_main(["preprocess", str(source), str(output)])

    assert rc == 0
    assert "Preprocessed ORACLE-import molecule" in capsys.readouterr().out


def test_gaussian_summary_cli_prints_log_markers(tmp_path, capsys):
    log = tmp_path / "job.log"
    log.write_text(
        "\n".join(
            [
                "SCF Done:  E(RHF) =  -75.0",
                "Frequencies -- 100.0 200.0 300.0",
                "Normal termination of Gaussian 16",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = matrix_run.main(["gaussian", "summary", str(log)])
    out = capsys.readouterr().out

    assert rc == 0
    assert "normal_termination: 1" in out
    assert "scf_count: 1" in out
    assert "frequencies: 3" in out


def test_gaussian_status_cli_calls_adapter(tmp_path, monkeypatch, capsys):
    calls = {}

    def fake_status(workdir):
        calls["workdir"] = workdir
        return SimpleNamespace(
            status="running",
            workdir=workdir,
            log_path=workdir / "gauin.log",
            input_path=workdir / "gauin.gjf",
            pid=123,
            normal_termination=False,
            error_termination=False,
            message="running",
        )

    monkeypatch.setattr("matrix_gaussian.gaussian_job_status", fake_status)

    rc = matrix_run.main(["gaussian", "status", str(tmp_path)])
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {"workdir": tmp_path}
    assert "status: running" in out
    assert "pid: 123" in out


def test_gaussian_run_cli_calls_adapter(tmp_path, monkeypatch, capsys):
    calls = {}
    input_path = tmp_path / "job.gjf"
    input_path.write_text("# HF/STO-3G\n\nsynthetic CLI adapter test\n\n0 1\nH 0 0 0\n\n")
    authorization = object()

    def fake_run(
        workdir,
        *,
        executable=None,
        input_path=None,
        background=False,
        timeout=None,
        resources=None,
        launch_authorization=None,
    ):
        calls["workdir"] = workdir
        calls["executable"] = executable
        calls["input_path"] = input_path
        calls["background"] = background
        calls["timeout"] = timeout
        calls["resources"] = resources.to_dict()
        calls["launch_authorization"] = launch_authorization
        return SimpleNamespace(
            input_path=workdir / "gauin.gjf",
            log_path=workdir / "gauin.log",
            pid=None,
            exit_code=0,
            success=True,
            message="ok",
        )

    monkeypatch.setattr("matrix_gaussian.run_gaussian_job", fake_run)
    monkeypatch.setattr(
        "matrix_cli.commands.backends.authorize_cli_calculation",
        lambda _plan, _args: authorization,
    )

    rc = matrix_run.main(
        [
            "gaussian",
            "run",
            str(tmp_path),
            "--executable",
            "g16",
            "--input",
            str(input_path),
            "--timeout",
            "1.5",
            "--processes-per-job",
            "2",
            "--threads-per-process",
            "3",
            "--memory-per-job-gb",
            "4",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {
        "workdir": tmp_path,
        "executable": "g16",
        "input_path": tmp_path / "job.gjf",
        "background": False,
        "timeout": 1.5,
        "resources": {
            "process_count_per_job": 2,
            "threads_per_process": 3,
            "threads_per_job": 6,
            "memory_per_job_gb": 4.0,
            "concurrent_jobs": 1,
            "maximum_processes": 2,
            "maximum_threads": 6,
            "maximum_memory_gb": 4.0,
        },
        "launch_authorization": authorization,
    }
    assert "success: 1" in out
    assert "message: ok" in out


def test_gaussian_formchk_cli_calls_adapter(tmp_path, monkeypatch, capsys):
    calls = {}
    chk = tmp_path / "job.chk"
    fchk = tmp_path / "job.fchk"

    def fake_formchk(source, target=None, *, executable, timeout=None):
        calls["source"] = source
        calls["target"] = target
        calls["executable"] = executable
        calls["timeout"] = timeout
        return target

    monkeypatch.setattr("matrix_gaussian.formchk_checkpoint", fake_formchk)

    rc = matrix_run.main(
        [
            "gaussian",
            "formchk",
            str(chk),
            str(fchk),
            "--executable",
            "formchk-test",
            "--timeout",
            "2",
        ]
    )

    assert rc == 0
    assert calls == {
        "source": chk,
        "target": fchk,
        "executable": "formchk-test",
        "timeout": 2.0,
    }
    assert f"Wrote formatted checkpoint: {fchk}" in capsys.readouterr().out


def test_gaussian_fchk_summary_cli_calls_qff_reader(tmp_path, monkeypatch, capsys):
    calls = {}
    fchk = tmp_path / "job.fchk"

    def fake_read(path):
        calls["path"] = path
        return SimpleNamespace(
            atomic_numbers=[1, 8, 1],
            cartesian_hessian_lower=[0.0] * 45,
            harmonic_frequencies_cm=[1.0, 2.0],
            anharmonic_frequencies_cm=[1.1],
            anharmonic_e2=[0.0] * 6,
            normal_modes=[0.0] * 9,
        )

    monkeypatch.setattr("matrix_gaussian.read_gaussian_fchk_qff", fake_read)

    rc = matrix_run.main(["gaussian", "fchk-summary", str(fchk)])
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {"path": fchk}
    assert "atoms: 3" in out
    assert "anharmonic_frequencies: 1" in out


def test_gaussian_promote_fchk_cli_calls_adapter(tmp_path, monkeypatch, capsys):
    calls = {}
    fchk = tmp_path / "job.fchk"
    xyzin = tmp_path / "mol.xyzin"

    def fake_promote(
        fchk_path,
        xyzin_path,
        *,
        write_cartesian_hessian=True,
        write_normal_modes=True,
        write_qff=True,
        write_electronic=True,
        write_orbitals=True,
    ):
        calls["fchk"] = fchk_path
        calls["xyzin"] = xyzin_path
        calls["write_cartesian_hessian"] = write_cartesian_hessian
        calls["write_normal_modes"] = write_normal_modes
        calls["write_qff"] = write_qff
        calls["write_electronic"] = write_electronic
        calls["write_orbitals"] = write_orbitals
        return SimpleNamespace(
            fchk_path=fchk_path,
            xyzin=xyzin_path,
            wrote_cartesian_hessian=write_cartesian_hessian,
            wrote_normal_modes=write_normal_modes,
            wrote_qff=write_qff,
            wrote_electronic=write_electronic,
            wrote_orbitals=write_orbitals,
        )

    monkeypatch.setattr("matrix_gaussian.promote_gaussian_fchk_to_xyzin", fake_promote)

    rc = matrix_run.main(
        [
            "gaussian",
            "promote-fchk",
            str(fchk),
            str(xyzin),
            "--no-normal-modes",
            "--no-electronic",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {
        "fchk": fchk,
        "xyzin": xyzin,
        "write_cartesian_hessian": True,
        "write_normal_modes": False,
        "write_qff": True,
        "write_electronic": False,
        "write_orbitals": True,
    }
    assert "wrote_normal_modes: 0" in out
    assert "wrote_electronic: 0" in out


def test_gaussian_promote_log_hessian_cli_calls_adapter(tmp_path, monkeypatch, capsys):
    calls = {}
    log = tmp_path / "job.log"
    xyzin = tmp_path / "mol.xyzin"

    def fake_promote(log_path, xyzin_path, *, write_normal_modes=True):
        calls["log"] = log_path
        calls["xyzin"] = xyzin_path
        calls["write_normal_modes"] = write_normal_modes
        return SimpleNamespace(
            log_path=log_path,
            xyzin=xyzin_path,
            wrote_cartesian_hessian=True,
            wrote_normal_modes=write_normal_modes,
        )

    monkeypatch.setattr("matrix_gaussian.promote_gaussian_log_hessian_to_xyzin", fake_promote)

    rc = matrix_run.main(
        ["gaussian", "promote-log-hessian", str(log), str(xyzin), "--no-normal-modes"]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {"log": log, "xyzin": xyzin, "write_normal_modes": False}
    assert "Promoted Gaussian log Hessian" in out
    assert "wrote_cartesian_hessian: 1" in out
    assert "wrote_normal_modes: 0" in out


def test_gaussian_promote_electronic_cli_calls_adapter(tmp_path, monkeypatch, capsys):
    calls = {}
    log = tmp_path / "td.log"
    xyzin = tmp_path / "mol.xyzin"
    molden = tmp_path / "mol.molden"

    def fake_promote(
        log_path,
        xyzin_path,
        *,
        write_electronic=True,
        write_transitions=True,
        orbital_files=(),
    ):
        calls["log"] = log_path
        calls["xyzin"] = xyzin_path
        calls["write_electronic"] = write_electronic
        calls["write_transitions"] = write_transitions
        calls["orbital_files"] = orbital_files
        return SimpleNamespace(
            log_path=log_path,
            xyzin=xyzin_path,
            wrote_electronic=write_electronic,
            wrote_transitions=write_transitions,
            wrote_orbitals=bool(orbital_files),
        )

    monkeypatch.setattr("matrix_gaussian.promote_gaussian_electronic_log_to_xyzin", fake_promote)

    rc = matrix_run.main(
        [
            "gaussian",
            "promote-electronic",
            str(log),
            str(xyzin),
            "--no-transitions",
            "--orbital-file",
            str(molden),
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {
        "log": log,
        "xyzin": xyzin,
        "write_electronic": True,
        "write_transitions": False,
        "orbital_files": (molden,),
    }
    assert "wrote_transitions: 0" in out
    assert "wrote_orbitals: 1" in out


def test_gaussian_promote_rovib_cli_calls_adapter(tmp_path, monkeypatch, capsys):
    calls = {}
    log = tmp_path / "job.log"
    xyzin = tmp_path / "mol.xyzin"

    def fake_promote(
        log_path,
        xyzin_path,
        *,
        write_vibrational=True,
        write_rotational=True,
        write_deltabvib=True,
        write_semidiagonal_cubic=True,
        invert_imaginary_modes=True,
        exclude_modes=(),
    ):
        calls["log"] = log_path
        calls["xyzin"] = xyzin_path
        calls["write_vibrational"] = write_vibrational
        calls["write_rotational"] = write_rotational
        calls["write_deltabvib"] = write_deltabvib
        calls["write_semidiagonal_cubic"] = write_semidiagonal_cubic
        calls["invert_imaginary_modes"] = invert_imaginary_modes
        calls["exclude_modes"] = exclude_modes
        return SimpleNamespace(
            log_path=log_path,
            xyzin=xyzin_path,
            wrote_vibrational=write_vibrational,
            wrote_rotational=write_rotational,
            wrote_deltabvib=write_deltabvib,
            wrote_semidiagonal_cubic=write_semidiagonal_cubic,
        )

    monkeypatch.setattr("matrix_gaussian.promote_gaussian_rovib_to_xyzin", fake_promote)

    rc = matrix_run.main(
        [
            "gaussian",
            "promote-rovib",
            str(log),
            str(xyzin),
            "--no-rotational",
            "--no-semidiagonal-cubic",
            "--no-invert-imaginary",
            "--exclude-mode",
            "3",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {
        "log": log,
        "xyzin": xyzin,
        "write_vibrational": True,
        "write_rotational": False,
        "write_deltabvib": True,
        "write_semidiagonal_cubic": False,
        "invert_imaginary_modes": False,
        "exclude_modes": (3,),
    }
    assert "wrote_rotational: 0" in out
    assert "wrote_semidiagonal_cubic: 0" in out


def test_gaussian_semidiagonal_input_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    output = tmp_path / "job.gjf"

    def fake_write(
        output_path,
        *,
        oldchk,
        route,
        harmonic_chk=None,
        cubic_chk=None,
        symmetry="sym=com",
        xyzin=None,
        manifest_path=None,
        write_manifest=True,
    ):
        calls["output"] = output_path
        calls["oldchk"] = oldchk
        calls["route"] = route
        calls["harmonic_chk"] = harmonic_chk
        calls["cubic_chk"] = cubic_chk
        calls["symmetry"] = symmetry
        calls["xyzin"] = xyzin
        calls["manifest_path"] = manifest_path
        calls["write_manifest"] = write_manifest
        output_path.write_text("#p test\n", encoding="utf-8")
        return output_path

    monkeypatch.setattr(
        "matrix_gaussian.write_semidiagonal_cubic_vibrot_gaussian_input",
        fake_write,
    )

    rc = matrix_run.main(
        [
            "gaussian",
            "semidiagonal-input",
            str(output),
            "--oldchk",
            "opt.chk",
            "--route",
            "#p mp2/chkbasis",
            "--harmonic-chk",
            "harm.chk",
            "--cubic-chk",
            "cubic.chk",
            "--symmetry",
            "nosymm",
            "--xyzin",
            str(tmp_path / "mol.xyzin"),
            "--manifest",
            str(tmp_path / "manifest.json"),
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {
        "output": output,
        "oldchk": "opt.chk",
        "route": "#p mp2/chkbasis",
        "harmonic_chk": "harm.chk",
        "cubic_chk": "cubic.chk",
        "symmetry": "nosymm",
        "xyzin": tmp_path / "mol.xyzin",
        "manifest_path": tmp_path / "manifest.json",
        "write_manifest": True,
    }
    assert "Wrote Gaussian semidiagonal vibrot input" in out
    assert "manifest:" in out


def test_gaussian_semidiagonal_summary_cli_prints_delta(tmp_path, monkeypatch, capsys):
    log = tmp_path / "job.log"
    log.write_text("log\n", encoding="utf-8")

    data = SimpleNamespace(
        natoms=3,
        nvib=4,
        linear=True,
    )
    delta = SimpleNamespace(
        beq_MHz=(0.0, 1000.0, 1000.0),
        total_MHz=(0.0, -1.0, -2.0),
        harmonic_MHz=(0.0, -0.1, -0.2),
        coriolis_MHz=(0.0, -0.3, -0.4),
        anharmonic_MHz=(0.0, -0.6, -1.4),
    )

    monkeypatch.setattr("matrix_gaussian.read_gaussian_semidiagonal_cubic_rovib", lambda path: data)
    monkeypatch.setattr(
        "matrix_gaussian.compute_deltabvib_from_semidiagonal_cubic_data", lambda item: delta
    )
    monkeypatch.setattr("matrix_gaussian.semidiagonal_cubic_cm", lambda item: {(0, 0, 0): 1.0})

    rc = matrix_run.main(["gaussian", "semidiagonal-summary", str(log)])
    out = capsys.readouterr().out

    assert rc == 0
    assert "linear: 1" in out
    assert "deltabvib_MHz: 0.00000000 -1.00000000 -2.00000000" in out
    assert "semidiagonal_cubic_terms: 1" in out

    rc = matrix_run.main(["gaussian", "semidiagonal-summary", str(log), "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert payload["linear"] is True
    assert payload["deltabvib_MHz"] == [0.0, -1.0, -2.0]


def test_gaussian_semidiagonal_promote_cli_calls_adapter(tmp_path, monkeypatch, capsys):
    log = tmp_path / "job.log"
    xyzin = tmp_path / "mol.xyzin"
    log.write_text("log\n", encoding="utf-8")
    data = SimpleNamespace(natoms=3, nvib=4, linear=True)
    delta = SimpleNamespace(
        beq_MHz=(0.0, 1000.0, 1000.0),
        total_MHz=(0.0, -1.0, -2.0),
        harmonic_MHz=(0.0, -0.1, -0.2),
        coriolis_MHz=(0.0, -0.3, -0.4),
        anharmonic_MHz=(0.0, -0.6, -1.4),
    )

    monkeypatch.setattr("matrix_gaussian.read_gaussian_semidiagonal_cubic_rovib", lambda path: data)
    monkeypatch.setattr(
        "matrix_gaussian.compute_deltabvib_from_semidiagonal_cubic_data", lambda item: delta
    )
    monkeypatch.setattr("matrix_gaussian.semidiagonal_cubic_cm", lambda item: {(0, 0, 0): 1.0})
    monkeypatch.setattr(
        "matrix_gaussian.promote_gaussian_rovib_to_xyzin",
        lambda log_path, xyzin_path: SimpleNamespace(
            wrote_vibrational=True,
            wrote_rotational=True,
            wrote_deltabvib=True,
            wrote_semidiagonal_cubic=True,
        ),
    )

    rc = matrix_run.main(["gaussian", "semidiagonal-promote", str(log), str(xyzin), "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert payload["xyzin"] == str(xyzin)
    assert payload["wrote_semidiagonal_cubic"] is True


def test_gf_cli_can_use_hessian_from_xyzin_without_fchk(tmp_path, monkeypatch, capsys):
    calls = {}
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")

    def fake_report(
        xyzin_path,
        *,
        scale_path=None,
        scale_records=(),
        scale_class_records=(),
        local=False,
        force_threshold=None,
        block_by_irrep=False,
        subtract_electrostatic=False,
        subtract_uff_vdw=False,
        nonbonded_14_scale=0.5,
        large_amplitude_frequency_cutoff_cm=250.0,
        large_amplitude_frequency_model="projected",
        cv_correction=False,
        cv_correction_sigma_scale=1.3,
        cv_correction_threshold=0.9,
    ):
        calls["xyzin"] = xyzin_path
        calls["local"] = local
        calls["block_by_irrep"] = block_by_irrep
        calls["large_amplitude_frequency_model"] = large_amplitude_frequency_model
        return _fake_gf_report("GF from xyzin", xyzin_path, xyzin=xyzin_path)

    monkeypatch.setattr("matrix_gf.run_xyzin_gf_report_from_xyzin", fake_report)

    rc = matrix_run.main(["gf", "--xyzin", str(xyzin), "--local", "--symmetry-blocks"])
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {
        "xyzin": xyzin,
        "local": True,
        "block_by_irrep": True,
        "large_amplitude_frequency_model": "projected",
    }
    assert "GF from xyzin" in out
    assert "Updated #GF_PED" in out
    section = read_gf_ped_section(xyzin)
    assert section.source_kind == "xyzin"
    assert section.modes[0].frequency_cm == 123.4
    assert section.gics[0].ped == (100.0,)


def test_gf_cli_does_not_expose_an_alternative_cv_model():
    parser = matrix_cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "gf",
                "--xyzin",
                "molecule.xyzin",
                "--cv-correction-amplitude-model",
                "bond-scale-period-line",
            ]
        )


def test_gf_cli_can_use_generic_hessian_engine(tmp_path, monkeypatch, capsys):
    calls = {}
    hessian = tmp_path / "job.out"
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")

    def fake_report(
        engine,
        hessian_path,
        xyzin_path,
        *,
        cfour_grd=None,
        cfour_output=None,
        xtb_geometry=None,
        xtb_spectrum=None,
        xtb_output=None,
        pyscf_input=None,
        scale_path=None,
        scale_records=(),
        scale_class_records=(),
        local=False,
        force_threshold=None,
        block_by_irrep=False,
        subtract_electrostatic=False,
        subtract_uff_vdw=False,
        nonbonded_14_scale=0.5,
        large_amplitude_frequency_cutoff_cm=250.0,
        large_amplitude_frequency_model="projected",
        cv_correction=False,
        cv_correction_sigma_scale=1.3,
        cv_correction_threshold=0.9,
    ):
        calls["run"] = (engine, hessian_path, xyzin_path, local, block_by_irrep)
        return _fake_gf_report("GF from generic Hessian", hessian_path, xyzin=xyzin_path)

    monkeypatch.setattr("matrix_gf.run_xyzin_gf_report_from_engine_hessian", fake_report)

    rc = matrix_run.main(
        [
            "gf",
            "--hessian-engine",
            "molpro",
            "--hessian-file",
            str(hessian),
            "--xyzin",
            str(xyzin),
            "--local",
            "--symmetry-blocks",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls["run"] == ("molpro", hessian, xyzin, True, True)
    assert "GF from generic Hessian" in out
    section = read_gf_ped_section(xyzin)
    assert section.source_kind == "molpro"
    assert section.source_path == hessian


def test_gf_cli_generic_hessian_can_promote_cartesian_section(tmp_path, monkeypatch, capsys):
    from matrix_gf import HessianInput
    from matrix_qm import read_cartesian_hessian_section

    calls = {}
    hessian = tmp_path / "hessian"
    geometry = tmp_path / "xtbopt.xyz"
    spectrum = tmp_path / "vibspectrum"
    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    hessian_input = HessianInput(
        atomic_numbers=np.asarray([1], dtype=int),
        cartesian_coordinates_bohr=np.zeros((1, 3), dtype=float),
        masses_amu=np.asarray([1.007825], dtype=float),
        cartesian_hessian=np.eye(3),
        harmonic_frequencies_cm=np.asarray([100.0], dtype=float),
        source="unit-hessian",
    )

    def fake_input(
        engine,
        path,
        *,
        grd=None,
        output=None,
        geometry=None,
        spectrum=None,
        input_path=None,
    ):
        calls["input"] = (engine, path, grd, output, geometry, spectrum)
        return hessian_input

    def fake_report(*args, **kwargs):
        return _fake_gf_report("GF promoted Hessian", hessian, xyzin=xyzin)

    monkeypatch.setattr("matrix_qm.hessian_input_from_engine", fake_input)
    monkeypatch.setattr("matrix_gf.run_xyzin_gf_report_from_hessian_input", fake_report)

    rc = matrix_run.main(
        [
            "gf",
            "--hessian-engine",
            "xtb",
            "--hessian-file",
            str(hessian),
            "--hessian-xtb-geometry",
            str(geometry),
            "--hessian-xtb-spectrum",
            str(spectrum),
            "--xyzin",
            str(xyzin),
            "--write-hessian-section",
        ]
    )
    capsys.readouterr()
    section = read_cartesian_hessian_section(xyzin)

    assert rc == 0
    assert calls["input"] == ("xtb", hessian, None, None, geometry, spectrum)
    np.testing.assert_allclose(section.cartesian_hessian, np.eye(3))
    assert section.source == f"xtb-hessian {hessian}"


def test_gf_cli_does_not_modify_xyzin_when_hessian_analysis_fails(tmp_path, monkeypatch):
    from matrix_gf import HessianInput

    hessian = tmp_path / "hessian"
    xyzin = tmp_path / "molecule.xyzin"
    original = "1\nunchanged\nH 0.0 0.0 0.0\n"
    xyzin.write_text(original, encoding="utf-8")
    hessian_input = HessianInput(
        atomic_numbers=np.asarray([1], dtype=int),
        cartesian_coordinates_bohr=np.zeros((1, 3), dtype=float),
        masses_amu=np.asarray([1.007825], dtype=float),
        cartesian_hessian=np.eye(3),
        harmonic_frequencies_cm=np.asarray([100.0], dtype=float),
        source="unit-hessian",
    )

    monkeypatch.setattr(
        "matrix_qm.hessian_input_from_engine",
        lambda *args, **kwargs: hessian_input,
    )

    def fail_analysis(*args, **kwargs):
        raise RuntimeError("GF validation failed")

    monkeypatch.setattr("matrix_gf.run_xyzin_gf_report_from_hessian_input", fail_analysis)

    with pytest.raises(RuntimeError, match="GF validation failed"):
        matrix_run.main(
            [
                "gf",
                "--hessian-engine",
                "xtb",
                "--hessian-file",
                str(hessian),
                "--xyzin",
                str(xyzin),
                "--write-hessian-section",
            ]
        )

    assert xyzin.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob(".molecule.xyzin.*.tmp")) == []


def test_transition_state_initial_hessian_records_every_observed_index():
    from types import SimpleNamespace

    from matrix_cli.commands.link import _verified_transition_state_hessian_source

    settings = SimpleNamespace(
        stationary_point="transition_state",
        min_hessian_eigenvalue=1.0e-6,
    )
    verified = _verified_transition_state_hessian_source(
        settings,
        np.diag((-0.2, 0.5)),
        "test-seed",
        None,
    )
    assert verified.endswith("initial-vibrational-index-observed-1")
    assert _verified_transition_state_hessian_source(
        settings,
        np.diag((0.2, 0.5)),
        "test-seed",
        None,
    ).endswith("initial-vibrational-index-observed-0")
    assert _verified_transition_state_hessian_source(
        settings,
        np.diag((-0.2, -0.1)),
        "test-seed",
        None,
    ).endswith("initial-vibrational-index-observed-2")


def test_trinity_optimize_gf_runs_optimizer_and_gf(tmp_path, monkeypatch, capsys):
    calls = {}
    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "optgf"
    gf_out = tmp_path / "gf.txt"
    hessian_file = tmp_path / "hessian.out"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")

    def fake_optimize(
        xyzin_path,
        *,
        run_dir,
        coordinate_model,
        engine_command="",
        backend=None,
        settings=None,
        timeout=None,
        initial_hessian=None,
        initial_hessian_source="metric-diagonal",
        refine_initial_qm_hessian_with_b_prime=False,
        initial_hessian_b_prime_workers=0,
    ):
        summary = Path(run_dir) / "optimizer_summary.json"
        final_hessian = Path(run_dir) / "optimizer_hessian.json"
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text("{}", encoding="utf-8")
        final_hessian.write_text("{}", encoding="utf-8")
        calls["optimize"] = (
            xyzin_path,
            run_dir,
            engine_command,
            initial_hessian_source,
            refine_initial_qm_hessian_with_b_prime,
            initial_hessian_b_prime_workers,
        )
        return SimpleNamespace(
            status="converged_gaussian",
            converged=True,
            atoms=("H",),
            final_coordinates_angstrom=np.asarray([[0.1, 0.0, 0.0]], dtype=float),
            summary_path=summary,
            final_hessian_path=final_hessian,
        )

    def fake_gf(engine, hessian_path, xyzin_path, *, block_by_irrep=False, **kwargs):
        calls["gf"] = (engine, hessian_path, xyzin_path, block_by_irrep)
        return _fake_gf_report("GF after optimize", hessian_path, xyzin=xyzin_path)

    monkeypatch.setattr("matrix_link.optimize_geometry", fake_optimize)
    monkeypatch.setattr("matrix_gf.run_xyzin_gf_report_from_engine_hessian", fake_gf)

    rc = matrix_run.main(
        [
            "link",
            "optimize-gf",
            str(xyzin),
            "--run-dir",
            str(run_dir),
            "--engine-command",
            "fake {xyz} {result} {index}",
            "--coordinate-kind",
            "cartesian",
            "--gf-hessian-engine",
            "molpro",
            "--gf-hessian-file",
            str(hessian_file),
            "--gf-out",
            str(gf_out),
            "--gf-symmetry-blocks",
        ]
    )
    out = capsys.readouterr().out
    optimized = run_dir / "optimized.xyzin"
    section = read_gf_ped_section(optimized)

    assert rc == 0
    assert calls["optimize"][:3] == (xyzin, run_dir, "fake {xyz} {result} {index}")
    assert calls["optimize"][4:] == (False, 0)
    assert calls["gf"] == ("molpro", hessian_file, optimized, True)
    assert "optimized_xyzin:" in out
    assert gf_out.read_text(encoding="utf-8") == "GF after optimize\n"
    from matrix_chem import read_geometry
    np.testing.assert_allclose(
        read_geometry(optimized).coordinates_angstrom, [[0.1, 0., 0.]],
        rtol=0., atol=1.e-12,
    )
    assert section.source_kind == "molpro"
    assert section.source_path == hessian_file
    workflow = json.loads((run_dir / "optimize_gf_workflow.json").read_text(encoding="utf-8"))
    assert workflow["gf_geometry_rule"].startswith("B and G are built")
    assert workflow["gf_hessian_source_kind"] == "molpro"


def test_gf_cli_scaling_preview_does_not_run_gf(tmp_path, monkeypatch, capsys):
    calls = {}
    xyzin = tmp_path / "molecule.xyzin"
    scale = tmp_path / "scale.txt"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    scale.write_text("class CH 0.95 R(\n", encoding="utf-8")

    def fake_preview_from_xyzin(
        xyzin_path, *, scale_path=None, scale_records=(), scale_class_records=()
    ):
        calls["preview"] = (xyzin_path, scale_path, scale_records, scale_class_records)
        return SimpleNamespace()

    def fake_format(preview):
        calls["format"] = preview
        return "scaling preview text"

    def fake_report(*args, **kwargs):
        raise AssertionError("GF report should not run during scaling preview")

    monkeypatch.setattr("matrix_gf.gf_scaling_preview_from_xyzin", fake_preview_from_xyzin)
    monkeypatch.setattr("matrix_gf.format_gf_scaling_preview", fake_format)
    monkeypatch.setattr("matrix_gf.run_xyzin_gf_report_from_xyzin", fake_report)

    rc = matrix_run.main(
        [
            "gf",
            "--xyzin",
            str(xyzin),
            "--scale-preview",
            "--scale-file",
            str(scale),
            "--scale-class",
            "CH:0.95:R(",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls["preview"] == (xyzin, scale, (), ("CH:0.95:R(",))
    assert out.strip() == "scaling preview text"


def test_vpt2_vci_cli_uses_qff_section_from_xyzin(tmp_path, monkeypatch, capsys):
    calls = {}
    xyzin = tmp_path / "molecule.xyzin"
    report_path = tmp_path / "vpt2_vci.report"
    csv_dir = tmp_path / "csv"

    def fake_load_force_field(*, fchk_path=None, qff_path=None, xyzin_path=None):
        calls["load"] = (fchk_path, qff_path, xyzin_path)
        return SimpleNamespace(harmonic_frequencies_cm=(100.0,))

    def fake_run(force_field, *, max_quanta, roots, options=None, vci_method="dense"):
        calls["run"] = (force_field.harmonic_frequencies_cm, max_quanta, roots, vci_method)
        return SimpleNamespace(text="vpt2 vci report")

    def fake_csv(report, outdir, *, prefix="vpt2_vci"):
        calls["csv"] = (report.text, outdir, prefix)
        return {"comparison.csv": outdir / "vpt2_vci_comparison.csv"}

    monkeypatch.setattr("matrix_vpt2_vci.load_force_field", fake_load_force_field)
    monkeypatch.setattr("matrix_vpt2_vci.run_vpt2_vci_report", fake_run)
    monkeypatch.setattr("matrix_vpt2_vci.write_csv_tables", fake_csv)

    rc = matrix_run.main(
        [
            "vpt2-vci",
            "--xyzin",
            str(xyzin),
            "--max-quanta",
            "3",
            "--roots",
            "4",
            "--vci-method",
            "davidson",
            "--out",
            str(report_path),
            "--csv-dir",
            str(csv_dir),
        ]
    )

    assert rc == 0
    assert calls["load"] == (None, None, xyzin)
    assert calls["run"] == ((100.0,), 3, 4, "davidson")
    assert calls["csv"] == ("vpt2 vci report", csv_dir, "vpt2_vci")
    assert report_path.read_text(encoding="utf-8") == "vpt2 vci report\n"
    assert "Wrote VPT2/VCI report" in capsys.readouterr().out


def test_hdcpt2_cli_writes_fundamentals_and_x_without_vci(tmp_path, monkeypatch):
    from matrix_vpt2_vci import QuarticForceField

    qff = QuarticForceField(
        harmonic_frequencies_cm=np.array([100.0, 200.0]),
        cubic_cm={(0, 0, 1): 12.0},
        quartic_cm={},
    )
    monkeypatch.setattr("matrix_vpt2_vci.load_force_field", lambda **kwargs: qff)
    monkeypatch.setattr(
        "matrix_vpt2_vci.run_vpt2_vci_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("VCI path called")),
    )
    run_dir = tmp_path / "hdcpt2"
    assert (
        matrix_run.main(
            [
                "vpt2-vci",
                "--fchk",
                str(tmp_path / "placeholder.fchk"),
                "--pt2-model",
                "hdcpt2",
                "--harmonic-mode",
                "1",
                "--run-dir",
                str(run_dir),
            ]
        )
        == 0
    )
    assert (run_dir / "hdcpt2.report").is_file()
    assert (run_dir / "hdcpt2_fundamentals.csv").is_file()
    assert (run_dir / "hdcpt2_x_matrix.csv").is_file()


def test_vpt2_vci_cli_writes_manifest_and_xyzin_section(tmp_path, monkeypatch, capsys):
    from matrix_vpt2_vci import read_vpt2_vci_section

    calls = {}
    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "run"
    xyzin.write_text("1\ncomment\nH 0.0 0.0 0.0\n", encoding="utf-8")

    def fake_load_force_field(*, fchk_path=None, qff_path=None, xyzin_path=None):
        return SimpleNamespace(harmonic_frequencies_cm=(100.0,))

    def fake_run(force_field, *, max_quanta, roots, options=None, vci_method="dense"):
        calls["run"] = (max_quanta, roots, vci_method)
        return SimpleNamespace(text="vpt2 vci report")

    def fake_csv(report, outdir, *, prefix="vpt2_vci"):
        paths = {
            "frequencies.csv": outdir / f"{prefix}_frequencies.csv",
            "comparison.csv": outdir / f"{prefix}_comparison.csv",
            "mode_contributions.csv": outdir / f"{prefix}_mode_contributions.csv",
        }
        paths["frequencies.csv"].write_text(
            "mode,harmonic_frequency_cm-1\n1,100.0\n", encoding="utf-8"
        )
        paths["comparison.csv"].write_text(
            "root,vpt2_abs_cm-1,vci_abs_cm-1,delta_abs_cm-1,"
            "vpt2_exc_cm-1,vci_exc_cm-1,delta_exc_cm-1\n"
            "1,50.0,50.0,0.0,0.0,0.0,0.0\n",
            encoding="utf-8",
        )
        paths["mode_contributions.csv"].write_text(
            "root,mode,expected_quanta\n1,1,0.5\n", encoding="utf-8"
        )
        return paths

    monkeypatch.setattr("matrix_vpt2_vci.load_force_field", fake_load_force_field)
    monkeypatch.setattr("matrix_vpt2_vci.run_vpt2_vci_report", fake_run)
    monkeypatch.setattr("matrix_vpt2_vci.write_csv_tables", fake_csv)

    rc = matrix_run.main(
        [
            "vpt2-vci",
            "--xyzin",
            str(xyzin),
            "--run-dir",
            str(run_dir),
            "--max-quanta",
            "3",
            "--roots",
            "4",
            "--vci-method",
            "davidson",
        ]
    )
    out = capsys.readouterr().out
    section = read_vpt2_vci_section(xyzin)

    assert rc == 0
    assert calls["run"] == (3, 4, "davidson")
    assert (run_dir / "vpt2_vci_manifest.json").is_file()
    assert section.status == "complete"
    assert section.outputs["comparison"] == run_dir / "vpt2_vci_comparison.csv"
    assert "manifest:" in out
    assert "Updated #VPT2_VCI" in out


def test_vpt2_vci_collect_cli_refreshes_section(tmp_path, capsys):
    from matrix_vpt2_vci import (
        read_vpt2_vci_section,
        vpt2_vci_section_from_run,
        write_vpt2_vci_section,
    )

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "vpt2_vci"
    xyzin.write_text("1\ncomment\nH 0.0 0.0 0.0\n", encoding="utf-8")
    run_dir.mkdir()
    (run_dir / "vpt2_vci.report").write_text("report\n", encoding="utf-8")
    (run_dir / "vpt2_vci_frequencies.csv").write_text(
        "mode,harmonic_frequency_cm-1\n1,100.0\n",
        encoding="utf-8",
    )
    (run_dir / "vpt2_vci_comparison.csv").write_text(
        "root,vpt2_abs_cm-1,vci_abs_cm-1,delta_abs_cm-1,"
        "vpt2_exc_cm-1,vci_exc_cm-1,delta_exc_cm-1\n"
        "1,50.0,50.0,0.0,0.0,0.0,0.0\n",
        encoding="utf-8",
    )
    (run_dir / "vpt2_vci_mode_contributions.csv").write_text(
        "root,mode,expected_quanta\n1,1,0.5\n",
        encoding="utf-8",
    )
    write_vpt2_vci_section(
        xyzin,
        vpt2_vci_section_from_run(
            source_kind="xyzin",
            source_path=xyzin,
            run_dir=run_dir,
            report_path=run_dir / "vpt2_vci.report",
            csv_dir=run_dir,
            manifest_path=None,
            max_quanta=2,
            roots=1,
            vci_method="dense",
            status="prepared",
        ),
    )

    rc = matrix_run.main(["vpt2-vci", "--collect", str(xyzin)])
    out = capsys.readouterr().out
    section = read_vpt2_vci_section(xyzin)

    assert rc == 0
    assert section.status == "complete"
    assert section.outputs["frequencies"] == run_dir / "vpt2_vci_frequencies.csv"
    assert "status: complete" in out
    assert "Updated #VPT2_VCI" in out


def test_dvr_prepare_cli_writes_manifest_and_xyzin_section(tmp_path, monkeypatch, capsys):
    calls = {}
    log = tmp_path / "scan.log"
    xyzin = tmp_path / "molecule.xyzin"
    outdir = tmp_path / "dvr"
    xyzin.write_text("1\ncomment\nH 0.0 0.0 0.0\n", encoding="utf-8")

    def fake_manifest(request, args):
        calls["manifest_request"] = request
        calls["manifest_args"] = tuple(args)
        manifest = request.outdir / f"{request.normalized_prefix}_manifest.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("{}\n", encoding="utf-8")
        return manifest

    monkeypatch.setattr("matrix_dvr.write_dvr_manifest", fake_manifest)

    rc = matrix_run.main(
        [
            "dvr",
            "prepare",
            str(log),
            "--outdir",
            str(outdir),
            "--prefix",
            "demo",
            "--boundary",
            "nonperiodic",
            "--no-rotconst",
            "--check-only",
            "--xyzin",
            str(xyzin),
        ]
    )
    out = capsys.readouterr().out
    request = calls["manifest_request"]

    assert rc == 0
    assert request.log_path == log
    assert request.outdir == outdir
    assert request.normalized_prefix == "demo"
    assert request.boundary == "nonperiodic"
    assert not request.compute_rotconst
    assert request.check_only
    assert "--gaussian-log" in calls["manifest_args"]
    assert "Updated #DVR" in out
    assert "#DVR" in xyzin.read_text(encoding="utf-8")


def test_dvr_collect_cli_refreshes_post_run_outputs(tmp_path, capsys):
    from matrix_dvr import DVRRequest, dvr_section_from_request, read_dvr_section, write_dvr_section

    xyzin = tmp_path / "molecule.xyzin"
    outdir = tmp_path / "dvr"
    xyzin.write_text("1\ncomment\nH 0.0 0.0 0.0\n", encoding="utf-8")
    request = DVRRequest(
        repo_root=tmp_path,
        log_path=tmp_path / "scan.log",
        outdir=outdir,
        figdir=tmp_path / "fig",
        prefix="demo",
    )
    write_dvr_section(xyzin, dvr_section_from_request(request))
    outdir.mkdir()
    (outdir / "demo_summary.txt").write_text("Mass-weighted path Hamiltonian\n", encoding="utf-8")
    (outdir / "demo_levels.csv").write_text(
        "state,energy_cm-1,energy_above_ground_cm-1\n0,10.0,0.0\n",
        encoding="utf-8",
    )
    (outdir / "demo_grid.csv").write_text(
        "grid,s_au,s_sqrtamu_angstrom,V_cm-1\n0,0.0,0.0,0.0\n",
        encoding="utf-8",
    )

    rc = matrix_run.main(["dvr", "collect", str(xyzin)])
    out = capsys.readouterr().out
    section = read_dvr_section(xyzin)

    assert rc == 0
    assert section.status == "complete"
    assert section.outputs["levels"] == outdir / "demo_levels.csv"
    assert "status: complete" in out
    assert "Updated #DVR" in out


def test_dvr_run_cli_uses_xyzin_request_and_collects_outputs(tmp_path, monkeypatch, capsys):
    from matrix_dvr import DVRRequest, dvr_section_from_request, read_dvr_section, write_dvr_section

    xyzin = tmp_path / "molecule.xyzin"
    outdir = tmp_path / "dvr"
    xyzin.write_text("1\ncomment\nH 0.0 0.0 0.0\n", encoding="utf-8")
    request = DVRRequest(
        repo_root=tmp_path,
        log_path=tmp_path / "scan.log",
        outdir=outdir,
        figdir=tmp_path / "fig",
        prefix="demo",
    )
    write_dvr_section(xyzin, dvr_section_from_request(request))
    calls = {}

    def fake_run(run_request, *, timeout=None):
        calls["request"] = run_request
        calls["timeout"] = timeout
        _write_cli_dvr_outputs(run_request.outdir, run_request.normalized_prefix)
        manifest = run_request.outdir / f"{run_request.normalized_prefix}_manifest.json"
        manifest.write_text("{}\n", encoding="utf-8")
        return SimpleNamespace(manifest_path=manifest, status="complete")

    monkeypatch.setattr("matrix_dvr.run_dvr_request", fake_run)

    rc = matrix_run.main(["dvr", "run", "--xyzin", str(xyzin), "--timeout", "3"])
    out = capsys.readouterr().out
    section = read_dvr_section(xyzin)

    assert rc == 0
    assert calls["request"].log_path == tmp_path / "scan.log"
    assert calls["request"].outdir == outdir
    assert calls["timeout"] == 3.0
    assert section.status == "complete"
    assert section.outputs["levels"] == outdir / "demo_levels.csv"
    assert "manifest:" in out
    assert "status: complete" in out
    assert "Updated #DVR" in out


def test_dvr_run_cli_builds_log_request_and_updates_xyzin(tmp_path, monkeypatch, capsys):
    from matrix_dvr import read_dvr_section

    log = tmp_path / "scan.log"
    xyzin = tmp_path / "molecule.xyzin"
    outdir = tmp_path / "dvr"
    log.write_text("scan\n", encoding="utf-8")
    xyzin.write_text("1\ncomment\nH 0.0 0.0 0.0\n", encoding="utf-8")
    calls = {}

    def fake_run(run_request, *, timeout=None):
        calls["request"] = run_request
        _write_cli_dvr_outputs(run_request.outdir, run_request.normalized_prefix)
        manifest = run_request.outdir / f"{run_request.normalized_prefix}_manifest.json"
        manifest.write_text("{}\n", encoding="utf-8")
        return SimpleNamespace(manifest_path=manifest, status="complete")

    monkeypatch.setattr("matrix_dvr.run_dvr_request", fake_run)

    rc = matrix_run.main(
        [
            "dvr",
            "run",
            str(log),
            "--outdir",
            str(outdir),
            "--prefix",
            "demo",
            "--solver",
            "sinc-dvr",
            "--xyzin",
            str(xyzin),
        ]
    )
    section = read_dvr_section(xyzin)

    assert rc == 0
    assert calls["request"].log_path == log
    assert calls["request"].outdir == outdir
    assert calls["request"].solver == "sinc-dvr"
    assert section.status == "complete"
    assert section.manifest_path == outdir / "demo_manifest.json"
    assert "Updated #DVR" in capsys.readouterr().out


def test_fragments_plan_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyz"

    def fake_write(target):
        calls["target"] = target

    monkeypatch.setattr("matrix_fragments.write_fragment_plan_section", fake_write)

    rc = matrix_run.main(["fragments", "plan", str(path)])

    assert rc == 0
    assert calls == {"target": path}
    assert "Planned MATRIX fragment workflow" in capsys.readouterr().out


def test_fragments_build_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"

    class FakeDefinition:
        reference_fragment = "F001"
        fragments = (object(), object())

    def fake_write(target):
        calls["target"] = target
        return FakeDefinition()

    monkeypatch.setattr("matrix_fragments.write_fragment_build_section", fake_write)

    rc = matrix_run.main(["fragments", "build", str(path)])

    assert rc == 0
    assert calls == {"target": path}
    assert "Built MATRIX fragments" in capsys.readouterr().out


def test_fragments_set_state_cli_calls_shared_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"

    class FakeDefinition:
        fragments = (object(), object())

    def fake_write(target, states):
        calls["target"] = target
        calls["states"] = states
        return FakeDefinition()

    monkeypatch.setattr("matrix_fragments.write_fragment_electronic_states", fake_write)

    rc = matrix_run.main(["fragments", "set-state", str(path), "F001:0:1", "F002:-1:2"])

    assert rc == 0
    assert calls == {"target": path, "states": {"F001": (0, 1), "F002": (-1, 2)}}
    assert "Updated MATRIX fragment electronic states" in capsys.readouterr().out


def test_fragments_centers_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"

    class FakeDefinition:
        centers = (object(), object(), object())
        interactions = (object(),)

    def fake_write(target):
        calls["target"] = target
        return FakeDefinition()

    monkeypatch.setattr("matrix_fragments.write_interaction_center_section", fake_write)

    rc = matrix_run.main(["fragments", "centers", str(path)])

    assert rc == 0
    assert calls == {"target": path}
    assert "Built MATRIX interaction centers" in capsys.readouterr().out


def test_rovib_summarize_cli_prints_summary(tmp_path, capsys):
    path = tmp_path / "molecule.xyzin"
    path.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0 0 0",
                "",
                "#ROTATIONAL",
                "A_MHz = 1000.0",
                "B_MHz = 900.0",
                "C_MHz = 800.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = matrix_run.main(["rovib", "summarize", str(path)])

    assert rc == 0
    assert "rotational: A=1000MHz B=900MHz C=800MHz" in capsys.readouterr().out


def test_lock_rotor_input_cli_writes_compatibility_input(tmp_path, capsys):
    path = tmp_path / "molecule.xyzin"
    out = tmp_path / "wmsrot.txt"
    path.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0 0 0",
                "",
                "#ROTATIONAL",
                "rotor_type = linear",
                "B_MHz = 60000.0",
                "Dipole_a_D = 1.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = matrix_run.main(
        ["lock", "rotor-input", str(path), "--out", str(out), "--j-max", "3", "--reduction", "S"]
    )

    assert rc == 0
    assert "Wrote LOCK compatibility input" in capsys.readouterr().out
    text = out.read_text(encoding="utf-8")
    assert "rotor_type = linear" in text
    assert "B_MHz = 60000" in text
    assert "J_MAX = 3" in text
    assert "DJ_MHz = 0" in text


def test_lock_esalc_scan_help_uses_only_public_esalc_name(capsys):
    with pytest.raises(SystemExit, match="0"):
        matrix_run.main(["lock", "tunneling", "esalc-scan", "--help"])

    help_text = capsys.readouterr().out
    assert "--esalc-coordinate" in help_text
    assert "SONIC" not in help_text
    assert "WMS" not in help_text


def test_lock_rotor_spectrum_cli_calls_native_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"
    out = tmp_path / "spectrum.csv"
    path.write_text("1\nh\nH 0 0 0\n\n#ROTATIONAL\nB_MHz = 1000\n", encoding="utf-8")

    def fake_write(
        target,
        output,
        *,
        plot_path=None,
        table_path=None,
        fwhm_MHz=0.0,
        options=None,
        write_section=True,
    ):
        calls["target"] = target
        calls["output"] = output
        calls["options"] = options
        output.write_text("Frequency (MHz),Relative intensity\n1.0,2.0\n", encoding="utf-8")
        return SimpleNamespace(
            csv_path=output,
            plot_path=plot_path,
            table_path=table_path,
            transitions=(object(),),
        )

    monkeypatch.setattr("matrix_rovib.write_lock_rotor_spectrum_outputs", fake_write)

    rc = matrix_run.main(
        [
            "lock",
            "rotor-spectrum",
            str(path),
            "--out",
            str(out),
            "--j-min",
            "2",
            "--j-max",
            "5",
            "--reduction",
            "A",
            "--no-c-type",
        ]
    )

    assert rc == 0
    assert calls["target"] == path
    assert calls["output"] == out
    assert calls["options"].j_min == 2
    assert calls["options"].j_max == 5
    assert calls["options"].reduction == "A"
    assert calls["options"].c_type is False
    assert "Wrote LOCK spectrum line list" in capsys.readouterr().out


def test_thermo_cli_calls_shared_pipeline(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"
    report = tmp_path / "custom.report"

    def fake_run(target, *, report=True, report_path=None, write_section=True, **kwargs):
        calls["target"] = target
        calls["report"] = report
        calls["report_path"] = report_path
        calls["write_section"] = write_section
        calls.update(kwargs)
        return SimpleNamespace(total=SimpleNamespace(Q_dimless=12.5))

    monkeypatch.setattr("matrix_thermo.run_thermo_on_xyzin", fake_run)

    rc = matrix_run.main(
        [
            "thermo",
            str(path),
            "--out",
            str(report),
            "--no-write-section",
            "--cutoff-cm1",
            "20",
            "--keep-low-positive",
        ]
    )

    assert rc == 0
    assert calls == {
        "target": path,
        "report": True,
        "report_path": report,
        "write_section": False,
        "cutoff_cm1": 20.0,
        "keep_low_positive": True,
    }
    out = capsys.readouterr().out
    assert "Ran MATRIX Thermo" in out
    assert "Q=12.5" in out


def test_gicforge_plan_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyz"

    def fake_write(target, *, symmetrize=False, sycart=False, fragment_mode="special-coordinates"):
        calls["target"] = target
        calls["symmetrize"] = symmetrize
        calls["sycart"] = sycart
        calls["fragment_mode"] = fragment_mode

    monkeypatch.setattr("matrix_smith.write_gicforge_plan_sections", fake_write)

    rc = matrix_run.main(["gicforge", "plan", str(path), "--symmetrize", "--sycart"])

    assert rc == 0
    assert calls == {
        "target": path,
        "symmetrize": True,
        "sycart": True,
        "fragment_mode": "special-coordinates",
    }
    assert "Planned GICForge workflow" in capsys.readouterr().out


def test_gicforge_build_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"

    class FakeDefinition:
        gics = (object(), object())
        rank = 2

    def fake_write(target, *, symmetrize=False, sycart=False):
        calls["target"] = target
        calls["symmetrize"] = symmetrize
        calls["sycart"] = sycart
        return FakeDefinition()

    monkeypatch.setattr("matrix_smith.write_gicforge_build_sections", fake_write)

    rc = matrix_run.main(["gicforge", "build", str(path), "--symmetrize", "--sycart"])

    assert rc == 0
    assert calls == {"target": path, "symmetrize": True, "sycart": True}
    assert "Built GICForge definition" in capsys.readouterr().out


def test_gicforge_build_cli_requires_explicit_transition_state_path(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "transition-state.xyzin"

    class FakeDefinition:
        gics = (object(),)
        rank = 1

    def fake_write(target, **kwargs):
        calls["target"] = target
        calls.update(kwargs)
        return FakeDefinition()

    monkeypatch.setattr("matrix_smith.write_gicforge_build_sections", fake_write)

    rc = matrix_run.main(
        [
            "smith",
            "build",
            str(path),
            "--stationary-point",
            "transition-state",
            "--no-diagnostics",
        ]
    )

    assert rc == 0
    assert calls == {
        "target": path,
        "symmetrize": False,
        "sycart": False,
        "fragment_context": "transition_state",
    }
    assert "Built GICForge definition" in capsys.readouterr().out


def test_gicforge_build_cli_enables_local_salc_contract(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"

    class FakeDefinition:
        gics = (object(),)
        rank = 1

    def fake_write(target, **kwargs):
        calls["target"] = target
        calls.update(kwargs)
        return FakeDefinition()

    monkeypatch.setattr("matrix_smith.write_gicforge_build_sections", fake_write)

    rc = matrix_run.main(
        [
            "smith",
            "build",
            str(path),
            "--local-salc",
            "--local-zeff-tolerance",
            "0.08",
            "--local-distance-tolerance",
            "0.04",
            "--local-template-rms-threshold",
            "0.15",
            "--local-template-margin",
            "0.03",
            "--local-angle-class-tolerance",
            "0.025",
            "--no-diagnostics",
        ]
    )

    assert rc == 0
    assert calls["local_salc"] is True
    settings = calls["local_salc_settings"]
    assert settings.zeff_tolerance == pytest.approx(0.08)
    assert settings.distance_tolerance_angstrom == pytest.approx(0.04)
    assert settings.template_rms_threshold == pytest.approx(0.15)
    assert settings.template_min_margin == pytest.approx(0.03)
    assert settings.angle_class_tolerance == pytest.approx(0.025)
    assert calls["target"] == path
    assert "Built GICForge definition" in capsys.readouterr().out


def test_smith_build_automatically_writes_human_report_and_cartesian_motions(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "molecule.xyzin"
    path.write_text("placeholder\n", encoding="utf-8")
    calls = {}

    class FakeDefinition:
        gics = (object(),)
        rank = 1

    class FakeDiagnostics:
        output_directory = tmp_path / "molecule_sonic"

    monkeypatch.setattr(
        "matrix_smith.write_gicforge_build_sections",
        lambda *_args, **_kwargs: FakeDefinition(),
    )

    def fake_diagnostics(target, output_directory=None, **kwargs):
        calls["target"] = target
        calls["output"] = output_directory
        calls.update(kwargs)
        return FakeDiagnostics()

    monkeypatch.setattr("matrix_smith.write_sonic_diagnostics", fake_diagnostics)

    assert matrix_run.main(["smith", "build", str(path)]) == 0
    assert calls["target"] == path
    assert calls["output"] is None
    assert callable(calls["progress_callback"])
    assert "Wrote SMITH ESALC diagnostics" in capsys.readouterr().out


def test_smith_cli_alias_calls_gicforge_build_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"

    class FakeDefinition:
        gics = (object(),)
        rank = 1

    def fake_write(target, *, symmetrize=False, sycart=False):
        calls["target"] = target
        calls["symmetrize"] = symmetrize
        calls["sycart"] = sycart
        return FakeDefinition()

    monkeypatch.setattr("matrix_smith.write_gicforge_build_sections", fake_write)

    rc = matrix_run.main(["smith", "build", str(path), "--symmetrize"])

    assert rc == 0
    assert calls == {"target": path, "symmetrize": True, "sycart": False}
    assert "Built GICForge definition" in capsys.readouterr().out


def test_smith_cli_alias_calls_gicforge_build_writer_with_reduced_group(
    tmp_path, monkeypatch, capsys
):
    calls = {}
    path = tmp_path / "molecule.xyzin"

    class FakeDefinition:
        gics = (object(),)
        rank = 1

    def fake_write(target, *, symmetrize=False, sycart=False, symmetry_group=None):
        calls["target"] = target
        calls["symmetrize"] = symmetrize
        calls["sycart"] = sycart
        calls["symmetry_group"] = symmetry_group
        return FakeDefinition()

    monkeypatch.setattr("matrix_smith.write_gicforge_build_sections", fake_write)

    rc = matrix_run.main(["smith", "build", str(path), "--symmetrize", "--symmetry-group", "C1"])

    assert rc == 0
    assert calls == {"target": path, "symmetrize": True, "sycart": False, "symmetry_group": "C1"}
    assert "Built GICForge definition" in capsys.readouterr().out


def test_smith_standalkeymaker_cli_calls_single_input_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    source = tmp_path / "water.smith.xyz"
    output = tmp_path / "water.xyzin"
    source.write_text("1\nh\nH 0 0 0\n\n#SMITH\nsymmetrize = false\n", encoding="utf-8")

    class FakeDefinition:
        gics = (object(), object())
        rank = 2

    def fake_write(input_path, output_path=None):
        calls["input"] = input_path
        calls["output"] = output_path
        return FakeDefinition()

    monkeypatch.setattr("matrix_smith.write_smith_build_sections_from_input", fake_write)

    rc = matrix_run.main(["SMITH", "standalone", str(source), str(output)])

    assert rc == 0
    assert calls == {"input": source, "output": output}
    assert "Built SMITH/ESALC definition" in capsys.readouterr().out


def test_gicforge_cli_reserves_improper_translation_for_gaussian_export(tmp_path):
    path = tmp_path / "molecule.xyzin"
    with pytest.raises(SystemExit):
        matrix_run.main(["gicforge", "plan", str(path), "--improper-dihedrals"])
    with pytest.raises(SystemExit):
        matrix_run.main(["gicforge", "build", str(path), "--improper-dihedrals"])


def test_gicforge_cli_accepts_pseudo_bond_fragment_mode(tmp_path, monkeypatch):
    calls = {}
    path = tmp_path / "molecule.xyzin"

    def fake_plan(target, *, fragment_mode="special-coordinates", **_kwargs):
        calls["plan"] = (target, fragment_mode)

    def fake_build(target, *, fragment_mode=None, **_kwargs):
        calls["build"] = (target, fragment_mode)
        return SimpleNamespace(gics=(), rank=0)

    monkeypatch.setattr("matrix_smith.write_gicforge_plan_sections", fake_plan)
    monkeypatch.setattr("matrix_smith.write_gicforge_build_sections", fake_build)

    assert matrix_run.main(["gicforge", "plan", str(path), "--fragment-mode", "pseudo-bonds"]) == 0
    assert matrix_run.main(["gicforge", "build", str(path), "--fragment-mode", "pseudo-bonds"]) == 0

    assert calls == {"plan": (path, "pseudo-bonds"), "build": (path, "pseudo-bonds")}


def test_gicforge_cli_passes_local_xh_policy(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"

    class FakeDefinition:
        gics = (object(),)
        rank = 1

    def fake_plan(target, **kwargs):
        calls["plan"] = (target, kwargs)

    def fake_build(target, **kwargs):
        calls["build"] = (target, kwargs)
        return FakeDefinition()

    monkeypatch.setattr("matrix_smith.write_gicforge_plan_sections", fake_plan)
    monkeypatch.setattr("matrix_smith.write_gicforge_build_sections", fake_build)

    rc_plan = matrix_run.main(
        [
            "gicforge",
            "plan",
            str(path),
            "--local-xh-class",
            "XH2",
            "--local-xh-bond",
            "1-2",
        ]
    )
    rc_build = matrix_run.main(
        [
            "gicforge",
            "build",
            str(path),
            "--xh-stretch-policy",
            "local-selected",
            "--local-xh-class",
            "XH3",
        ]
    )

    assert rc_plan == 0
    assert rc_build == 0
    assert calls["plan"][0] == path
    assert calls["plan"][1]["xh_stretch_policy"] == "local-selected"
    assert calls["plan"][1]["local_xh_classes"] == ("XH2",)
    assert calls["plan"][1]["local_xh_bonds"] == ((1, 2),)
    assert calls["build"][0] == path
    assert calls["build"][1]["xh_stretch_policy"] == "local-selected"
    assert calls["build"][1]["local_xh_classes"] == ("XH3",)
    assert "Built GICForge definition" in capsys.readouterr().out


def test_gf_cli_runs_xyzin_report_and_csv_export(tmp_path, monkeypatch, capsys):
    calls = {}
    fchk = tmp_path / "job.fchk"
    xyzin = tmp_path / "molecule.xyzin"
    out = tmp_path / "gf.txt"
    csv_dir = tmp_path / "csv"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")

    def fake_run(
        fchk_path,
        xyzin_path,
        *,
        scale_path=None,
        scale_records=(),
        scale_class_records=(),
        local=False,
        force_threshold=None,
        block_by_irrep=False,
        subtract_electrostatic=False,
        subtract_uff_vdw=False,
        nonbonded_14_scale=0.5,
        large_amplitude_frequency_cutoff_cm=250.0,
        large_amplitude_frequency_model="projected",
        cv_correction=False,
        cv_correction_sigma_scale=1.3,
        cv_correction_threshold=0.9,
    ):
        calls["run"] = (
            fchk_path,
            xyzin_path,
            scale_path,
            scale_records,
            scale_class_records,
            local,
            force_threshold,
            block_by_irrep,
            subtract_electrostatic,
            subtract_uff_vdw,
            nonbonded_14_scale,
            large_amplitude_frequency_cutoff_cm,
            large_amplitude_frequency_model,
            cv_correction,
            cv_correction_sigma_scale,
            cv_correction_threshold,
        )
        return _fake_gf_report("gf report", fchk_path, xyzin=xyzin_path)

    def fake_csv(report, outdir, *, prefix="gf"):
        calls["csv"] = (report.text, outdir, prefix)
        return {"frequencies.csv": outdir / "gic_gf_frequencies.csv"}

    monkeypatch.setattr("matrix_gf.run_xyzin_gf_report_from_fchk", fake_run)
    monkeypatch.setattr("matrix_gf.write_csv_tables", fake_csv)

    rc = matrix_run.main(
        [
            "gf",
            "--fchk",
            str(fchk),
            "--xyzin",
            str(xyzin),
            "--out",
            str(out),
            "--csv-dir",
            str(csv_dir),
            "--scale",
            "GIC003=0.9",
            "--scale-class",
            "CH_stretches:0.95:R(1,2)|R(1,3)",
            "--local",
            "--symmetry-blocks",
            "--force-threshold",
            "1e-8",
            "--large-amplitude-frequency-cutoff-cm",
            "300",
            "--large-amplitude-frequency-model",
            "projected",
            "--cv-correction",
            "--cv-correction-sigma-scale",
            "1.3",
            "--cv-correction-threshold",
            "0.9",
            "--subtract-electrostatic",
            "--subtract-uff-vdw",
            "--nonbonded-14-scale",
            "0.25",
        ]
    )

    assert rc == 0
    assert calls["run"] == (
        fchk,
        xyzin,
        None,
        ("GIC003=0.9",),
        ("CH_stretches:0.95:R(1,2)|R(1,3)",),
        True,
        1.0e-8,
        True,
        True,
        True,
        0.25,
        300.0,
        "projected",
        True,
        1.3,
        0.9,
    )
    assert calls["csv"] == ("gf report", csv_dir, "gic_gf")
    assert out.read_text(encoding="utf-8") == "gf report\n"
    output = capsys.readouterr().out
    assert "Wrote TRINITY harmonic report" in output
    assert "Updated #GF_PED" in output
    section = read_gf_ped_section(xyzin)
    assert section.source_kind == "fchk"
    assert section.source_path == fchk
    assert section.report_path == out
    assert section.csv_dir == csv_dir
    assert section.matrix_model == "FULL+IRREP_BLOCKS"


def test_gicforge_bmatrix_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"
    output = tmp_path / "bmat.out"

    class FakeMatrix:
        rows = ((1.0, 2.0, 3.0),)
        cartesian_columns = ("1:X", "1:Y", "1:Z")

    def fake_write(target, out):
        calls["target"] = target
        calls["output"] = out
        return FakeMatrix()

    monkeypatch.setattr("matrix_smith.write_gic_b_matrix", fake_write)

    rc = matrix_run.main(["gicforge", "bmatrix", str(path), str(output)])

    assert rc == 0
    assert calls == {"target": path, "output": output}
    assert "Wrote GIC B matrix" in capsys.readouterr().out


def test_gicforge_report_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"
    output = tmp_path / "gicforge_report.txt"

    def fake_write(target, out):
        calls["target"] = target
        calls["output"] = out
        return out

    monkeypatch.setattr("matrix_smith.write_gic_report", fake_write)

    rc = matrix_run.main(["gicforge", "report", str(path), str(output)])

    assert rc == 0
    assert calls == {"target": path, "output": output}
    assert "Wrote MATRIX SMITH/ESALC report" in capsys.readouterr().out


def test_smith_motions_cli_calls_diagnostic_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"
    output = tmp_path / "sonic-motion"

    class FakeDiagnostics:
        output_directory = output
        motions = (object(), object())

    def fake_write(target, output_directory=None, **kwargs):
        calls["target"] = target
        calls["output"] = output_directory
        calls.update(kwargs)
        return FakeDiagnostics()

    monkeypatch.setattr("matrix_smith.write_sonic_diagnostics", fake_write)

    rc = matrix_run.main(
        [
            "smith",
            "motions",
            str(path),
            str(output),
            "--distance-step",
            "0.04",
            "--angle-step-degrees",
            "4",
            "--ring-step-degrees",
            "6",
            "--metric",
            "mass-weighted",
            "--mass-source",
            "default-isotope",
            "--isotopologue-label",
            "parent",
            "--max-atom-displacement",
            "0.12",
            "--topology-workers",
            "2",
        ]
    )

    assert rc == 0
    assert calls["target"] == path
    assert calls["output"] == output
    assert calls["distance_step_angstrom"] == pytest.approx(0.04)
    assert calls["angle_step_radian"] == pytest.approx(np.deg2rad(4.0))
    assert calls["ring_puckering_step_radian"] == pytest.approx(np.deg2rad(6.0))
    assert calls["cartesian_metric"] == "mass-weighted"
    assert calls["mass_source"] == "default-isotope"
    assert calls["isotopologue_label"] == "parent"
    assert calls["max_atom_displacement_angstrom"] == pytest.approx(0.12)
    assert calls["topology_workers"] == 2
    assert calls["use_topology_cache"] is True
    assert callable(calls["progress_callback"])
    assert "Wrote SMITH ESALC Cartesian motions" in capsys.readouterr().out


def test_smith_view_cli_launches_shared_motion_viewer(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    path = tmp_path / "molecule.xyzin"
    hessian = tmp_path / "sonic-hessian.json"
    calls = {}

    def fake_launch(target, **kwargs):
        calls["target"] = target
        calls.update(kwargs)
        return 0

    monkeypatch.setattr("matrix_gui.motion_viewer.launch_motion_viewer", fake_launch)

    assert (
        matrix_run.main(
            [
                "smith",
                "view",
                str(path),
                "--source",
                "normal-sonic",
                "--sonic-hessian",
                str(hessian),
            ]
        )
        == 0
    )
    assert calls == {
        "target": path,
        "source": "normal-sonic",
        "sonic_hessian": hessian,
    }


def test_gicforge_salc_snapshot_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    path = tmp_path / "molecule.xyzin"
    output = tmp_path / "salc_snapshot.json"

    def fake_write(target, out):
        calls["target"] = target
        calls["output"] = out
        return out

    monkeypatch.setattr("matrix_smith.write_salc_snapshot_from_xyzin", fake_write)

    rc = matrix_run.main(["gicforge", "salc-snapshot", str(path), str(output)])

    assert rc == 0
    assert calls == {"target": path, "output": output}
    assert "Wrote MATRIX SMITH SALC snapshot" in capsys.readouterr().out


def test_gicforge_corpus_cli_prints_inventory(capsys):
    rc = matrix_run.main(["gicforge", "corpus", "--root", str(GIC_CORPUS)])

    out = capsys.readouterr().out
    assert rc == 0
    expected_total = 157 if (GIC_CORPUS / "c6h5.fchk").is_file() else 151
    assert f"TOTAL_FILES {expected_total}" in out
    assert "SUFFIX .inp 129" in out
    assert "ROLE legacy_gic_input 129" in out


def test_gicforge_corpus_cli_filters_paths(capsys):
    rc = matrix_run.main(
        [
            "gicforge",
            "corpus",
            "--root",
            str(GIC_CORPUS),
            "--format",
            "paths",
            "--suffix",
            ".inp",
            "--limit",
            "2",
        ]
    )

    lines = capsys.readouterr().out.splitlines()
    assert rc == 0
    assert len(lines) == 2
    assert all(line.endswith(".inp") for line in lines)


def test_gicforge_corpus_audit_cli_prints_parser_budget(capsys):
    rc = matrix_run.main(["gicforge", "corpus-audit", "--root", str(GIC_CORPUS)])

    out = capsys.readouterr().out
    assert rc == 0
    assert "TOTAL_FILES 132" in out
    assert "PASS 131" in out
    assert "FAIL 1" in out
    assert "SOURCE_FORMAT gaussian_zmatrix_input " in out


def test_gicforge_corpus_audit_cli_prints_failures(capsys):
    rc = matrix_run.main(
        [
            "gicforge",
            "corpus-audit",
            "--root",
            str(GIC_CORPUS),
            "--format",
            "failures",
            "--limit",
            "1",
        ]
    )

    lines = capsys.readouterr().out.splitlines()
    assert rc == 0
    assert len(lines) == 1
    assert lines[0].startswith("FAIL ")
    assert "Error" in lines[0]


def test_gicforge_fortran_audit_cli_prints_summary(tmp_path, monkeypatch, capsys):
    from matrix_smith import GICForgeFortranAudit, GICForgeFortranAuditResult

    calls = {}

    def fake_audit(**kwargs):
        calls.update(kwargs)
        return GICForgeFortranAudit(
            root=kwargs["root"],
            workdir=kwargs["workdir"],
            tolerance=kwargs["tolerance"],
            results=(
                GICForgeFortranAuditResult(
                    molecule="naphtalene.inp",
                    source=kwargs["root"] / "naphtalene.inp",
                    status="PASS",
                    oracle_rank=48,
                    fortran_rank=48,
                    oracle_row_rank=48,
                    fortran_row_rank=48,
                    row_space_residual=1.0e-10,
                ),
            ),
        )

    monkeypatch.setattr("matrix_smith.audit_gicforge_fortran_corpus", fake_audit)

    rc = matrix_run.main(
        [
            "gicforge",
            "fortran-audit",
            "--root",
            str(GIC_CORPUS),
            "--workdir",
            str(tmp_path / "audit"),
            "--molecule",
            "naphtalene.inp",
            "--tolerance",
            "1e-7",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls["root"] == GIC_CORPUS
    assert calls["workdir"] == tmp_path / "audit"
    assert calls["molecules"] == ["naphtalene.inp"]
    assert calls["tolerance"] == 1.0e-7
    assert "PASS 1" in out
    assert "MIXED_SYMMETRY_GROUPS 0" in out
    assert "CASE PASS naphtalene.inp" in out
    assert "mixed_symmetry_groups=0" in out


def test_semiexp_benchmark_cli_calls_paper_artifact_generator(tmp_path, monkeypatch, capsys):
    calls = {}
    snapshot = tmp_path / "snapshot.json"
    outdir = tmp_path / "paper"

    def fake_generate(**kwargs):
        calls.update(kwargs)
        return (
            {"cases": {"water": {}}, "planar_pair_diagnostics": {"azulene": {}}},
            {"summary_tex": outdir / "benchmark_summary.tex"},
        )

    monkeypatch.setattr("matrix_morpheus.generate_paper_benchmark_artifacts", fake_generate)

    rc = matrix_run.main(
        [
            "semiexp-benchmark",
            "--snapshot",
            str(snapshot),
            "--outdir",
            str(outdir),
            "--no-refresh",
            "--update-snapshot",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {
        "snapshot_path": snapshot,
        "outdir": outdir,
        "refresh_from_outputs": False,
        "update_snapshot": True,
    }
    assert "cases: 1" in out
    assert f"summary_tex: {outdir / 'benchmark_summary.tex'}" in out


def test_semiexp_ensemble_paper_cli_calls_artifact_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    job = tmp_path / "ensemble.toml"
    paper_dir = tmp_path / "paper"
    outdir = tmp_path / "analysis"

    def fake_write(job_path, target_paper_dir, **kwargs):
        calls["job"] = job_path
        calls["paper_dir"] = target_paper_dir
        calls.update(kwargs)
        return {"prior_comparison": paper_dir / "generated" / "prior.tex"}

    monkeypatch.setattr("matrix_morpheus.write_ensemble_jpcl_artifacts", fake_write)

    rc = matrix_run.main(
        [
            "semiexp-ensemble-paper",
            "--job",
            str(job),
            "--paper-dir",
            str(paper_dir),
            "--outdir",
            str(outdir),
            "--soft-prior-sigma",
            "0.002",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls == {
        "job": job,
        "paper_dir": paper_dir,
        "outdir": outdir,
        "soft_prior_sigma": 0.002,
    }
    assert "prior_comparison:" in out


def test_semiexp_ensemble_scan_cli_calls_scan_helpers(tmp_path, monkeypatch, capsys):
    calls = {}
    job = tmp_path / "ensemble.toml"
    outdir = tmp_path / "scan"

    def fake_prior(job_path, target, **kwargs):
        calls["prior"] = (job_path, target, kwargs)
        return [{"prior_sigma": 1.0e-4}, {"prior_sigma": 1.0e-3}]

    def fake_synthon(job_path, target, **kwargs):
        calls["synthon"] = (job_path, target, kwargs)
        return [{"synthon_threshold": 0.01}]

    monkeypatch.setattr("matrix_morpheus.run_ensemble_prior_scan", fake_prior)
    monkeypatch.setattr("matrix_morpheus.run_ensemble_synthon_threshold_scan", fake_synthon)

    rc_prior = matrix_run.main(
        [
            "semiexp-ensemble-prior-scan",
            "--job",
            str(job),
            "--outdir",
            str(outdir / "prior"),
            "--sigma",
            "0.0001",
            "--sigma",
            "0.001",
        ]
    )
    out_prior = capsys.readouterr().out
    rc_synthon = matrix_run.main(
        [
            "semiexp-ensemble-synthon-scan",
            "--job",
            str(job),
            "--outdir",
            str(outdir / "synthon"),
            "--threshold",
            "0.01",
        ]
    )
    out_synthon = capsys.readouterr().out

    assert rc_prior == 0
    assert rc_synthon == 0
    assert calls["prior"] == (job, outdir / "prior", {"sigmas": (1.0e-4, 1.0e-3)})
    assert calls["synthon"] == (job, outdir / "synthon", {"thresholds": (0.01,)})
    assert "rows: 2" in out_prior
    assert "rows: 1" in out_synthon


def test_multistructure_reference_search_cli_calls_library(tmp_path, monkeypatch, capsys):
    calls = {}
    query = tmp_path / "query.xyz"
    outdir = tmp_path / "matches"

    def fake_search(query_xyz, **kwargs):
        calls["query"] = query_xyz
        calls.update(kwargs)
        return SimpleNamespace(
            library_root=tmp_path / "se_geometries",
            matches=(SimpleNamespace(slug="water", similarity_combined=0.99),),
            skipped=(),
        )

    monkeypatch.setattr("matrix_morpheus.search_reference_library", fake_search)

    rc = matrix_run.main(
        [
            "multistructure-reference-search",
            "--query-xyz",
            str(query),
            "--outdir",
            str(outdir),
            "--top-k",
            "3",
            "--ring-weight",
            "0.4",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls["query"] == query
    assert calls["outdir"] == outdir
    assert calls["top_k"] == 3
    assert calls["include_ring_comparison"] is True
    assert calls["ring_weight"] == 0.4
    assert "top_match: water similarity=0.99" in out


def test_multistructure_build_reference_geometry_cli_calls_library(tmp_path, monkeypatch, capsys):
    calls = {}
    query = tmp_path / "query.xyz"
    outdir = tmp_path / "assisted"

    def fake_build(query_xyz, **kwargs):
        calls["query"] = query_xyz
        calls.update(kwargs)
        return SimpleNamespace(
            library_root=tmp_path / "se_geometries",
            targets=(object(), object()),
            unmatched=(object(),),
            iterations=4,
            rms_target_residual_final=1.2e-4,
        )

    monkeypatch.setattr("matrix_morpheus.build_reference_assisted_geometry", fake_build)

    rc = matrix_run.main(
        [
            "multistructure-build-reference-geometry",
            "--query-xyz",
            str(query),
            "--outdir",
            str(outdir),
            "--top-library-matches",
            "5",
            "--max-fragment-matches",
            "2",
            "--apply-kind",
            "bond",
            "--apply-kind",
            "angle",
            "--no-ring-comparison",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert calls["query"] == query
    assert calls["outdir"] == outdir
    assert calls["top_library_matches"] == 5
    assert calls["max_fragment_matches"] == 2
    assert calls["apply_kinds"] == ("bond", "angle")
    assert calls["include_ring_comparison"] is False
    assert "targets: 2" in out
    assert "unmatched: 1" in out


def test_gicforge_gaussian_input_cli_calls_writer(tmp_path, monkeypatch, capsys):
    calls = {}
    xyzin = tmp_path / "molecule.xyzin"
    output = tmp_path / "molecule.gjf"

    def fake_write(
        target,
        out,
        *,
        route,
        title=None,
        charge=None,
        multiplicity=None,
        g16_compatibility=False,
    ):
        calls["target"] = target
        calls["output"] = out
        calls["route"] = route
        calls["title"] = title
        calls["charge"] = charge
        calls["multiplicity"] = multiplicity
        calls["g16_compatibility"] = g16_compatibility
        return out

    monkeypatch.setattr("matrix_smith.write_gicforge_gaussian_input", fake_write)

    rc = matrix_run.main(
        [
            "gicforge",
            "gaussian-input",
            str(xyzin),
            str(output),
            "--route",
            "#p hf/3-21g opt",
            "--title",
            "job",
            "--charge",
            "1",
            "--multiplicity",
            "2",
        ]
    )

    assert rc == 0
    assert calls == {
        "target": xyzin,
        "output": output,
        "route": "#p hf/3-21g opt",
        "title": "job",
        "charge": 1,
        "multiplicity": 2,
        "g16_compatibility": False,
    }
    assert "Wrote Gaussian input" in capsys.readouterr().out


def _write_cli_dvr_outputs(outdir: Path, prefix: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{prefix}_summary.txt").write_text(
        "Mass-weighted path Hamiltonian\n",
        encoding="utf-8",
    )
    (outdir / f"{prefix}_levels.csv").write_text(
        "state,energy_cm-1,energy_above_ground_cm-1\n0,10.0,0.0\n",
        encoding="utf-8",
    )
    (outdir / f"{prefix}_grid.csv").write_text(
        "grid,s_au,s_sqrtamu_angstrom,V_cm-1\n0,0.0,0.0,0.0\n",
        encoding="utf-8",
    )
