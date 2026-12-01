"""ORACLE native xTB contract, round trips and resource-bounded qualification.

The electronic cases in this module are run on a verified compute host.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from matrix_oracle.electronic_population import (
    MatrixGFN2OraclePopulationBackend,
    OracleElectronicPopulationWorkflow,
    create_population_workflow,
    run_standard_hbond_training,
)
from matrix_qm.xtb_population import (
    XTBPopulationObservables,
    read_xtb_population_section,
    write_xtb_population_section,
    xtb_population_from_dict,
)


WATER = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.927297, 0.0]])


def sample():
    return XTBPopulationObservables(
        np.array([-0.8, 0.4, 0.4]),
        {(0, 1): 0.95, (0, 2): 0.95},
        np.zeros(3),
        8.0,
        0,
        1,
    )


def test_native_contract_roundtrip_keeps_definitions_and_exact_zero(tmp_path):
    population = sample()
    payload = population.to_dict(source="ORACLE/MATRIX-GFN2")
    assert payload["charge_model"] == "SCC"
    assert payload["electron_space"] == "XTB_VALENCE"
    assert "cm5_charges" not in payload
    assert not hasattr(population, "cm5_charges")
    assert xtb_population_from_dict(payload).mayer_bond_orders[1, 2] == 0.0
    path = tmp_path / "water.xyzin"
    path.write_text("3\nwater\nO 0 0 0\nH .9572 0 0\nH -.239987 .927297 0\n")
    write_xtb_population_section(path, population, source="ORACLE/MATRIX-GFN2")
    restored, source = read_xtb_population_section(path)
    assert source == "ORACLE/MATRIX-GFN2"
    np.testing.assert_array_equal(restored.atomic_charges, population.atomic_charges)
    np.testing.assert_array_equal(restored.spin_populations, population.spin_populations)


@pytest.mark.parametrize(
    "field,value",
    [
        ("atomic_charges", [0.0, 0.0, 1.0]),
        ("spin_populations", [1.0, 0.0, 0.0]),
        ("spin_populations", [0.0, 0.0]),
        ("electron_count", float("nan")),
        ("multiplicity", 0),
        ("charge_model", "CM5"),
    ],
)
def test_native_contract_rejects_incomplete_or_mislabeled_data(field, value):
    payload = sample().to_dict()
    payload[field] = value
    with pytest.raises(ValueError):
        xtb_population_from_dict(payload)


def test_sparse_native_result_is_never_materialized(monkeypatch):
    from matrix_gfn2 import GFN2Calculator
    from matrix_gfn2.sparse_observables import LazyAtomicPairMatrix

    class NoDense(LazyAtomicPairMatrix):
        def to_dense(self):
            raise AssertionError("sparse populations must not materialize a dense matrix")

    class Calculator:
        def __init__(self, atoms, **options):
            self.atomic_numbers = (8, 1, 1)
            self.parameters = SimpleNamespace(
                elements={
                    8: SimpleNamespace(shells=[SimpleNamespace(reference_occupation=6)]),
                    1: SimpleNamespace(shells=[SimpleNamespace(reference_occupation=1)]),
                }
            )

        def evaluate(self, coordinates, **options):
            assert options["compute_gradient"] is False
            assert options["compute_cm5"] is False
            return SimpleNamespace(
                converged=True,
                spin_populations=np.zeros(3),
                charges_electron=np.array([-0.8, 0.4, 0.4]),
                bond_orders=NoDense(3, np.array([1, 2]), np.array([0, 0]), np.array([0.95, 0.95])),
                density_solver="sparse-sp2",
                energy_hartree=-5.0,
            )

    monkeypatch.setattr("matrix_gfn2.GFN2Calculator", Calculator)
    assert GFN2Calculator is not Calculator
    calculation = create_population_workflow().calculate("water", ("O", "H", "H"), WATER)
    assert calculation.request["accuracy_level"] == "XTB"
    assert calculation.observables.bond_orders == {(0, 1): 0.95, (0, 2): 0.95}


def test_cache_reuse_and_separation(tmp_path):
    class Backend(MatrixGFN2OraclePopulationBackend):
        calls = 0

        def calculate(self, *args, **kwargs):
            self.calls += 1
            return sample(), -5.0, True

    backend = Backend()
    workflow = OracleElectronicPopulationWorkflow(backend, cache_directory=tmp_path)
    first = workflow.calculate("first", ("O", "H", "H"), WATER)
    second = workflow.calculate("second", ("O", "H", "H"), WATER)
    assert first.cache_key == second.cache_key and backend.calls == 1
    restored = OracleElectronicPopulationWorkflow(backend, cache_directory=tmp_path)
    np.testing.assert_array_equal(
        restored.calculate("third", ("O", "H", "H"), WATER).observables.atomic_charges,
        first.observables.atomic_charges,
    )
    assert backend.calls == 1
    other = OracleElectronicPopulationWorkflow(
        Backend(calculator_options={"temperature_kelvin": 100.0})
    )
    assert other.calculate("different", ("O", "H", "H"), WATER).cache_key != first.cache_key
    # A disk cache is optional: the memory cache must still avoid repeated SCF.
    memory_backend = Backend()
    memory = OracleElectronicPopulationWorkflow(memory_backend)
    memory.calculate("one", ("O", "H", "H"), WATER)
    memory.calculate("two", ("O", "H", "H"), WATER)
    assert memory_backend.calls == 1


def test_unconverged_populations_are_not_cached(tmp_path):
    class Backend(MatrixGFN2OraclePopulationBackend):
        def calculate(self, *args, **kwargs):
            return sample(), -5.0, False

    workflow = OracleElectronicPopulationWorkflow(Backend(), cache_directory=tmp_path)
    with pytest.raises(RuntimeError, match="unconverged"):
        workflow.calculate("water", ("O", "H", "H"), WATER)
    assert not list(tmp_path.glob("*.json"))


def test_native_charges_cannot_enter_cm5_training():
    with pytest.raises(ValueError, match="requires CM5"):
        run_standard_hbond_training(create_population_workflow())


def test_cli_and_configuration_expose_same_population_choices(tmp_path):
    from matrix_oracle.cli import build_parser
    from matrix_oracle.config import load_oracle_config

    args = build_parser().parse_args(
        [
            "analyze",
            "radical.xyz",
            "-o",
            "radical.xyzin",
            "--population-method",
            "matrix-gfn2",
            "--charge",
            "-1",
            "--multiplicity",
            "2",
        ]
    )
    assert (args.population_method, args.charge, args.multiplicity) == ("matrix-gfn2", -1, 2)
    config = tmp_path / "oracle.toml"
    config.write_text('[population]\nmethod="matrix-gfn2"\n')
    assert load_oracle_config(config).population.method == args.population_method


@pytest.mark.parametrize(
    "atoms,xyz,charge,multiplicity",
    [
        (("O", "H", "H"), WATER, 0, 1),
        (("H", "H"), np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]), 1, 2),
        (("O", "H"), np.array([[0.0, 0.0, 0.0], [0.97, 0.0, 0.0]]), -1, 1),
        (
            ("C", "H", "H", "H"),
            np.array(
                [[0.0, 0.0, 0.0], [1.08, 0.0, 0.0], [-0.54, 0.935307, 0.0], [-0.54, -0.935307, 0.0]]
            ),
            0,
            2,
        ),
    ],
)
def test_electronic_native_population_matches_standard_scf(atoms, xyz, charge, multiplicity):
    from matrix_gfn2 import GFN2Calculator

    calculator = GFN2Calculator(atoms, charge=charge, multiplicity=multiplicity)
    population_only = calculator.evaluate(xyz, compute_gradient=False, collect_telemetry=False)
    assert population_only.gradient_computed is False
    assert population_only.gradient_hartree_per_bohr.shape == (0, 3)
    reference = GFN2Calculator(atoms, charge=charge, multiplicity=multiplicity).evaluate(xyz)
    assert reference.gradient_computed is True
    np.testing.assert_allclose(
        reference.spin_populations, population_only.spin_populations, atol=1.0e-9
    )
    assert population_only.energy_hartree == pytest.approx(reference.energy_hartree, abs=1.0e-10)
    np.testing.assert_allclose(
        population_only.charges_electron, reference.charges_electron, atol=1.0e-9
    )
    np.testing.assert_allclose(population_only.bond_orders, reference.bond_orders, atol=1.0e-9)
    assert np.sum(population_only.charges_electron) == pytest.approx(charge, abs=1.0e-6)
    assert np.sum(population_only.spin_populations) == pytest.approx(multiplicity - 1, abs=1.0e-6)
    result = create_population_workflow().calculate(
        "smoke", atoms, xyz, charge=charge, multiplicity=multiplicity
    )
    assert result.observables.natoms == len(atoms)


def test_analyze_reuses_native_populations_without_cm5(tmp_path):
    from matrix_chem.link import electronic_population_overrides_from_xyzin
    from matrix_oracle.api import analyze_structure
    from matrix_core import read_sectioned_lines, section_content

    source = tmp_path / "water.xyz"
    source.write_text("3\nwater\nO 0 0 0\nH .9572 0 0\nH -.239987 .927297 0\n")
    output = tmp_path / "water.xyzin"
    analyze_structure(
        source, output, population_method="matrix-gfn2", cartesian_symmetrization="retain"
    )
    population, _ = read_xtb_population_section(output)
    overrides = electronic_population_overrides_from_xyzin(output)
    assert "SCC" in overrides["charge_source"]
    assert set(overrides["charges"]) == {0, 1, 2}
    assert not section_content(read_sectioned_lines(output), "QM_POPULATION")
    reused = tmp_path / "reused.xyzin"
    analyze_structure(output, reused, source_kind="enriched_xyz", cartesian_symmetrization="retain")
    np.testing.assert_array_equal(
        read_xtb_population_section(reused)[0].atomic_charges, population.atomic_charges
    )


def test_sparse_population_only_matches_dense_water():
    from matrix_gfn2 import GFN2Calculator

    tight = dict(
        scf_energy_tolerance_hartree=1.0e-12,
        scf_mixer_tolerance=1.0e-9,
        scf_wavefunction_tolerance_electron=1.0e-10,
        maximum_scf_iterations=200,
    )
    sparse = GFN2Calculator(("O", "H", "H"), density_solver="sparse-sp2", **tight)
    result = sparse.evaluate(WATER, compute_gradient=False, collect_telemetry=False)
    dense = GFN2Calculator(("O", "H", "H"), **tight).evaluate(WATER, compute_gradient=False)
    assert result.density_solver == "sparse-sp2"
    assert not result.gradient_computed
    assert result.energy_hartree == pytest.approx(dense.energy_hartree, abs=2.0e-6)
    np.testing.assert_allclose(result.charges_electron, dense.charges_electron, atol=2.0e-5)


def test_capture_consumer_uses_saved_spin_and_sparse_mayer_pairs(tmp_path):
    from matrix_oracle.capture_electronic_sites import capture_electronic_sites_from_xyzin

    path = tmp_path / "radical.xyzin"
    path.write_text("1\nH radical\nH 0 0 0\n")
    population = XTBPopulationObservables(np.zeros(1), {}, np.ones(1), 1.0, 0, 2)
    write_xtb_population_section(path, population, source="ORACLE/MATRIX-GFN2")
    topology = SimpleNamespace(
        natoms=1,
        bonds=(),
        atomic_numbers=(1,),
        fragments=(SimpleNamespace(atoms=(1,), fragment_id=1),),
    )
    sites = capture_electronic_sites_from_xyzin(path, topology, np.zeros((1, 3)))
    assert len(sites) == 1 and sites[0].kind == "unpaired-electron"
    assert sites[0].evidence == "saved atomic spin population"


def test_gui_action_forwards_electronic_state_and_population_method(tmp_path):
    from matrix_gui.actions import oracle_import_action, oracle_reanalyze_action
    from matrix_gui.project import open_matrix_project

    source = tmp_path / "input.xyz"
    source.write_text("2\nH2+\nH 0 0 0\nH .74 0 0\n")
    state = open_matrix_project(workdir=tmp_path / "project")
    action = oracle_import_action(
        state,
        source,
        tmp_path / "out.xyzin",
        population_method="matrix-gfn2",
        charge=1,
        multiplicity=2,
    )
    command = action.request.command
    assert command[command.index("--population-method") + 1] == "matrix-gfn2"
    assert command[command.index("--charge") + 1] == "1"
    assert command[command.index("--multiplicity") + 1] == "2"
    # Reanalysis carries the same choice, rather than reverting to auto.
    existing = tmp_path / "existing.xyzin"
    existing.write_text(source.read_text())
    state = open_matrix_project(existing, workdir=tmp_path / "project")
    command = oracle_reanalyze_action(
        state, geometry_source=source, population_method="matrix-gfn2"
    ).request.command
    assert command[command.index("--population-method") + 1] == "matrix-gfn2"


def test_cli_charge_multiplicity_match_serialized_native_state(tmp_path):
    from matrix_oracle.cli import main
    from matrix_chem import read_geometry_with_kind

    source, output = tmp_path / "ion.xyz", tmp_path / "ion.xyzin"
    source.write_text("2\nH2+\nH 0 0 0\nH .74 0 0\n")
    main(
        [
            "analyze",
            str(source),
            "-o",
            str(output),
            "--population-method",
            "matrix-gfn2",
            "--charge",
            "1",
            "--multiplicity",
            "2",
            "--cartesian-symmetrization",
            "retain",
        ]
    )
    geometry = read_geometry_with_kind(output, "enriched_xyz")
    population, _ = read_xtb_population_section(output)
    assert (geometry.charge, geometry.multiplicity) == (population.charge, population.multiplicity)
    assert population.charge == 1 and population.multiplicity == 2


def test_pbe0_remains_cm5_and_uses_distinct_grid_cache_keys(tmp_path):
    from matrix_oracle.electronic_population import PySCFOraclePopulationBackend
    from matrix_qm import QMPopulationObservables

    atoms, xyz = ("H", "H"), np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    first = OracleElectronicPopulationWorkflow(
        PySCFOraclePopulationBackend(scf_grid_level=1, population_grid_level=1, threads=1),
        cache_directory=tmp_path,
    )
    result = first.calculate("H2", atoms, xyz, basis="sto-3g")
    assert result.request["method"] == "PBE0" and result.request["accuracy_level"] == "L0"
    assert isinstance(result.observables, QMPopulationObservables)
    assert abs(result.observables.cm5_charges.sum()) < 1.0e-6
    second = OracleElectronicPopulationWorkflow(
        PySCFOraclePopulationBackend(scf_grid_level=2, population_grid_level=1, threads=1),
        cache_directory=tmp_path,
    )
    other = second.calculate("H2", atoms, xyz, basis="sto-3g")
    assert result.cache_key != other.cache_key


def test_qt_population_choice_reaches_the_oracle_command(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QMessageBox
    from matrix_gui.project import open_matrix_project
    from matrix_gui.registry import matrix_tool_window
    from matrix_gui.windows import create_tool_window

    app = QApplication.instance() or QApplication([])
    actions = []
    window = create_tool_window(
        matrix_tool_window("oracle"),
        open_matrix_project(workdir=tmp_path / "project"),
        actions.append,
    )
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    source = tmp_path / "H.xyz"
    source.write_text("1\nH radical\nH 0 0 0\n")
    window.source.setText(str(source))
    window.output.setText(str(tmp_path / "H.xyzin"))
    window.population_method.setCurrentText("matrix-spgfn2")
    window.population_multiplicity.setText("2")
    window._import()
    command = actions[0].request.command
    assert command[command.index("--population-method") + 1] == "matrix-spgfn2"
    assert command[command.index("--multiplicity") + 1] == "2"
    window.close()
    app.processEvents()


def test_population_cache_rejects_a_changed_request(tmp_path):
    import json

    class Backend(MatrixGFN2OraclePopulationBackend):
        def calculate(self, *args, **kwargs):
            return sample(), -5.0, True

    workflow = OracleElectronicPopulationWorkflow(Backend(), cache_directory=tmp_path)
    result = workflow.calculate("water", ("O", "H", "H"), WATER)
    path = tmp_path / f"{result.cache_key}.json"
    payload = json.loads(path.read_text())
    payload["request"]["method"] = "PBE0"
    path.write_text(json.dumps(payload))
    restored = OracleElectronicPopulationWorkflow(Backend(), cache_directory=tmp_path)
    with pytest.raises(ValueError, match="cache request"):
        restored.calculate("water", ("O", "H", "H"), WATER)
