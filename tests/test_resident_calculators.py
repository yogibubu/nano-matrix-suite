from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


def test_openmm_session_reuses_one_context_and_returns_link_units(tmp_path):
    openmm = pytest.importorskip("openmm")
    from openmm import unit

    from matrix_link.openmm_resident import OpenMMResidentSession

    system = openmm.System()
    system.addParticle(1.0 * unit.dalton)
    system.addParticle(1.0 * unit.dalton)
    force = openmm.HarmonicBondForce()
    force.addBond(
        0,
        1,
        0.74 * unit.angstrom,
        500.0 * unit.kilojoule_per_mole / unit.nanometer**2,
    )
    system.addForce(force)
    system_path = tmp_path / "harmonic.xml"
    system_path.write_text(openmm.XmlSerializer.serialize(system), encoding="utf-8")
    coordinates = np.asarray([[0.0, 0.0, 0.0], [0.80, 0.0, 0.0]])
    session = OpenMMResidentSession(
        ("H", "H"),
        coordinates,
        bonds=((0, 1),),
        system_xml=system_path,
    )
    context = session.context

    first = session.evaluate(coordinates)
    second = session.evaluate(np.asarray([[0.0, 0.0, 0.0], [0.78, 0.0, 0.0]]))

    assert session.context is context
    assert first.gradient_hartree_per_bohr.shape == (2, 3)
    assert np.isfinite(first.energy_hartree)
    assert second.energy_hartree < first.energy_hartree
    assert first.potential.startswith("system:")


def test_oracle_gaff_assignment_builds_openmm_system(tmp_path):
    pytest.importorskip("openmm")
    from matrix_architect.openmm_gaff import write_openmm_gaff_system
    from matrix_chem import read_xyz
    from matrix_gui.molecule_commands import build_smiles_artifacts
    from matrix_gui.owner_engines.keymaker_pipeline import _switch_gaff_contract
    from matrix_link.openmm_resident import OpenMMResidentSession
    from matrix_switch import parse_smiles

    _smi, xyz, _svg = build_smiles_artifacts("CCO", workspace=tmp_path, title="ethanol")
    geometry = read_xyz(xyz)
    contract = _switch_gaff_contract(parse_smiles("CCO"), xyz)
    assert contract["topology_fixed"] is True
    assert contract["gaff_eligible"] is True
    system_path = write_openmm_gaff_system(
        geometry.atoms,
        contract["bonds"],
        contract["atom_types"],
        contract["atom_charges"],
        tmp_path / "ethanol.gaff2.xml",
    )
    session = OpenMMResidentSession(
        geometry.atoms,
        geometry.coordinates_angstrom,
        bonds=contract["bonds"],
        system_xml=system_path,
    )
    evaluation = session.evaluate(geometry.coordinates_angstrom)

    assert contract["atom_types"] == (
        "c3",
        "c3",
        "oh",
        "hc",
        "hc",
        "hc",
        "hc",
        "hc",
        "ho",
    )
    assert np.isfinite(evaluation.energy_hartree)
    assert evaluation.gradient_hartree_per_bohr.shape == (9, 3)


def test_oracle_rejects_force_field_when_initial_graph_disagrees(tmp_path):
    from matrix_chem import read_xyz
    from matrix_gui.molecule_commands import build_smiles_artifacts
    from matrix_oracle import build_preoptimization_topology_contract

    _smi, xyz, _svg = build_smiles_artifacts("CCO", workspace=tmp_path, title="ethanol")
    geometry = read_xyz(xyz)
    contract = build_preoptimization_topology_contract(
        geometry,
        expected_bonds=((0, 1),),
    )

    assert contract.topology_fixed is False
    assert contract.gaff_eligible is False
    assert contract.reason == ("ORACLE_INITIAL_TOPOLOGY_DISAGREES_WITH_CONSTITUTIONAL_GRAPH")


def test_matrix_gfn2_session_constructs_once_and_reuses_native_result(
    monkeypatch, tmp_path
):
    package = ModuleType("matrix_gfn2")
    created = []

    class Calculator:
        def __init__(self, atoms, **kwargs):
            self.atoms = tuple(atoms)
            self.options = dict(kwargs)
            self.calls = 0
            created.append(self)

        def evaluate(self, positions, *, compute_cm5, compute_bond_orders=True):
            self.calls += 1
            return SimpleNamespace(
                energy_hartree=-1.0 - 0.1 * self.calls,
                gradient_hartree_per_bohr=np.zeros((2, 3)),
                cm5_charges_electron=np.zeros(2) if compute_cm5 else None,
                charges_electron=np.zeros(2),
                bond_orders=(
                    np.asarray([[0.0, 0.8], [0.8, 0.0]])
                    if compute_bond_orders else np.empty((0, 0))
                ),
                iterations=4,
                telemetry=None,
            )

    package.GFN2Calculator = Calculator
    def write_scaling(path, atoms, coordinates, result):
        target = Path(path)
        target.write_text(
            json.dumps(
                {
                    "schema": "matrix.gfn2.scaling_observables.v1",
                    "atoms": list(atoms),
                    "coordinates_angstrom": np.asarray(coordinates).tolist(),
                    "iterations": result.iterations,
                }
            ),
            encoding="utf-8",
        )
        return target

    package.write_gfn2_scaling_observables = write_scaling
    package.qualification_status = lambda: SimpleNamespace(
        require_production_ready=lambda: None
    )
    monkeypatch.setitem(sys.modules, "matrix_gfn2", package)

    from matrix_link.matrix_gfn2_backend import MatrixGFN2Session

    session = MatrixGFN2Session(
        ("H", "H"), solver_mode="dense", linear_scaling_threshold=64
    )
    first = session.evaluate(np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]))
    second = session.evaluate(np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]]))
    cached = session.evaluate(np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]]))

    assert len(created) == 1
    assert session.processors == 1
    assert session.effective_processors == 1
    assert created[0].options["density_solver"] == "diagonalization"
    assert created[0].options["dense_sp2_min_orbitals"] == 64
    assert first.gradient_hartree_per_bohr.shape == (6,)
    np.testing.assert_allclose(first.bond_orders, ((0.0, 0.8), (0.8, 0.0)))
    assert first.charges is not None
    assert second.energy_hartree < first.energy_hartree
    assert cached.energy_hartree == second.energy_hartree
    assert cached.cache_hit is True
    assert session.statistics.backend_evaluations == 2
    assert session.statistics.cache_hits == 1
    assert second.charges is None
    assert second.bond_orders is None
    assert session.statistics.scc_iterations == 8
    scaling_path = tmp_path / "scaling-observables.json"
    assert session.write_scaling_observables(
        scaling_path,
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]]),
    ) == scaling_path
    assert json.loads(scaling_path.read_text())["iterations"] == 4
    assert session.statistics.backend_evaluations == 3
    linear = MatrixGFN2Session(("H", "H"), solver_mode="linear")
    linear_result = linear.evaluate(
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    )
    assert linear_result.charges is not None
    assert linear_result.bond_orders is not None
    assert created[1].options["density_solver"] == "auto"
    assert created[1].options["sparse_sp2_min_orbitals"] == 128
    every_point = MatrixGFN2Session(("H", "H"), population_analysis="every-point")
    repeated_first = every_point.evaluate(
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    )
    repeated_second = every_point.evaluate(
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]])
    )
    assert repeated_first.charges is not None
    assert repeated_second.charges is not None
    scc = MatrixGFN2Session(("H", "H"), population_analysis="scc")
    scc_result = scc.evaluate(
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    )
    assert scc_result.charges is not None
    assert scc_result.bond_orders is None
    with pytest.raises(ValueError, match="population_analysis"):
        MatrixGFN2Session(("H", "H"), population_analysis="sometimes")
    with pytest.raises(ValueError, match="between 1 and 64"):
        MatrixGFN2Session(("H", "H"), processors=65)
    medium = MatrixGFN2Session(tuple("H" for _ in range(160)), processors=8)
    assert medium.processors == 8
    assert medium.effective_processors == 8
    with pytest.raises(ValueError, match="dense, linear, or auto"):
        MatrixGFN2Session(("H", "H"), solver_mode="unknown")
    with pytest.raises(ValueError, match="must be positive"):
        MatrixGFN2Session(("H", "H"), linear_scaling_threshold=0)


def test_matrix_gfn2_session_exposes_complete_sf_tda_manifold(tmp_path) -> None:
    from matrix_link.matrix_gfn2_backend import MatrixGFN2Session

    session = MatrixGFN2Session(
        ("O", "H", "H"), charge=1, multiplicity=2, population_analysis="never"
    )
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0))
    )
    result = session.evaluate_sf_tda(coordinates, target_state_id=2, roots=6)
    assert result.target_state_id == 2
    assert len(result.excitation_energies_hartree) >= 2
    assert result.gradient_hartree_per_bohr.shape == (9,)
    assert result.transition_density_vectors.shape[0] == len(
        result.excitation_energies_hartree
    )
    assert result.difference_density_vectors.shape == result.transition_density_vectors.shape
    cached = session.evaluate_sf_tda(coordinates, target_state_id=2, roots=6)
    assert cached.cache_hit
    coupling = session.evaluate_sf_tda_coupling(
        coordinates,
        state_ids=(1, 2),
        roots=6,
    )
    assert coupling.energies_hartree.shape == (2,)
    assert coupling.gradients_hartree_per_bohr.shape == (2, 9)
    assert coupling.interstate_numerator_hartree_per_bohr.shape == (9,)
    assert coupling.derivative_coupling_per_bohr is not None
    np.testing.assert_allclose(
        coupling.energy_gap_hartree,
        coupling.excitation_energies_hartree[1]
        - coupling.excitation_energies_hartree[0],
    )
    cached_coupling = session.evaluate_sf_tda_coupling(
        coordinates,
        state_ids=(1, 2),
        roots=6,
    )
    assert cached_coupling.cache_hit
    checkpoint = session.write_sf_tda_tracking_checkpoint(
        tmp_path / "sf-tda-tracking.json"
    )
    displaced = coordinates.copy()
    displaced[1, 0] += 1.0e-3
    followed = session.evaluate_sf_tda_coupling(
        displaced,
        state_ids=(1, 2),
        roots=6,
    )
    assert followed.subspace_match is not None
    assert followed.subspace_match.continuous
    assert followed.subspace_match.minimum_principal_overlap > 0.99
    restarted = MatrixGFN2Session(
        ("O", "H", "H"), charge=1, multiplicity=2, population_analysis="never"
    )
    restarted.load_sf_tda_tracking_checkpoint(checkpoint)
    restarted_result = restarted.evaluate_sf_tda_coupling(
        displaced,
        state_ids=(1, 2),
        roots=6,
    )
    assert restarted_result.subspace_match is not None
    assert restarted_result.subspace_match.continuous
    assert restarted_result.state_ids == followed.state_ids
    np.testing.assert_allclose(
        restarted_result.interstate_numerator_hartree_per_bohr,
        followed.interstate_numerator_hartree_per_bohr,
        atol=5.0e-10,
    )


def test_removed_tblite_backend_is_not_accepted_as_a_qm_backend() -> None:
    from matrix_link import QMScanBackend

    with pytest.raises(ValueError, match="unsupported QM scan backend"):
        QMScanBackend(name="tblite")


def test_gfnff_session_constructs_topology_once_and_reuses_libxtb(monkeypatch):
    interface = ModuleType("xtb.interface")
    libxtb = ModuleType("xtb.libxtb")
    created = []

    class Param:
        GFNFF = "GFNFF"

    class Result:
        def __init__(self, energy):
            self.energy = energy

        def get_energy(self):
            return self.energy

        def get_gradient(self):
            return np.zeros((2, 3))

        def get_charges(self):
            return np.asarray((0.1, -0.1))

    class Calculator:
        def __init__(self, method, numbers, positions, **kwargs):
            self.method = method
            self.numbers = np.asarray(numbers)
            self.positions = np.asarray(positions)
            self.options = dict(kwargs)
            self.settings = []
            self.previous = []
            created.append(self)

        def set_verbosity(self, value):
            self.settings.append(("verbosity", value))

        def set_accuracy(self, value):
            self.settings.append(("accuracy", value))

        def update(self, *, positions):
            self.positions = np.asarray(positions)

        def singlepoint(self, previous):
            self.previous.append(previous)
            return Result(-2.0 - 0.1 * len(self.previous))

    interface.Calculator = Calculator
    interface.Param = Param
    libxtb.VERBOSITY_MUTED = 0
    package = ModuleType("xtb")
    package.interface = interface
    package.libxtb = libxtb
    monkeypatch.setitem(sys.modules, "xtb", package)
    monkeypatch.setitem(sys.modules, "xtb.interface", interface)
    monkeypatch.setitem(sys.modules, "xtb.libxtb", libxtb)

    from matrix_xtb.gfnff import GfnffSession

    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 0.74)))
    session = GfnffSession(("H", "H"), coordinates, processors=1)
    first = session.evaluate(coordinates)
    second = session.evaluate(coordinates + np.asarray((0.0, 0.0, 0.01)))

    assert len(created) == 1
    assert created[0].method == Param.GFNFF
    assert created[0].settings == [("verbosity", 0), ("accuracy", 1.0)]
    assert created[0].previous[0] is None
    assert created[0].previous[1] is not None
    assert first.energy_hartree == pytest.approx(-2.1)
    assert second.energy_hartree == pytest.approx(-2.2)
    assert first.charges is not None
    assert second.charges is None
    assert first.gradient_hartree_per_bohr.shape == (6,)


def test_link_scan_batch_uses_one_matrix_gfn2_session(tmp_path, monkeypatch):
    import matrix_link.resident_calculators as resident_calculators
    from matrix_link import QMScanBackend, ScanPoint, run_qm_scan_points

    sessions = []

    class Session:
        def __init__(self, atoms, **kwargs):
            sessions.append(self)
            self.processors = kwargs.get("processors")
            self.solver_mode = kwargs.get("solver_mode")
            self.linear_scaling_threshold = kwargs.get("linear_scaling_threshold")
            self.calls = 0

        def evaluate(self, coordinates):
            self.calls += 1
            return SimpleNamespace(
                energy_hartree=-float(self.calls),
                gradient_hartree_per_bohr=np.zeros(np.asarray(coordinates).size),
            )

    monkeypatch.setattr(
        resident_calculators,
        "create_resident_calculator",
        lambda *a, **k: Session(a[1], **k),
    )
    source = tmp_path / "h2.xyzin"
    source.write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
    points = (
        ScanPoint(0, 0.0, np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])),
        ScanPoint(1, 0.01, np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]])),
    )

    results = run_qm_scan_points(
        source,
        points,
        QMScanBackend(
            name="matrix_gfn2",
            method="MATRIX-GFN2",
            matrix_gfn2_solver_mode="linear-scaling",
            matrix_gfn2_linear_scaling_threshold=32,
        ),
        run_dir=tmp_path / "points",
    )

    assert len(sessions) == 1
    assert sessions[0].processors == 1
    assert sessions[0].solver_mode == "linear"
    assert sessions[0].linear_scaling_threshold == 32
    assert sessions[0].calls == 2
    assert [result.execution["process_launches"] for result in results] == [0, 0]
    assert [result.execution["solver_mode"] for result in results] == ["linear", "linear"]


def test_link_scan_accepts_explicit_reference_gfnff_session(tmp_path):
    from matrix_link import QMScanBackend, ScanPoint, run_qm_scan_points

    class Session:
        def __init__(self):
            self.calls = 0

        def evaluate(self, coordinates):
            self.calls += 1
            return SimpleNamespace(
                energy_hartree=-float(self.calls),
                gradient_hartree_per_bohr=np.zeros(np.asarray(coordinates).size),
                charges=np.zeros(len(coordinates)) if self.calls == 1 else None,
            )

    source = tmp_path / "h2.xyzin"
    source.write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
    points = (
        ScanPoint(0, 0.0, np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])),
        ScanPoint(1, 0.01, np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]])),
    )
    session = Session()

    results = run_qm_scan_points(
        source,
        points,
        QMScanBackend(name="gfnff_reference", method="GFN-FF"),
        run_dir=tmp_path / "points",
        gfnff_session=session,
    )

    assert session.calls == 2
    assert [result.energy_hartree for result in results] == [-1.0, -2.0]
    assert [result.execution["process_launches"] for result in results] == [0, 0]
    assert all(result.execution["topology_reuse"] is True for result in results)
    assert all(result.execution["reference_only"] is True for result in results)


def test_optimizer_resident_matrix_gfn2_receives_linear_solver_contract(tmp_path, monkeypatch):
    import matrix_link.resident_calculators as resident_calculators
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_link import (
        GeometryEvaluationService,
        OptimizerSettings,
        QMScanBackend,
        coordinate_model_from_xyzin,
    )
    from matrix_smith import write_gicforge_build_sections

    captured = {}

    class Session:
        def __init__(self, atoms, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        resident_calculators,
        "create_resident_calculator",
        lambda *a, **k: Session(a[1], **k),
    )
    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        """3
water
O  0.000000000  0.000000000  0.000000000
H  0.758602000  0.000000000  0.504284000
H -0.758602000  0.000000000  0.504284000
""",
        encoding="utf-8",
    )
    source = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(xyz, source)
    write_validation_section(source)
    write_gicforge_build_sections(source, symmetrize=False, symmetry_group="C1")
    model = coordinate_model_from_xyzin(
        source,
        kind="sonic",
        task_regime="MINIMUM",
        matrix_free=True,
    )

    service = GeometryEvaluationService(
        xyzin_path=source,
        run_dir=tmp_path / "run",
        coordinate_model=model,
        backend=QMScanBackend(
            name="matrix_gfn2",
            matrix_gfn2_solver_mode="linear",
            matrix_gfn2_linear_scaling_threshold=24,
        ),
        settings=OptimizerSettings(step_model="lbfgs"),
    )

    assert service._matrix_gfn2_session is not None
    assert captured["solver_mode"] == "linear"
    assert captured["linear_scaling_threshold"] == 24


def test_pyscf_resident_scanner_evaluates_two_geometries_in_one_process():
    pytest.importorskip("pyscf")
    from matrix_pyscf import PySCFResidentCalculator

    first_geometry = np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]])
    calculator = PySCFResidentCalculator(
        ("H", "H"),
        first_geometry,
        method="HF",
        basis="sto-3g",
        density_fitting=False,
    )
    first = calculator.evaluate(first_geometry)
    second = calculator.evaluate(first_geometry * 1.02, include_gradient=False)

    assert np.isfinite(first.energy_hartree)
    assert np.isfinite(second.energy_hartree)
    assert first.gradient_hartree_per_bohr.shape == (6,)
    assert second.gradient_hartree_per_bohr is None
    assert first.density.shape == second.density.shape
    assert first.fock.shape == second.fock.shape


@pytest.mark.parametrize(
    ("method", "derivative", "gradient_evaluations"),
    (("HF", "analytic", 0), ("MP2", "central_difference_of_analytic_MP2_gradients", 12)),
)
def test_pyscf_lower_level_hessian_is_finite(method, derivative, gradient_evaluations):
    pytest.importorskip("pyscf")
    from matrix_pyscf import pyscf_cartesian_hessian

    result = pyscf_cartesian_hessian(
        ("H", "H"),
        np.asarray([[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]]),
        method=method,
        basis="STO-3G",
    )

    assert result.derivative == derivative
    assert result.gradient_evaluations == gradient_evaluations
    assert result.hessian_hartree_per_bohr2.shape == (6, 6)
    assert np.all(np.isfinite(result.hessian_hartree_per_bohr2))


def test_pyfock_session_parses_each_basis_only_once(monkeypatch):
    pyfock = ModuleType("pyfock")
    integrals = ModuleType("pyfock.Integrals")
    loads = []

    class Mol:
        def __init__(self, *, atoms, charge):
            self.atoms = atoms
            self.charge = charge

    class Basis:
        @staticmethod
        def load(*, mol, basis_name):
            loads.append(basis_name)
            return f"payload:{basis_name}"

        def __init__(self, molecule, payload):
            self.molecule = molecule
            self.payload = payload

    class DFT:
        def __init__(self, molecule, basis, **kwargs):
            self.molecule = molecule
            self.basis = basis
            self.kwargs = kwargs

    pyfock.Mol = Mol
    pyfock.Basis = Basis
    pyfock.DFT = DFT
    pyfock.DFT_Grad = object
    pyfock.DFT_NumGrad = object
    integrals.overlap_mat_symm = lambda basis: np.eye(1)
    monkeypatch.setitem(sys.modules, "pyfock", pyfock)
    monkeypatch.setitem(sys.modules, "pyfock.Integrals", integrals)

    from matrix_link.pyfock_resident import PyFockResidentSession

    coordinates = np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]])
    session = PyFockResidentSession(
        ("H", "H"),
        coordinates,
        basis_name="sto-3g",
        method="PBE",
        charge=0,
        processors=2,
    )
    for scale in (1.0, 1.02):
        molecule = session.molecule(coordinates * scale)
        basis = session.basis(molecule)
        calculation = session.calculation(molecule, basis)
        assert calculation.kwargs["ncores"] == 2

    assert loads == ["sto-3g", "def2-universal-jfit"]


def test_apoc_owns_and_bounds_accepted_scf_history():
    from matrix_apoc import APOCStateHistory, SCF_STATE_SCHEMA, SCFState

    history = APOCStateHistory(maximum_history=2)
    for index in range(3):
        history.record(
            SCFState(
                backend="pyscf",
                method="HF",
                basis="sto-3g",
                charge=0,
                multiplicity=1,
                electronic_state=0,
                coordinates=np.asarray([[0.0, 0.0, float(index)]]),
                density_alpha=np.eye(1),
            )
        )

    states = history.snapshot()
    assert SCF_STATE_SCHEMA == "matrix.apoc.scf_state.v1"
    assert len(states) == 2
    assert states[0].coordinates[0, 2] == 1.0
