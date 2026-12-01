from __future__ import annotations

from pathlib import Path
import json
import shutil
import subprocess

import numpy as np
import pytest

from matrix_apoc import (
    ElectronicState,
    ExcitedState,
    GaussianBasis,
    analyze_source,
    analyze_pyscf_output,
    attach_apoc_analysis,
    electronic_state_from_gaussian_fchk,
    follow_excited_state,
    follow_state_subspace,
    follow_state_fingerprint,
    match_excited_states,
    match_state_fingerprints,
    StateFingerprint,
    natural_orbitals,
    read_electronic_state_trexio,
    recanonicalize_orbitals,
    write_electronic_state_trexio,
)
from matrix_apoc.cli import main as apoc_main
from matrix_architect.cli import main as architect_main
from matrix_qm import (
    QMPopulationObservables,
    population_observables_from_dict,
    read_qm_population_section,
    write_qm_population_section,
)
from matrix_pyscf import (
    population_observables_from_pyscf,
    spin_population_observables_from_pyscf,
)


ROOT = Path(__file__).resolve().parents[1]


def test_apoc_auto_detects_gaussian_fchk_adapter(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "wavefunction.fchk"
    source.write_text("formatted checkpoint\n", encoding="utf-8")
    marker = object()
    monkeypatch.setattr(
        "matrix_apoc.service.analyze_gaussian_fchk",
        lambda path, **kwargs: marker,
    )

    assert analyze_source(source) is marker


def test_direct_gaussian_fchk_adapter_preserves_the_ao_state() -> None:
    pytest.importorskip("iodata")
    pytest.importorskip("pyscf")
    state = electronic_state_from_gaussian_fchk(
        ROOT / "tests" / "fixtures" / "gf" / "h2o.fchk"
    )

    assert state.spin_channels == 1
    assert state.multiplicity == 1
    assert state.basis is not None
    assert state.basis.cartesian is False
    for coefficients in state.mo_coefficients:
        np.testing.assert_allclose(
            coefficients.T @ state.overlap_ao @ coefficients,
            np.eye(coefficients.shape[1]),
            atol=2.0e-6,
            rtol=0.0,
        )
    electron_count = sum(
        np.trace(state.density_ao(channel) @ state.overlap_ao)
        for channel in range(state.spin_channels)
    )
    assert electron_count == pytest.approx(state.electron_count, abs=2.0e-6)


def test_qm_population_section_round_trip(tmp_path: Path) -> None:
    xyzin = tmp_path / "h2.xyzin"
    xyzin.write_text("2\nh2\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
    expected = QMPopulationObservables(
        hirshfeld_charges=np.zeros(2),
        cm5_charges=np.zeros(2),
        mayer_bond_orders=np.asarray([[0.0, 1.02], [1.02, 0.0]]),
        electron_count=2.0,
        charge=0.0,
    )
    write_qm_population_section(xyzin, expected, source="APOC unit")

    restored, source = read_qm_population_section(xyzin)

    assert source == "APOC unit"
    np.testing.assert_allclose(restored.cm5_charges, expected.cm5_charges)
    np.testing.assert_allclose(restored.mayer_bond_orders, expected.mayer_bond_orders)
    assert expected.spin_populations is None
    assert restored.spin_populations is None


def test_apoc_json_distinguishes_absent_closed_shell_spin_from_open_shell_spin() -> None:
    closed = QMPopulationObservables(
        hirshfeld_charges=np.zeros(1),
        cm5_charges=np.zeros(1),
        mayer_bond_orders=np.zeros((1, 1)),
        electron_count=2.0,
        charge=0.0,
    )
    closed_payload = closed.to_dict()
    assert closed_payload["spin_population_present"] is False
    assert "spin_populations" not in closed_payload
    assert population_observables_from_dict(closed_payload).spin_populations is None

    opened = QMPopulationObservables(
        hirshfeld_charges=np.zeros(1),
        cm5_charges=np.zeros(1),
        mayer_bond_orders=np.zeros((1, 1)),
        electron_count=1.0,
        charge=0.0,
        spin_populations=np.ones(1),
    )
    open_payload = opened.to_dict()
    assert open_payload["spin_population_present"] is True
    assert open_payload["spin_populations"] == [1.0]
    np.testing.assert_array_equal(
        population_observables_from_dict(open_payload).spin_populations,
        np.ones(1),
    )


def test_apoc_ecp_hirshfeld_uses_valence_space_and_physical_atomic_numbers() -> None:
    pyscf = pytest.importorskip("pyscf")
    molecule = pyscf.gto.M(
        atom="H 0 0 0; I 0 0 1.61",
        unit="Angstrom",
        basis="def2-tzvp",
        ecp="def2-tzvp",
        charge=0,
        spin=0,
        verbose=0,
    )
    mean_field = pyscf.scf.RHF(molecule).run(conv_tol=1.0e-10)
    assert mean_field.converged

    result = population_observables_from_pyscf(
        molecule,
        mean_field.make_rdm1(),
        grid_level=2,
    )

    assert result.ecp_core_electrons.tolist() == [0, 28]
    assert result.electron_count == pytest.approx(54.0, abs=2.0e-7)
    assert np.sum(result.hirshfeld_charges) == pytest.approx(0.0, abs=1.0e-12)
    assert np.sum(result.cm5_charges) == pytest.approx(0.0, abs=1.0e-12)
    assert np.isfinite(result.mayer_bond_orders[0, 1])


def test_pyscf_spin_population_contract_conserves_alpha_minus_beta() -> None:
    pyscf = pytest.importorskip("pyscf")
    molecule = pyscf.gto.M(
        atom="H 0.0 0.0 0.0",
        basis="sto-3g",
        charge=0,
        spin=1,
        verbose=0,
    )
    mean_field = pyscf.scf.UHF(molecule).run()
    atomic_spin, spin_mayer = spin_population_observables_from_pyscf(
        molecule,
        mean_field.make_rdm1(),
        grid_level=2,
    )
    combined = population_observables_from_pyscf(
        molecule,
        mean_field.make_rdm1(),
        grid_level=2,
    )

    assert atomic_spin.tolist() == pytest.approx([1.0], abs=2.0e-4)
    assert spin_mayer.shape == (1, 1)
    np.testing.assert_allclose(spin_mayer, 0.0)
    assert combined.spin_populations is not None
    assert combined.spin_populations.tolist() == pytest.approx([1.0], abs=2.0e-4)


def test_gaussian_apoc_and_architect_direct_entry_point(tmp_path: Path) -> None:
    pytest.importorskip("iodata")
    pytest.importorskip("pyscf")
    source = ROOT / "tests" / "fixtures" / "gf" / "h2o.fchk"
    analysis = analyze_source(source)
    xyzin = tmp_path / "water.xyzin"
    attach_apoc_analysis(xyzin, analysis)

    assert analysis.observables.natoms == 3
    assert np.sum(analysis.observables.cm5_charges) == pytest.approx(0.0, abs=2.0e-5)
    assert analysis.observables.mayer_bond_orders[0, 1] == pytest.approx(0.96416568)
    second = tmp_path / "water-from-architect.xyzin"
    assert architect_main(["apoc", str(source), "--xyzin", str(second)]) == 0
    restored, _source = read_qm_population_section(second)
    assert restored.natoms == 3


def test_oracle_consumes_apoc_instead_of_backend_specific_population(tmp_path: Path) -> None:
    from matrix_chem import read_enriched_xyz
    from matrix_chem.link import write_topology_and_synthons_sections
    from matrix_core import read_sectioned_lines, section_content

    pytest.importorskip("iodata")
    pytest.importorskip("pyscf")
    source = ROOT / "tests" / "fixtures" / "gf" / "h2o.fchk"
    xyzin = tmp_path / "water.xyzin"
    analysis = analyze_source(source)
    attach_apoc_analysis(xyzin, analysis)
    write_topology_and_synthons_sections(xyzin, read_enriched_xyz(xyzin))

    lines = read_sectioned_lines(xyzin)
    topology = section_content(lines, "TOPOLOGY")
    synthons = section_content(lines, "SYNTHONS")
    assert any(line.startswith("BOND_ORDER_SOURCE APOC Mayer") for line in topology)
    assert any(line.startswith("CHARGE_SOURCE APOC CM5") for line in synthons)


def test_cm5_quality_gate_is_whole_vector_and_checks_electronic_invariants() -> None:
    from matrix_apoc import evaluate_cm5_quality
    from matrix_qm import QMPopulationObservables

    valid = QMPopulationObservables(
        hirshfeld_charges=np.asarray((-0.2, 0.1, 0.1)),
        cm5_charges=np.asarray((-0.5, 0.25, 0.25)),
        mayer_bond_orders=np.zeros((3, 3)),
        electron_count=10.0,
        charge=0.0,
    )
    assert evaluate_cm5_quality(
        valid,
        (8, 1, 1),
        multiplicity=1,
        density_trace_error_e=2.0e-8,
        charge_uncertainty_e=np.full(3, 0.02),
    ).passed

    inconsistent = QMPopulationObservables(
        hirshfeld_charges=valid.hirshfeld_charges,
        cm5_charges=np.asarray((-0.5, 0.25, 0.35)),
        mayer_bond_orders=valid.mayer_bond_orders,
        electron_count=9.8,
        charge=0.0,
    )
    quality = evaluate_cm5_quality(inconsistent, (8, 1, 1))
    assert not quality.passed
    assert quality.failure_reasons == ("CHARGE_CONSERVATION", "ELECTRON_COUNT")
    assert quality.scientific_validation_record().status == "FAIL"


def test_orca_611_molden_population_regression() -> None:
    executable = shutil.which("pyscf-python")
    if executable is None:
        pytest.skip("optional PySCF runtime is not installed")
    molden = (
        ROOT / "tests" / "fixtures" / "orca" / "water_hf_sto3g_orca_6.1.1" / "water.molden.input"
    )
    code = f"""
import json, sys
from pathlib import Path
root = Path({str(ROOT)!r})
for src in sorted(root.glob('packages/*/src'), reverse=True):
    sys.path.insert(0, str(src))
from matrix_apoc import analyze_molden
obs = analyze_molden(sys.argv[1], grid_level=4, charge=0).observables
print(json.dumps({{'electrons': obs.electron_count, 'cm5': obs.cm5_charges.tolist(), 'mayer': obs.mayer_bond_orders.tolist()}}))
"""
    completed = subprocess.run(
        [executable, "-c", code, str(molden)],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout.splitlines()[-1])

    assert payload["electrons"] == pytest.approx(10.0, abs=1.0e-9)
    assert payload["cm5"] == pytest.approx([-0.57148821, 0.28574411, 0.28574411], abs=2.0e-6)
    assert payload["mayer"][0][1] == pytest.approx(0.95420061, abs=2.0e-6)
    assert payload["mayer"][0][2] == pytest.approx(0.95420061, abs=2.0e-6)


def test_structured_pyscf_output_is_an_apoc_source(tmp_path: Path) -> None:
    payload = {
        "schema": "matrix.pyscf.hessian_result.v1",
        "atoms": ["H", "H"],
        "coordinates_angstrom": [[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]],
        "charge": 0,
        "multiplicity": 1,
        "method": "HF",
        "basis": "sto-3g",
        "energy_hartree": -1.1,
        "gradient_hartree_per_bohr": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "hirshfeld_charges": [0.0, 0.0],
        "cm5_charges": [0.0, 0.0],
        "mayer_bond_orders": [[0.0, 1.0], [1.0, 0.0]],
        "electron_count": 2.0,
        "population_charge": 0.0,
        "converged": True,
    }
    output = tmp_path / "h2.out"
    output.write_text(
        "MATRIX_PYSCF_RESULT " + json.dumps(payload) + "\nMATRIX PYSCF TERMINATED NORMALLY\n",
        encoding="utf-8",
    )

    analysis = analyze_pyscf_output(output)

    assert analysis.backend == "PySCF"
    assert analysis.geometry.atoms == ("H", "H")
    assert analysis.observables.electron_count == pytest.approx(2.0)


def test_natural_orbitals_respect_nonorthogonal_ao_metric() -> None:
    overlap = np.diag([2.0, 0.5, 1.5])
    coefficients = np.diag(1.0 / np.sqrt(np.diag(overlap)))
    occupations = np.asarray([1.85, 0.14, 0.01])
    density = (coefficients * occupations[None, :]) @ coefficients.T

    orbitals = natural_orbitals(density, overlap)

    np.testing.assert_allclose(
        orbitals.coefficients.T @ overlap @ orbitals.coefficients,
        np.eye(3),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(orbitals.occupations, occupations, atol=1.0e-12)
    np.testing.assert_allclose(
        (orbitals.coefficients * orbitals.occupations[None, :]) @ orbitals.coefficients.T,
        density,
        atol=1.0e-12,
    )


def test_recanonicalization_preserves_density_between_equal_occupations() -> None:
    coefficients = np.eye(3)
    occupations = np.asarray([2.0, 2.0, 0.0])
    fock = np.asarray(
        [
            [-0.7, 0.15, 0.25],
            [0.15, -0.4, -0.2],
            [0.25, -0.2, 0.3],
        ]
    )

    result = recanonicalize_orbitals(
        coefficients,
        fock,
        np.eye(3),
        occupations=occupations,
    )

    before = (coefficients * occupations[None, :]) @ coefficients.T
    after = (result.coefficients * occupations[None, :]) @ result.coefficients.T
    projected = result.coefficients.T @ fock @ result.coefficients
    np.testing.assert_allclose(after, before, atol=1.0e-12)
    assert abs(projected[0, 1]) < 1.0e-12
    # Occupied/virtual mixing is forbidden because it would alter the density.
    assert abs(result.coefficients[2, 0]) < 1.0e-12
    assert abs(result.coefficients[2, 1]) < 1.0e-12


def test_tddft_state_matching_follows_transition_density_not_energy_order() -> None:
    t1 = np.zeros((3, 3))
    t2 = np.zeros((3, 3))
    t1[0, 1] = 1.0
    t2[0, 2] = 1.0
    reference = (
        ExcitedState(1, t1, energy_hartree=0.10, label="S1"),
        ExcitedState(2, t2, energy_hartree=0.11, label="S2"),
    )
    # Energies cross and the second transition density changes its arbitrary phase.
    candidate = (
        ExcitedState(1, -t2, energy_hartree=0.095, label="root 1"),
        ExcitedState(2, t1, energy_hartree=0.115, label="root 2"),
    )

    matches = match_excited_states(reference, candidate, np.eye(3))

    assert [(item.reference_state_id, item.candidate_state_id) for item in matches] == [
        (1, 2),
        (2, 1),
    ]
    assert [item.overlap for item in matches] == pytest.approx([1.0, 1.0])
    assert matches[1].phase == pytest.approx(-1.0)


def test_tddft_optimizer_follows_one_root_and_rejects_ambiguous_step() -> None:
    reference_density = np.zeros((2, 2))
    reference_density[0, 1] = 1.0
    reference = ExcitedState(3, reference_density)
    clear = reference_density.copy()
    orthogonal = np.zeros((2, 2))
    orthogonal[1, 0] = 1.0

    selected, match = follow_excited_state(
        reference,
        (ExcitedState(1, orthogonal), ExcitedState(2, clear)),
        np.eye(2),
    )

    assert selected.state_id == 2
    assert match.continuous
    with pytest.raises(RuntimeError, match="ambiguous assignment"):
        follow_excited_state(
            reference,
            (
                ExcitedState(1, 0.8 * clear + 0.6 * orthogonal),
                ExcitedState(2, 0.79 * clear + 0.61 * orthogonal),
            ),
            np.eye(2),
        )


def test_backend_state_fingerprints_follow_character_across_root_crossing() -> None:
    reference = StateFingerprint(
        1,
        np.asarray([1.0, 0.0, 0.0]),
        "et-eom-cc-right-amplitudes.v1",
        energy_hartree=0.10,
    )
    candidates = (
        StateFingerprint(
            1,
            np.asarray([0.0, -1.0, 0.0]),
            reference.representation,
            energy_hartree=0.09,
        ),
        StateFingerprint(
            2,
            np.asarray([-1.0, 0.0, 0.0]),
            reference.representation,
            energy_hartree=0.12,
        ),
    )

    selected, match = follow_state_fingerprint(reference, candidates)

    assert selected.state_id == 2
    assert match.overlap == pytest.approx(1.0)
    assert match.phase == pytest.approx(-1.0)


def test_apoc_tracks_degenerate_subspace_through_root_exchange_and_rotation() -> None:
    representation = "matrix-gfn2-sf-tda-transition-density-ao.v1"
    reference = (
        StateFingerprint(1, np.asarray((1.0, 0.0, 0.0, 0.0)), representation),
        StateFingerprint(2, np.asarray((0.0, 1.0, 0.0, 0.0)), representation),
    )
    angle = 0.63
    candidate = (
        StateFingerprint(
            1,
            np.asarray((-np.sin(angle), np.cos(angle), 0.0, 0.0)),
            representation,
        ),
        StateFingerprint(2, np.asarray((0.0, 0.0, 1.0, 0.0)), representation),
        StateFingerprint(
            3,
            np.asarray((np.cos(angle), np.sin(angle), 0.0, 0.0)),
            representation,
        ),
    )

    selected, match = follow_state_subspace(reference, candidate)

    assert tuple(state.state_id for state in selected) == (1, 3)
    np.testing.assert_allclose(match.principal_overlaps, (1.0, 1.0), atol=1.0e-12)
    assert match.continuous
    assert not match.ambiguous


def test_apoc_subspace_tracking_is_fail_closed_for_ambiguous_manifolds() -> None:
    representation = "test-subspace.v1"
    reference = (
        StateFingerprint(1, np.asarray((1.0, 0.0, 0.0)), representation),
        StateFingerprint(2, np.asarray((0.0, 1.0, 0.0)), representation),
    )
    candidates = (
        StateFingerprint(1, np.asarray((1.0, 0.0, 0.0)), representation),
        StateFingerprint(2, np.asarray((0.0, 1.0, 0.0)), representation),
        StateFingerprint(3, np.asarray((0.0, 1.0, 1.0e-4)), representation),
    )
    with pytest.raises(RuntimeError, match="ambiguous candidate subspaces"):
        follow_state_subspace(reference, candidates, ambiguity_margin=0.01)


def test_backend_state_assignment_rejects_remote_energy_alias() -> None:
    reference = StateFingerprint(
        1,
        np.asarray([1.0, 0.0]),
        "gaussian-td-configurations.v1",
        energy_hartree=0.20,
    )
    candidates = (
        StateFingerprint(
            1,
            np.asarray([0.8, 0.6]),
            reference.representation,
            energy_hartree=0.21,
        ),
        StateFingerprint(
            2,
            np.asarray([1.0, 0.0]),
            reference.representation,
            energy_hartree=0.30,
        ),
    )

    match = match_state_fingerprints(
        (reference,),
        candidates,
        maximum_energy_difference_hartree=0.05,
    )[0]

    assert match.candidate_state_id == 1
    assert match.overlap == pytest.approx(0.8)
    assert match.continuous


def test_direct_pyscf_state_adapter_handles_restricted_and_spin_channels() -> None:
    executable = shutil.which("pyscf-python")
    if executable is None:
        pytest.skip("optional PySCF runtime is not installed")
    code = f"""
import json, sys
from pathlib import Path
import numpy as np
root = Path({str(ROOT)!r})
for src in sorted(root.glob('packages/*/src'), reverse=True):
    sys.path.insert(0, str(src))
from pyscf import gto, scf
from matrix_apoc import electronic_state_from_pyscf, population_observables_from_electronic_state
records = []
cases = (
    ('RHF', gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0), scf.RHF),
    ('UHF', gto.M(atom='H 0 0 0', basis='sto-3g', spin=1, verbose=0), scf.UHF),
)
for label, molecule, constructor in cases:
    mean_field = constructor(molecule)
    mean_field.kernel()
    state = electronic_state_from_pyscf(mean_field)
    errors = [float(np.max(np.abs(c.T @ state.overlap_ao @ c - np.eye(c.shape[1])))) for c in state.mo_coefficients]
    population = population_observables_from_electronic_state(state, grid_level=2) if label == 'RHF' else None
    records.append({{'label': label, 'channels': state.spin_channels, 'electrons': state.electron_count, 'orthogonality': max(errors), 'cm5': None if population is None else population.cm5_charges.tolist(), 'mayer': None if population is None else population.mayer_bond_orders.tolist()}})
print(json.dumps(records))
"""
    completed = subprocess.run(
        [executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    records = json.loads(completed.stdout.splitlines()[-1])

    assert records[0]["channels"] == 1
    assert records[0]["electrons"] == pytest.approx(2.0)
    assert records[0]["cm5"] == pytest.approx([0.0, 0.0], abs=2.0e-6)
    assert records[0]["mayer"][0][1] > 0.9
    assert records[1]["channels"] == 2
    assert records[1]["electrons"] == pytest.approx(1.0)
    assert max(item["orthogonality"] for item in records) < 1.0e-12


def test_apoc_trexio_round_trip_preserves_orbitals_basis_and_excited_state(
    tmp_path: Path,
) -> None:
    basis = GaussianBasis(
        cartesian=False,
        shell_nucleus_index=np.asarray([0, 1]),
        shell_angular_momentum=np.asarray([0, 0]),
        shell_factor=np.ones(2),
        shell_r_power=np.zeros(2, dtype=int),
        primitive_shell_index=np.asarray([0, 1]),
        primitive_exponent=np.asarray([1.0, 1.0]),
        primitive_coefficient=np.asarray([1.0, 1.0]),
        primitive_factor=np.ones(2),
        ao_shell=np.asarray([0, 1]),
        ao_normalization=np.ones(2),
    )
    transition = np.asarray([[0.0, 0.4], [0.1, 0.0]])
    difference = np.asarray([[-0.2, 0.0], [0.0, 0.2]])
    expected = ElectronicState(
        atomic_numbers=np.asarray([1, 1]),
        coordinates_bohr=np.asarray([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]]),
        overlap_ao=np.eye(2),
        mo_coefficients=(np.eye(2),),
        mo_occupations=(np.asarray([2.0, 0.0]),),
        mo_energies_hartree=(np.asarray([-0.5, 0.2]),),
        excited_states=(
            ExcitedState(
                1,
                transition,
                difference_density_ao=difference,
                energy_hartree=0.3,
                oscillator_strength=0.12,
                label="S1",
                symmetry="A",
            ),
        ),
        basis=basis,
        total_energy_hartree=-1.0,
        method="HF",
        basis_label="minimal",
        source="synthetic",
    )
    path = write_electronic_state_trexio(tmp_path / "h2.trexio.h5", expected)

    restored = read_electronic_state_trexio(path)

    np.testing.assert_allclose(restored.overlap_ao, expected.overlap_ao)
    np.testing.assert_allclose(restored.mo_coefficients[0], expected.mo_coefficients[0])
    np.testing.assert_allclose(restored.mo_occupations[0], expected.mo_occupations[0])
    np.testing.assert_allclose(restored.density_ao(), expected.density_ao())
    np.testing.assert_allclose(
        restored.excited_states[0].transition_density_ao,
        transition,
    )
    np.testing.assert_allclose(restored.excited_states[0].difference_density_ao, difference)
    assert restored.basis is not None
    assert restored.basis.shell_count == 2
    assert restored.method == "HF"


def test_apoc_state_cli_inspects_transforms_and_tracks(tmp_path: Path, capsys) -> None:
    transition = np.asarray([[0.0, 1.0], [0.0, 0.0]])
    state = ElectronicState(
        atomic_numbers=np.asarray([1, 1]),
        coordinates_bohr=np.asarray([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]]),
        overlap_ao=np.eye(2),
        mo_coefficients=(np.eye(2),),
        mo_occupations=(np.asarray([2.0, 0.0]),),
        mo_energies_hartree=(np.asarray([-0.5, 0.2]),),
        excited_states=(ExcitedState(1, transition, label="S1"),),
        method="HF",
    )
    reference = write_electronic_state_trexio(tmp_path / "reference.h5", state)
    candidate = write_electronic_state_trexio(tmp_path / "candidate.h5", state)
    natural = tmp_path / "natural.h5"

    assert apoc_main(["state", "inspect", str(reference)]) == 0
    assert '"electron_count": 2.0' in capsys.readouterr().out
    assert (
        apoc_main(
            [
                "state",
                "natural-orbitals",
                str(reference),
                str(natural),
                "--recanonicalize",
            ]
        )
        == 0
    )
    assert natural.exists()
    assert (
        apoc_main(
            [
                "state",
                "track",
                str(reference),
                str(candidate),
                "--strict",
            ]
        )
        == 0
    )
    assert '"continuous": true' in capsys.readouterr().out
