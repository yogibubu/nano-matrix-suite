from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator
import numpy as np

from matrix_rovib import (
    ContractedVibronicModel,
    contract_diabatic_vibronic_hamiltonian,
    hund_case_a_to_b_transform,
    read_variational_rovibronic_model,
    solve_variational_rovibronic,
    variational_rovibronic_hamiltonian,
    variational_rovibronic_factorized_terms,
    variational_rovibronic_matvec,
    variational_rovibronic_transitions,
    write_variational_rovibronic_model,
)


def _zero_triplet(size: int):
    return tuple(np.zeros((size, size), dtype=complex) for _ in range(3))


def test_contracts_a_diabatic_jahn_teller_surface_before_rotation():
    grid = np.linspace(-1.0, 1.0, 5)
    vectors, _ = np.linalg.qr(np.column_stack((np.ones(5), grid)))
    surface = np.zeros((5, 2, 2), dtype=complex)
    surface[:, 0, 0] = 20.0 * grid
    surface[:, 1, 1] = -20.0 * grid
    surface[:, 0, 1] = surface[:, 1, 0] = 7.0
    contracted = contract_diabatic_vibronic_hamiltonian(vectors, surface)
    assert contracted.shape == (4, 4)
    assert np.allclose(contracted, contracted.conj().T)
    assert np.linalg.norm(contracted) > 0.0


def test_variational_block_combines_jt_spin_orbit_coriolis_and_spin_lam():
    vibronic = np.diag((0.0, 50.0, 100.0, 160.0)).astype(complex)
    vibronic[0, 3] = vibronic[3, 0] = 12.0
    lz = np.diag((1.0, -1.0))
    lam_y = np.asarray(((0.0, -1.0j), (1.0j, 0.0)))
    model = ContractedVibronicModel(
        vibronic_hamiltonian_MHz=vibronic,
        electronic_angular_momentum=(np.zeros((2, 2)), np.zeros((2, 2)), lz),
        lam_angular_momentum=(np.zeros((2, 2)), lam_y, np.zeros((2, 2))),
        two_S=1,
        rotational_metric_MHz=np.diag((8000.0, 7000.0, 6000.0)),
        spin_orbit_MHz=np.diag((0.0, 0.0, 80.0)),
        spin_lam_MHz=np.diag((0.0, 5.0, 0.0)),
    )
    matrix = variational_rovibronic_hamiltonian(model, 1)
    assert matrix.shape == (16, 16)
    assert np.allclose(matrix, matrix.conj().T, atol=1.0e-10)
    result = solve_variational_rovibronic(model, two_j_values=(1, 3), levels_per_block=6)
    assert len(result.blocks) == 2
    assert max(np.max(block.residual_norms_MHz) for block in result.blocks) < 1.0e-8
    vector = np.arange(matrix.shape[0], dtype=float) + 1.0j
    terms = variational_rovibronic_factorized_terms(model, 1)
    assert np.allclose(
        variational_rovibronic_matvec(terms, vector, backend="python"),
        matrix @ vector,
        atol=1.0e-9,
    )
    iterative = solve_variational_rovibronic(
        model, two_j_values=(1,), levels_per_block=4, assembly_backend="matrix-free"
    )
    assert iterative.blocks[0].assembly_backend == "matrix-free-kronecker"
    assert np.allclose(
        iterative.blocks[0].energies_MHz,
        np.linalg.eigvalsh(matrix)[:4],
        atol=1.0e-7,
    )


def test_hund_case_a_b_transformation_is_unitary():
    sigmas, two_ns, transform = hund_case_a_to_b_transform(
        two_J=3, two_S=1, two_Lambda=2
    )
    assert sigmas == (-1, 1)
    assert two_ns == (2, 4)
    assert np.allclose(transform.T @ transform, np.eye(2), atol=1.0e-12)


def test_contracted_hyperfine_and_dipoles_share_variational_space(tmp_path):
    hyperfine = np.diag((-3.0, 3.0)).astype(complex)
    dipoles = (
        np.zeros((1, 1), dtype=complex),
        np.zeros((1, 1), dtype=complex),
        np.ones((1, 1), dtype=complex),
    )
    model = ContractedVibronicModel(
        vibronic_hamiltonian_MHz=np.zeros((1, 1)),
        electronic_angular_momentum=_zero_triplet(1),
        lam_angular_momentum=_zero_triplet(1),
        two_S=1,
        rotational_metric_MHz=np.diag((10.0, 9.0, 8.0)),
        contracted_internal_hyperfine_MHz=hyperfine,
        transition_dipoles_D=dipoles,
    )
    without = ContractedVibronicModel(
        vibronic_hamiltonian_MHz=np.zeros((1, 1)),
        electronic_angular_momentum=_zero_triplet(1),
        lam_angular_momentum=_zero_triplet(1),
        two_S=1,
        rotational_metric_MHz=np.diag((10.0, 9.0, 8.0)),
        transition_dipoles_D=dipoles,
    )
    assert not np.allclose(
        np.linalg.eigvalsh(variational_rovibronic_hamiltonian(model, 1)),
        np.linalg.eigvalsh(variational_rovibronic_hamiltonian(without, 1)),
    )
    result = solve_variational_rovibronic(model, two_j_values=(1, 3))
    lines = variational_rovibronic_transitions(result, temperature_K=20.0)
    assert lines
    assert max(line["line_strength_D2"] for line in lines) > 0.0
    restored = read_variational_rovibronic_model(
        write_variational_rovibronic_model(tmp_path / "contracted.npz", model)
    )
    assert np.allclose(restored.contracted_internal_hyperfine_MHz, hyperfine)
    assert np.allclose(restored.transition_dipoles_D[2], dipoles[2])


def test_rovib_npz_handoff_runs_through_public_lock_cli(tmp_path, capsys):
    from matrix_cli import main as matrix_main
    from matrix_rovib import write_lock_variational_rovibronic_handoff

    grid = np.linspace(-1.0, 1.0, 5)
    vectors = np.ones((5, 1), dtype=complex) / np.sqrt(5.0)
    surface = np.zeros((5, 2, 2), dtype=complex)
    surface[:, 0, 0] = grid * grid
    surface[:, 1, 1] = 100.0 + grid * grid
    surface[:, 0, 1] = surface[:, 1, 0] = 5.0
    dipole_z = np.zeros_like(surface)
    dipole_z[:, 0, 0] = 1.0
    dipole_z[:, 1, 1] = 0.5
    zero_lam = _zero_triplet(1)
    electronic = _zero_triplet(2)
    model_path = write_lock_variational_rovibronic_handoff(
        tmp_path / "model.npz",
        lam_vectors=vectors,
        diabatic_surface_MHz=surface,
        electronic_angular_momentum=electronic,
        lam_angular_momentum=zero_lam,
        two_S=1,
        rotational_metric_MHz=np.diag((10.0, 9.0, 8.0)),
        vibronic_labels=("v0",),
        electronic_labels=("E1", "E2"),
        dipole_surfaces_D=(np.zeros_like(surface), np.zeros_like(surface), dipole_z),
    )
    restored = read_variational_rovibronic_model(model_path)
    assert restored.vibronic_hamiltonian_MHz.shape == (2, 2)
    copied = write_variational_rovibronic_model(tmp_path / "copy.npz", restored)
    assert copied.is_file()

    result_path = tmp_path / "levels.json"
    line_path = tmp_path / "lines.csv"
    status = matrix_main(
        [
            "lock", "variational-rovibronic", str(model_path),
            "--j-min", "0.5", "--j-max", "1.5",
            "--levels-per-block", "4", "--out", str(result_path),
            "--lines", str(line_path), "--temperature-k", "20",
        ],
        repo_root=Path(__file__).resolve().parents[1],
    )
    assert status == 0
    payload = json.loads(result_path.read_text())
    schema = json.loads(
        (Path(__file__).resolve().parents[1]
         / "docs/schemas/matrix.lock.variational_rovibronic_result.v1.json").read_text()
    )
    Draft202012Validator(schema).validate(payload)
    assert len(payload["blocks"]) == 2
    assert line_path.read_text().startswith("lower_two_J,")
    assert "max residual=" in capsys.readouterr().out
