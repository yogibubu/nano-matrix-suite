"""Read finite analytic observations, with no electronic calculations."""

import numpy as np
import pytest
from matrix_gaussian.anharmonic_samples import read_gaussian_anharmonic_samples
from matrix_gaussian.fchk import BOHR_TO_ANGSTROM


def source_files(tmp_path):
    xyz = np.array([[0.0, 0.0, 0.2], [0.0, 1.4, -0.9], [0.0, -1.4, -0.9]])
    masses = np.array([16.0, 1.0, 1.0])
    charges = np.array([8.0, 1.0, 1.0])
    hessian = np.diag(np.linspace(0.2, 0.8, 9))
    vectors = np.array(
        [
            [[0, 0, 0.03], [0, -0.3, -0.5], [0, 0.3, -0.5]],
            [[0, 0, 0.02], [0, 0.5, -0.3], [0, -0.5, -0.3]],
            [[0, -0.04, 0], [0, 0.4, -0.2], [0, 0.4, 0.2]],
        ]
    )
    step = 0.018897261
    rotation = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    transform = np.kron(np.eye(3), rotation.T)
    input_xyz = xyz @ rotation.T + np.array([0.1, 0.2, 0.3])
    parent_input = transform.T @ hessian @ transform
    gradient = np.arange(9) * 1e-5

    def orientation(name, geometry):
        return "\n".join(
            [
                name + " orientation:",
                "-" * 60,
                "Center Atomic Atomic Coordinates (Angstroms)",
                "Number Number Type X Y Z",
                "-" * 60,
            ]
            + [
                f"{i + 1} {int(charges[i])} 0 "
                + " ".join(f"{v:.9f}" for v in row * BOHR_TO_ANGSTROM)
                for i, row in enumerate(geometry)
            ]
            + ["-" * 60]
        )

    def hblock(h):
        return "\n".join(
            ["Force constants in Cartesian coordinates:", " ".join(str(i + 1) for i in range(9))]
            + [
                str(i + 1) + " " + " ".join(f"{v:.12E}" for v in row[: i + 1])
                for i, row in enumerate(h)
            ]
        )

    def array(label, values, kind="R"):
        values = np.asarray(values).ravel()
        return (
            f"{label:43s} {kind}   N= {len(values):12d}\n"
            + " ".join(str(int(v)) if kind == "I" else f"{v:.12E}" for v in values)
            + "\n"
        )

    fchk = tmp_path / "source.fchk"
    fchk.write_text(
        "synthetic\nanalytic source\n"
        + array("Current cartesian coordinates", xyz)
        + array("Nuclear charges", charges)
        + array("Real atomic weights", masses)
        + array("Cartesian Force Constants", hessian[np.tril_indices(9)])
        + array("Anharmonic displacement flags", [1, 2, 3], "I")
        + array("Anharmonic displacements", vectors)
    )
    chunks = [
        orientation("Input", input_xyz),
        orientation("Standard", xyz),
        hblock(parent_input),
        "D2Numr ... symmetry will not be used.",
    ]
    for mode, vector in enumerate(vectors, 1):
        for sign, direction in [(1, "up"), (-1, "down")]:
            displacement = sign * step * vector
            geometry = xyz + displacement
            energy = (
                -76.0
                + gradient @ displacement.ravel()
                + 0.5 * displacement.ravel() @ hessian @ displacement.ravel()
            )
            forces = -(gradient + hessian @ displacement.ravel()).reshape(-1, 3)
            nuclear = sum(
                charges[i] * charges[j] / np.linalg.norm(geometry[i] - geometry[j])
                for i in range(3)
                for j in range(i)
            )
            chunks += [
                f"nuclear repulsion energy {nuclear:.12f} Hartrees.",
                f"E2(revDSDPBEP86D3) = -0.1D+00 E(revDSDPBEP86D3) = {energy:.12E}",
                "Center Atomic Forces (Hartrees/Bohr)",
                "Number Number X Y Z",
                "-" * 60,
            ]
            chunks += [
                f"{i + 1} {int(charges[i])} " + " ".join(f"{v:.12E}" for v in row)
                for i, row in enumerate(forces)
            ]
            chunks += [
                "-" * 60,
                hblock(hessian),
                f"Re-enter D2Numr: normal mode {mode} step-{direction} number 1",
            ]
    chunks.append("Normal termination of Gaussian")
    log = tmp_path / "source.log"
    log.write_text("\n".join(chunks) + "\n")
    return log, fchk, xyz, vectors, step, hessian


def test_recovers_finite_samples_including_force_sign_and_restored_parent_axes(tmp_path):
    log, fchk, xyz, vectors, step, hessian = source_files(tmp_path)
    samples, evidence = read_gaussian_anharmonic_samples(log, fchk)
    assert len(samples) == 6
    assert evidence["common_displacement_step_bohr"] == pytest.approx(step, abs=1e-9)
    assert evidence["maximum_nuclear_repulsion_error_hartree"] < 1e-9
    assert evidence["higher_derivative_targets_used"] is False
    for i, row in enumerate(samples):
        sign = 1 if i % 2 == 0 else -1
        expected = xyz + sign * step * vectors[i // 2]
        np.testing.assert_allclose(row["coordinates_bohr"], expected, atol=1e-9)
        np.testing.assert_allclose(row["hessian_hartree_per_bohr2"], hessian, atol=1e-12)
        gradient = np.arange(9) * 1e-5 + hessian @ (expected - xyz).ravel()
        np.testing.assert_allclose(row["gradient_hartree_per_bohr"], gradient, atol=1e-12)


def test_rejects_inconsistent_nuclear_repulsion_instead_of_guessing_geometry(tmp_path):
    log, fchk, *_ = source_files(tmp_path)
    text = log.read_text()
    start = text.index("nuclear repulsion energy")
    end = text.index("Hartrees.", start)
    text = text[:start] + "nuclear repulsion energy 12.123456 " + text[end:]
    log.write_text(text)
    with pytest.raises(ValueError, match="common archived displacement"):
        read_gaussian_anharmonic_samples(log, fchk)


def test_rejects_incomplete_stencil(tmp_path):
    log, fchk, *_ = source_files(tmp_path)
    log.write_text(
        log.read_text().replace(
            "Re-enter D2Numr: normal mode 3 step-down number 1", "missing marker"
        )
    )
    with pytest.raises(ValueError, match="Incomplete paired"):
        read_gaussian_anharmonic_samples(log, fchk)
