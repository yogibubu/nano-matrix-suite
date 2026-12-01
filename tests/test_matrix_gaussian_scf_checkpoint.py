import struct

import numpy as np

from matrix_gaussian import (
    GaussianProjectedSCFState,
    extrapolate_projected_gaussian_states,
    gaussian_array_matrix,
    gaussian_matrix_array_values,
    read_gaussian_binary_arrays,
    read_gaussian_faf_point_result,
    replace_gaussian_binary_arrays,
    transport_density_through_projected_orbitals,
    transport_fock_through_projected_orbitals,
)


def _record(payload):
    marker = struct.pack("<I", len(payload))
    return marker + payload + marker


def _header(label, values, dimensions):
    n1, n2, n3, n4, n5 = dimensions
    metadata = (0, 1, len(values), 4000, n1, n2, n3, n4, n5, 0)
    return _record(label.encode("ascii").ljust(64) + struct.pack("<10q", *metadata))


def _faf(path, arrays):
    records = [
        _record(
            b"Gaussian matrix elements".ljust(64)
            + struct.pack("<10q", 3, 1, *([0] * 8))
        )
    ]
    for label, values, dimensions in arrays:
        flat = np.asarray(values, dtype="<f8").reshape(-1)
        records.append(_header(label, flat, dimensions))
        payload = np.zeros(4000, dtype="<f8")
        payload[: flat.size] = flat
        records.append(_record(payload.tobytes()))
    path.write_bytes(b"".join(records))
    return path


def test_gaussian_faf_density_and_fock_round_trip_is_bit_exact(tmp_path):
    density = np.asarray([[1.25, 0.125], [0.125, 0.75]])
    fock = np.asarray([[-0.75, 0.05], [0.05, 0.2]])
    source = _faf(
        tmp_path / "source.faf",
        (
            ("ALPHA DENSITY MATRIX", density[np.tril_indices(2)], (-2, 2, 0, 0, 0)),
            ("ALPHA FOCK MATRIX", fock[np.tril_indices(2)], (-2, 2, 1, 0, 0)),
        ),
    )
    arrays = read_gaussian_binary_arrays(
        source, labels=("ALPHA DENSITY MATRIX", "ALPHA FOCK MATRIX")
    )
    np.testing.assert_array_equal(gaussian_array_matrix(arrays["ALPHA DENSITY MATRIX"]), density)
    np.testing.assert_array_equal(gaussian_array_matrix(arrays["ALPHA FOCK MATRIX"]), fock)

    replacement = np.asarray([[1.1, -0.02], [-0.02, 0.9]])
    target = replace_gaussian_binary_arrays(
        source,
        tmp_path / "target.faf",
        {
            "ALPHA DENSITY MATRIX": gaussian_matrix_array_values(
                replacement, arrays["ALPHA DENSITY MATRIX"]
            )
        },
    )
    updated = read_gaussian_binary_arrays(target, labels=("ALPHA DENSITY MATRIX",))
    np.testing.assert_array_equal(
        gaussian_array_matrix(updated["ALPHA DENSITY MATRIX"]), replacement
    )


def test_gaussian_faf_selected_update_contains_only_replaced_arrays(tmp_path):
    density = np.asarray([[1.25, 0.125], [0.125, 0.75]])
    fock = np.asarray([[-0.75, 0.05], [0.05, 0.2]])
    source = _faf(
        tmp_path / "source.faf",
        (
            ("ALPHA DENSITY MATRIX", density[np.tril_indices(2)], (-2, 2, 0, 0, 0)),
            ("ALPHA FOCK MATRIX", fock[np.tril_indices(2)], (-2, 2, 1, 0, 0)),
        ),
    )
    arrays = read_gaussian_binary_arrays(
        source, labels=("ALPHA DENSITY MATRIX", "ALPHA FOCK MATRIX")
    )
    replacement = np.asarray([[1.1, -0.02], [-0.02, 0.9]])
    update = replace_gaussian_binary_arrays(
        source,
        tmp_path / "update.faf",
        {
            "ALPHA DENSITY MATRIX": gaussian_matrix_array_values(
                replacement, arrays["ALPHA DENSITY MATRIX"]
            )
        },
        selected_only=True,
    )

    assert update.stat().st_size < source.stat().st_size
    selected = read_gaussian_binary_arrays(update, labels=("ALPHA DENSITY MATRIX",))
    np.testing.assert_array_equal(
        gaussian_array_matrix(selected["ALPHA DENSITY MATRIX"]), replacement
    )


def test_direct_link9999_faf_may_omit_derived_orbital_occupations(tmp_path):
    identity = np.eye(2)
    source = _faf(
        tmp_path / "direct.faf",
        (
            ("ALPHA MO COEFFICIENTS", identity.reshape(-1, order="F"), (2, 2, 0, 0, 0)),
            ("ALPHA DENSITY MATRIX", np.array([1.0, 0.0, 0.0]), (-2, 2, 0, 0, 0)),
            ("ALPHA FOCK MATRIX", np.array([-1.0, 0.0, 0.5]), (-2, 2, 0, 0, 0)),
        ),
    )

    arrays = read_gaussian_binary_arrays(source)

    assert "SCF ORBITAL OCCUPATIONS" not in arrays
    assert "ALPHA DENSITY MATRIX" in arrays
    assert "ALPHA FOCK MATRIX" in arrays


def test_gaussian_faf_point_result_reuses_the_binary_export(tmp_path):
    coordinates = np.asarray([0.0, 0.0, -0.7, 0.0, 0.0, 0.7])
    gradient = np.asarray([0.0, 0.0, 0.01, 0.0, 0.0, -0.01])
    source = _faf(
        tmp_path / "point.faf",
        (
            ("REAL ZNUCLEAR", [1.0, 1.0], (2, 0, 0, 0, 0)),
            ("OPT COORDINATES", coordinates, (6, 1, 1, 0, 0)),
            ("OPT ENERGIES", [-1.125], (1, 1, 0, 0, 0)),
            ("NUCLEAR GRADIENT", gradient, (3, 2, 0, 0, 0)),
        ),
    )
    result = read_gaussian_faf_point_result(source)
    np.testing.assert_array_equal(result.atomic_numbers, [1, 1])
    np.testing.assert_array_equal(result.cartesian_coordinates_bohr.reshape(-1), coordinates)
    np.testing.assert_array_equal(result.cartesian_gradient_hartree_per_bohr, gradient)
    assert result.total_energy_hartree == -1.125


def test_fock_transport_preserves_projected_mo_operator():
    source_orbitals = np.asarray([[0.8, -0.3], [0.2, 1.1]])
    target_orbitals = np.asarray([[0.7, -0.4], [0.4, 1.0]])
    source_fock = np.asarray([[-0.9, 0.12], [0.12, 0.3]])
    target_fock, residual = transport_fock_through_projected_orbitals(
        source_fock, source_orbitals, target_orbitals
    )
    np.testing.assert_allclose(
        target_orbitals.T @ target_fock @ target_orbitals,
        source_orbitals.T @ source_fock @ source_orbitals,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert residual < 1.0e-12


def test_density_transport_preserves_projected_mo_density():
    source_orbitals = np.asarray([[0.8, -0.3], [0.2, 1.1]])
    target_orbitals = np.asarray([[0.7, -0.4], [0.4, 1.0]])
    source_density = np.asarray([[1.2, 0.15], [0.15, 0.6]])
    target_density, residual = transport_density_through_projected_orbitals(
        source_density, source_orbitals, target_orbitals
    )
    source_inverse = np.linalg.inv(source_orbitals)
    target_inverse = np.linalg.inv(target_orbitals)
    np.testing.assert_allclose(
        target_inverse @ target_density @ target_inverse.T,
        source_inverse @ source_density @ source_inverse.T,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert residual < 1.0e-12


def test_joint_gaussian_extrapolation_falls_back_if_density_loses_psd(tmp_path):
    common = dict(
        source_checkpoint=tmp_path / "source.chk",
        projected_checkpoint=tmp_path / "projected.chk",
        target_coordinates_angstrom=np.asarray([[2.0, 0.0, 0.0]]),
        fock_alpha=np.eye(2),
        orbitals_alpha=np.eye(2),
        occupations_alpha=np.asarray([1.0, 1.0]),
        electron_count=2.0,
        overlap=np.eye(2),
    )
    first = GaussianProjectedSCFState(
        **common,
        source_coordinates_angstrom=np.asarray([[0.0, 0.0, 0.0]]),
        density_alpha=np.diag([1.0, 1.0]),
    )
    second = GaussianProjectedSCFState(
        **common,
        source_coordinates_angstrom=np.asarray([[1.0, 0.0, 0.0]]),
        density_alpha=np.diag([1.5, 0.5]),
    )
    result, status, _error = extrapolate_projected_gaussian_states(
        (first, second), np.asarray([[4.0, 0.0, 0.0]])
    )
    assert result is second
    assert status == "projected_fallback_excessive_density_repair"
