"""Matched G16 H2O2 torsion/OO-stretch reduced Hamiltonian.

The torsion is periodic and variational. At each torsional grid point the
transverse potential and dipole are expanded through Cartesian Hessian and
dipole Jacobian; the full moving two-coordinate metric is sampled directly.
"""

import bootstrap  # noqa: F401

import json
from pathlib import Path
import sys
from itertools import product
from time import perf_counter

import numpy as np
from scipy.linalg import block_diag, eigh, null_space
from scipy.signal import resample

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.torsional_bath import (
    path_orthogonal_bath_frame, solve_torsion_one_bath,
)
from matrix_trinity.torsional_dvr import AMU_TO_ELECTRON_MASS
from matrix_pdvci import (
    ContractedModeBasis, DressedSelectionSettings, ProductOperator,
    ProductTerm, second_order_effective_property, solve_dressed_selected_vci,
)
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR


HERE = Path(__file__).resolve().parent
SCAN = HERE.parents[2] / "tests/fixtures/pdvci_h2o2_torsion_scan_g16.npz"
MASSES = np.array((15.99491461957, 15.99491461957,
                   1.00782503223, 1.00782503223))


def _derivative(values):
    count = len(values)
    waves = np.fft.fftfreq(count, d=1 / count)
    shape = (count,) + (1,) * (values.ndim - 1)
    return np.fft.ifft((1j * waves).reshape(shape)
                       * np.fft.fft(values, axis=0), axis=0).real


def _metric(xyz, tangent, channel):
    centered = xyz - np.average(xyz, axis=0, weights=MASSES)
    root = np.sqrt(MASSES)[:, None]
    rigid = np.column_stack(
        [(root * np.tile(axis, (4, 1))).ravel() for axis in np.eye(3)]
        + [(root * np.cross(axis, centered)).ravel() for axis in np.eye(3)]
    )
    rigid, _ = np.linalg.qr(rigid)
    jacobian = np.column_stack((tangent, channel))
    projected = jacobian - rigid @ (rigid.T @ jacobian)
    return projected.T @ projected


def build_model(*, grid_count=24, quadrature=16):
    with np.load(SCAN) as saved:
        xyz = np.asarray(saved["geometry_bohr"])
        energy = np.asarray(saved["energy_hartree"])
        gradient = np.asarray(saved["gradient_hartree_per_bohr"])
        hessian = np.asarray(saved["hessian_hartree_per_bohr2"])
        dipole = np.asarray(saved["dipole_au"])
        dipole_jacobian = np.asarray(saved["dipole_jacobian_au_per_bohr"])
    if grid_count < 24 or grid_count % 2:
        raise ValueError("an even grid with at least 24 points is required")
    if grid_count != 24:
        xyz, energy, gradient, hessian, dipole, dipole_jacobian = (
            resample(array, grid_count, axis=0).real for array in
            (xyz, energy, gradient, hessian, dipole, dipole_jacobian)
        )
    xprime = _derivative(xyz)
    mass_root = np.repeat(np.sqrt(MASSES), 3)
    frames = [path_orthogonal_bath_frame(x, MASSES, tangent)
              for x, tangent in zip(xyz, xprime)]
    origin = grid_count // 3  # the archived minimum lies near 2*pi/3
    reference_cartesian = frames[origin].basis / mass_root[:, None]
    eigenvalues, eigenvectors = np.linalg.eigh(
        reference_cartesian.T @ hessian[origin] @ reference_cartesian)
    oo = np.zeros(12)
    bond = xyz[origin, 1] - xyz[origin, 0]
    bond /= np.linalg.norm(bond)
    oo[:3], oo[3:6] = -bond, bond
    oo /= mass_root
    oo /= np.linalg.norm(oo)
    overlaps = abs(eigenvectors.T @ frames[origin].basis.T @ oo)
    selected = int(np.argmax(overlaps))
    reference_channel = frames[origin].basis @ eigenvectors[:, selected]
    channel = np.empty((grid_count, 12))
    stiffness = np.empty(grid_count)
    linear_force = np.empty(grid_count)
    dipole_slope = np.empty((grid_count, 3))
    spectator_zpe = np.empty(grid_count)
    projections = np.empty(grid_count)
    for i, frame in enumerate(frames):
        coefficients = frame.basis.T @ reference_channel
        projections[i] = np.linalg.norm(coefficients)
        if projections[i] < 0.8:
            raise ValueError("the OO stretching channel loses its identity")
        coefficients /= projections[i]
        rotated = frame.basis @ np.column_stack(
            (coefficients, null_space(coefficients[None, :])))
        channel[i] = rotated[:, 0]
        cartesian = rotated / mass_root[:, None]
        force = cartesian.T @ hessian[i] @ cartesian
        stiffness[i] = force[0, 0]
        linear_force[i] = gradient[i] @ cartesian[:, 0]
        dipole_slope[i] = dipole_jacobian[i] @ cartesian[:, 0]
        spectator = np.linalg.eigvalsh(force[1:, 1:])
        if min(spectator) <= 0:
            raise ValueError("a spectator mode is unstable on the rigid path")
        spectator_zpe[i] = 0.5 * np.sqrt(spectator).sum() * HESSIAN_EIGENVALUE_TO_CM
    if min(stiffness) <= 0:
        raise ValueError("the OO stretching channel is unstable")
    channel_prime = _derivative(channel)
    omega = float(np.sqrt(stiffness[origin]) * HESSIAN_EIGENVALUE_TO_CM)
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    q_grid = nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
    potential = np.empty((grid_count, quadrature))
    metric = np.empty((grid_count, quadrature, 2, 2))
    property_grid = np.empty((grid_count, quadrature, 3))
    for i in range(grid_count):
        for j, q in enumerate(q_grid):
            displacement = channel[i] / mass_root * q
            displaced = (xyz[i].ravel() + displacement).reshape(4, 3)
            tangent = (xprime[i].ravel() * mass_root + channel_prime[i] * q)
            metric[i, j] = _metric(displaced, tangent, channel[i])
            potential[i, j] = (
                (energy[i] - min(energy)) * CM_PER_HARTREE
                + (spectator_zpe[i] - spectator_zpe[origin])
                + CM_PER_HARTREE * (linear_force[i] * q
                                    + 0.5 * stiffness[i] * q * q))
            property_grid[i, j] = dipole[i] + dipole_slope[i] * q
    if np.min(np.linalg.eigvalsh(metric)) <= 0:
        raise ValueError("the sampled moving metric is not positive")
    metadata = dict(grid_count=grid_count, quadrature=quadrature,
                    electronic_method="G16.C02 B3LYP/6-31G(d)",
                    bath_mode="OO stretching",
                    reference_bath_frequency_cm=omega,
                    reference_oo_projection=float(overlaps[selected]),
                    minimum_channel_projection=float(min(projections)),
                    minimum_metric_eigenvalue=float(np.min(np.linalg.eigvalsh(metric))),
                    potential_model="rigid periodic scan plus local quadratic transverse expansion and spectator ZPE",
                    property_model="torsion dipole plus local linear transverse response")
    return potential, metric, property_grid, metadata


def run():
    rows = []
    for grid in (24, 48):
        potential, metric, dipole, info = build_model(grid_count=grid)
        for occupation in (4, 6):
            result = solve_torsion_one_bath(
                potential, metric,
                oscillator_frequency_cm=info["reference_bath_frequency_cm"],
                quadrature_count=16, occupation_count=occupation,
                dipole_au=dipole, level_count=8)
            rows.append(dict(**info, occupation_count=occupation,
                             gaps_cm=(result.energies_cm-result.energies_cm[0]).tolist(),
                             ir_km_mol=result.ir_intensities_km_mol.tolist(),
                             overlap_condition=result.overlap_condition))
            print(json.dumps({k:v for k,v in rows[-1].items()
                              if k not in ("gaps_cm", "ir_km_mol")}), flush=True)
    (HERE / "h2o2_torsion_bath.json").write_text(
        json.dumps(dict(schema="matrix.pdvci.h2o2_torsion_bath.v1", rows=rows), indent=2)+"\n")
    return rows


def compare_pdvci():
    """Compare selected and full VCI using exactly the same 2D Galerkin field."""
    potential, metric, dipole, info = build_model(grid_count=24)
    captured = {}

    def trace(frame, event, arg):
        if (frame.f_code is solve_torsion_one_bath.__code__
                and event == "return"):
            for key in ("hamiltonian", "overlap", "amplitude", "weight"):
                captured[key] = np.array(frame.f_locals[key], copy=True)

    old_profile = sys.getprofile()
    try:
        sys.setprofile(trace)
        reference = solve_torsion_one_bath(
            potential, metric, oscillator_frequency_cm=info["reference_bath_frequency_cm"],
            quadrature_count=16, occupation_count=6, dipole_au=dipole,
            level_count=8)
    finally:
        sys.setprofile(old_profile)
    count, bath = 24, 6
    overlap = captured["overlap"]
    hamiltonian = captured["hamiltonian"]
    amplitude = captured["amplitude"]
    weight = captured["weight"]
    properties = [amplitude.conj().T @ ((weight * dipole[..., a].ravel())[:, None]
                     * amplitude) for a in range(3)]
    whiteners = []
    for index in range(count):
        values, vectors = eigh(overlap[index*bath:(index+1)*bath,
                                        index*bath:(index+1)*bath])
        whiteners.append((vectors * values**-0.5) @ vectors.conj().T)
    transform = block_diag(*whiteners)
    h_orthogonal = transform.conj().T @ hamiltonian @ transform
    p_orthogonal = [transform.conj().T @ p @ transform for p in properties]
    torsion_energies, torsion_vectors = eigh(h_orthogonal[::bath, ::bath])
    transform = np.kron(torsion_vectors, np.eye(bath))
    h_modal = transform.conj().T @ h_orthogonal @ transform
    p_modal = [transform.conj().T @ p @ transform for p in p_orthogonal]
    energies, vectors = eigh(h_modal, subset_by_index=(0, 7))
    if np.max(abs(energies-reference.energies_cm)) > 1e-7:
        raise AssertionError("contracted and original Galerkin energies differ")
    ops_t = {"identity": np.eye(count)}
    ops_b = {"identity": np.eye(bath)}
    terms = []
    property_terms = [[] for _ in range(3)]
    for left, right in product(range(bath), repeat=2):
        unit = np.zeros((bath, bath))
        unit[left, right] = 1
        unit_key = f"u_{left}_{right}"
        ops_b[unit_key] = unit
        key = f"h_{left}_{right}"
        ops_t[key] = h_modal.reshape(count, bath, count, bath)[:, left, :, right]
        terms.append(ProductTerm(1, ((0, key), (1, unit_key))))
        for component, matrix in enumerate(p_modal):
            key = f"p{component}_{left}_{right}"
            ops_t[key] = matrix.reshape(count, bath, count, bath)[:, left, :, right]
            property_terms[component].append(
                ProductTerm(1, ((0, key), (1, unit_key))))
    bath_energies = np.real(np.diag(h_modal)[:bath]) - torsion_energies[0]
    modes = (
        ContractedModeBasis("H2O2 torsion", "periodic-DVR", torsion_energies,
                            count, count, count, ops_t),
        ContractedModeBasis("OO stretch", "contracted-HO", bath_energies,
                            bath, bath, 16, ops_b),
    )
    operator = ProductOperator(modes, tuple(terms))
    property_operators = tuple(ProductOperator(modes, tuple(items))
                               for items in property_terms)
    states = tuple(product(range(count), range(bath)))
    np.testing.assert_allclose(operator.sparse_matrix(states).toarray(), h_modal,
                               atol=1e-9)
    for op, expected in zip(property_operators, p_modal):
        np.testing.assert_allclose(op.sparse_matrix(states).toarray(), expected,
                                   atol=1e-11)
    initial = tuple(states[index] for index in np.argsort(np.real(np.diag(h_modal)))[:12])
    start = perf_counter()
    result = solve_dressed_selected_vci(
        operator, states, initial,
        settings=DressedSelectionSettings(
            roots=8, maximum_iterations=80, promotion_batch=8,
            energy_score_threshold_cm=.003,
            wavefunction_weight_threshold=1e-6,
            property_strength_threshold=3e-8, workers=4),
        selection_properties=property_operators)
    elapsed = perf_counter()-start
    full_strength = sum(abs(vectors.conj().T @ p @ vectors)**2 for p in p_modal)
    selected_vectors = result.variational_eigenvectors
    selected_strength = sum(abs(selected_vectors.conj().T
                                @ second_order_effective_property(p, result.wave_operator)
                                @ selected_vectors)**2 for p in p_modal)
    upper = np.triu(np.ones((8, 8), dtype=bool), 1)
    full_gaps = energies[None, :] - energies[:, None]
    selected_gaps = result.energies_cm[None, :] - result.energies_cm[:, None]
    full_ir = IR_TRANSITION_FACTOR * np.maximum(full_gaps, 0) * full_strength
    selected_ir = IR_TRANSITION_FACTOR * np.maximum(selected_gaps, 0) * selected_strength
    if np.max(abs(full_ir[0] - reference.ir_intensities_km_mol)) > 1e-7:
        raise AssertionError("reconstructed dipole operators differ from TRINITY")
    row = dict(**info, selected=len(result.variational_indices),
               dimension=len(states), converged=result.converged,
               seconds=elapsed,
               max_level_error_cm=float(np.max(abs(energies-result.energies_cm))),
               max_band_error_cm=float(np.max(abs(full_gaps-selected_gaps)[upper])),
               max_ir_error_km_mol=float(np.max(abs(full_ir-selected_ir)[upper])),
               reference_gaps_cm=(energies-energies[0]).tolist(),
               pdvci_gaps_cm=(result.energies_cm-result.energies_cm[0]).tolist(),
               reference_ir_km_mol=full_ir.tolist(),
               pdvci_ir_km_mol=selected_ir.tolist())
    (HERE / "h2o2_pdvci_comparison.json").write_text(json.dumps(row, indent=2)+"\n")
    print(json.dumps({key:value for key,value in row.items()
                      if key not in ("reference_gaps_cm", "pdvci_gaps_cm",
                                     "reference_ir_km_mol", "pdvci_ir_km_mol")}, indent=2))
    return row


if __name__ == "__main__":
    run()
    compare_pdvci()
