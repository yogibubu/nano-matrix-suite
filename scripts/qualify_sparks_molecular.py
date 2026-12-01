#!/usr/bin/env python3
"""Remote checks for molecular operators, Coulomb matching and H2+ ionization.

Uses existing reference spectra and no new electronic jobs. H2+ is a one-electron
point-nucleus problem; its local potential requires no density functional.
"""

import argparse
import json
import socket
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source

add_sparks_source()

import mpmath as mp
import numpy as np
from matrix_sparks.continuum import (
    AODysonOrbital,
    AOHartreePotential,
    NuclearPotential,
    ProjectedDipoleSource,
    ProjectedLocalPotential,
    RealSphericalChannels,
    SpectralRMatrixBackend,
    assemble_radial,
    bound_dipole_source,
    coulomb_boundary,
    free_boundary,
    propagate_boundary,
    solve_bound_state,
)
from scipy.spatial.transform import Rotation


def check_operators():
    checks = {}
    channels = RealSphericalChannels([(l, m) for l in range(3) for m in range(-l, l + 1)])
    overlap = channels.values.T @ (channels.weights[:, None] * channels.values)
    checks["angular_overlap_max_abs"] = float(np.max(abs(overlap - np.eye(9))))
    assert checks["angular_overlap_max_abs"] < 2e-14
    charges, positions = [1.0, 2.0], np.array([[0.2, -0.3, 0.6], [-0.8, 0.1, -0.2]])
    potential = NuclearPotential(channels, charges, positions)
    r = np.array([0.1, 0.3, 1.3, 3.1])
    direct_rule = RealSphericalChannels(channels.labels, polar_order=100, azimuthal_order=205)
    xyz = r[:, None, None] * direct_rule.directions[None, :, :]
    values = -np.sum(
        np.array(charges) / np.linalg.norm(xyz[:, :, None, :] - positions, axis=-1), axis=-1
    )
    projected = np.einsum(
        "pa,rp,pb,p->rab",
        direct_rule.values,
        values,
        direct_rule.values,
        direct_rule.weights,
        optimize=True,
    )
    checks["nuclear_vs_spatial_quadrature_max_abs"] = float(np.max(abs(projected - potential(r))))
    assert checks["nuclear_vs_spatial_quadrature_max_abs"] < 2e-11
    rotated = NuclearPotential(
        channels, charges, Rotation.from_rotvec([0.2, 0.5, -0.3]).apply(positions)
    )
    checks["nuclear_rotation_eigenvalues_max_abs"] = float(
        np.max(abs(np.linalg.eigvalsh(rotated(r)) - np.linalg.eigvalsh(potential(r))))
    )
    assert checks["nuclear_rotation_eigenvalues_max_abs"] < 2e-12
    pchannels = RealSphericalChannels([(1, 1), (1, -1), (1, 0)])
    orbital = lambda xyz: np.exp(-0.3 * np.sum(xyz**2, axis=1)) / np.sqrt(4 * np.pi)
    source = ProjectedDipoleSource(pchannels, orbital, radial_batch=2)
    exact = r[:, None, None] ** 2 * np.exp(-0.3 * r[:, None, None] ** 2) / np.sqrt(3) * np.eye(3)
    checks["dipole_projection_max_abs"] = float(np.max(abs(source(r) - exact)))
    assert checks["dipole_projection_max_abs"] < 2e-14
    # APOC/PySCF import and signed AO amplitudes, without running SCF.
    from matrix_apoc.state import ElectronicState, gaussian_basis_from_pyscf
    from pyscf import gto

    ao_errors = []
    for cart in (True, False):
        mol = gto.M(
            atom="He 0.1 -0.2 0.3",
            cart=cart,
            verbose=0,
            basis={"He": [[l, [0.3, 1.0], [0.9, 0.2]] for l in range(3)]},
        )
        s = mol.intor_symmetric("int1e_ovlp")
        vals, vecs = np.linalg.eigh(s)
        coeff = vecs / np.sqrt(vals)
        state = ElectronicState(
            atomic_numbers=mol.atom_charges(),
            coordinates_bohr=mol.atom_coords(),
            overlap_ao=s,
            mo_coefficients=(coeff,),
            mo_occupations=(np.r_[2.0, np.zeros(len(s) - 1)],),
            basis=gaussian_basis_from_pyscf(mol),
        )
        dyson = -0.7 * coeff[:, 1]
        provider = AODysonOrbital(state, dyson, batch_size=7)
        xyz = np.random.default_rng(261026).normal(size=(31, 3))
        reference = mol.eval_gto("GTOval_cart" if cart else "GTOval_sph", xyz) @ dyson
        error = float(np.max(abs(provider(xyz) - reference)))
        assert error < 2e-13
        assert abs(provider.norm_squared - 0.49) < 2e-13
        ao_errors.append(
            dict(cartesian=cart, max_absolute=error, dyson_norm_squared=provider.norm_squared)
        )
    # Actual density deliberately differs from the stored MO occupations.
    actual = (coeff[:, :2] * [0.8, 0.6]) @ coeff[:, :2].T
    state = replace(state, density_matrices_ao=(actual,))
    hartree = AOHartreePotential(state, workspace_bytes=8 * len(s) ** 2 * 3)
    values = hartree(xyz[:8])
    reference = []
    for point in xyz[:8]:
        with mol.with_rinv_origin(point):
            reference.append(np.einsum("ij,ji", mol.intor("int1e_rinv"), actual))
    error = float(np.max(abs(values - reference)))
    assert error < 2e-12
    assert abs(hartree.electron_number - 1.4) < 2e-13
    spin = replace(
        state,
        mo_coefficients=(coeff, coeff),
        mo_occupations=(state.mo_occupations[0] / 2,) * 2,
        density_matrices_ao=(actual / 2, actual / 2),
    )
    assert np.allclose(AOHartreePotential(spin)(xyz[:8]), values, rtol=1e-13, atol=1e-13)
    checks["actual_density_hartree_max_abs"] = error
    checks["hartree_electron_number"] = hartree.electron_number
    radial_potential = ProjectedLocalPotential(
        channels, lambda xyz: np.exp(-np.sum(xyz**2, axis=1))
    )
    projected = radial_potential(r)
    assert np.max(abs(projected - np.exp(-(r[:, None, None] ** 2)) * np.eye(9))) < 2e-14
    checks["apoc_dyson"] = ao_errors
    return checks


def check_coulomb():
    errors = []
    start = perf_counter()
    for energy, radius, charge in [
        (0.03, 20.0, 2.0),
        (0.2, 12.0, 1.0),
        (1.0, 7.0, 0.0),
        (0.7, 30.0, -1.0),
    ]:
        lvalues = [0, 1, 3, 7]
        waves = coulomb_boundary(energy, radius, lvalues, charge)
        with mp.workdps(35):
            k = mp.sqrt(2 * energy)
            eta, rho = -charge / k, k * radius
            expected = []
            for l in lvalues:
                f, g = mp.coulombf(l, eta, rho), mp.coulombg(l, eta, rho)
                a = (l + 1) / rho + eta / (l + 1)
                b = mp.sqrt(1 + (eta / (l + 1)) ** 2)
                fp = k * (a * f - b * mp.coulombf(l + 1, eta, rho))
                gp = k * (a * g - b * mp.coulombg(l + 1, eta, rho))
                norm = mp.sqrt(2 / (mp.pi * k))
                expected.append([float(norm * v) for v in (f, g, fp, gp)])
        expected = np.array(expected).T
        actual = np.array(
            [waves.regular, waves.irregular, waves.regular_derivative, waves.irregular_derivative]
        )
        error = float(np.max(abs(actual - expected) / np.maximum(1, abs(expected))))
        assert error < 2e-8, (energy, radius, charge, error)
        errors.append(dict(energy=energy, radius=radius, charge=charge, max_scaled_error=error))
    # Full-matrix matching must give the same result as the diagonal route.
    ops = assemble_radial(np.linspace(0, 12, 41), [0, 1], lambda r: np.zeros((len(r), 2, 2)))
    solver = SpectralRMatrixBackend(ops.hamiltonian, ops.overlap, ops.boundary, ops.sources)
    waves = free_boundary(0.4, 12, [0, 1])
    from matrix_sparks.continuum import BoundaryWaves

    matrix_waves = BoundaryWaves(
        *[
            np.diag(x)
            for x in (
                waves.regular,
                waves.irregular,
                waves.regular_derivative,
                waves.irregular_derivative,
            )
        ]
    )
    difference = float(
        np.max(
            abs(
                solver.evaluate(0.4, waves).scattering
                - solver.evaluate(0.4, matrix_waves).scattering
            )
        )
    )
    assert difference < 2e-13
    # Propagated free waves have to match direct waves at the inner radius.
    propagated = propagate_boundary(
        0.4, 12, 22, [0, 1], lambda r: np.zeros((len(r), 2, 2)), free_boundary(0.4, 22, [0, 1])
    )
    direct = solver.evaluate(0.4, waves)
    result = solver.evaluate(0.4, propagated)
    propagation_error = float(np.max(abs(result.scattering - direct.scattering)))
    assert propagation_error < 2e-8

    # A non-diagonal outer tail: moving the boundary must preserve amplitudes.
    def coupled(r):
        return np.exp(-(r[:, None, None] ** 2) / 16) * np.array([[[-0.5, 0.15], [0.15, -0.2]]])

    def compact_source(r):
        return (r**2 * np.maximum(1 - (r / 3) ** 2, 0) ** 4)[:, None, None] * np.array(
            [[[1.0], [0.4]]]
        )

    solutions = []
    for radius in (4.0, 10.0):
        ops = assemble_radial(
            np.linspace(0, radius, int(radius * 10) + 1), [0, 1], coupled, source=compact_source
        )
        solver = SpectralRMatrixBackend(ops.hamiltonian, ops.overlap, ops.boundary, ops.sources)
        boundary = propagate_boundary(
            0.4, radius, 10.0, [0, 1], coupled, free_boundary(0.4, 10.0, [0, 1])
        )
        solutions.append(solver.evaluate(0.4, boundary))
    coupled_amp_error = float(np.max(abs(solutions[0].amplitudes - solutions[1].amplitudes)))
    coupled_s_error = float(np.max(abs(solutions[0].scattering - solutions[1].scattering)))
    assert max(coupled_amp_error, coupled_s_error) < 2e-8, (coupled_amp_error, coupled_s_error)
    # Reconstruct the hydrogen bound state and all three dipoles through exactly
    # the molecular pipeline, including angular projection and multiplicity.
    initial = RealSphericalChannels([(0, 0)])
    final = RealSphericalChannels([(1, 1), (1, -1), (1, 0)])
    points = np.linspace(0, 25, 126)
    ground_ops = assemble_radial(points, [0], NuclearPotential(initial, [1], [[0, 0, 0]]))
    ground = solve_bound_state(ground_ops)
    continuum_ops = assemble_radial(
        points,
        [1, 1, 1],
        NuclearPotential(final, [1], [[0, 0, 0]]),
        source=bound_dipole_source(initial, ground, final),
    )
    solver = SpectralRMatrixBackend(
        continuum_ops.hamiltonian,
        continuum_ops.overlap,
        continuum_ops.boundary,
        continuum_ops.sources,
    )
    energy = 0.2
    result = solver.evaluate(energy, coulomb_boundary(energy, 25, [1, 1, 1], 1))
    k = np.sqrt(2 * energy)
    computed = 4 * np.pi**2 / 3 * (energy - ground.energy) * np.sum(abs(result.amplitudes) ** 2)
    exact = (
        512
        * np.pi**2
        / 3
        * np.exp(-4 * np.arctan(k) / k)
        / ((1 + k * k) ** 4 * (-np.expm1(-2 * np.pi / k)))
    )
    hydrogen_ratio = float(computed / exact)
    assert abs(hydrogen_ratio - 1) < 2e-7, hydrogen_ratio
    return dict(
        hydrogen_molecular_pipeline_ratio_to_exact=hydrogen_ratio,
        coupled_tail_amplitudes_radius_error=coupled_amp_error,
        coupled_tail_scattering_radius_error=coupled_s_error,
        coulomb_cases=errors,
        diagonal_vs_matrix_scattering=difference,
        free_tail_scattering_max_abs=propagation_error,
        total_seconds=perf_counter() - start,
    )


def h2plus(lmax, step, inner, outer, energies):
    start = perf_counter()
    initial = RealSphericalChannels([(l, 0) for l in range(0, lmax + 1, 2)])
    points = np.unique(np.r_[np.arange(0, inner, step), 1.0, inner])
    charges, positions = [1, 1], [[0, 0, 1], [0, 0, -1]]
    nuclear = NuclearPotential(initial, charges, positions)
    ops = assemble_radial(points, initial.angular_momenta, nuclear, quadrature=14)
    bound = solve_bound_state(ops)
    rows = [dict(energy_hartree=e, dipole_strength=0.0, scattering_unitarity=0.0) for e in energies]
    stages = []
    for m, multiplicity in [(0, 1), (1, 2)]:
        tick = perf_counter()
        final = RealSphericalChannels([(l, m) for l in range(1, lmax + 1, 2)])
        potential = NuclearPotential(final, charges, positions)
        ops = assemble_radial(
            points,
            final.angular_momenta,
            potential,
            source=bound_dipole_source(initial, bound, final),
            quadrature=14,
        )
        solver = SpectralRMatrixBackend(ops.hamiltonian, ops.overlap, ops.boundary, ops.sources)
        preparation = perf_counter() - tick
        for row in rows:
            energy = row["energy_hartree"]
            waves = coulomb_boundary(energy, outer, final.angular_momenta, 2.0)
            waves = propagate_boundary(
                energy, inner, outer, final.angular_momenta, potential, waves
            )
            result = solver.evaluate(energy, waves)
            row["dipole_strength"] += multiplicity * float(np.sum(abs(result.amplitudes) ** 2))
            row["scattering_unitarity"] = max(
                row["scattering_unitarity"],
                float(
                    np.max(
                        abs(
                            result.scattering.conj().T @ result.scattering
                            - np.eye(len(final.labels))
                        )
                    )
                ),
            )
        stages.append(
            dict(
                m=m,
                symmetry_multiplicity=multiplicity,
                dimension=len(ops.hamiltonian),
                preparation_seconds=preparation,
                total_seconds=perf_counter() - tick,
            )
        )
    alpha, bohr2_mb = 7.2973525693e-3, 28.0028520539
    for row in rows:
        row["sigma_megabarn"] = float(
            4
            * np.pi**2
            * alpha
            / 3
            * (row["energy_hartree"] - bound.energy)
            * row["dipole_strength"]
            * bohr2_mb
        )
        assert row["scattering_unitarity"] < 2e-7, row
    return dict(
        lmax=lmax,
        radial_step=step,
        inner_radius=inner,
        outer_radius=outer,
        bound_energy_hartree=bound.energy,
        energies=rows,
        blocks=stages,
        total_seconds=perf_counter() - start,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--h2plus", action="store_true")
    parser.add_argument("--lmax", type=int, action="append")
    parser.add_argument("--radial-step", type=float, default=0.3)
    parser.add_argument("--inner-radius", type=float, default=20.0)
    parser.add_argument("--outer-radius", type=float, default=80.0)
    parser.add_argument("--reference-spectrum", type=Path)
    args = parser.parse_args()
    host = socket.getfqdn().lower()
    if "oracle" not in host and "mac.homenet" not in host and "mac-studio" not in host:
        raise RuntimeError("Run only on Oracle or MAC-STUDIO")
    report = dict(host=host, operators=check_operators(), matching=check_coulomb())
    if args.h2plus:
        energies = [0.2, 0.5, 1.0]
        report["h2plus"] = [
            h2plus(lmax, args.radial_step, args.inner_radius, args.outer_radius, energies)
            for lmax in (args.lmax or [8, 10])
        ]
        report["molecular_reference_equivalence"] = (
            "not established; basis and normalization controls required"
        )
        if args.reference_spectrum:
            data = np.loadtxt(args.reference_spectrum)
            report["reference_spectrum"] = str(args.reference_spectrum)
            for model in report["h2plus"]:
                for row in model["energies"]:
                    index = np.argmin(abs(data[:, 0] - row["energy_hartree"]))
                    assert abs(data[index, 0] - row["energy_hartree"]) < 1e-8
                    row["reference_raw_sigma_megabarn"] = float(data[index, 1])
                    # Official sigma1c_2.f90 sets zocc=2 unless IOCC is supplied;
                    # the distributed H2+ sigma job retains that default.
                    row["reference_orbital_occupation"] = 2.0
                    row["reference_sigma_per_electron_megabarn"] = float(data[index, 1]) / 2
                    row["relative_deviation_per_electron"] = (
                        row["sigma_megabarn"] / row["reference_sigma_per_electron_megabarn"] - 1
                    )
    report["status"] = "passed"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
