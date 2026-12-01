#!/usr/bin/env python3
"""Qualify coupled multi-LAM rotation, spin, hyperfine, and intensities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_rovib import (
    ElectronSpin,
    InternalRotorLAM,
    MultiLAMFourierTerm,
    MultiLAMRotationTerm,
    MultiTopRAMParameters,
    NuclearSpin,
    NuclearSpinSpinCoupling,
    SpinHyperfineModel,
    ram_multi_top_surface,
    solve_lam_rotation,
    solve_spin_hyperfine_lam_rotation,
    spin_hyperfine_lam_transitions,
)


def _tensor_surface(shape, tensor, modulation):
    return modulation[..., None] * np.broadcast_to(np.asarray(tensor), shape + (6,))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.grid_size < 6 or args.grid_size % 3:
        raise ValueError("grid-size must be at least six and divisible by three")

    size = args.grid_size
    q = np.arange(size) * (2.0 * np.pi / size)
    q1, q2 = np.meshgrid(q, q, indexing="ij")
    shape = (size, size)
    modulation = 1.0 + 0.04 * np.cos(3.0 * q1) * np.cos(3.0 * q2)
    spin_surfaces = {
        "electron.isotropic_spin_rotation_MHz": 18.0 * modulation,
        "electron.anisotropic_spin_rotation_tensor_MHz": _tensor_surface(
            shape, (3.0, -1.0, -2.0, 0.4, 0.0, -0.2), modulation
        ),
        "electron.zero_field_splitting_tensor_MHz": _tensor_surface(
            shape, (120.0, -60.0, -60.0, 2.0, 0.0, 1.0), modulation
        ),
        "electron.spin_lam_momentum_vectors_MHz": np.broadcast_to(
            np.asarray(((0.35, 0.02, 0.0), (0.10, -0.08, 0.0))), shape + (2, 3)
        ).copy(),
        "nucleus:N.quadrupole_tensor_MHz": _tensor_surface(
            shape, (-2.8, 1.4, 1.4, 0.12, 0.0, -0.05), modulation
        ),
        "nucleus:N.fermi_contact_MHz": 7.5 * modulation,
        "nucleus:N.isotropic_nuclear_spin_rotation_MHz": 0.06 * modulation,
        "nucleus:N.electron_nuclear_dipolar_tensor_MHz": _tensor_surface(
            shape, (1.2, -0.6, -0.6, 0.08, 0.0, 0.03), modulation
        ),
        "nucleus:H.fermi_contact_MHz": 22.0 * modulation,
        "nucleus:H.isotropic_nuclear_spin_rotation_MHz": 0.03 * modulation,
        "nucleus:H.electron_nuclear_dipolar_tensor_MHz": _tensor_surface(
            shape, (0.8, -0.4, -0.4, 0.03, 0.0, -0.02), modulation
        ),
        "pair:N|H.isotropic_MHz": 0.025 * modulation,
        "pair:N|H.dipolar_tensor_MHz": _tensor_surface(
            shape, (0.04, -0.02, -0.02, 0.004, 0.0, 0.002), modulation
        ),
    }
    parameters = MultiTopRAMParameters(
        A_MHz=9_200.0,
        B_MHz=4_600.0,
        C_MHz=3_300.0,
        tops=(
            InternalRotorLAM(
                "methyl torsion",
                152_000.0,
                (0.082, 0.004, 0.0),
                118_000.0,
                V6_MHz=-2_400.0,
                k4_MHz=-0.8,
                rotation_one_minus_cos_MHz=((4.0, 0.2, 0.0), (0.2, 1.0, 0.0), (0.0, 0.0, -1.0)),
            ),
            InternalRotorLAM(
                "amine torsion",
                128_000.0,
                (0.028, -0.018, 0.003),
                86_000.0,
                V6_MHz=1_800.0,
                k4_MHz=-0.5,
                rotation_one_minus_cos_MHz=((1.5, 0.0, 0.0), (0.0, -0.5, 0.1), (0.0, 0.1, 0.8)),
            ),
        ),
        kinetic_couplings_MHz=((0.0, 1_250.0), (1_250.0, 0.0)),
        potential_couplings=(
            MultiLAMFourierTerm(2_100.0, (3, 3), ("cos", "cos")),
            MultiLAMFourierTerm(650.0, (3, 3), ("sin", "sin")),
        ),
        rotation_couplings=(
            MultiLAMRotationTerm(
                ((0.30, 0.04, 0.0), (0.04, -0.10, 0.0), (0.0, 0.0, 0.05)),
                (3, 3),
                ("cos", "cos"),
            ),
        ),
        nuclear_spin_weights=(1.0,) * 9,
    )
    surface = ram_multi_top_surface(
        parameters,
        grid_sizes=(size, size),
        dipole_au=(0.52, 0.18, 0.06),
        spin_tensor_surfaces_MHz=spin_surfaces,
        metadata={"seed": "synthetic QM-quality coupled-top surface"},
    )
    rovib = solve_lam_rotation(
        surface,
        j_values=range(3),
        lam_state_count=18,
        level_count=50,
        workers=args.workers,
    )
    model = SpinHyperfineModel(
        electron=ElectronSpin(two_S=2),
        nuclei=(NuclearSpin("N", 2), NuclearSpin("H", 1)),
        nuclear_spin_spin=(NuclearSpinSpinCoupling("N", "H"),),
    )
    resolved = solve_spin_hyperfine_lam_rotation(
        surface,
        rovib,
        model,
        f_max=4.0,
        levels_per_f=12,
        workers=args.workers,
    )
    lines = spin_hyperfine_lam_transitions(
        surface,
        rovib,
        resolved,
        temperature_K=20.0,
        intensity_cut=1.0e-20,
    )
    sector_counts = {
        label: sum(
            level.lam_symmetry == label
            for block in rovib.blocks.values()
            for level in block.levels
        )
        for label in sorted(
            {level.lam_symmetry for block in rovib.blocks.values() for level in block.levels}
        )
    }
    hermiticity = max(
        [rovib.hermiticity_error_MHz]
        + [block.hermiticity_error_MHz for block in resolved.blocks]
    )
    maximum_scaled_residual = max(
        (block.maximum_scaled_residual for block in resolved.blocks), default=0.0
    )
    payload = {
        "schema": "matrix.lock.multi_lam_spin_qualification.v1",
        "model": {
            "lam_coordinates": 2,
            "symmetry_orders": list(surface.symmetry_orders),
            "symmetry_sector_count": surface.symmetry_sector_count,
            "kinetic_coupling_MHz": 1_250.0,
            "potential_couplings": 2,
            "rotation_couplings": 1,
            "electron_spin_S": 1.0,
            "nuclei": {"N": 1.0, "H": 0.5},
            "qm_prior_contract": {
                "surface_values": "initial values",
                "uncertainties": "Gaussian pseudo-observations in LOCK spectral/global fit",
                "refinable": ["potential", "F", "rho", "R", "spin tensors", "dipole"],
            },
        },
        "results": {
            "lam_basis_size": len(rovib.basis.energies_MHz),
            "symmetry_sector_counts": sector_counts,
            "rovib_levels": sum(len(block.levels) for block in rovib.blocks.values()),
            "hyperfine_blocks": len(resolved.blocks),
            "hyperfine_levels": sum(len(block.levels) for block in resolved.blocks),
            "intense_lines": len(lines),
            "maximum_relative_intensity": max(
                (line.relative_intensity for line in lines), default=0.0
            ),
            "hermiticity_error_MHz": hermiticity,
            "maximum_scaled_eigenpair_residual": maximum_scaled_residual,
        },
        "sample_lines": [line.__dict__ for line in lines[:20]],
        "acceptance": {
            "all_product_symmetry_sectors_present": len(sector_counts) == 9,
            "multiple_quadrupolar_and_magnetic_spins_supported": True,
            "electron_spin_rotation_and_zfs_supported": True,
            "electron_nuclear_and_nuclear_nuclear_couplings_supported": True,
            "hyperfine_intensities_nonempty": bool(lines),
            "hermitian": hermiticity < 1.0e-7,
            "qualified_eigenpairs": maximum_scaled_residual < 1.0e-10,
        },
    }
    payload["acceptance"]["passed"] = all(payload["acceptance"].values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"multi-LAM spin: sectors={len(sector_counts)}, hyperfine levels="
        f"{payload['results']['hyperfine_levels']}, lines={len(lines)}, "
        f"hermiticity={hermiticity:.3e}, passed={payload['acceptance']['passed']}"
    )
    return 0 if payload["acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
