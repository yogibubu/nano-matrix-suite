"""Matched single-mode ESALC-I/C benchmarks for formic acid and its cyclic dimer."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM, MolecularGeometry, analyze_molecular_symmetry
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_link.internal_coordinates import nonlinear_internal_coordinate_step
from matrix_smith import (
    FrozenGIC, GICDefinition, GICPrimitive, build_gic_b_matrix,
    evaluate_gic_values,
)
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.coordinate_gauge import (
    assess_chart_consistency, quadratic_chart_connection, solve_common_gauge_vp2td,
)
from matrix_trinity.curvilinear_vpt2 import acquire_sonic_vpt2_from_cartesian_evaluator
from matrix_trinity.gvpt2_spectroscopy import (
    IR_TRANSITION_FACTOR, acquire_modal_property_derivatives_from_gradients,
)
from matrix_trinity.keymaker_esalci_gvpt2 import (
    _fundamental_polyad_spectrum_states,
    run_esalci_gvpt2_smith_metric_eckart_protocol,
)
from matrix_trinity.symmetry_stencil import SymmetryStencilEvaluator
from matrix_trinity.sparse_stencil import SparseModeContributionCache
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

ROOT = Path(__file__).resolve().parent
ROUTE = "#p B3LYP/6-31G(d) EmpiricalDispersion=GD3BJ Freq=NoRaman Int=UltraFine output=pickett"
MASSES_ONE = np.array((1.00782503223, 12.0, 15.99491461957,
                       15.99491461957, 1.00782503223))


def definition(xyz: np.ndarray) -> GICDefinition:
    """A complete, fixed R/A/D internal chart; the dimer bridge is O...O."""
    if len(xyz) == 5:
        order = (2, 3, 4, 1, 5)
        refs = {3: (2,), 4: (2, 3), 1: (2, 3, 4), 5: (4, 2, 3)}
    elif len(xyz) == 10:
        order = (2, 3, 4, 1, 5, 8, 7, 9, 6, 10)
        refs = {3: (2,), 4: (2, 3), 1: (2, 3, 4), 5: (4, 2, 3),
                8: (3, 2, 4), 7: (8, 3, 2), 9: (7, 8, 3),
                6: (7, 8, 3), 10: (9, 7, 8)}
    else:
        raise ValueError("Expected one or two formic-acid units")
    items = []
    for atom in order[1:]:
        for offset, function in enumerate(("R", "A", "D")):
            if len(refs[atom]) >= offset + 1:
                items.append((function, (atom,) + refs[atom][:offset + 1]))
    family = {"R": "STRETCH", "A": "BEND", "D": "TORSION"}
    primitives = tuple(
        GICPrimitive(f"P{i}", f"P{i}", family[fn], fn, atoms)
        for i, (fn, atoms) in enumerate(items)
    )
    gics = tuple(
        FrozenGIC(f"G{i}", p.name, p.family, "A", p.identifier,
                  p.gaussian_expression())
        for i, p in enumerate(primitives)
    )
    result = GICDefinition(
        backend="matrix-smith-native.v1", point_group="C1", symmetrize=False,
        target_rank=len(gics), rank=len(gics), candidate_count=len(gics),
        reference_coordinates_angstrom=tuple(map(tuple, xyz)),
        primitives=primitives, gics=gics,
    )
    b = np.asarray(build_gic_b_matrix(result, coordinates_angstrom=xyz).rows)
    if np.linalg.matrix_rank(b) != 3 * len(xyz) - 6:
        raise ValueError("Frozen internal chart is rank deficient")
    return result


def chart(defn: GICDefinition, xyz: np.ndarray, masses: np.ndarray):
    q0 = evaluate_gic_values(defn, coordinates_angstrom=xyz)
    b = np.asarray(build_gic_b_matrix(defn, coordinates_angstrom=xyz).rows)
    cache: dict[bytes, np.ndarray] = {}

    def geometry(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float).reshape(-1)
        key = np.ascontiguousarray(s).tobytes()
        if key not in cache:
            if np.max(np.abs(s)) == 0:
                cache[key] = xyz / BOHR_TO_ANGSTROM
            else:
                def evaluate(point):
                    return (evaluate_gic_values(defn, coordinates_angstrom=point),
                            np.asarray(build_gic_b_matrix(
                                defn, coordinates_angstrom=point).rows))
                solved = nonlinear_internal_coordinate_step(
                    xyz, q0 + s, evaluate, tolerance=1e-10,
                )
                if not solved.converged or np.max(abs(solved.residual)) > 1e-8:
                    raise ValueError("Internal-coordinate realization failed")
                aligned = align_eckart(solved.coordinates_angstrom, xyz, masses)
                cache[key] = (aligned + np.average(xyz, axis=0, weights=masses)) / BOHR_TO_ANGSTROM
        return cache[key]

    return geometry, BOHR_TO_ANGSTROM * b


class ElectronicPoints:
    GEOMETRY_CACHE_TOLERANCE_ANGSTROM = 1e-9

    def __init__(self, folder: Path, xyz_bohr: np.ndarray, atoms: tuple[str, ...],
                 *, allow_new: bool = True, fixed_frame: bool = False):
        self.folder = folder
        self.reference = xyz_bohr * BOHR_TO_ANGSTROM
        self.atoms = atoms
        self.allow_new = allow_new
        self.fixed_frame = bool(fixed_frame)
        # Tensor transport restores the caller's Cartesian axes, but Gaussian
        # may still reorient its atom-centred DFT grid between separate jobs.
        self.grid_orientation_fixed = False
        # Gaussian retains molecular symmetry.  Its output tensors are rotated
        # back to the caller's Cartesian frame in _calculate.
        self.route = ROUTE
        self.cache_route = (
            ROUTE + " | symmetry-following-output-transport-v2"
            if fixed_frame else ROUTE
        )
        self.gradient0 = None
        self.cache = folder / "point_cache"
        self.cache.mkdir(exist_ok=True)
        self.memory = {}
        self.cache_geometries = []
        for path in self.cache.glob("*.npz"):
            with np.load(path) as saved:
                cached_xyz = np.asarray(saved["xyz"], dtype=float)
                expected_key = hashlib.sha256(
                    self.cache_route.encode() + np.ascontiguousarray(cached_xyz).tobytes()
                ).hexdigest()
                if path.stem == expected_key:
                    self.cache_geometries.append((cached_xyz, path))
        self.new = 0
        self.reused = 0

    def point(self, xyz_angstrom: np.ndarray) -> dict:
        xyz = np.asarray(xyz_angstrom, dtype=float).reshape(self.reference.shape)
        if np.max(abs(xyz - self.reference)) < 1e-10:
            xyz = self.reference
        key = hashlib.sha256(self.cache_route.encode() + np.ascontiguousarray(xyz).tobytes()).hexdigest()
        if key in self.memory:
            return self.memory[key]
        path = self.cache / f"{key}.npz"
        if not path.exists():
            nearest = min(
                ((float(np.max(abs(cached_xyz - xyz))), cached_path)
                 for cached_xyz, cached_path in self.cache_geometries),
                default=None,
            )
            if nearest is not None and nearest[0] <= self.GEOMETRY_CACHE_TOLERANCE_ANGSTROM:
                path = nearest[1]
        if path.exists():
            with np.load(path) as saved:
                if np.max(abs(saved["xyz"] - xyz)) > self.GEOMETRY_CACHE_TOLERANCE_ANGSTROM:
                    raise ValueError("Cached-point geometry mismatch")
                record = {name: saved[name] for name in
                          ("energy", "gradient", "hessian", "dipole_jacobian")}
            record["energy"] = float(record["energy"])
            self.reused += 1
        else:
            if not self.allow_new:
                raise RuntimeError("cache-only benchmark is missing an electronic point")
            record = self._calculate(xyz, key)
            with path.with_suffix(".tmp").open("wb") as handle:
                np.savez_compressed(handle, xyz=xyz, **record)
            path.with_suffix(".tmp").replace(path)
            self.cache_geometries.append((xyz.copy(), path))
            self.new += 1
            print(f"{self.folder.name}: point {self.new} complete", flush=True)
        self.memory[key] = record
        return record

    def _calculate(self, xyz: np.ndarray, key: str) -> dict:
        work = self.folder / "work" / key
        work.mkdir(parents=True, exist_ok=True)
        lines = ["%chk=point.chk", "%nprocshared=4", "%mem=4GB", self.route,
                 "", "Single-mode ESALC stencil", "", "0 1"]
        lines.extend(f"{atom} {r[0]:.12f} {r[1]:.12f} {r[2]:.12f}"
                     for atom, r in zip(self.atoms, xyz, strict=True))
        (work / "point.gjf").write_text("\n".join(lines) + "\n\n")
        gdv, formchk = shutil.which("gdv"), shutil.which("formchk")
        if not gdv or not formchk:
            raise RuntimeError("GDV and formchk are required")
        subprocess.run((gdv, "point.gjf"), cwd=work, check=True, timeout=600,
                       stdout=subprocess.DEVNULL)
        log = (work / "point.log").read_text(errors="replace")
        if "Normal termination of Gaussian" not in log:
            raise RuntimeError(f"Electronic point failed: {work / 'point.log'}")
        subprocess.run((formchk, "point.chk", "point.fchk"), cwd=work,
                       check=True, timeout=60, stdout=subprocess.DEVNULL)
        data = read_gaussian_fchk(work / "point.fchk")
        expected = tuple({"H": 1, "C": 6, "N": 7, "O": 8}[a] for a in self.atoms)
        if tuple(data.atomic_numbers) != expected:
            raise ValueError("Electronic backend reordered atoms")
        observed = np.asarray(data.cartesian_coordinates_bohr).reshape(xyz.shape) * BOHR_TO_ANGSTROM
        source, target = xyz - xyz.mean(axis=0), observed - observed.mean(axis=0)
        u, _, vt = np.linalg.svd(source.T @ target)
        rotation = u @ np.diag((1, 1, np.linalg.det(u @ vt))) @ vt
        if np.max(abs(source @ rotation - target)) > 2e-7:
            raise ValueError("Electronic orientation could not be mapped")
        transform = np.kron(np.eye(len(self.atoms)), rotation.T)
        gradient = transform.T @ np.asarray(data.cartesian_gradient_hartree_per_bohr)
        hessian = transform.T @ lower_to_symmetric(data.cartesian_hessian_lower) @ transform
        dipole = np.asarray(data.dipole_derivatives_au_per_bohr).reshape(3 * len(xyz), 3).T
        return {"energy": float(data.total_energy_hartree),
                "gradient": gradient, "hessian": (hessian + hessian.T) / 2,
                "dipole_jacobian": rotation @ dipole @ transform}

    def evaluate(self, xyz_angstrom: np.ndarray):
        p = self.point(xyz_angstrom)
        gradient_offset = (np.zeros_like(p["gradient"]) if self.gradient0 is None
                           else self.gradient0)
        energy_offset = np.dot(
            gradient_offset,
            ((np.asarray(xyz_angstrom).reshape(self.reference.shape) - self.reference)
             / BOHR_TO_ANGSTROM).reshape(-1),
        )
        return SimpleNamespace(
            energy_hartree=p["energy"] - energy_offset,
            gradient_hartree_per_bohr=p["gradient"] - gradient_offset,
            hessian_hartree_per_bohr2=p["hessian"],
            dipole_derivatives_au_per_bohr=p["dipole_jacobian"],
        )


def compact(result, spectrum, dipole) -> dict:
    def real_record(value):
        if isinstance(value, dict):
            return {key: real_record(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [real_record(item) for item in value]
        if isinstance(value, np.generic):
            return real_record(value.item())
        if isinstance(value, complex):
            if abs(value.imag) > 1e-10:
                raise ValueError("formic-acid resonance record is not real")
            return float(value.real)
        return value

    n = len(result.frequencies_cm)
    harmonic_ir = 0.5 * IR_TRANSITION_FACTOR * np.asarray(result.frequencies_cm) * (
        np.sum(np.asarray(dipole.first) ** 2, axis=0))
    fundamental_ir = np.real_if_close(spectrum.ir_intensities_km_mol[1:n+1])
    if np.iscomplexobj(fundamental_ir):
        raise ValueError("formic-acid fundamental IR intensities are not real")
    return {"harmonic_cm": np.asarray(result.frequencies_cm).tolist(),
            "harmonic_ir_km_mol": harmonic_ir.tolist(),
            "fundamentals_cm": np.asarray(result.fundamentals_cm).tolist(),
            "fundamental_ir_km_mol": fundamental_ir.tolist(),
            "zero_point_cm": float(result.zero_point_cm),
            "resonances": real_record(result.resonances)}


def align_eckart(xyz: np.ndarray, reference: np.ndarray, masses: np.ndarray) -> np.ndarray:
    centered = xyz - np.average(xyz, axis=0, weights=masses)
    target = reference - np.average(reference, axis=0, weights=masses)
    u, _, vt = np.linalg.svd((centered * masses[:, None]).T @ target)
    return centered @ u @ np.diag((1.0, 1.0, np.linalg.det(u @ vt))) @ vt


def run(name: str, *, metric_only: bool = False, cache_only: bool = False,
        gauge_control: bool = False) -> dict:
    folder = ROOT / name
    data = read_gaussian_fchk(folder / "reference/reference.fchk")
    xyz_bohr = np.asarray(data.cartesian_coordinates_bohr)
    xyz_angstrom = xyz_bohr * BOHR_TO_ANGSTROM
    atoms = tuple({1: "H", 6: "C", 8: "O"}[int(z)] for z in data.atomic_numbers)
    masses = np.tile(MASSES_ONE, len(atoms) // 5)
    n = 3 * len(atoms) - 6
    frozen = definition(xyz_angstrom)
    geometry, b = chart(frozen, xyz_angstrom, masses)
    derivative = build_sparse_gic_b_matrix_derivative(frozen, coordinates_angstrom=xyz_angstrom)
    if derivative.numerical_fallback_primitives:
        raise ValueError("SMITH B-prime was not fully analytic")
    gate = {"method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02-compatible GDV",
            "cache_geometry_tolerance_angstrom": ElectronicPoints.GEOMETRY_CACHE_TOLERANCE_ANGSTROM,
            "stencil_step_dimensionless": 0.16,
            "stencil_policy": "reference plus/minus single modes only",
            "internal_coordinate_count": n,
            "smith_b_rank": int(np.linalg.matrix_rank(b)),
            "smith_b_smallest_singular_value": float(np.linalg.svd(b, compute_uv=False)[-1]),
            "smith_bprime_analytic": True}
    if metric_only:
        return gate
    backend = ElectronicPoints(folder, xyz_bohr, atoms, allow_new=not cache_only)
    reference = backend.point(xyz_angstrom)
    backend.gradient0 = np.asarray(reference["gradient"]).copy()
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=atoms, coordinates_angstrom=xyz_angstrom),
        distance_tolerance=1e-8, inertia_tolerance=1e-8, max_rotation_order=6,
    )
    electronic = SymmetryStencilEvaluator(
        backend.evaluate, xyz_angstrom, masses, symmetry.operations,
        tolerance_angstrom=1e-8, gradient_offset=backend.gradient0,
    )
    # A changed method, chart or acquisition implementation invalidates every
    # mode record. The solver consumes these records without another QM point.
    namespace_digest = hashlib.sha256()
    namespace_digest.update(ROUTE.encode())
    namespace_digest.update(np.ascontiguousarray(xyz_angstrom).tobytes())
    namespace_digest.update(np.ascontiguousarray(b).tobytes())
    trinity_source = Path(__file__).parents[2] / "packages/matrix-trinity/src/matrix_trinity"
    for source in (trinity_source / "curvilinear_vpt2.py",
                   trinity_source / "sparse_stencil.py"):
        namespace_digest.update(source.read_bytes())
    namespace = namespace_digest.hexdigest()
    cache_i = SparseModeContributionCache(folder / "mode_contributions/esalci",
                                          namespace=namespace)
    cache_c = SparseModeContributionCache(folder / "mode_contributions/esalcc",
                                          namespace=namespace)
    # TARS automatic Fermi criteria select resonant edges over the full basis.
    # Every fundamental and its connected polyad partners enters the spectrum.
    max_quanta = 3 if n == 9 else 2
    max_states = 3000 if n == 9 else 500
    fermi_basis_policy = "complete" if n == 9 else "tars_auto"
    result_i = run_esalci_gvpt2_smith_metric_eckart_protocol(
        smith_definition=frozen, atomic_numbers=np.asarray(data.atomic_numbers),
        masses_amu=masses, frozen_esalci_b=b, geometry_at_s=geometry,
        evaluator=electronic, step_dimensionless=0.16,
        mode_contribution_cache=cache_i,
        geometry_derivative_step_s=1e-4, max_quanta=max_quanta,
        max_states=max_states, resonance_policy="fermi_auto",
        fermi_basis_policy=fermi_basis_policy,
        polyad_selection_policy="fixed",
        spectrum_state_policy="fundamentals_polyads",
    )
    hessian = np.asarray(reference["hessian"])
    weights = np.repeat(masses, 3)
    eigenvalues, eigenvectors = np.linalg.eigh(hessian / np.sqrt(np.outer(weights, weights)))
    if np.any(eigenvalues[-n:] <= 0):
        raise ValueError("Reference has an imaginary vibrational mode")
    modes = eigenvectors[:, -n:] / np.sqrt(weights[:, None])
    def cart_geometry(s):
        return align_eckart(xyz_bohr + (modes @ np.asarray(s)).reshape(-1, 3),
                            xyz_bohr, masses) + np.average(xyz_bohr, axis=0, weights=masses)
    acquired_c = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=cart_geometry, masses_amu=masses,
        evaluator=electronic, coordinate_count=n,
        mode_contribution_cache=cache_c,
        step_dimensionless=0.16, geometry_derivative_step_s=1e-4,
        complete_quartic=False, fermi_only=True,
        single_mode_only=True, return_field=True,
    )
    result_c = solve_sonic_gvpt2(acquired_c.field, max_quanta=max_quanta,
                                  max_states=max_states, resonance_policy="fermi_auto",
                                  fermi_basis_policy=fermi_basis_policy)
    transform = np.asarray(acquired_c.acquisition["sonic_displacements_per_dimensionless_mode"])
    # Property acquisition expects derivatives in the coordinate s, before
    # multiplication by the fixed s-per-dimensionless-normal-mode matrix.
    def cart_property_gradient(s):
        p = electronic(cart_geometry(s) * BOHR_TO_ANGSTROM)
        h = 1e-4
        tangent = np.column_stack([
            ((cart_geometry(s + h * np.eye(n)[j])
              - cart_geometry(s - h * np.eye(n)[j])) / (2 * h)).reshape(-1)
            for j in range(n)
        ])
        return np.asarray(p.dipole_derivatives_au_per_bohr) @ tangent
    dipole_c = acquire_modal_property_derivatives_from_gradients(
        cart_property_gradient, transform, component_count=3,
        step_dimensionless=0.16, single_mode_only=True,
    )
    spectrum_result_c = _fundamental_polyad_spectrum_states(result_c)
    spectrum_c = sonic_gvpt2_spectrum(spectrum_result_c, dipole=dipole_c,
                                       field=acquired_c.field, transition_order="second")
    residual = float(np.max(abs(np.sort(result_i.gvpt2.frequencies_cm)
                                - np.sort(result_c.frequencies_cm))))
    if residual > 0.01:
        raise ValueError(f"Harmonic ESALC-I/C identity failed: {residual} cm-1")
    if gauge_control:
        connection = quadratic_chart_connection(
            native_geometry_at_s=geometry,
            reference_geometry_at_s=cart_geometry,
            native_displacement_per_q=np.asarray(
                result_i.acquired.acquisition["sonic_displacements_per_dimensionless_mode"]),
            reference_displacement_per_q=transform,
            masses_amu=masses, include_cubic=True,
        )
        common = solve_common_gauge_vp2td(
            result_i.acquired.field, result_i.dipole_derivatives, connection,
            max_quanta=max_quanta, max_states=max_states,
            resonance_policy="fermi_auto", fermi_basis_policy=fermi_basis_policy,
        )
        transported_field = common.field
        transported_dipole = common.dipole
        transported_result = common.gvpt2
        transported_spectrum = sonic_gvpt2_spectrum(
            _fundamental_polyad_spectrum_states(transported_result),
            dipole=transported_dipole, field=transported_field,
            transition_order="second",
        )
        blocks_c = {tuple(block["indices"]): block for block in result_c.blocks}
        blocks_i = {tuple(block["indices"]): block for block in result_i.gvpt2.blocks}
        blocks_t = {tuple(block["indices"]): block for block in transported_result.blocks}
        if blocks_t.keys() != blocks_c.keys() or blocks_i.keys() != blocks_c.keys():
            raise ValueError("common-gauge comparison changed the selected polyads")
        block_comparison = []
        for indices, cartesian in blocks_c.items():
            native = blocks_i[indices]
            transported = blocks_t[indices]
            cartesian_roots = np.asarray(cartesian["eigenvalues_cm"], dtype=float)
            native_roots = np.asarray(native["eigenvalues_cm"], dtype=float)
            transported_roots = np.asarray(transported["eigenvalues_cm"], dtype=float)
            block_comparison.append({
                "indices": list(indices),
                "native_roots_cm": native_roots.tolist(),
                "cartesian_roots_cm": cartesian_roots.tolist(),
                "transported_roots_cm": transported_roots.tolist(),
                "native_max_residual_cm": float(np.max(abs(native_roots-cartesian_roots))),
                "transported_max_residual_cm": float(np.max(abs(
                    transported_roots-cartesian_roots))),
            })
        ir_c = np.real_if_close(spectrum_c.ir_intensities_km_mol)
        ir_t = np.real_if_close(transported_spectrum.ir_intensities_km_mol)
        if np.iscomplexobj(ir_c) or np.iscomplexobj(ir_t):
            raise ValueError("common-gauge IR intensities have a nonzero imaginary part")
        if ir_t.shape != ir_c.shape or transported_spectrum.states != spectrum_c.states:
            raise ValueError("common-gauge comparison changed the spectrum state set")
        consistency = assess_chart_consistency(
            native_field=result_i.acquired.field, reference_field=acquired_c.field,
            native_fundamentals_cm=result_i.gvpt2.fundamentals_cm,
            reference_fundamentals_cm=result_c.fundamentals_cm,
            common_fundamentals_cm=transported_result.fundamentals_cm,
            reference_ir_km_mol=ir_c[1:n+1], common_ir_km_mol=ir_t[1:n+1],
            frequency_tolerance_cm=0.5, ir_tolerance_km_mol=0.5,
        )
        ir_diagnostic = None
        if name == "cyclic_dimer":
            # Swap field and property independently in the common harmonic
            # gauge to locate the source of the largest IR residual.
            mode = 11  # one-based mode 12
            common_field_reference_dipole = sonic_gvpt2_spectrum(
                _fundamental_polyad_spectrum_states(transported_result),
                dipole=dipole_c, field=transported_field,
                transition_order="second",
            )
            reference_field_common_dipole = sonic_gvpt2_spectrum(
                _fundamental_polyad_spectrum_states(result_c),
                dipole=transported_dipole, field=acquired_c.field,
                transition_order="second",
            )
            def real_ir(value):
                scalar = np.real_if_close(value)
                if np.iscomplexobj(scalar):
                    raise ValueError("mode-12 IR diagnostic has an imaginary component")
                return float(scalar)

            tensor_effects = {}
            for label, field_name in (
                ("F3", "cubic_sonic"), ("F4", "quartic_sonic"),
                ("Gprime", "metric_first_sonic"),
                ("Gdoubleprime", "metric_second_sonic"),
            ):
                trial_field = replace(acquired_c.field, **{
                    field_name: getattr(transported_field, field_name),
                })
                trial = sonic_gvpt2_spectrum(
                    _fundamental_polyad_spectrum_states(result_c),
                    dipole=dipole_c, field=trial_field,
                    transition_order="second",
                )
                tensor_effects[label] = real_ir(
                    trial.ir_intensities_km_mol[mode + 1]) - real_ir(ir_c[mode + 1])
            quartic_delta = (transported_field.quartic_sonic
                             - acquired_c.field.quartic_sonic)
            index = np.indices(quartic_delta.shape)
            repeated = np.zeros(quartic_delta.shape, dtype=bool)
            for first_axis in range(4):
                for second_axis in range(first_axis + 1, 4):
                    repeated |= index[first_axis] == index[second_axis]
            quartic_coverage_effects = {}
            for label, mask in (("single_mode_covered", repeated),
                                ("four_distinct_uncovered", ~repeated)):
                trial_field = replace(
                    acquired_c.field,
                    quartic_sonic=acquired_c.field.quartic_sonic
                    + np.where(mask, quartic_delta, 0.0),
                )
                trial = sonic_gvpt2_spectrum(
                    _fundamental_polyad_spectrum_states(result_c),
                    dipole=dipole_c, field=trial_field,
                    transition_order="second",
                )
                quartic_coverage_effects[label] = {
                    "ir_shift_km_mol": real_ir(
                        trial.ir_intensities_km_mol[mode + 1])
                    - real_ir(ir_c[mode + 1]),
                    "tensor_difference_norm": float(np.linalg.norm(
                        quartic_delta[mask])),
                }
            ir_diagnostic = {
                "mode_one_based": mode + 1,
                "native_ir_i_km_mol": real_ir(
                    result_i.spectrum.ir_intensities_km_mol[mode + 1]),
                "reference_ir_km_mol": real_ir(ir_c[mode + 1]),
                "transported_ir_km_mol": real_ir(ir_t[mode + 1]),
                "common_field_reference_dipole_ir_km_mol": real_ir(
                    common_field_reference_dipole.ir_intensities_km_mol[mode + 1]),
                "reference_field_common_dipole_ir_km_mol": real_ir(
                    reference_field_common_dipole.ir_intensities_km_mol[mode + 1]),
                "single_tensor_effects_km_mol": tensor_effects,
                "quartic_coverage_effects": quartic_coverage_effects,
                "reference_ir_order_terms_km_mol": np.real_if_close(
                    spectrum_c.ir_intensity_orders_km_mol[:, mode + 1]).tolist(),
                "transported_ir_order_terms_km_mol": np.real_if_close(
                    transported_spectrum.ir_intensity_orders_km_mol[:, mode + 1]).tolist(),
                "reference_transition_dipole_au": np.real_if_close(
                    spectrum_c.dipole_moments_au[mode + 1]).tolist(),
                "transported_transition_dipole_au": np.real_if_close(
                    transported_spectrum.dipole_moments_au[mode + 1]).tolist(),
            }
        return {
            "schema": "matrix.trinity.esalci-esalcc.gauge-control.v1",
            "method": gate["method"], "molecule": name,
            "step_dimensionless": gate["stencil_step_dimensionless"],
            "new_electronic_points": backend.new,
            "harmonic_max_residual_cm": residual,
            "fundamental_native_max_residual_cm": float(np.max(abs(
                result_i.gvpt2.fundamentals_cm-result_c.fundamentals_cm))),
            "fundamental_transported_max_residual_cm": float(np.max(abs(
                transported_result.fundamentals_cm-result_c.fundamentals_cm))),
            "fundamental_ir_transported_max_residual_km_mol": float(np.max(abs(
                ir_t[1:n+1]-ir_c[1:n+1]))),
            "consistency": consistency,
            "ir_mode_12_diagnostic": ir_diagnostic,
            "polyads": block_comparison,
        }
    gate.update({
        "keymaker_protocol_id": "trinity-esalci-gvpt2-ir-smith-metric-eckart.v5",
        "variational_max_quanta": max_quanta,
        "variational_state_count": len(result_i.gvpt2.states),
        "fermi_basis_policy": fermi_basis_policy,
        "harmonic_protocol_frequency_residual_cm": result_i.acquired.acquisition[
            "harmonic_esalci_esalcc_frequency_residual_cm"],
        "harmonic_protocol_ir_residual_km_mol": result_i.acquired.acquisition[
            "harmonic_esalci_esalcc_ir_residual_km_mol"],
        "reference_energy_hartree": float(reference["energy"]),
        "reference_gradient_max_hartree_per_bohr": float(np.max(abs(backend.gradient0))),
        "esalci": compact(result_i.gvpt2, result_i.spectrum, result_i.dipole_derivatives),
        "esalcc": compact(result_c, spectrum_c, dipole_c),
        "harmonic_identity_residual_cm": residual,
        "maximum_fundamental_difference_cm": float(np.max(abs(
            result_i.gvpt2.fundamentals_cm - result_c.fundamentals_cm))),
        "new_electronic_points": backend.new,
        "reused_electronic_points": backend.reused,
        "symmetry_reused_electronic_points": electronic.reused,
        "esalci_cached_mode_contributions": result_i.acquired.acquisition[
            "cached_mode_contributions"],
        "esalcc_cached_mode_contributions": acquired_c.acquisition[
            "cached_mode_contributions"],
    })
    (folder / "comparison.json").write_text(json.dumps(gate, indent=2) + "\n")
    return gate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("monomer", "cyclic_dimer"))
    parser.add_argument("--metric-only", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--gauge-control", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.name, metric_only=arguments.metric_only,
                         cache_only=arguments.cache_only,
                         gauge_control=arguments.gauge_control), indent=2))
