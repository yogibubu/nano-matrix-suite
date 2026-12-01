#!/usr/bin/env python3
"""Reproducible ORACLE PIC force-field corpus, scan and Morse calibration tools."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import tomllib

import numpy as np


SCF_ENERGY_RE = re.compile(r"SCF Done:\s+E\([^)]*\)\s*=\s*([-+]?\d+\.\d+(?:[DEde][-+]?\d+)?)")
MM_ENERGY_RE = re.compile(r"^\s*Energy=\s*([-+]?\d+\.\d+(?:[DEde][-+]?\d+)?)", re.MULTILINE)
FREQUENCY_RE = re.compile(r"Frequencies --\s+([^\n]+)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    corpus = sub.add_parser("corpus", help="Run deterministic PIC functional coverage")
    corpus.add_argument("manifest", type=Path)
    corpus.add_argument("--output", type=Path, required=True)
    generate = sub.add_parser("generate-remote", help="Write Gaussian scan and glycine inputs")
    generate.add_argument("manifest", type=Path)
    generate.add_argument("--output-dir", type=Path, required=True)
    collect = sub.add_parser("collect-scans", help="Collect Link1 Gaussian scan logs as CSV")
    collect.add_argument("manifest", type=Path)
    collect.add_argument("--log-dir", type=Path, required=True)
    collect.add_argument("--output-dir", type=Path, required=True)
    calibrate = sub.add_parser("calibrate", help="Fit Morse functions and the synthon scale")
    calibrate.add_argument("manifest", type=Path)
    calibrate.add_argument("--scan-dir", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    audit = sub.add_parser("audit-g16", help="Audit a Gaussian supported-subset round trip")
    audit.add_argument("input", type=Path)
    audit.add_argument("audit", type=Path)
    audit.add_argument("log", type=Path)
    audit.add_argument("--output", type=Path, required=True)
    hessian = sub.add_parser("audit-hessian", help="Compare fresh and frozen Gaussian Hessians")
    hessian.add_argument("log", type=Path)
    hessian.add_argument("fchk", type=Path)
    hessian.add_argument("--output", type=Path, required=True)
    spectrum = sub.add_parser(
        "spectral-error",
        help="Compare QM, complete PIC and Gaussian-subset Hessian eigenvalues",
    )
    spectrum.add_argument("xyzin", type=Path)
    spectrum.add_argument("qm_log", type=Path)
    spectrum.add_argument("g16_log", type=Path)
    spectrum.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "corpus":
        payload = run_corpus(args.manifest)
        _write_json(args.output, payload)
        print(args.output.resolve())
        return 0 if payload["status"] == "PASS" else 2
    if args.command == "generate-remote":
        paths = generate_remote_inputs(args.manifest, args.output_dir)
        for path in paths:
            print(path.resolve())
        return 0
    if args.command == "collect-scans":
        paths = collect_scan_logs(args.manifest, args.log_dir, args.output_dir)
        for path in paths:
            print(path.resolve())
        return 0
    if args.command == "calibrate":
        payload = calibrate_morse_scans(args.manifest, args.scan_dir)
        _write_json(args.output, payload)
        print(args.output.resolve())
        return 0 if payload["status"] == "PASS" else 2
    if args.command == "audit-g16":
        payload = audit_gaussian_round_trip(args.input, args.audit, args.log)
        _write_json(args.output, payload)
        print(args.output.resolve())
        return 0 if payload["status"] == "PASS" else 2
    if args.command == "audit-hessian":
        payload = audit_gaussian_hessian(args.log, args.fchk)
        _write_json(args.output, payload)
        print(args.output.resolve())
        return 0 if payload["status"] == "PASS" else 2
    if args.command == "spectral-error":
        payload = hessian_spectral_error(args.xyzin, args.qm_log, args.g16_log)
        _write_json(args.output, payload)
        print(args.output.resolve())
        return 0 if payload["status"] == "PASS" else 2
    raise AssertionError(args.command)


def run_corpus(manifest_path: Path | str) -> dict:
    from matrix_chem import (
        PrimitiveFunctionalPolicy,
        derive_primitive_mm_force_field,
        evaluate_primitive_functional_parameter,
        primitive_b_matrix,
        read_enriched_xyz,
        read_primitive_contract,
    )
    from matrix_gaussian import promote_gaussian_fchk_to_xyzin
    from matrix_oracle import analyze_structure
    from matrix_oracle.force_field import derive_pic_force_field_from_xyzin

    manifest_path = Path(manifest_path).resolve()
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    records = []
    with tempfile.TemporaryDirectory(prefix="oracle-ff-corpus-") as scratch_text:
        scratch = Path(scratch_text)
        for case in manifest["case"]:
            source = (manifest_path.parent / case["path"]).resolve()
            xyzin = scratch / f"{case['id']}.xyzin"
            analysis = analyze_structure(source, xyzin)
            geometry = read_enriched_xyz(xyzin)
            contract = read_primitive_contract(xyzin)
            b_matrix = primitive_b_matrix(contract.primitives, geometry.coordinates_angstrom)
            constants = np.asarray(
                [_reference_curvature(item.kind) for item in contract.primitives]
            )
            cartesian_hessian = b_matrix.T @ (constants[:, None] * b_matrix)
            policies = {}
            for stretch_form in ("harmonic", "morse", "inverse_distance"):
                field = derive_primitive_mm_force_field(
                    contract.primitives,
                    geometry.coordinates_angstrom,
                    cartesian_hessian,
                    tuple(_atomic_numbers(geometry.atoms)),
                    hessian_unit="hartree/angstrom^2",
                    functional_policy=PrimitiveFunctionalPolicy(
                        stretch_form=stretch_form,
                        angle_form="cosine",
                    ),
                )
                maximum_gradient_error = 0.0
                maximum_curvature_error = 0.0
                asymptotes = []
                for function in field.functional_parameters:
                    _energy, gradient, curvature = evaluate_primitive_functional_parameter(
                        function,
                        function.reference_value,
                    )
                    maximum_gradient_error = max(
                        maximum_gradient_error,
                        abs(gradient - function.gradient_at_qm),
                    )
                    maximum_curvature_error = max(
                        maximum_curvature_error,
                        abs(curvature - function.curvature_at_qm),
                    )
                    if function.form in {"morse", "inverse_distance"}:
                        far_energy, far_gradient, _far_curvature = (
                            evaluate_primitive_functional_parameter(function, 1.0e8)
                        )
                        asymptotes.append(
                            {
                                "type": function.primitive_type_id,
                                "energy": far_energy,
                                "gradient": far_gradient,
                            }
                        )
                policies[stretch_form] = {
                    "equilibrium_status": field.equilibrium_fit_status,
                    "maximum_gradient_error": maximum_gradient_error,
                    "maximum_curvature_error": maximum_curvature_error,
                    "asymptotes": asymptotes,
                }
            real_hessian = None
            if case.get("fchk"):
                fchk = (manifest_path.parent / case["fchk"]).resolve()
                promote_gaussian_fchk_to_xyzin(
                    fchk,
                    xyzin,
                    write_normal_modes=False,
                    write_qff=False,
                    write_electronic=False,
                    write_orbitals=False,
                )
                try:
                    fitted = derive_pic_force_field_from_xyzin(
                        xyzin,
                        stretch_form="morse",
                        angle_form="cosine",
                        write_section=False,
                    )
                    real_hessian = {
                        "status": fitted.equilibrium_fit_status,
                        "charge_source": fitted.charge_source,
                        "primitive_types": len(fitted.primitive_types),
                        "type_splits": fitted.equilibrium_type_split_count,
                        "cartesian_reconstruction_rms": fitted.cartesian_reconstruction_rms,
                        "sparse_cartesian_reconstruction_rms": fitted.sparse_cartesian_reconstruction_rms,
                        "coupling_alerts": len(fitted.coupling_alerts),
                    }
                except ValueError as exc:
                    real_hessian = {"status": "FAIL", "error": str(exc)}
            kind_counts = {}
            for primitive in contract.primitives:
                kind_counts[primitive.kind] = kind_counts.get(primitive.kind, 0) + 1
            records.append(
                {
                    "id": case["id"],
                    "source": str(case["path"]),
                    "analysis_status": analysis.status,
                    "atoms": len(geometry.atoms),
                    "primitive_kinds": kind_counts,
                    "focus": case["focus"],
                    "functional_policies": policies,
                    "real_hessian": real_hessian,
                }
            )
    passed = all(
        record["analysis_status"] in {"PASS", "WARN"}
        and all(
            policy["equilibrium_status"] == "PASS"
            and policy["maximum_gradient_error"] < 1.0e-8
            and policy["maximum_curvature_error"] < 1.0e-8
            and all(abs(item["gradient"]) < 1.0e-8 for item in policy["asymptotes"])
            for policy in record["functional_policies"].values()
        )
        and (record["real_hessian"] is None or record["real_hessian"]["status"] == "PASS")
        for record in records
    )
    return {
        "schema": "matrix.oracle.pic_force_field_corpus_results.v1",
        "status": "PASS" if passed else "FAIL",
        "cases": records,
    }


def generate_remote_inputs(manifest_path: Path | str, output_dir: Path | str) -> list[Path]:
    manifest_path = Path(manifest_path).resolve()
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for scan in manifest["scan"]:
        sections = []
        for index, distance in enumerate(scan["distances_angstrom"]):
            sections.extend(
                _gaussian_scan_section(
                    scan["id"],
                    scan["atoms"],
                    float(distance),
                    manifest["method"],
                    manifest["basis"],
                    first=index == 0,
                )
            )
        path = output / f"{scan['id']}_scan.gjf"
        path.write_text("\n".join(sections) + "\n", encoding="utf-8")
        paths.append(path)
    glycine = manifest_path.parent / "inputs" / "glycine_ii.xyz"
    lines = glycine.read_text(encoding="utf-8").splitlines()
    coordinates = lines[2:]
    path = output / "glycine_ii_freq.gjf"
    path.write_text(
        "\n".join(
            (
                "%nprocshared=8",
                "%mem=8GB",
                "%chk=glycine_ii_freq.chk",
                "#p B3LYP/6-31+G(d) EmpiricalDispersion=GD3BJ Freq Pop=Hirshfeld SCF=(Tight,XQC)",
                "",
                "ORACLE glycine II Hessian round trip",
                "",
                "0 1",
                *coordinates,
                "",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    paths.append(path)
    return paths


def collect_scan_logs(
    manifest_path: Path | str,
    log_dir: Path | str,
    output_dir: Path | str,
) -> list[Path]:
    manifest_path = Path(manifest_path).resolve()
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    log_dir = Path(log_dir).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for scan in manifest["scan"]:
        log_path = log_dir / f"{scan['id']}_scan.log"
        energies = [
            float(value.replace("D", "E").replace("d", "e"))
            for value in SCF_ENERGY_RE.findall(
                log_path.read_text(encoding="utf-8", errors="replace")
            )
        ]
        distances = [float(value) for value in scan["distances_angstrom"]]
        if len(energies) != len(distances):
            raise ValueError(
                f"{log_path} contains {len(energies)} SCF energies for {len(distances)} scan points"
            )
        target = output / f"{scan['id']}.csv"
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(("distance_angstrom", "energy_hartree"))
            writer.writerows(zip(distances, energies, strict=True))
        paths.append(target)
    return paths


def calibrate_morse_scans(manifest_path: Path | str, scan_dir: Path | str) -> dict:
    from matrix_chem import build_topology_objects
    from matrix_chem.topology.elements import atomic_number

    manifest_path = Path(manifest_path).resolve()
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    scan_dir = Path(scan_dir).resolve()
    fits = []
    for scan in manifest["scan"]:
        rows = list(csv.DictReader((scan_dir / f"{scan['id']}.csv").open(encoding="utf-8")))
        distances = np.asarray([float(row["distance_angstrom"]) for row in rows])
        energies = np.asarray([float(row["energy_hartree"]) for row in rows])
        fit = fit_morse_scan(distances, energies)
        numbers = tuple(atomic_number(symbol) for symbol in scan["atoms"])
        coords = np.asarray([[0.0, 0.0, 0.0], [fit["r0_angstrom"], 0.0, 0.0]])
        _continuous, _discrete, _rings, synthons, _aromaticity = build_topology_objects(
            coords, numbers
        )
        radius_sum = float(synthons.covalent_radius_eff(0) + synthons.covalent_radius_eff(1))
        bond_order = max(float(synthons.bond_order(0, 1)), 0.1)
        scale = fit["alpha_inverse_angstrom"] * radius_sum / math.sqrt(bond_order)
        fits.append(
            {
                "id": scan["id"],
                "atoms": scan["atoms"],
                **fit,
                "synthon_radius_sum_angstrom": radius_sum,
                "continuous_bond_order": bond_order,
                "morse_alpha_scale": scale,
            }
        )
    scales = np.asarray([item["morse_alpha_scale"] for item in fits])
    passed = all(item["rmse_microhartree"] < 500.0 for item in fits)
    return {
        "schema": "matrix.oracle.morse_calibration_results.v1",
        "status": "PASS" if passed else "REVIEW",
        "method": manifest["method"],
        "basis": manifest["basis"],
        "fits": fits,
        "global_scale_mean": float(np.mean(scales)),
        "global_scale_sample_stddev": float(np.std(scales, ddof=1)) if len(scales) > 1 else 0.0,
        "recommended_provisional_scale": float(np.median(scales)),
    }


def audit_gaussian_round_trip(
    input_path: Path | str,
    audit_path: Path | str,
    log_path: Path | str,
) -> dict:
    input_label = str(Path(input_path))
    audit_label = str(Path(audit_path))
    log_label = str(Path(log_path))
    input_path = Path(input_path).resolve()
    audit_path = Path(audit_path).resolve()
    log_path = Path(log_path).resolve()
    input_text = input_path.read_text(encoding="utf-8")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    frequencies = [
        float(value.replace("D", "E").replace("d", "e"))
        for row in FREQUENCY_RE.findall(log_text)
        for value in row.split()
    ]
    energies = [
        float(value.replace("D", "E").replace("d", "e")) for value in MM_ENERGY_RE.findall(log_text)
    ]
    natoms = len(audit.get("gaussian_atom_types", ()))
    expected_modes = max(0, 3 * natoms - 6)
    checks = {
        "supported_subset_contract": (
            audit.get("mode") == "supported-subset"
            and audit.get("exact_full_field") is False
            and bool(audit.get("omitted_terms"))
        ),
        "explicit_connectivity": "geom=connectivity" in input_text.lower().replace(" ", ""),
        "parameter_deck_read": "Read MM parameter file:" in log_text,
        "normal_termination": "Normal termination of Gaussian 16" in log_text,
        "no_error_termination": "Error termination" not in log_text,
        "complete_frequency_count": len(frequencies) == expected_modes,
    }
    return {
        "schema": "matrix.oracle.gaussian_round_trip_results.v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "input": input_label,
        "audit": audit_label,
        "log": log_label,
        "input_sha256": _sha256(input_path),
        "audit_sha256": _sha256(audit_path),
        "log_sha256": _sha256(log_path),
        "checks": checks,
        "atoms": natoms,
        "frequency_count": len(frequencies),
        "imaginary_frequency_count": sum(value < 0.0 for value in frequencies),
        "minimum_frequency_cm_inverse": min(frequencies) if frequencies else None,
        "maximum_frequency_cm_inverse": max(frequencies) if frequencies else None,
        "mm_energy_kcal_mol": energies[-1] if energies else None,
        "included_functional_parameter_count": len(
            audit.get("included_functional_parameter_ids", ())
        ),
        "included_coupling_count": len(audit.get("included_couplings", ())),
        "omitted_term_count": len(audit.get("omitted_terms", ())),
    }


def audit_gaussian_hessian(log_path: Path | str, fchk_path: Path | str) -> dict:
    from matrix_gaussian import (
        hessian_input_from_gaussian_fchk,
        hessian_input_from_gaussian_log,
    )

    log_label = str(Path(log_path))
    fchk_label = str(Path(fchk_path))
    log_path = Path(log_path).resolve()
    fchk_path = Path(fchk_path).resolve()
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    fresh = hessian_input_from_gaussian_log(log_path)
    frozen = hessian_input_from_gaussian_fchk(fchk_path)
    coordinate_difference = fresh.cartesian_coordinates_bohr - frozen.cartesian_coordinates_bohr
    hessian_difference = fresh.cartesian_hessian - frozen.cartesian_hessian
    checks = {
        "normal_termination": "Normal termination of Gaussian 16" in log_text,
        "same_atomic_numbers": np.array_equal(fresh.atomic_numbers, frozen.atomic_numbers),
        "coordinate_match": float(np.max(np.abs(coordinate_difference))) < 1.0e-8,
        "hessian_print_precision_match": float(np.sqrt(np.mean(hessian_difference**2)))
        < 1.0e-6,
    }
    return {
        "schema": "matrix.oracle.gaussian_hessian_audit.v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "log": log_label,
        "fchk": fchk_label,
        "log_sha256": _sha256(log_path),
        "fchk_sha256": _sha256(fchk_path),
        "checks": checks,
        "atoms": int(len(fresh.atomic_numbers)),
        "coordinate_max_abs_difference_bohr": float(np.max(np.abs(coordinate_difference))),
        "hessian_max_abs_difference_hartree_per_bohr2": float(
            np.max(np.abs(hessian_difference))
        ),
        "hessian_rms_difference_hartree_per_bohr2": float(
            np.sqrt(np.mean(hessian_difference**2))
        ),
    }


def hessian_spectral_error(
    xyzin_path: Path | str,
    qm_log_path: Path | str,
    g16_log_path: Path | str,
) -> dict:
    """Compare projected Cartesian Hessian spectra without a GF transformation."""
    from matrix_chem import (
        BOHR_TO_ANGSTROM,
        build_topology_objects,
        nonbonded_cartesian_hessian_components,
        preferred_atomic_charges_from_xyzin,
        primitive_b_matrix,
        primitive_force_field_bonded_cartesian_hessian,
        read_enriched_xyz,
        read_primitive_contract,
        topology_bonds_from_xyzin,
    )
    from matrix_gaussian import hessian_input_from_gaussian_log
    from matrix_oracle.force_field import derive_pic_force_field_from_xyzin
    from matrix_qm import read_cartesian_hessian_section

    xyzin_label = str(Path(xyzin_path))
    qm_label = str(Path(qm_log_path))
    g16_label = str(Path(g16_log_path))
    xyzin_path = Path(xyzin_path).resolve()
    qm_log_path = Path(qm_log_path).resolve()
    g16_log_path = Path(g16_log_path).resolve()
    geometry = read_enriched_xyz(xyzin_path)
    contract = read_primitive_contract(xyzin_path)
    section = read_cartesian_hessian_section(xyzin_path)
    numbers = tuple(int(value) for value in section.atomic_numbers)
    _continuous, _discrete, _rings, synthons, _aromaticity = build_topology_objects(
        geometry.coordinates_angstrom,
        numbers,
    )
    charges, charge_source = preferred_atomic_charges_from_xyzin(
        xyzin_path,
        len(numbers),
        hessian_charges=section.atomic_charges,
        hessian_charge_model=section.charge_model,
        preference="auto",
    )
    correction = nonbonded_cartesian_hessian_components(
        section.cartesian_coordinates_bohr,
        np.asarray(numbers, dtype=int),
        topology_bonds_from_xyzin(xyzin_path),
        charges=charges,
        charge_source=charge_source,
        electrostatic=True,
        uff_vdw=True,
        one_four_scale=0.5,
    )
    field = derive_pic_force_field_from_xyzin(
        xyzin_path,
        stretch_form="morse",
        angle_form="cosine",
        write_section=False,
    )
    bonded_hessian = primitive_force_field_bonded_cartesian_hessian(
        field,
        contract.primitives,
        geometry.coordinates_angstrom,
        step_angstrom=2.0e-5,
    )
    bonded_hessian_fine = primitive_force_field_bonded_cartesian_hessian(
        field,
        contract.primitives,
        geometry.coordinates_angstrom,
        step_angstrom=1.0e-5,
    )
    complete_pic = bonded_hessian_fine * BOHR_TO_ANGSTROM**2 + correction.total
    b_matrix = primitive_b_matrix(contract.primitives, geometry.coordinates_angstrom)
    dense_pic_ceiling = (
        b_matrix.T @ field.primitive_hessian @ b_matrix
    ) * BOHR_TO_ANGSTROM**2 + correction.total
    qm = hessian_input_from_gaussian_log(qm_log_path)
    g16 = hessian_input_from_gaussian_log(g16_log_path)
    basis = _vibrational_cartesian_basis(qm.cartesian_coordinates_bohr)
    reference = _projected_eigenvalues(qm.cartesian_hessian, basis)
    dense = _projected_eigenvalues(dense_pic_ceiling, basis)
    complete = _projected_eigenvalues(complete_pic, basis)
    reduced = _projected_eigenvalues(g16.cartesian_hessian, basis)
    coordinate_match = float(
        np.max(np.abs(qm.cartesian_coordinates_bohr - g16.cartesian_coordinates_bohr))
    )
    finite_difference_rms = float(
        np.sqrt(np.mean(((bonded_hessian - bonded_hessian_fine) * BOHR_TO_ANGSTROM**2) ** 2))
    )
    ablation = _force_field_ablation(
        xyzin_path,
        contract.primitives,
        geometry.coordinates_angstrom,
        qm.cartesian_hessian,
        correction.total,
        b_matrix,
        basis,
        reference,
    )
    checks = {
        "same_geometry": coordinate_match < 1.0e-8,
        "vibrational_rank": len(reference) == max(0, 3 * len(numbers) - 6),
        "finite_difference_converged": finite_difference_rms < 1.0e-6,
        "finite_spectra": bool(
            np.isfinite(reference).all()
            and np.isfinite(dense).all()
            and np.isfinite(complete).all()
            and np.isfinite(reduced).all()
        ),
    }
    return {
        "schema": "matrix.oracle.hessian_spectral_error.v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "comparison": "projected Cartesian Hessian eigenvalues; no GF transformation",
        "xyzin": xyzin_label,
        "qm_log": qm_label,
        "g16_log": g16_label,
        "qm_log_sha256": _sha256(qm_log_path),
        "g16_log_sha256": _sha256(g16_log_path),
        "checks": checks,
        "atoms": len(numbers),
        "projected_dimension": len(reference),
        "geometry_max_abs_difference_bohr": coordinate_match,
        "bonded_finite_difference_rms_hartree_per_bohr2": finite_difference_rms,
        "reference_negative_eigenvalue_count": int(np.sum(reference < 0.0)),
        "reference_qm_eigenvalues_hartree_per_bohr2": reference.tolist(),
        "dense_pic_projection_ceiling": _eigenvalue_error_metrics(reference, dense),
        "complete_pic_field": _eigenvalue_error_metrics(reference, complete),
        "gaussian_supported_subset": _eigenvalue_error_metrics(reference, reduced),
        "model_ablation": ablation,
    }


def _force_field_ablation(
    xyzin_path: Path,
    primitives,
    coordinates_angstrom: np.ndarray,
    qm_cartesian_hessian_bohr: np.ndarray,
    nonbonded_hessian_bohr: np.ndarray,
    b_matrix: np.ndarray,
    vibrational_basis: np.ndarray,
    reference_eigenvalues: np.ndarray,
) -> dict:
    from matrix_chem import (
        BOHR_TO_ANGSTROM,
        SynthonTypingThresholds,
        primitive_force_field_bonded_cartesian_hessian,
    )
    from matrix_oracle.force_field import derive_pic_force_field_from_xyzin

    base_thresholds = SynthonTypingThresholds()
    type_scales = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 16.0)
    coupling_thresholds = (0.0, 0.005, 0.01, 0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50)
    joint_models = []
    one_by_one = []
    class_ablation = []
    relation_subset_models = []
    for type_scale in type_scales:
        thresholds = SynthonTypingThresholds(
            zeff=base_thresholds.zeff * type_scale,
            coordination=base_thresholds.coordination * type_scale,
            charge=base_thresholds.charge * type_scale,
            bond_order=base_thresholds.bond_order * type_scale,
            hessian_relative=base_thresholds.hessian_relative * type_scale,
            hessian_absolute=base_thresholds.hessian_absolute * type_scale,
            equilibrium_distance=base_thresholds.equilibrium_distance * type_scale,
            equilibrium_angle=min(math.pi, base_thresholds.equilibrium_angle * type_scale),
            coupling_relative=0.0,
            coupling_absolute=0.0,
            eigenvalue_relative=base_thresholds.eigenvalue_relative,
            eigenvalue_absolute=base_thresholds.eigenvalue_absolute,
        )
        field = derive_pic_force_field_from_xyzin(
            xyzin_path,
            thresholds=thresholds,
            stretch_form="morse",
            angle_form="cosine",
            allow_inexact_equilibrium=True,
            write_section=False,
        )
        diagonal_field = replace(
            field,
            retained_couplings=(),
            sparse_typed_hessian=np.diag(field.typed_force_constants),
        )
        diagonal_bonded = primitive_force_field_bonded_cartesian_hessian(
            diagonal_field,
            primitives,
            coordinates_angstrom,
            step_angstrom=1.0e-5,
        )
        diagonal_cartesian = (
            diagonal_bonded * BOHR_TO_ANGSTROM**2 + nonbonded_hessian_bohr
        )
        coupling_contributions = {
            tuple(item.primitive_indices): (
                item.force_constant
                * (
                    np.outer(b_matrix[item.primitive_indices[0]], b_matrix[item.primitive_indices[1]])
                    + np.outer(
                        b_matrix[item.primitive_indices[1]], b_matrix[item.primitive_indices[0]]
                    )
                )
                * BOHR_TO_ANGSTROM**2
            )
            for item in field.retained_couplings
        }
        for threshold in coupling_thresholds:
            selected = tuple(
                item
                for item in field.retained_couplings
                if item.normalized_magnitude >= threshold
                and (threshold == 0.0 or abs(item.force_constant) >= 1.0e-4)
            )
            joint_models.append(
                _ablation_model_record(
                    f"typing-{type_scale:g}-coupling-{threshold:g}",
                    field,
                    selected,
                    diagonal_cartesian,
                    coupling_contributions,
                    vibrational_basis,
                    reference_eigenvalues,
                    type_scale=type_scale,
                    coupling_threshold=threshold,
                )
            )
        if type_scale in {0.25, 1.0}:
            ranked = tuple(
                sorted(
                    field.retained_couplings,
                    key=lambda item: (
                        item.normalized_magnitude,
                        abs(item.force_constant),
                        item.primitive_indices,
                    ),
                    reverse=True,
                )
            )
            for retained_count in range(len(ranked) + 1):
                selected = ranked[:retained_count]
                record = _ablation_model_record(
                    f"typing-{type_scale:g}-ranked-{retained_count:03d}",
                    field,
                    selected,
                    diagonal_cartesian,
                    coupling_contributions,
                    vibrational_basis,
                    reference_eigenvalues,
                    type_scale=type_scale,
                    coupling_threshold=None,
                )
                record["removed_coupling_count"] = len(ranked) - retained_count
                one_by_one.append(record)
            relations = tuple(sorted({item.relation for item in field.retained_couplings}))
            for mask in range(1 << len(relations)):
                selected_relations = {
                    relation for index, relation in enumerate(relations) if mask & (1 << index)
                }
                relation_label = (
                    "+".join(sorted(item.lower() for item in selected_relations))
                    if selected_relations
                    else "diagonal"
                )
                for threshold in coupling_thresholds:
                    selected = tuple(
                        item
                        for item in field.retained_couplings
                        if item.relation in selected_relations
                        and item.normalized_magnitude >= threshold
                        and (threshold == 0.0 or abs(item.force_constant) >= 1.0e-4)
                    )
                    relation_subset_models.append(
                        _ablation_model_record(
                            f"typing-{type_scale:g}-relations-{relation_label}-coupling-{threshold:g}",
                            field,
                            selected,
                            diagonal_cartesian,
                            coupling_contributions,
                            vibrational_basis,
                            reference_eigenvalues,
                            type_scale=type_scale,
                            coupling_threshold=threshold,
                        )
                    )
            for relation in relations:
                for mode, selected in (
                    (
                        "only",
                        tuple(item for item in field.retained_couplings if item.relation == relation),
                    ),
                    (
                        "without",
                        tuple(item for item in field.retained_couplings if item.relation != relation),
                    ),
                ):
                    class_ablation.append(
                        _ablation_model_record(
                            f"typing-{type_scale:g}-{mode}-{relation.lower()}",
                            field,
                            selected,
                            diagonal_cartesian,
                            coupling_contributions,
                            vibrational_basis,
                            reference_eigenvalues,
                            type_scale=type_scale,
                            coupling_threshold=None,
                        )
                    )
    selection = _select_ablation_models(
        joint_models + relation_subset_models + one_by_one + class_ablation
    )
    origin_blind = _origin_blind_coupling_selection(
        xyzin_path,
        primitives,
        b_matrix,
        qm_cartesian_hessian_bohr,
        nonbonded_hessian_bohr,
        vibrational_basis,
    )
    return {
        "comparison": "same projected Cartesian Hessian spectrum; no GF transformation",
        "parameter_count_contract": (
            "independent native bonded scalars plus one scalar per retained coupling; "
            "atomic classes are reported separately"
        ),
        "type_scales": list(type_scales),
        "coupling_relative_thresholds": list(coupling_thresholds),
        "joint_models": joint_models,
        "one_coupling_at_a_time": one_by_one,
        "coupling_class_ablation": class_ablation,
        "coupling_relation_subset_models": relation_subset_models,
        "selection": selection,
        "origin_blind_cartesian_selection": origin_blind,
    }


def _origin_blind_coupling_selection(
    xyzin_path: Path,
    primitives,
    b_matrix: np.ndarray,
    qm_cartesian_hessian_bohr: np.ndarray,
    nonbonded_hessian_bohr: np.ndarray,
    vibrational_basis: np.ndarray,
) -> dict:
    from matrix_chem import classify_primitive_coupling
    from matrix_oracle.coupling_selection import (
        SparsePICSelectionPolicy,
        select_sparse_pic_hessian,
    )
    from matrix_oracle.force_field import derive_pic_force_field_from_xyzin

    field = derive_pic_force_field_from_xyzin(
        xyzin_path,
        stretch_form="morse",
        angle_form="cosine",
        allow_inexact_equilibrium=True,
        write_section=False,
    )
    policy = SparsePICSelectionPolicy(
        ridge=1.0e-3,
        target_relative_l2_eigenvalue_error=1.0e-3,
        target_maximum_relative_eigenvalue_error=5.0e-2,
    )
    result = select_sparse_pic_hessian(
        field.primitive_hessian,
        b_matrix,
        qm_cartesian_hessian_bohr,
        nonbonded_hessian_bohr,
        vibrational_basis,
        policy=policy,
    )
    reference_pairs = {item.primitive_indices for item in result.couplings}
    sensitivity = []
    sensitivity_pair_sets = []
    for ridge, prefilter in (
        (3.0e-4, 0.0),
        (1.0e-3, 0.0),
        (3.0e-3, 0.0),
        (1.0e-2, 0.0),
        (1.0e-3, 1.0e-5),
        (1.0e-3, 1.0e-4),
        (1.0e-3, 5.0e-4),
        (1.0e-3, 1.0e-3),
    ):
        trial_policy = SparsePICSelectionPolicy(
            ridge=ridge,
            target_relative_l2_eigenvalue_error=(
                policy.target_relative_l2_eigenvalue_error
            ),
            target_maximum_relative_eigenvalue_error=(
                policy.target_maximum_relative_eigenvalue_error
            ),
            contribution_prefilter=prefilter,
        )
        trial = select_sparse_pic_hessian(
            field.primitive_hessian,
            b_matrix,
            qm_cartesian_hessian_bohr,
            nonbonded_hessian_bohr,
            vibrational_basis,
            policy=trial_policy,
        )
        trial_pairs = {item.primitive_indices for item in trial.couplings}
        union = reference_pairs | trial_pairs
        final_trial = trial.history[-1]
        sensitivity.append(
            {
                "ridge": ridge,
                "contribution_prefilter": prefilter,
                "status": trial.status,
                "retained_coupling_count": len(trial.couplings),
                "retained_coupling_fraction": trial.retained_coupling_fraction,
                "relative_l2_eigenvalue_error": (
                    final_trial.relative_l2_eigenvalue_error
                ),
                "maximum_relative_eigenvalue_error": (
                    final_trial.maximum_relative_eigenvalue_error
                ),
                "sign_mismatch_count": final_trial.sign_mismatch_count,
                "jaccard_against_reference": (
                    len(reference_pairs & trial_pairs) / len(union) if union else 1.0
                ),
            }
        )
        if trial.status == "PASS":
            sensitivity_pair_sets.append(trial_pairs)
    relation_counts = Counter()
    kind_pair_counts = Counter()
    coupling_records = []
    for coupling in result.couplings:
        left, right = coupling.primitive_indices
        relation = classify_primitive_coupling(primitives[left], primitives[right])
        relation_counts[relation] += 1
        kind_pair = "+".join(sorted((primitives[left].kind, primitives[right].kind)))
        kind_pair_counts[kind_pair] += 1
        coupling_records.append(
            {
                "primitive_indices": [left, right],
                "primitive_kinds": [primitives[left].kind, primitives[right].kind],
                "primitive_atoms_zero_based": [
                    list(primitives[left].atoms),
                    list(primitives[right].atoms),
                ],
                "relation": relation,
                "original_force_constant": coupling.original_force_constant,
                "fitted_force_constant": coupling.fitted_force_constant,
                "original_cartesian_contribution": coupling.original_cartesian_contribution,
                "selection_step": coupling.selection_step,
                "residual_correlation": coupling.residual_correlation,
            }
        )
    final = result.history[-1]
    return {
        "status": result.status,
        "selection_space": (
            "same-geometry translational/rotationally projected Cartesian Hessian; "
            "chemical labels are assigned only after selection"
        ),
        "algorithm": (
            "contribution-normalized orthogonal matching pursuit with a ridge refit "
            "of all active diagonal and off-diagonal PIC Hessian entries"
        ),
        "stopping_contract": {
            "relative_l2_eigenvalue_error_maximum": (
                policy.target_relative_l2_eigenvalue_error
            ),
            "maximum_relative_eigenvalue_error_maximum": (
                policy.target_maximum_relative_eigenvalue_error
            ),
            "sign_mismatch_count": 0,
            "ridge": policy.ridge,
        },
        "primitive_count": result.primitive_count,
        "total_independent_coupling_count": result.total_coupling_count,
        "retained_coupling_count": len(result.couplings),
        "retained_coupling_fraction": result.retained_coupling_fraction,
        "removed_coupling_count": result.total_coupling_count - len(result.couplings),
        "relative_l2_eigenvalue_error": final.relative_l2_eigenvalue_error,
        "relative_l2_eigenvalue_error_percent": (
            100.0 * final.relative_l2_eigenvalue_error
        ),
        "maximum_relative_eigenvalue_error": final.maximum_relative_eigenvalue_error,
        "maximum_relative_eigenvalue_error_percent": (
            100.0 * final.maximum_relative_eigenvalue_error
        ),
        "rms_relative_eigenvalue_error": final.rms_relative_eigenvalue_error,
        "rms_relative_eigenvalue_error_percent": (
            100.0 * final.rms_relative_eigenvalue_error
        ),
        "sign_mismatch_count": final.sign_mismatch_count,
        "minimum_model_eigenvalue": final.minimum_model_eigenvalue,
        "coefficient_contribution_change": final.coefficient_contribution_change,
        "relation_counts": dict(sorted(relation_counts.items())),
        "primitive_kind_pair_counts": dict(sorted(kind_pair_counts.items())),
        "sensitivity": sensitivity,
        "stable_core_coupling_count": (
            len(set.intersection(*sensitivity_pair_sets))
            if sensitivity_pair_sets
            else 0
        ),
        "couplings": coupling_records,
        "history": [
            {
                "retained_coupling_count": item.retained_coupling_count,
                "retained_coupling_fraction": item.retained_coupling_fraction,
                "relative_l2_eigenvalue_error": item.relative_l2_eigenvalue_error,
                "maximum_relative_eigenvalue_error": (
                    item.maximum_relative_eigenvalue_error
                ),
                "rms_relative_eigenvalue_error": item.rms_relative_eigenvalue_error,
                "sign_mismatch_count": item.sign_mismatch_count,
                "minimum_model_eigenvalue": item.minimum_model_eigenvalue,
                "coefficient_contribution_change": (
                    item.coefficient_contribution_change
                ),
            }
            for item in result.history
        ],
    }


def _ablation_model_record(
    identifier: str,
    field,
    selected_couplings,
    diagonal_cartesian: np.ndarray,
    coupling_contributions: dict,
    vibrational_basis: np.ndarray,
    reference_eigenvalues: np.ndarray,
    *,
    type_scale: float,
    coupling_threshold: float | None,
) -> dict:
    model_hessian = np.asarray(diagonal_cartesian, dtype=float).copy()
    relation_counts = {}
    for coupling in selected_couplings:
        model_hessian += coupling_contributions[tuple(coupling.primitive_indices)]
        relation_counts[coupling.relation] = relation_counts.get(coupling.relation, 0) + 1
    eigenvalues = _projected_eigenvalues(model_hessian, vibrational_basis)
    metrics = _eigenvalue_error_metrics(
        reference_eigenvalues,
        eigenvalues,
        include_eigenvalues=False,
    )
    analytic_scalars = _independent_bonded_scalar_count(field)
    return {
        "id": identifier,
        "type_threshold_scale": type_scale,
        "coupling_relative_threshold": coupling_threshold,
        "atomic_type_count": len(field.atomic_types),
        "primitive_type_count": len(field.primitive_types),
        "analytic_bonded_scalar_count": analytic_scalars,
        "retained_coupling_count": len(selected_couplings),
        "total_fitted_scalar_count": analytic_scalars + len(selected_couplings),
        "coupling_relation_counts": relation_counts,
        "equilibrium_fit_status": field.equilibrium_fit_status,
        "equilibrium_gradient_rms_hartree_per_angstrom": field.equilibrium_gradient_rms,
        "valid_equilibrium": field.equilibrium_fit_status == "PASS",
        **metrics,
    }


def _independent_bonded_scalar_count(field) -> int:
    # Each diagonal function has two locally fitted continuous scalars. Morse
    # alpha is supplied by one shared synthon/bond-order rule, counted once.
    count = 2 * (len(field.functional_parameters) + len(field.torsion_fourier_parameters))
    if any(item.form == "morse" for item in field.functional_parameters):
        count += 1
    return count


def _select_ablation_models(models: list[dict]) -> dict:
    valid = [item for item in models if item["valid_equilibrium"]]
    if not valid:
        return {"status": "NO_VALID_MODEL"}
    best_error = min(item["relative_l2_error"] for item in valid)
    minimum_error = min(
        valid,
        key=lambda item: (item["relative_l2_error"], item["total_fitted_scalar_count"]),
    )
    within_five_percent = [
        item for item in valid if item["relative_l2_error"] <= 1.05 * best_error
    ]
    recommended = min(
        within_five_percent,
        key=lambda item: (
            item["total_fitted_scalar_count"],
            item["atomic_type_count"],
            item["relative_l2_error"],
        ),
    )
    best_by_complexity = {}
    for item in valid:
        count = item["total_fitted_scalar_count"]
        current = best_by_complexity.get(count)
        if current is None or item["relative_l2_error"] < current["relative_l2_error"]:
            best_by_complexity[count] = item
    frontier = []
    running_error = math.inf
    for count in sorted(best_by_complexity):
        item = best_by_complexity[count]
        if item["relative_l2_error"] < running_error:
            frontier.append(item)
            running_error = item["relative_l2_error"]
    counts = np.asarray([item["total_fitted_scalar_count"] for item in frontier], dtype=float)
    errors = np.asarray([item["relative_l2_error"] for item in frontier], dtype=float)
    if len(frontier) == 1:
        balanced = frontier[0]
    else:
        normalized_count = (counts - counts.min()) / max(float(np.ptp(counts)), 1.0)
        log_errors = np.log(np.maximum(errors, np.finfo(float).tiny))
        normalized_error = (log_errors - log_errors.min()) / max(float(np.ptp(log_errors)), 1.0e-15)
        balanced = frontier[int(np.argmin(np.hypot(normalized_count, normalized_error)))]
    return {
        "status": "PASS",
        "criterion": (
            "recommend the smallest valid model within 5% of the minimum relative L2 "
            "eigenvalue error; also report the balanced log-error/complexity Pareto point"
        ),
        "minimum_error_model_id": minimum_error["id"],
        "minimum_relative_l2_error": minimum_error["relative_l2_error"],
        "recommended_model_id": recommended["id"],
        "recommended_relative_l2_error": recommended["relative_l2_error"],
        "recommended_total_fitted_scalar_count": recommended["total_fitted_scalar_count"],
        "recommended_atomic_type_count": recommended["atomic_type_count"],
        "recommended_primitive_type_count": recommended["primitive_type_count"],
        "recommended_retained_coupling_count": recommended["retained_coupling_count"],
        "balanced_pareto_model_id": balanced["id"],
        "pareto_model_ids": [item["id"] for item in frontier],
    }


def _vibrational_cartesian_basis(coordinates: np.ndarray) -> np.ndarray:
    xyz = np.asarray(coordinates, dtype=float)
    natoms = len(xyz)
    centered = xyz - np.mean(xyz, axis=0)
    vectors = []
    for axis in np.eye(3):
        translation = np.tile(axis, (natoms, 1))
        vectors.append(translation.reshape(-1))
    for axis in np.eye(3):
        vectors.append(np.cross(axis, centered).reshape(-1))
    external = np.column_stack(vectors)
    _u, singular_values, vh = np.linalg.svd(external.T, full_matrices=True)
    rank = int(np.sum(singular_values > 1.0e-10 * singular_values[0]))
    return vh[rank:, :].T


def _projected_eigenvalues(hessian: np.ndarray, basis: np.ndarray) -> np.ndarray:
    matrix = np.asarray(hessian, dtype=float)
    reduced = basis.T @ (0.5 * (matrix + matrix.T)) @ basis
    return np.linalg.eigvalsh(0.5 * (reduced + reduced.T))


def _eigenvalue_error_metrics(
    reference: np.ndarray,
    model: np.ndarray,
    *,
    include_eigenvalues: bool = True,
) -> dict:
    reference = np.asarray(reference, dtype=float)
    model = np.asarray(model, dtype=float)
    difference = model - reference
    scale = max(float(np.max(np.abs(reference))), np.finfo(float).eps)
    sign_threshold = 1.0e-8 * scale
    resolved = np.abs(reference) > sign_threshold
    sign_mismatches = int(np.sum(np.sign(model[resolved]) != np.sign(reference[resolved])))
    result = {
        "rmse_hartree_per_bohr2": float(np.sqrt(np.mean(difference**2))),
        "maximum_absolute_error_hartree_per_bohr2": float(np.max(np.abs(difference))),
        "mean_absolute_error_hartree_per_bohr2": float(np.mean(np.abs(difference))),
        "relative_l2_error": float(np.linalg.norm(difference) / np.linalg.norm(reference)),
        "relative_l2_error_percent": float(
            100.0 * np.linalg.norm(difference) / np.linalg.norm(reference)
        ),
        "negative_eigenvalue_count": int(np.sum(model < -sign_threshold)),
        "resolved_sign_mismatch_count": sign_mismatches,
    }
    if include_eigenvalues:
        result["eigenvalues_hartree_per_bohr2"] = model.tolist()
    return result


def fit_morse_scan(distances_angstrom, energies_hartree) -> dict:
    distances = np.asarray(distances_angstrom, dtype=float)
    energies = np.asarray(energies_hartree, dtype=float)
    if distances.ndim != 1 or energies.shape != distances.shape or len(distances) < 5:
        raise ValueError("a Morse scan requires at least five paired distance/energy points")
    if np.any(~np.isfinite(distances)) or np.any(~np.isfinite(energies)):
        raise ValueError("Morse scan values must be finite")
    minimum = float(distances[int(np.argmin(energies))])
    alpha_center, r0_center = 1.8, minimum
    alpha_width, r0_width = 1.7, 0.12
    best = None
    for _iteration in range(5):
        alphas = np.linspace(max(0.05, alpha_center - alpha_width), alpha_center + alpha_width, 121)
        r0_values = np.linspace(r0_center - r0_width, r0_center + r0_width, 121)
        for alpha in alphas:
            for r0 in r0_values:
                shape = (1.0 - np.exp(-alpha * (distances - r0))) ** 2
                design = np.column_stack((np.ones_like(shape), shape))
                offset, dissociation = np.linalg.lstsq(design, energies, rcond=None)[0]
                if dissociation <= 0.0:
                    continue
                residual = energies - design @ np.asarray([offset, dissociation])
                sse = float(residual @ residual)
                if best is None or sse < best[0]:
                    best = (sse, alpha, r0, float(offset), float(dissociation), residual)
        if best is None:
            raise ValueError("no physical Morse fit was found")
        _sse, alpha_center, r0_center, _offset, _dissociation, _residual = best
        alpha_width *= 0.18
        r0_width *= 0.18
    sse, alpha, r0, offset, dissociation, residual = best
    return {
        "alpha_inverse_angstrom": alpha,
        "r0_angstrom": r0,
        "dissociation_hartree": dissociation,
        "energy_offset_hartree": offset,
        "rmse_microhartree": float(np.sqrt(sse / len(distances)) * 1.0e6),
        "maximum_residual_microhartree": float(np.max(np.abs(residual)) * 1.0e6),
    }


def _gaussian_scan_section(
    identifier: str,
    atoms: list[str],
    distance: float,
    method: str,
    basis: str,
    *,
    first: bool,
) -> list[str]:
    prefix = [] if first else ["--Link1--"]
    return [
        *prefix,
        "%nprocshared=4",
        "%mem=2GB",
        f"#p {method}/{basis} SP SCF=(Tight,XQC)",
        "",
        f"ORACLE Morse calibration {identifier} r={distance:.8f} A",
        "",
        "0 1",
        f"{atoms[0]} 0.0 0.0 0.0",
        f"{atoms[1]} {distance:.10f} 0.0 0.0",
        "",
    ]


def _reference_curvature(kind: str) -> float:
    return {
        "bond": 1.0,
        "hbond_dist": 0.08,
        "pseudo_bond": 0.05,
        "angle": 0.30,
        "linear_bend": 0.20,
        "dihedral": 0.10,
        "out_of_plane": 0.15,
    }.get(kind, 0.10)


def _atomic_numbers(atoms) -> tuple[int, ...]:
    from matrix_chem.topology.elements import atomic_number

    return tuple(atomic_number(atom) for atom in atoms)


def _write_json(path: Path | str, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
