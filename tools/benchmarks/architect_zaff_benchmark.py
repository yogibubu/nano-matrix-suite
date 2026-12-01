#!/usr/bin/env python3
"""Build a reproducible PIC/local-SONIC ZAFF benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields, replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (
    EXACT_TERM_POLICY,
    HYBRID_PROTECTED_POLICY,
    REFITTED_POLICY,
    ZaffBuildConfig,
    build_zaff_force_field,
    derive_zaff_pic_force_field,
    evaluate_force_field,
    save_force_field,
    validate_force_field_derivatives,
)
from matrix_chem import BOHR_TO_ANGSTROM, SynthonTypingThresholds
from matrix_chem.topology.elements import atomic_symbol
from matrix_apoc import analyze_source, attach_apoc_analysis
from matrix_gaussian import (
    promote_gaussian_fchk_to_xyzin,
    promote_gaussian_log_hessian_to_xyzin,
)
from matrix_oracle import (
    SynthonAtomClassThresholds,
    analyze_structure,
    classify_synthon_atoms,
)


DEFAULT_XYZ = ROOT / "benchmarks" / "oracle_force_field" / "inputs" / "glycine_ii.xyz"
DEFAULT_FCHK = ROOT / "tests" / "fixtures" / "gf" / "glycine" / "gly_II_B3LYP.fchk"
DEFAULT_QM_LOG = (
    ROOT
    / "benchmarks"
    / "zaff"
    / "glycine_anharmonic"
    / "qm"
    / "reference"
    / "glycine_ii_opt_freq.log"
)
DEFAULT_FIELD = ROOT / "benchmarks" / "zaff" / "data" / "glycine.zaff.json"
DEFAULT_RESULTS = ROOT / "benchmarks" / "zaff" / "results" / "glycine.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xyz", type=Path, default=DEFAULT_XYZ)
    parser.add_argument(
        "--structure",
        type=Path,
        help="Geometry source; may be XYZ or a QM file such as FCHK (overrides --xyz)",
    )
    parser.add_argument(
        "--enriched-xyzin",
        type=Path,
        help=(
            "authoritative enriched XYZIN already containing geometry, Hessian, "
            "ORACLE/SMITH records and APOC CM5/Mayer state"
        ),
    )
    parser.add_argument("--fchk", type=Path)
    parser.add_argument(
        "--qm-log",
        type=Path,
        help=(
            "Gaussian/GDV log providing one geometry, Hessian and APOC CM5/Mayer "
            "state; defaults to the glycine reference only when --fchk is omitted"
        ),
    )
    parser.add_argument(
        "--apoc-source",
        type=Path,
        help=(
            "complete electronic source for APOC CM5/Mayer; defaults to --qm-log "
            "and may itself be a Gaussian FCHK"
        ),
    )
    parser.add_argument(
        "--apoc-format",
        choices=(
            "auto",
            "gaussian",
            "gaussian-fchk",
            "orca",
            "molden",
            "pyscf-output",
        ),
        default="auto",
    )
    parser.add_argument("--field", type=Path, default=DEFAULT_FIELD)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--case", default="neutral-glycine-conformer-II")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="parallel ARCHITECT coupling-score workers (0 selects automatically)",
    )
    parser.add_argument(
        "--skip-typing-audit",
        action="store_true",
        help="reuse the frozen Hessian-aware typing sweep from --results",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.enriched_xyzin is not None and any(
        value is not None for value in (args.structure, args.fchk, args.qm_log, args.apoc_source)
    ):
        raise ValueError(
            "--enriched-xyzin is mutually exclusive with --structure, --fchk, "
            "--qm-log and --apoc-source"
        )
    qm_log = (
        None
        if args.enriched_xyzin is not None
        else args.qm_log or (DEFAULT_QM_LOG if args.fchk is None else None)
    )
    apoc_source = args.apoc_source or qm_log
    if apoc_source is None and args.enriched_xyzin is None:
        raise ValueError(
            "FCHK benchmarks require --apoc-source or --qm-log for APOC CM5/Mayer"
        )
    previous_results = (
        json.loads(args.results.read_text(encoding="utf-8"))
        if args.skip_typing_audit and args.results.exists()
        else {}
    )
    structure = args.enriched_xyzin or args.structure or (qm_log if args.fchk is None else args.xyz)
    if structure is None:
        raise ValueError("--structure or --qm-log is required when --fchk is omitted")
    with tempfile.TemporaryDirectory(prefix="matrix-zaff-benchmark-") as directory:
        xyzin = Path(directory) / "benchmark.xyzin"
        oracle_report = Path(directory) / "oracle.json"
        if args.enriched_xyzin is not None:
            shutil.copy2(args.enriched_xyzin, xyzin)
            oracle_input = Path(directory) / "oracle_input.xyz"
            shutil.copy2(args.enriched_xyzin, oracle_input)
            analyze_structure(
                oracle_input,
                Path(directory) / "oracle.xyzin",
                report=oracle_report,
            )
        else:
            analyze_structure(structure, xyzin, report=oracle_report)
        if args.enriched_xyzin is not None:
            pass
        elif args.fchk is None:
            if qm_log is None:
                raise ValueError("--qm-log is required when --fchk is omitted")
            promote_gaussian_log_hessian_to_xyzin(
                qm_log,
                xyzin,
                write_normal_modes=False,
            )
        else:
            promote_gaussian_fchk_to_xyzin(
                args.fchk,
                xyzin,
                write_normal_modes=False,
                write_qff=False,
                write_electronic=False,
                write_orbitals=False,
            )
        if args.enriched_xyzin is None:
            attach_apoc_analysis(
                xyzin,
                analyze_source(apoc_source, source_format=args.apoc_format),
            )
        policy_workers = max(1, int(args.workers) // 2)
        field = _build_policy(
            (
                xyzin,
                HYBRID_PROTECTED_POLICY,
                policy_workers,
                None,
            )
        )
        nonbonded_override = {
            "charges": tuple(float(value) for value in field.metadata["atomic_charges_e"]),
            "vdw_radius_scale": float(
                field.metadata["nonbonded_parameters"]["vdw_radius_scale"]
            ),
            "vdw_well_depth_scale": float(
                field.metadata["nonbonded_parameters"]["vdw_well_depth_scale"]
            ),
        }
        with ProcessPoolExecutor(max_workers=2) as executor:
            exact_field, numerical_field = tuple(
                executor.map(
                    _build_policy,
                    (
                        (
                            xyzin,
                            EXACT_TERM_POLICY,
                            policy_workers,
                            nonbonded_override,
                        ),
                        (
                            xyzin,
                            REFITTED_POLICY,
                            policy_workers,
                            nonbonded_override,
                        ),
                    ),
                )
            )
        synthon_class_audit = _synthon_class_threshold_audit(
            json.loads(oracle_report.read_text(encoding="utf-8"))["continuous_descriptors"]["atoms"]
        )
        typed_pic_audit = (
            previous_results.get("hessian_aware_pic_type_threshold_audit")
            if args.skip_typing_audit
            else _typed_pic_threshold_audit(xyzin)
        )
        if typed_pic_audit is None:
            raise ValueError("--skip-typing-audit requires an existing compatible result file")
    metadata = dict(field.metadata)
    hessian_source = (
        args.enriched_xyzin
        if args.enriched_xyzin is not None
        else qm_log if args.fchk is None else args.fchk
    )
    if hessian_source is None:
        raise ValueError("unable to determine the Hessian source")
    metadata["source_xyzin"] = f"generated:{structure.name}+{hessian_source.name}"
    metadata["benchmark_note"] = (
        "allow_inexact_equilibrium enables compilation diagnostics; the reported "
        "projected stationarity residual remains quantitative"
    )
    field = replace(field, metadata=metadata)
    save_force_field(args.field, field)

    displaced = field.reference_coordinates_angstrom.copy()
    displaced[1, 0] += 0.001
    evaluation = evaluate_force_field(field, displaced)
    derivative_validation = validate_force_field_derivatives(field)
    frontiers = exact_field.metadata["basis_comparison"]["frontiers"]
    hybrid_frontiers = field.metadata["basis_comparison"]["frontiers"]
    numerical_frontiers = numerical_field.metadata["basis_comparison"]["frontiers"]
    results = {
        "schema": "matrix.zaff.benchmark.v1",
        "case": str(args.case),
        "sources": {
            "geometry": _source_record(structure),
            "qm_hessian": _source_record(hessian_source),
        }
        | {
            "apoc_population": _source_record(
                args.enriched_xyzin if args.enriched_xyzin is not None else apoc_source
            )
        },
        "configuration": {
            "electrostatic_subtraction": True,
            "vdw_model": "EXPPE_FROM_UFF",
            "uff_pair_parameter_source": True,
            "charge_model_preference": "CM5",
            "electrostatic_charge_model": (
                "reference charges with constrained ZAFF relaxation: exact total charge, "
                "0.05 e weak-prior scale and 0.15 e per-atom bound"
            ),
            "nonbonded_parameter_relaxation": (
                "constrained global Exp-PE well-depth and radius scales; "
                "UFF supplies transferable pair priors"
            ),
            "topology_partition": (
                "topology-independent collective all-pair field plus local "
                "topology-dependent stretch, bend and torsion corrections"
            ),
            "discrete_pair_exclusions": False,
            "sonic_local_salc": True,
            "sonic_global_symmetrization": False,
            "coupling_selection": (
                "protected physical core: exact diagonals and threshold-large QM "
                "couplings plus a compressed numerical small-coupling tail"
            ),
            "comparison_control": (
                "legacy orthogonal matching pursuit with full active-support numerical refit"
            ),
            "protected_core_thresholds": {
                "vpt2_mixing_index": 1.0,
                "relative_second_order_shift": 0.10,
                "diagonal_gap_floor_fraction": 0.10,
            },
            "comparison_metric": (
                "projected Cartesian Hessian eigenvalue relative L2 error plus "
                "same-geometry Wilson-GF frequency RMS/maximum error"
            ),
            "hessian_chain_rule": "B^T F B + sum_i(g_i B'_i) + H_nonbonded",
        },
        "coordinate_contract": dict(field.coordinate_contract),
        "basis_comparison": field.metadata["basis_comparison"],
        "basis_comparison_methods": {
            "protected_core_hybrid": field.metadata["basis_comparison"],
            "physical_exact_qm_terms": exact_field.metadata["basis_comparison"],
            "numerical_refitted_control": numerical_field.metadata["basis_comparison"],
        },
        "diagonal_baselines": {
            name: records[0]
            for name, records in frontiers.items()
            if records and records[0]["retained_coupling_count"] == 0
        },
        "diagonal_baselines_by_method": {
            "protected_core_hybrid": {
                name: records[0]
                for name, records in frontiers.items()
                if records and records[0]["retained_coupling_count"] == 0
            },
            "physical_exact_qm_terms": {
                name: records[0]
                for name, records in frontiers.items()
                if records and records[0]["retained_coupling_count"] == 0
            },
            "numerical_refitted_control": {
                name: records[0]
                for name, records in numerical_frontiers.items()
                if records and records[0]["retained_coupling_count"] == 0
            },
        },
        "protected_core_starting_models": {
            name: records[0]
            for name, records in hybrid_frontiers.items()
            if records
        },
        "synthon_atom_class_threshold_audit": synthon_class_audit,
        "hessian_aware_pic_type_threshold_audit": typed_pic_audit,
        "zoom_levels": [
            level.to_dict() | {"hessian_hartree_per_bohr2": "see field"}
            for level in field.zoom_levels
        ],
        "displaced_runtime_check": {
            "atom_index_one_based": 2,
            "cartesian_component": "x",
            "displacement_angstrom": 0.001,
            "energy_hartree": evaluation.energy_hartree,
            "gradient_l2_hartree_per_bohr": float(
                np.linalg.norm(evaluation.gradient_hartree_per_bohr)
            ),
            "hessian_trace_hartree_per_bohr2": float(
                np.trace(evaluation.hessian_hartree_per_bohr2)
            ),
        },
        "analytic_derivative_validation": derivative_validation.to_dict(),
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(
        json.dumps(results, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(args.field)
    print(args.results)
    return 0


def _build_policy(
    payload: tuple[
        Path,
        str,
        int,
        dict[str, object] | None,
    ],
):
    xyzin, policy, workers, nonbonded_override = payload
    override = nonbonded_override or {}
    return build_zaff_force_field(
        xyzin,
        config=ZaffBuildConfig(
            allow_inexact_equilibrium=True,
            parallel_workers=workers,
            coupling_policy=policy,
            optimize_electrostatic_charges=nonbonded_override is None,
            optimize_nonbonded_parameters=nonbonded_override is None,
            preoptimized_atomic_charges_e=override.get("charges"),
            preoptimized_vdw_radius_scale=override.get("vdw_radius_scale"),
            preoptimized_vdw_well_depth_scale=override.get("vdw_well_depth_scale"),
        ),
    )


def _source_record(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    try:
        display_path = str(resolved.relative_to(ROOT))
    except ValueError:
        display_path = str(resolved)
    return {
        "path": display_path,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _synthon_class_threshold_audit(atoms: list[dict[str, object]]) -> dict[str, object]:
    baseline = SynthonAtomClassThresholds()
    rows = []
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        thresholds = SynthonAtomClassThresholds(
            **{item.name: float(getattr(baseline, item.name)) * scale for item in fields(baseline)}
        )
        partition = classify_synthon_atoms(atoms, thresholds)
        by_element: dict[str, list[list[int]]] = {}
        for atom_class in partition.classes:
            by_element.setdefault(atom_class.element, []).append(list(atom_class.atoms))
        rows.append(
            {
                "threshold_scale": scale,
                "class_count": len(partition.classes),
                "classes_by_element": {
                    element: {
                        "count": len(groups),
                        "atoms_one_based": groups,
                    }
                    for element, groups in sorted(by_element.items())
                },
            }
        )
    return {
        "baseline_thresholds": asdict(baseline),
        "rows": rows,
        "interpretation": (
            "Descriptor-only complete-link partitions; a class reduction is admissible "
            "for ZAFF only after the class-constrained Hessian error is also checked."
        ),
    }


def _typed_pic_threshold_audit(xyzin: Path) -> dict[str, object]:
    baseline = SynthonTypingThresholds()
    scaled_fields = (
        "zeff",
        "coordination",
        "charge",
        "bond_order",
        "pi_index",
        "pi_pi_index",
        "hessian_relative",
        "hessian_absolute",
    )
    rows = []
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        values = {name: getattr(baseline, name) for name in baseline.__dataclass_fields__}
        for name in scaled_fields:
            values[name] = float(values[name]) * scale
        values["coupling_relative"] = 0.0
        values["coupling_absolute"] = 0.0
        field = derive_zaff_pic_force_field(
            xyzin,
            thresholds=SynthonTypingThresholds(**values),
            allow_inexact_equilibrium=True,
        )
        classes_by_element: dict[str, list[list[int]]] = {}
        for atom_type in field.atomic_types:
            element = atomic_symbol(atom_type.atomic_number)
            classes_by_element.setdefault(element, []).append(
                [int(atom) + 1 for atom in atom_type.atoms]
            )
        residual_rms_angstrom = field.residual_cartesian_hessian_rms / BOHR_TO_ANGSTROM**2
        relative_rms = field.sparse_cartesian_reconstruction_rms / max(
            residual_rms_angstrom,
            1.0e-30,
        )
        rows.append(
            {
                "threshold_scale": scale,
                "atomic_type_count": len(field.atomic_types),
                "classes_by_element": {
                    element: {
                        "count": len(groups),
                        "atoms_one_based": groups,
                    }
                    for element, groups in sorted(classes_by_element.items())
                },
                "primitive_type_count": len(field.primitive_types),
                "equilibrium_type_split_count": field.equilibrium_type_split_count,
                "chemical_support_coupling_count": len(field.retained_couplings),
                "relative_cartesian_hessian_matrix_rms": relative_rms,
            }
        )
    reference = float(rows[0]["relative_cartesian_hessian_matrix_rms"])
    for row in rows:
        row["hessian_rms_increase_from_tightest"] = (
            float(row["relative_cartesian_hessian_matrix_rms"]) - reference
        )
    return {
        "baseline_thresholds": asdict(baseline),
        "scaled_fields": list(scaled_fields),
        "rows": rows,
        "interpretation": (
            "Hessian-aware atomic types and typed PIC chemical-support refits. "
            "Use the RMS increase across the sweep, not the absolute sparse-model RMS, "
            "to judge whether a type merge is numerically harmless."
        ),
    }


if __name__ == "__main__":
    raise SystemExit(main())
