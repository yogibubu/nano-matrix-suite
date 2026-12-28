"""Command-line access to shared CYPHER analysis services."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

from .enhanced_sampling import (
    load_enhanced_sampling_trajectory,
    static_bias_reweighting,
    umbrella_wham,
)
from .solvent import (
    FastClusteringConfig,
    RigidSolventAnalysisConfig,
    analyze_rigid_solvent_trajectory,
    cluster_phase_space,
)


def _array_from_path(path: Path, key: str | None) -> np.ndarray:
    data = np.load(path, allow_pickle=False)
    if isinstance(data, np.ndarray):
        if key is not None:
            raise ValueError(f"{path} is a .npy array and does not accept an array key")
        return np.asarray(data)
    try:
        selected = key
        if selected is None:
            if len(data.files) != 1:
                raise ValueError(f"{path} contains multiple arrays; select one with --descriptor-key")
            selected = data.files[0]
        if selected not in data.files:
            raise ValueError(f"{path} has no array named {selected!r}")
        return np.asarray(data[selected])
    finally:
        data.close()


def _deduplicate_mouse(args: argparse.Namespace) -> int:
    from .mouse_ensemble import MouseDuplicateThresholds, deduplicate_mouse_endpoints

    try:
        manifest = json.loads(args.input.read_text())
        thresholds = MouseDuplicateThresholds(**manifest.get("thresholds", {}))
        report = deduplicate_mouse_endpoints(
            manifest["endpoints"], thresholds=thresholds, geometry_only=args.geometry_only,
            report_torsions=args.report_torsions,
        )
        report.update(schema="cypher-mouse-ensemble.v1", geometry_only=args.geometry_only,
                      thresholds=vars(thresholds))
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"matrix-cypher deduplicate-mouse: {exc}", file=sys.stderr)
        return 2
    return 0


def _cluster(args: argparse.Namespace) -> int:
    descriptors = _array_from_path(args.input, args.descriptor_key)
    partitions = (
        None
        if args.partition_key is None
        else _array_from_path(args.input, args.partition_key)
    )
    result = cluster_phase_space(
        descriptors,
        partition_signatures=partitions,
        geometric_rms_threshold=args.rms_threshold,
        config=FastClusteringConfig(
            subset_size=args.subset_size,
            maximum_iterations=args.maximum_iterations,
            random_seed=args.seed,
            merge_rms_threshold=args.merge_rms_threshold,
            workers=args.workers,
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        frame_labels=result.frame_labels,
        populations=result.populations,
        population_fractions=result.population_fractions,
        representative_frame_indices=result.representative_frame_indices,
        partition_signatures=result.partition_signatures,
    )
    return 0


def _rigid_solvent(args: argparse.Namespace) -> int:
    with np.load(args.input, allow_pickle=False) as data:
        frames = np.asarray(data[args.frames_key], dtype=float)
        axes = np.asarray(data[args.axes_key], dtype=float)
        if getattr(args, 'water_model', None) is not None:
            if args.site_charges is not None:
                raise ValueError('Select either a water model or explicit site charges')
            from matrix_zaff.rigid_water import rigid_water_model
            charges = rigid_water_model(args.water_model).charges_e
        elif args.site_charges is None:
            charges = np.asarray(data[args.charges_key], dtype=float)
        else:
            charges = np.asarray(args.site_charges, dtype=float)
    result = analyze_rigid_solvent_trajectory(
        frames,
        axes,
        charges,
        config=RigidSolventAnalysisConfig(
            central_site=args.central_site,
            donor_hydrogen_sites=tuple(args.hydrogen_sites),
            target_number_density_angstrom3=args.number_density,
            rdf_maximum_angstrom=args.rdf_maximum,
            rdf_bin_count=args.rdf_bins,
            hydrogen_bond_distance_angstrom=args.hbond_distance,
            hydrogen_bond_angle_degree=args.hbond_angle,
            density_shell_count=args.density_shells,
            workers=args.workers,
        ),
    )
    arrays = {
        name: value
        for name, value in vars(result).items()
        if isinstance(value, np.ndarray)
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    summary = {
        "central_central_first_peak_angstrom": result.central_central_first_peak_angstrom,
        "central_central_first_minimum_angstrom": (
            result.central_central_first_minimum_angstrom
        ),
        "central_central_coordination_number": (
            result.central_central_coordination_number
        ),
        "interior_reference_counts": list(result.interior_reference_counts),
        "workers": args.workers,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


def _umbrella_reweight(args: argparse.Namespace) -> int:
    trajectory = load_enhanced_sampling_trajectory(args.input, stride=args.stride)
    result = static_bias_reweighting(
        trajectory.bias_energy_hartree,
        temperature_kelvin=args.temperature,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        schema=np.asarray("matrix.cypher.umbrella_reweighting.v1"),
        sample_steps=trajectory.sample_steps,
        collective_variable_names=np.asarray(
            trajectory.collective_variable_names,
            dtype="U",
        ),
        collective_variable_values=trajectory.collective_variable_values,
        physical_energy_hartree=trajectory.physical_energy_hartree,
        bias_energy_hartree=trajectory.bias_energy_hartree,
        normalized_weights=result.normalized_weights,
        effective_sample_size=np.asarray(result.effective_sample_size),
        effective_sample_fraction=np.asarray(result.effective_sample_fraction),
        temperature_kelvin=np.asarray(args.temperature),
    )
    return 0


def _umbrella_wham(args: argparse.Namespace) -> int:
    trajectories = tuple(
        load_enhanced_sampling_trajectory(path, stride=args.stride)
        for path in args.inputs
    )
    if not (
        len(trajectories) == len(args.centers) == len(args.force_constants)
    ):
        raise ValueError(
            "WHAM needs one center and force constant for every trajectory"
        )
    samples = tuple(trajectory.variable(args.variable) for trajectory in trajectories)
    periods = (
        None
        if args.period is None
        else tuple(float(args.period) for _trajectory in trajectories)
    )
    result = umbrella_wham(
        samples,
        centers=args.centers,
        force_constants_hartree=args.force_constants,
        temperature_kelvin=args.temperature,
        bin_edges=np.linspace(args.minimum, args.maximum, args.bins + 1),
        periods=periods,
        tolerance=args.tolerance,
        maximum_iterations=args.maximum_iterations,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        schema=np.asarray("matrix.cypher.umbrella_wham.v1"),
        variable=np.asarray(args.variable),
        bin_centers=result.bin_centers,
        probability=result.probability,
        free_energy_hartree=result.free_energy_hartree,
        window_free_energy_hartree=result.window_free_energy_hartree,
        window_histograms=result.window_histograms,
        iterations=np.asarray(result.iterations),
        converged=np.asarray(result.converged),
        maximum_residual=np.asarray(result.maximum_residual),
        temperature_kelvin=np.asarray(args.temperature),
    )
    if not result.converged:
        raise RuntimeError(
            f"WHAM did not converge; residual={result.maximum_residual:.3e}"
        )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="matrix-cypher",
        description="Scalable MATRIX trajectory analysis and ensemble reduction.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    dedup = subparsers.add_parser("deduplicate-mouse", help="identify equivalent MOUSE endpoints before L1")
    dedup.add_argument("input", type=Path)
    dedup.add_argument("output", type=Path)
    dedup.add_argument("--geometry-only", action="store_true", help="compare legacy endpoints without populations")
    dedup.add_argument("--report-torsions", action="store_true", help="describe torsions of surviving endpoints")
    dedup.set_defaults(handler=_deduplicate_mouse)

    cluster = subparsers.add_parser(
        "cluster",
        help="cluster continuous descriptors with optional hard partitions",
    )
    cluster.add_argument("input", type=Path)
    cluster.add_argument("output", type=Path)
    cluster.add_argument("--descriptor-key")
    cluster.add_argument("--partition-key")
    cluster.add_argument("--rms-threshold", type=float)
    cluster.add_argument("--merge-rms-threshold", type=float)
    cluster.add_argument("--subset-size", type=int, default=512)
    cluster.add_argument("--maximum-iterations", type=int, default=12)
    cluster.add_argument("--seed", type=int, default=871233)
    cluster.add_argument("--workers", type=int, default=1)
    cluster.set_defaults(handler=_cluster)

    solvent = subparsers.add_parser(
        "rigid-solvent",
        help="analyze a fixed-site molecular-solvent trajectory",
    )
    solvent.add_argument("input", type=Path)
    solvent.add_argument("output", type=Path)
    solvent.add_argument("--frames-key", default="frames_angstrom")
    solvent.add_argument("--axes-key", default="axes_angstrom")
    solvent.add_argument("--charges-key", default="site_charges_e")
    solvent.add_argument("--site-charges", type=float, nargs="+")
    solvent.add_argument("--water-model", choices=("degauss-3p-exppe",), help="load site charges from the shared rigid-water recipe")
    solvent.add_argument("--central-site", type=int, default=0)
    solvent.add_argument("--hydrogen-sites", type=int, nargs="+", default=(1, 2))
    solvent.add_argument("--number-density", type=float, default=0.03326082112628835)
    solvent.add_argument("--rdf-maximum", type=float, default=8.0)
    solvent.add_argument("--rdf-bins", type=int, default=160)
    solvent.add_argument("--hbond-distance", type=float, default=2.50)
    solvent.add_argument("--hbond-angle", type=float, default=135.0)
    solvent.add_argument("--density-shells", type=int, default=20)
    solvent.add_argument("--workers", type=int, default=1)
    solvent.set_defaults(handler=_rigid_solvent)

    reweight = subparsers.add_parser(
        "umbrella-reweight",
        help="remove one static umbrella bias from a MIFUNE trajectory",
    )
    reweight.add_argument("input", type=Path)
    reweight.add_argument("output", type=Path)
    reweight.add_argument("--temperature", type=float, required=True)
    reweight.add_argument("--stride", type=int, default=1)
    reweight.set_defaults(handler=_umbrella_reweight)

    wham = subparsers.add_parser(
        "umbrella-wham",
        help="combine one-dimensional MIFUNE umbrella windows with WHAM",
    )
    wham.add_argument("output", type=Path)
    wham.add_argument("inputs", type=Path, nargs="+")
    wham.add_argument("--variable", required=True)
    wham.add_argument("--centers", type=float, nargs="+", required=True)
    wham.add_argument(
        "--force-constants",
        type=float,
        nargs="+",
        required=True,
        help="harmonic force constants in hartree per CV-unit squared",
    )
    wham.add_argument("--temperature", type=float, required=True)
    wham.add_argument("--minimum", type=float, required=True)
    wham.add_argument("--maximum", type=float, required=True)
    wham.add_argument("--bins", type=int, default=200)
    wham.add_argument("--period", type=float)
    wham.add_argument("--stride", type=int, default=1)
    wham.add_argument("--tolerance", type=float, default=1.0e-10)
    wham.add_argument("--maximum-iterations", type=int, default=100_000)
    wham.set_defaults(handler=_umbrella_wham)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CYPHER command-line interface."""

    args = _parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
