"""Frozen-surface convergence controls for LOCK cut-product pruning."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import socket
from time import perf_counter

import numpy as np
from matrix_core.atomic_io import atomic_json_write
from matrix_core.manifest import sha256_file
from matrix_core.protocol_library import resolve_keymaker_protocol

from .lam_fit import LAMLevelSelector, _lam_level_energy
from .lam_rotation import read_lam_rotation_surface, solve_lam_basis, solve_lam_rotation

PROTOCOL_ID = "lock-lam-cut-pruning.v1"
REQUEST_SCHEMA = "matrix.lock.lam_cut_pruning_request.v1"
RESULT_SCHEMA = "matrix.lock.lam_cut_pruning_result.v1"


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _tolerance(value, name):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _observables(result, observables):
    return {
        name: math.fsum(weight * _lam_level_energy(selector, result, {}) for weight, selector in terms)
        for name, terms in observables.items()
    }


def _rotation_check(reference, optimized, plain_values, optimized_values):
    shifts = []
    for j, block in reference.blocks.items():
        energies = optimized.blocks[j].energies_MHz
        if energies.shape != block.energies_MHz.shape:
            return None
        shifts.extend(np.abs(energies - block.energies_MHz))
    shifts.extend(abs(plain_values[name] - optimized_values[name]) for name in plain_values)
    return 1000 * float(max(shifts, default=0.0))


def run_lam_cut_pruning_protocol(request_path: Path | str, *, outdir: Path | str):
    """Run or resume the finite full-basis and pruned-basis comparison."""
    request_path = Path(request_path).resolve()
    raw = request_path.read_bytes()
    request = json.loads(raw)
    if request.get("schema") != REQUEST_SCHEMA:
        raise ValueError("unsupported LOCK cut pruning request schema")
    host = socket.getfqdn()
    if host.casefold() != str(request["expected_compute_host"]).casefold():
        raise ValueError(f"compute host {host!r} differs from the frozen request")
    protocol = resolve_keymaker_protocol(PROTOCOL_ID)
    surface_path = (request_path.parent / request["surface"]).resolve()
    digest = sha256_file(surface_path)
    if digest != request["surface_sha256"]:
        raise ValueError("surface differs from the frozen SHA256")
    identity = {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": protocol.sha256,
        "request_sha256": hashlib.sha256(raw).hexdigest(),
        "surface_sha256": digest,
        "host": host,
    }
    ladder = tuple(_positive_integer(n, "cut product count") for n in request["cut_product_counts"])
    if len(ladder) < 2 or tuple(sorted(set(ladder))) != ladder:
        raise ValueError("provide at least two strictly increasing cut product counts")
    surface = read_lam_rotation_surface(surface_path)
    grid_size = math.prod(surface.grid_shape)
    if surface.dimension < 2 or grid_size > _positive_integer(request["max_grid_points"], "max_grid_points"):
        raise ValueError("surface lies outside the declared LAM dimension or grid budget")
    j_values = tuple(request["j_values"])
    if not j_values or any(type(j) is not int or j < 0 for j in j_values) or len(set(j_values)) != len(j_values):
        raise ValueError("j_values must contain distinct nonnegative integers")
    state_count = _positive_integer(request["lam_state_count"], "lam_state_count")
    tolerance = _tolerance(request["rotation_tolerance_kHz"], "rotation_tolerance_kHz")
    observables = {}
    tolerances = {}
    for item in request["observables"]:
        name = item["name"]
        if not isinstance(name, str) or not name.strip() or name in observables:
            raise ValueError("observable names must be nonempty and unique")
        terms = tuple((float(term["coefficient"]), LAMLevelSelector.from_dict(term["level"]))
                      for term in item["terms"])
        if (len(terms) < 2 or any(not math.isfinite(w) or selector.J not in j_values or
                selector.Ka is None or selector.lam_symmetry is None or
                selector.reference_index is not None or selector.state_id is not None
                for w, selector in terms) or abs(math.fsum(w for w, _ in terms)) > 1.e-12):
            raise ValueError("use a finite energy difference with explicit rotational and LAM labels")
        observables[name] = terms
        tolerances[name] = _tolerance(item["tolerance_kHz"], name)
    if not observables:
        raise ValueError("at least one energy difference is required")

    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    stages = []
    for count in (None, *ladder):
        key = "full" if count is None else f"cut-{count}"
        checkpoint = outdir / f"{key}.json"
        if checkpoint.exists():
            stage = json.loads(checkpoint.read_text(encoding="utf-8"))
            if stage.get("identity") != identity or stage.get("cut_product_count") != count:
                raise ValueError(f"checkpoint does not match the frozen request: {checkpoint}")
        else:
            start = perf_counter()
            basis = solve_lam_basis(surface, state_count=state_count, cut_product_count=count)
            basis_seconds = perf_counter() - start
            options = dict(j_values=j_values, lam_state_count=state_count, lam_basis=basis)
            start = perf_counter()
            direct = solve_lam_rotation(surface, **options)
            rotation_seconds = perf_counter() - start
            values = _observables(direct, observables)
            diagnostics = basis.diagnostics or {}
            stage = {
                "identity": identity, "cut_product_count": count,
                "primitive_sector_dimensions": diagnostics.get(
                    "cut_product_sector_dimensions", diagnostics.get("sector_dimensions", [grid_size]),
                ),
                "observables_MHz": values, "basis_seconds": basis_seconds,
                "rotation_seconds": rotation_seconds,
            }
            if count is not None:
                start = perf_counter()
                optimized = solve_lam_rotation(surface, reuse_conjugate_sectors=True, **options)
                stage["optimized_rotation_seconds"] = perf_counter() - start
                stage["optimized_backends"] = list(optimized.assembly_backends)
                stage["rotation_difference_kHz"] = _rotation_check(
                    direct, optimized, values, _observables(optimized, observables),
                )
            atomic_json_write(checkpoint, stage, allow_nan=False)
        stages.append(stage)

    ref, *cuts = stages
    for stage in cuts:
        differences = {name: 1000 * (value - ref["observables_MHz"][name])
                       for name, value in stage["observables_MHz"].items()}
        stage["differences_kHz"] = differences
        stage["passed"] = (
            all(abs(value) <= tolerances[name] for name, value in differences.items())
            and stage["rotation_difference_kHz"] is not None
            and stage["rotation_difference_kHz"] <= tolerance
        )
    chosen = next(
        (stage["cut_product_count"] for i, stage in enumerate(cuts[:-1])
         if all(item["passed"] for item in cuts[i:])
         and sum(stage["primitive_sector_dimensions"]) < sum(ref["primitive_sector_dimensions"])
         and any(sum(other["primitive_sector_dimensions"]) > sum(stage["primitive_sector_dimensions"])
                 for other in cuts[i + 1:])),
        None,
    )
    report = {
        "schema": RESULT_SCHEMA, **identity, "accepted_cut_product_count": chosen,
        "passed": chosen is not None, "stages": stages,
    }
    atomic_json_write(outdir / "qualification.json", report, allow_nan=False)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_lam_cut_pruning_protocol(args.request, outdir=args.outdir)
    print(args.outdir / "qualification.json")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
