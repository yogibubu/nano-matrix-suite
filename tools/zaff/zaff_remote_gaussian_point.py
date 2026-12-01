#!/usr/bin/env python3
"""Evaluate one ZAFF anharmonic request with GDV/Gaussian locally or remotely."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (  # noqa: E402
    ZAFF_ANHARMONIC_POINT_REQUEST_SCHEMA,
    ZaffAnharmonicPointRequest,
    ZaffAnharmonicPointResult,
    build_zaff_local_sonic_definition,
)
from matrix_core import calculation_execution_directive, configured_remote_machine  # noqa: E402
from matrix_gaussian import (  # noqa: E402
    read_gaussian_point_result,
    summarize_gaussian_log,
    write_gaussian_point_input,
)
from matrix_smith import gaussian_gic_lines_from_xyzin  # noqa: E402


DEFAULT_ROUTE = (
    "#p B3LYP/6-31+G(d) EmpiricalDispersion=GD3BJ Force Int=UltraFine SCF=(Tight,XQC)"
)
INITIAL_HESSIAN = calculation_execution_directive(
    "gaussian.initial_hessian.owner_selected.v1"
).keyword


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("response", type=Path)
    parser.add_argument("--xyzin", type=Path, required=True)
    parser.add_argument(
        "--machine", "--host", dest="machine", default="", help="configured logical machine name"
    )
    parser.add_argument(
        "--engine",
        choices=("gdv", "gdv32", "g16"),
        default=os.environ.get("MATRIX_GAUSSIAN_ENGINE", "gdv"),
    )
    parser.add_argument(
        "--remote-input-directory",
        default=os.environ.get(
            "MATRIX_REMOTE_INPUT_DIRECTORY",
            "matrix/inputs/glycine_anharmonic/points",
        ),
    )
    parser.add_argument("--reference-log", type=Path)
    parser.add_argument(
        "--basis-file",
        type=Path,
        help="general basis included after the Cartesian molecule specification",
    )
    parser.add_argument(
        "--cached-log",
        type=Path,
        help="parse an already fetched Gaussian/GDV log without submitting a new job",
    )
    parser.add_argument("--route", default=DEFAULT_ROUTE)
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--memory", default="4GB")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.machine.strip().casefold() in {"local", "localhost"}:
        args.host = args.machine
    else:
        args.host = configured_remote_machine(args.machine, engine=args.engine).host
    request = ZaffAnharmonicPointRequest.from_dict(
        json.loads(args.request.read_text(encoding="utf-8"))
    )
    if request.schema != ZAFF_ANHARMONIC_POINT_REQUEST_SCHEMA:
        raise ValueError("unexpected ZAFF anharmonic request schema")
    if args.response.exists():
        cached = ZaffAnharmonicPointResult.from_dict(
            json.loads(args.response.read_text(encoding="utf-8"))
        )
        if cached.point_id == request.point_id:
            return 0
    if args.cached_log is not None:
        result = _result_from_log(request, args.cached_log)
        metadata = dict(result.metadata)
        metadata.update({"engine": args.engine, "route": args.route, "reconciled": True})
        _write_response(
            args.response,
            ZaffAnharmonicPointResult(
                point_id=result.point_id,
                energy_hartree=result.energy_hartree,
                cartesian_gradient_hartree_per_bohr=result.cartesian_gradient_hartree_per_bohr,
                coordinates_angstrom=result.coordinates_angstrom,
                metadata=metadata,
            ),
        )
        return 0
    if request.point_id == "reference" and args.reference_log is not None:
        result = _result_from_log(request, args.reference_log)
        _write_response(args.response, result)
        return 0

    local_directory = args.request.parent
    input_path = local_directory / f"{request.point_id}.gjf"
    log_path = local_directory / f"{request.point_id}.log"
    if request.operation == "CONSTRAINED_OPTIMIZATION_THEN_ENERGY_GRADIENT":
        _write_constrained_input(
            input_path,
            request,
            args.xyzin,
            route=args.route,
            nproc=args.nproc,
            memory=args.memory,
        )
    else:
        write_gaussian_point_input(
            input_path,
            request.atoms,
            request.coordinates_angstrom,
            route=args.route,
            title=f"ZAFF {request.point_id}",
            link0=(
                f"%chk={request.point_id}.chk",
                f"%nprocshared={args.nproc}",
                f"%mem={args.memory}",
            ),
            ensure_force=re.search(r"\bfreq\b", args.route, flags=re.IGNORECASE) is None,
        )
        if args.basis_file is not None:
            _append_general_basis(input_path, args.basis_file)

    if args.host.strip().casefold() in {"local", "localhost"}:
        _run_local_gaussian(args, input_path, log_path)
        result = _result_from_log(request, log_path)
        metadata = dict(result.metadata)
        metadata.update(
            {
                "execution_host": "local",
                "route": args.route,
                "engine": args.engine,
            }
        )
        _write_response(
            args.response,
            ZaffAnharmonicPointResult(
                point_id=result.point_id,
                energy_hartree=result.energy_hartree,
                cartesian_gradient_hartree_per_bohr=result.cartesian_gradient_hartree_per_bohr,
                coordinates_angstrom=result.coordinates_angstrom,
                metadata=metadata,
            ),
        )
        return 0

    _ssh(args.host, f"mkdir -p {shlex.quote(args.remote_input_directory)}")
    remote_input = f"{args.remote_input_directory}/{input_path.name}"
    _run(("scp", str(input_path), f"{args.host}:{remote_input}"))
    submitted = _ssh(
        args.host,
        f"matrix-submit {shlex.quote(args.engine)} {shlex.quote(remote_input)}",
    )
    workdir = _submitted_field(submitted, "Workdir")
    native_output = _submitted_field(submitted, "Native output")
    pid = _submitted_field(submitted, "PID")
    _wait_for_gaussian(
        args.host,
        native_output,
        pid,
        expected_normal_terminations=(
            2 if request.operation == "CONSTRAINED_OPTIMIZATION_THEN_ENERGY_GRADIENT" else 1
        ),
        poll_seconds=args.poll_seconds,
        timeout_seconds=args.timeout_seconds,
    )
    _run(("scp", f"{args.host}:{native_output}", str(log_path)))
    result = _result_from_log(request, log_path)
    metadata = dict(result.metadata)
    metadata.update(
        {
            "remote_host": _host_label(args.host),
            "remote_workdir": _remote_uri(args.host, workdir),
            "remote_native_output": _remote_uri(args.host, native_output),
            "route": args.route,
            "engine": args.engine,
        }
    )
    _write_response(
        args.response,
        ZaffAnharmonicPointResult(
            point_id=result.point_id,
            energy_hartree=result.energy_hartree,
            cartesian_gradient_hartree_per_bohr=result.cartesian_gradient_hartree_per_bohr,
            coordinates_angstrom=result.coordinates_angstrom,
            metadata=metadata,
        ),
    )
    return 0


def _write_planar_constrained_input(
    path: Path,
    request: ZaffAnharmonicPointRequest,
    xyzin: Path,
    *,
    route: str,
    nproc: int,
    memory: str,
) -> None:
    definition, _audit = build_zaff_local_sonic_definition(xyzin)
    if request.coordinate_index is None:
        raise ValueError("planar request has no coordinate index")
    gic = definition.gics[request.coordinate_index]
    components = tuple(gic.coefficients or ((gic.primitive_id, 1.0),))
    if len(components) != 1 or abs(float(components[0][1])) < 1.0e-12:
        raise ValueError("planar Gaussian constraint requires one native out-of-plane primitive")
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}
    primitive = primitive_by_id[components[0][0]]
    if primitive.function != "U" or len(primitive.atoms) != 4:
        raise ValueError("planar Gaussian constraint requires U(center,n1,n2,n3)")
    center, first, second, third = primitive.atoms
    improper = (first, center, third, second)
    route_body = re.sub(r"^\s*#\w*\s*", "", route, flags=re.IGNORECASE)
    route_body = re.sub(r"\bForce\b", "", route_body, flags=re.IGNORECASE)
    lines = [
        f"%chk={request.point_id}.opt.chk",
        f"%nprocshared={nproc}",
        f"%mem={memory}",
        f"#p {route_body} Opt=(ModRedundant,Tight,{INITIAL_HESSIAN},MaxCycles=100)",
        "",
        f"ZAFF constrained planar structure {request.point_id}",
        "",
        "0 1",
    ]
    for atom, xyz in zip(request.atoms, request.coordinates_angstrom, strict=True):
        lines.append(f"{atom:<3s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}")
    lines.extend(
        [
            "",
            f"D {improper[0]} {improper[1]} {improper[2]} {improper[3]} F",
            "",
            "--Link1--",
            f"%oldchk={request.point_id}.opt.chk",
            f"%chk={request.point_id}.force.chk",
            f"%nprocshared={nproc}",
            f"%mem={memory}",
            f"#p {route_body} Force Geom=AllCheck Guess=Read",
            "",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_constrained_input(
    path: Path,
    request: ZaffAnharmonicPointRequest,
    xyzin: Path,
    *,
    route: str,
    nproc: int,
    memory: str,
) -> None:
    if request.constraints and all(
        constraint.get("basis") == "SONIC_LOCAL_RPCK" for constraint in request.constraints
    ):
        _write_ring_puckering_constrained_input(
            path,
            request,
            xyzin,
            route=route,
            nproc=nproc,
            memory=memory,
        )
        return
    _write_planar_constrained_input(
        path,
        request,
        xyzin,
        route=route,
        nproc=nproc,
        memory=memory,
    )


def _write_ring_puckering_constrained_input(
    path: Path,
    request: ZaffAnharmonicPointRequest,
    xyzin: Path,
    *,
    route: str,
    nproc: int,
    memory: str,
) -> None:
    definition, _audit = build_zaff_local_sonic_definition(xyzin)
    available_lines = gaussian_gic_lines_from_xyzin(
        xyzin,
        total_symmetric_only=False,
        freeze_non_total=False,
    )
    by_label = {
        line.split("=", 1)[0].strip().split("(", 1)[0]: line
        for line in available_lines
        if "=" in line
    }
    frozen_lines = []
    for constraint in request.constraints:
        index = int(constraint["coordinate_index"])
        if index < 0 or index >= len(definition.gics):
            raise ValueError("ring-puckering constraint coordinate is outside the SONIC chart")
        gic = definition.gics[index]
        if gic.family != "RING_PUCKER_COMPONENT":
            raise ValueError("ring-puckering optimization can freeze only native RPck coordinates")
        label = str(gic.name)
        line = by_label.get(label)
        if line is None:
            raise ValueError(f"Gaussian GIC block has no native ring component {label}")
        _old_label, expression = line.split("=", 1)
        frozen_lines.append(f"{label}(Frozen) = {expression.strip()}")

    route_body = re.sub(r"^\s*#\w*\s*", "", route, flags=re.IGNORECASE)
    route_body = re.sub(r"\bForce\b", "", route_body, flags=re.IGNORECASE)
    route_body = re.sub(r"\bOpt(?:\s*=\s*(?:\([^)]*\)|\S+))?", "", route_body, flags=re.IGNORECASE)
    lines = [
        f"%chk={request.point_id}.opt.chk",
        f"%nprocshared={nproc}",
        f"%mem={memory}",
        f"#p {route_body} Opt=(AddGIC,{INITIAL_HESSIAN},NoEigenTest,MaxCycles=200)",
        "",
        f"ZAFF constrained RPck optimization {request.point_id}",
        "",
        "0 1",
    ]
    for atom, xyz in zip(request.atoms, request.coordinates_angstrom, strict=True):
        lines.append(f"{atom:<3s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}")
    lines.extend(
        [
            "",
            *frozen_lines,
            "",
            "--Link1--",
            f"%oldchk={request.point_id}.opt.chk",
            f"%chk={request.point_id}.force.chk",
            f"%nprocshared={nproc}",
            f"%mem={memory}",
            f"#p {route_body} Force Geom=AllCheck Guess=Read",
            "",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _append_general_basis(input_path: Path, basis_file: Path) -> None:
    source = basis_file.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    text = input_path.read_text(encoding="utf-8")
    input_path.write_text(text.rstrip() + f"\n\n@{source}\n\n", encoding="utf-8")


def _run_local_gaussian(args, input_path: Path, log_path: Path) -> None:
    if args.engine in {"gdv", "gdv32"}:
        executable = os.environ.get("MATRIX_GDV_EXE", "matrix-gdv")
    else:
        executable = os.environ.get("MATRIX_G16_EXE", "g16")
    driver_output = input_path.with_suffix(".driver.stdout")
    with driver_output.open("w", encoding="utf-8") as handle:
        subprocess.run(
            (executable, input_path.name),
            check=True,
            cwd=input_path.parent,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    if not log_path.is_file():
        raise RuntimeError(f"local {args.engine} job wrote no native log: {log_path}")


def _result_from_log(
    request: ZaffAnharmonicPointRequest,
    log_path: Path,
) -> ZaffAnharmonicPointResult:
    point = read_gaussian_point_result(log_path)
    if not point.normal_termination:
        raise RuntimeError(f"Gaussian did not terminate normally: {log_path}")
    coordinates = request.coordinates_angstrom
    if request.operation == "CONSTRAINED_OPTIMIZATION_THEN_ENERGY_GRADIENT":
        summary = summarize_gaussian_log(log_path)
        if summary.last_orientation is None:
            raise RuntimeError("constrained planar job has no final Cartesian geometry")
        coordinates = summary.last_orientation.coordinates_angstrom
    return ZaffAnharmonicPointResult(
        point_id=request.point_id,
        energy_hartree=point.energy_hartree,
        cartesian_gradient_hartree_per_bohr=point.gradient_hartree_per_bohr,
        coordinates_angstrom=coordinates,
        metadata={
            "gaussian_log": f"point://{request.point_id}/{log_path.name}",
            "gaussian_model": point.model,
        },
    )


def _host_label(host: str) -> str:
    return str(host).rsplit("@", 1)[-1].strip() or "remote"


def _remote_uri(host: str, path: str) -> str:
    value = str(path).strip()
    marker = "/matrix/"
    relative = value.split(marker, 1)[1] if marker in value else Path(value).name
    return f"remote://{_host_label(host)}/{relative}"


def _wait_for_gaussian(
    host: str,
    output: str,
    pid: str,
    *,
    expected_normal_terminations: int,
    poll_seconds: float,
    timeout_seconds: float,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        command = (
            "normal_count=$(grep -c 'Normal termination of Gaussian' "
            f"{shlex.quote(output)} 2>/dev/null || true); "
            f'if [ "$normal_count" -ge {expected_normal_terminations} ]; '
            "then echo COMPLETE; "
            f"elif grep -q 'Error termination' {shlex.quote(output)} 2>/dev/null; "
            "then echo ERROR; "
            f"elif kill -0 {shlex.quote(pid)} 2>/dev/null; then echo RUNNING; "
            "else echo STOPPED; fi"
        )
        try:
            state = _ssh(host, command).strip().splitlines()[-1]
        except subprocess.CalledProcessError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"remote Gaussian point timed out: {output}") from None
            time.sleep(max(poll_seconds, 2.0))
            continue
        if state == "COMPLETE":
            return
        if state in {"ERROR", "STOPPED"}:
            raise RuntimeError(f"remote Gaussian point stopped with state {state}: {output}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"remote Gaussian point timed out: {output}")
        time.sleep(max(poll_seconds, 0.2))


def _submitted_field(output: str, label: str) -> str:
    prefix = f"{label}:"
    for line in output.splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    raise RuntimeError(f"matrix-submit output has no {label!r} field: {output}")


def _ssh(host: str, command: str) -> str:
    completed = _run(("ssh", "-o", "BatchMode=yes", host, command))
    return completed.stdout


def _run(command: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
    attempts = 20 if command and command[0] in {"ssh", "scp"} else 1
    completed: subprocess.CompletedProcess[str] | None = None
    for attempt in range(attempts):
        completed = subprocess.run(
            command,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if completed.returncode == 0:
            return completed
        if completed.returncode != 255 or attempt + 1 >= attempts:
            completed.check_returncode()
        time.sleep(min(1.0 + 0.5 * attempt, 5.0))
    raise RuntimeError("unreachable remote-command retry state")


def _write_response(path: Path, result: ZaffAnharmonicPointResult) -> None:
    path.write_text(
        json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
