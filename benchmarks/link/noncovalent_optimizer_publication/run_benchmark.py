#!/usr/bin/env python3
"""Run the four-class ARCHITECT/LINK noncovalent optimization benchmark."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import perf_counter

from matrix_chem import read_enriched_xyz
from matrix_oracle import materialize_optimization_chart_artifact
from matrix_smith import write_gicforge_build_sections


ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = ROOT.parents[2]
MATRIX_CLI = Path(sys.executable).with_name("matrix")
CASES = (
    ("water_dimer", "hydrogen-bonded", 0, (("F001", 0, 1), ("F002", 0, 1)), False),
    ("methane_dimer", "dispersion-bound", 0, (("F001", 0, 1), ("F002", 0, 1)), False),
    ("ammonium_nitrate", "ionic", 0, (("F001", 1, 1), ("F002", -1, 1)), True),
    ("benzene_dimer", "pi-stacked", 0, (("F001", 0, 1), ("F002", 0, 1)), False),
)
SECANT_PATTERN = re.compile(r"(?:^|:)secant_error=([^:]+)")


def _run(arguments: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    subprocess.run(arguments, cwd=cwd, env=env, check=True)


def _timed_backend_seconds(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(
        float(json.loads(line)["wall_seconds"])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def _maximum_secant_error(summary: dict[str, object]) -> float:
    values = []
    for iteration in summary.get("iterations", []):
        status = str(iteration.get("coordinate_model_status", ""))
        match = SECANT_PATTERN.search(status)
        if match:
            values.append(float(match.group(1)))
    return max(values, default=0.0)


def _stable_chart_tail(summary: dict[str, object]) -> int:
    events = list(summary.get("chart_lifecycle", ()))
    count = 0
    for event in reversed(events):
        if event.get("status") != "KEEP":
            break
        count += 1
    return count


def _run_link(
    xyzin: Path,
    *,
    run_dir: Path,
    wrapper: Path,
    total_charge: int,
    max_steps: int,
    convergence: str,
    environment: dict[str, str],
    chart_lifecycle: bool = False,
) -> None:
    command = [
        str(MATRIX_CLI),
        "link",
        "optimize",
        str(xyzin),
        "--run-dir",
        str(run_dir),
        "--backend",
        "xtb",
        "--executable",
        str(wrapper),
        "--gradient-mode",
        "analytic",
        "--coordinate-kind",
        "sonic",
        "--charge",
        str(total_charge),
        "--max-steps",
        str(max_steps),
        "--stationary-point",
        "minimum",
        "--convergence",
        convergence,
        "--timeout",
        "1200",
    ]
    if chart_lifecycle:
        command.append("--chart-lifecycle")
    _run(command, cwd=REPOSITORY_ROOT, env=environment)


def _write_tex(records: list[dict[str, object]], path: Path) -> None:
    lines = [
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"System & Class & $n_q$ & Explore & Exploit & QM & $|g|_\infty$ & QM/s & LINK/s \\",
        r"\midrule",
    ]
    for record in records:
        lines.append(
            f"{record['system_tex']} & {record['class_tex']} & "
            f"{record['coordinate_count']} & {record['exploration_steps']} & "
            f"{record['optimization_steps']} & {record['total_qm_evaluations']} & "
            f"{record['final_gradient_inf_norm']:.2e} & "
            f"{record['backend_wall_seconds']:.2f} & "
            f"{record['optimizer_overhead_seconds']:.2f} \\\\"
        )
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results",
        help="Benchmark work and summary directory",
    )
    parser.add_argument("--xtb", default=shutil.which("xtb"))
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument(
        "--exploration-max-steps",
        type=int,
        default=160,
        help="Maximum dynamic-chart exploration steps for topology-changing cases",
    )
    parser.add_argument(
        "--minimum-stable-chart-events",
        type=int,
        default=20,
        help="Required consecutive unchanged accepted charts before handoff",
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=tuple(item[0] for item in CASES),
        help="Run only the selected case (repeatable); default: all cases",
    )
    arguments = parser.parse_args()
    if not arguments.xtb:
        raise SystemExit("xTB executable not found")
    if not MATRIX_CLI.is_file():
        raise SystemExit(f"MATRIX CLI is not installed beside the active Python: {MATRIX_CLI}")
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    wrapper = ROOT / "xtb_timed.py"
    wrapper.chmod(0o755)
    records: list[dict[str, object]] = []
    selected_cases = (
        CASES
        if not arguments.case
        else tuple(item for item in CASES if item[0] in set(arguments.case))
    )
    for (
        name,
        interaction_class,
        total_charge,
        fragment_states,
        requires_exploration_handoff,
    ) in selected_cases:
        case_dir = output / name
        if case_dir.exists():
            shutil.rmtree(case_dir)
        case_dir.mkdir()
        xyz = case_dir / f"{name}.xyz"
        shutil.copyfile(ROOT / f"{name}.xyz", xyz)
        xyzin = case_dir / f"{name}.xyzin"
        _run(
            [
                str(MATRIX_CLI),
                "oracle",
                "analyze",
                str(xyz),
                "-o",
                str(xyzin),
                "--source-kind",
                "xyz",
                "--freeze-onic-contract",
                "--stationary-point",
                "minimum",
            ],
            cwd=REPOSITORY_ROOT,
        )
        _run(
            [str(MATRIX_CLI), "fragments", "plan", str(xyzin)],
            cwd=REPOSITORY_ROOT,
        )
        _run(
            [str(MATRIX_CLI), "fragments", "build", str(xyzin)],
            cwd=REPOSITORY_ROOT,
        )
        state_tokens = [f"{label}:{charge}:{multiplicity}" for label, charge, multiplicity in fragment_states]
        _run(
            [str(MATRIX_CLI), "fragments", "set-state", str(xyzin), *state_tokens],
            cwd=REPOSITORY_ROOT,
        )
        _run(
            [
                str(MATRIX_CLI),
                "smith",
                "build",
                str(xyzin),
                "--oracle-contract",
                "--symmetrize",
                "--stationary-point",
                "minimum",
                "--no-diagnostics",
            ],
            cwd=REPOSITORY_ROOT,
        )
        timing_log = case_dir / "xtb_timings.jsonl"
        environment = os.environ.copy()
        environment["MATRIX_REAL_XTB"] = str(arguments.xtb)
        environment["MATRIX_XTB_TIMING_LOG"] = str(timing_log)
        started = perf_counter()
        exploitation_xyzin = xyzin
        exploration_summary: dict[str, object] | None = None
        chart_rebuilds = 0
        stable_chart_events = 0
        if requires_exploration_handoff:
            exploration_run = case_dir / "exploration"
            _run_link(
                xyzin,
                run_dir=exploration_run,
                wrapper=wrapper,
                total_charge=total_charge,
                max_steps=arguments.exploration_max_steps,
                convergence="normal",
                environment=environment,
                chart_lifecycle=True,
            )
            exploration_summary = json.loads(
                (exploration_run / "optimizer_summary.json").read_text(encoding="utf-8")
            )
            events = list(exploration_summary.get("chart_lifecycle", ()))
            chart_rebuilds = sum(event.get("status") == "REBUILT" for event in events)
            stable_chart_events = _stable_chart_tail(exploration_summary)
            if chart_rebuilds < 1:
                raise RuntimeError(f"{name}: exploration did not detect a topology change")
            if stable_chart_events < arguments.minimum_stable_chart_events:
                raise RuntimeError(
                    f"{name}: only {stable_chart_events} stable chart events before handoff"
                )
            exploitation_xyzin = case_dir / f"{name}_exploitation.xyzin"
            geometry = read_enriched_xyz(xyzin)
            materialize_optimization_chart_artifact(
                xyzin,
                exploitation_xyzin,
                geometry.atoms,
                exploration_summary["final_coordinates_angstrom"],
                task_regime="MINIMUM",
            )
            definition = write_gicforge_build_sections(
                exploitation_xyzin,
                symmetrize=True,
                fragment_context="minimum",
            )
            if definition.rank != definition.target_rank:
                raise RuntimeError(f"{name}: handoff chart is not full rank")
        _run_link(
            exploitation_xyzin,
            run_dir=case_dir / "link",
            wrapper=wrapper,
            total_charge=total_charge,
            max_steps=arguments.max_steps,
            convergence="geometry-seed",
            environment=environment,
        )
        total_seconds = perf_counter() - started
        summary = json.loads(
            (case_dir / "link" / "optimizer_summary.json").read_text(encoding="utf-8")
        )
        if not bool(summary["converged"]):
            raise RuntimeError(f"{name}: frozen exploitation did not converge")
        backend_seconds = _timed_backend_seconds(timing_log)
        exploration_steps = (
            0
            if exploration_summary is None
            else int(exploration_summary["optimization_steps"])
        )
        exploration_qm = (
            0 if exploration_summary is None else int(exploration_summary["qm_evaluations"])
        )
        records.append(
            {
                "system": name,
                "system_tex": name.replace("_", r"\_"),
                "interaction_class": interaction_class,
                "total_charge": total_charge,
                "class_tex": interaction_class.replace("-", "--"),
                "coordinate_count": len(summary["final_q"]),
                "status": summary["status"],
                "converged": bool(summary["converged"]),
                "workflow": (
                    "dynamic_exploration_frozen_handoff_exploitation"
                    if requires_exploration_handoff
                    else "frozen_exploitation"
                ),
                "exploration_steps": exploration_steps,
                "exploration_qm_evaluations": exploration_qm,
                "exploration_chart_rebuilds": chart_rebuilds,
                "exploration_stable_chart_events": stable_chart_events,
                "optimization_steps": int(summary["optimization_steps"]),
                "qm_evaluations": int(summary["qm_evaluations"]),
                "total_qm_evaluations": exploration_qm + int(summary["qm_evaluations"]),
                "final_energy_hartree": float(summary["final_energy_hartree"]),
                "final_gradient_inf_norm": float(summary["final_gradient_inf_norm"]),
                "final_gradient_rms_norm": float(summary["final_gradient_rms_norm"]),
                "maximum_secant_relative_error": _maximum_secant_error(summary),
                "total_wall_seconds": total_seconds,
                "backend_wall_seconds": backend_seconds,
                "optimizer_overhead_seconds": max(total_seconds - backend_seconds, 0.0),
                "xtb_version": "6.7.1",
            }
        )
    payload = {
        "schema": "matrix.link.noncovalent_optimizer_publication.v2",
        "method": "GFN2-xTB",
        "coordinate_policy": "ORACLE_EXPLORATION_TO_FROZEN_SONIC_EXPLOITATION",
        "convergence": "LINK_GEOMETRY_SEED_FROZEN_EXPLOITATION",
        "records": records,
    }
    (output / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_tex(records, output / "generated_table.tex")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
