"""One fail-closed CLI authorization path for every QM launcher."""

from __future__ import annotations

import argparse
import sys

from matrix_core import (
    CalculationLaunchError,
    CalculationResources,
    authorize_calculation_launch,
    calculation_launch_plan_lines,
)


def calculation_resources_from_args(args: argparse.Namespace) -> CalculationResources:
    """Build the exact resource envelope displayed before authorization."""

    return CalculationResources(
        process_count=int(args.processes_per_job),
        threads_per_process=int(args.threads_per_process),
        memory_per_job_gb=float(args.memory_per_job_gb),
        concurrent_jobs=int(args.concurrent_jobs),
    )


def authorize_cli_calculation(plan, args: argparse.Namespace):
    """Display and authorize one exact plan; non-interactive use needs its digest."""

    for line in calculation_launch_plan_lines(plan):
        print(line)
    digest = str(args.authorize_launch_plan_sha256).strip().lower()
    if digest:
        try:
            return authorize_calculation_launch(
                plan,
                approved_plan_sha256=digest,
                authorized_by="matrix-cli-user",
            )
        except CalculationLaunchError as exc:
            print(f"authorization_error: {exc}")
            return None
    if not sys.stdin.isatty():
        print(
            "authorization_required: rerun with --authorize-launch-plan-sha256 "
            "set to the exact digest displayed above"
        )
        return None
    answer = input("Authorize this exact calculation launch? [y/N]: ").strip().casefold()
    if answer not in {"y", "yes", "s", "si", "sì"}:
        return None
    return authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
        authorized_by="matrix-cli-user",
    )
