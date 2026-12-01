"""Shared parser contract for resource-explicit calculation authorization."""

from __future__ import annotations


def add_calculation_authorization_arguments(parser) -> None:
    parser.add_argument("--processes-per-job", type=int, default=1)
    parser.add_argument("--threads-per-process", type=int, default=1)
    parser.add_argument("--memory-per-job-gb", type=float, required=True)
    parser.add_argument("--concurrent-jobs", type=int, default=1)
    parser.add_argument(
        "--authorize-launch-plan-sha256",
        default="",
        help="Authorize only the exact launch-plan digest printed by preflight",
    )
