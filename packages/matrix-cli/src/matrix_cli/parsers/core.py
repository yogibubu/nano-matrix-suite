"""Core argument parsers for the MATRIX command suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from ._calculation import add_calculation_authorization_arguments

def add_commands(sub, *, root: Path) -> None:
    init = sub.add_parser("init", help="Create a MATRIX project workspace")
    init.add_argument("workdir", type=Path)
    provenance = sub.add_parser(
        "provenance",
        help="Verify a Keymaker project provenance hash chain",
    )
    provenance.add_argument("project", type=Path)
    provenance.add_argument("--json", action="store_true")
    oracle = sub.add_parser(
        "oracle",
        add_help=False,
        help="Run ORACLE topology, symmetry and continuous perception",
    )
    oracle.add_argument("oracle_args", nargs=argparse.REMAINDER)
    apoc = sub.add_parser(
        "apoc",
        add_help=False,
        help="Run APOC electronic population analysis",
    )
    apoc.add_argument("apoc_args", nargs=argparse.REMAINDER)
    architect = sub.add_parser(
        "architect",
        add_help=False,
        help="Run ARCHITECT force-field construction and runtime",
    )
    architect.add_argument("architect_args", nargs=argparse.REMAINDER)
    gui = sub.add_parser(
        "gui",
        help="Launch the MATRIX desktop or one tool window",
        description="Launch the MATRIX desktop or one tool window",
    )
    gui.add_argument(
        "tool",
        nargs="?",
        help=("ORACLE, APOC, FRAGMENTS, SMITH, ARCHITECT, LINK, SENTINEL, MORPHEUS or TRINITY"),
    )
    gui.add_argument("xyzin", nargs="?", type=Path, help="Existing MATRIX enriched XYZ project")
    gui.add_argument("--workdir", type=Path, help="Workspace for runs, logs and reports")
    gui.add_argument("--keymaker", action="store_true", help="Force the guided Keymaker entry point")
    gui.add_argument("--smoke-test", action="store_true", help="Create the shell and exit")
    validate = sub.add_parser("validate", help="Validate an enriched XYZ after preprocessing")
    validate.add_argument("xyzin", type=Path)
    validate.add_argument("--require-fragments", action="store_true")
    topology = sub.add_parser("topology", help="Inspect frozen MATRIX topology sections")
    topology_sub = topology.add_subparsers(dest="topology_command")
    topology_report = topology_sub.add_parser("report", help="Write a readable topology report")
    topology_report.add_argument("xyzin", type=Path)
    topology_report.add_argument("output", type=Path, nargs="?")
    topology_snapshot = topology_sub.add_parser(
        "snapshot",
        help="Write a compact topology golden snapshot",
    )
    topology_snapshot.add_argument("xyzin", type=Path)
    topology_snapshot.add_argument("output", type=Path)
    contracts = sub.add_parser("contracts", help="List standalone xyzin tool contracts")
    contracts.add_argument("--tool", help="Show one tool contract by key or planned name")
    contracts.add_argument("--framework", action="store_true", help="Show the planned MATRIX name")
    contracts.add_argument(
        "--check-xyzin",
        type=Path,
        help="Check whether an xyzin contains the required sections for selected contracts",
    )
    contracts.add_argument(
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="Output format",
    )
    contracts.add_argument("--no-gui", action="store_true", help="Omit the GUI orchestrator")
    help_cmd = sub.add_parser(
        "help",
        aliases=("manuals",),
        help="Show online help and manual links for MATRIX tools",
    )
    help_cmd.add_argument("tool", nargs="?", help="Tool key, planned name or compatibility alias")
    help_cmd.add_argument("--xyzin", type=Path, help="Show readiness against a MATRIX xyzin file")
    help_cmd.add_argument(
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="Output format",
    )
    help_cmd.add_argument("--no-gui", action="store_true", help="Omit the GUI orchestrator")
    properties = sub.add_parser("properties", help="Inspect normalized QM properties")
    properties_sub = properties.add_subparsers(dest="properties_command")
    properties_summary = properties_sub.add_parser("summary", help="Summarize #PROPERTIES")
    properties_summary.add_argument("xyzin", type=Path)
    properties_summary.add_argument("--name", help="Filter by normalized property name")
    properties_summary.add_argument("--atom", type=int, help="Filter by one-based atom index")
    properties_summary.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format",
    )
    properties_compare = properties_sub.add_parser(
        "compare",
        help="Compare one normalized property across xyzin files",
    )
    properties_compare.add_argument("reference", type=Path)
    properties_compare.add_argument("candidates", nargs="+", type=Path)
    properties_compare.add_argument("--name", required=True, help="Normalized property name")
    properties_compare.add_argument("--atom", type=int, help="Filter by one-based atom index")
    properties_compare.add_argument(
        "--index",
        type=int,
        default=0,
        help="Zero-based index after filtering when multiple records match",
    )
    properties_compare.add_argument(
        "--atol",
        type=float,
        default=0.0,
        help="Absolute tolerance in the property unit",
    )
    properties_compare.add_argument("--rtol", type=float, default=0.0, help="Relative tolerance")
    properties_compare.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format",
    )
    qm = sub.add_parser("qm", help="Remote QM job orchestration")
    qm_sub = qm.add_subparsers(dest="qm_command")
    remote_submit = qm_sub.add_parser("remote-submit", help="Submit a QM input on a remote host")
    remote_submit.add_argument("input", type=Path)
    remote_submit.add_argument(
        "--engine",
        choices=("gdv32", "g16", "molpro", "orca", "mrcc", "cfour", "xtb", "pyscf", "et"),
        required=True,
    )
    remote_submit.add_argument(
        "--machine",
        "--host",
        dest="machine",
        default="",
        help="configured MATRIX machine name or canonical SSH alias; default: profile routing",
    )
    remote_submit.add_argument(
        "--remote-root", default="", help="override the selected machine's configured QM root"
    )
    remote_submit.add_argument("--extra-arg", action="append", default=[])
    remote_submit.add_argument("--ssh", default="ssh")
    remote_submit.add_argument("--scp", default="scp")
    add_calculation_authorization_arguments(remote_submit)
    remote_monitor = qm_sub.add_parser(
        "remote-run-monitor",
        help="Submit a background QM job, poll it, and fetch its native output",
    )
    remote_monitor.add_argument("input", type=Path)
    remote_monitor.add_argument(
        "--engine",
        choices=("gdv32", "g16", "molpro", "orca", "mrcc", "cfour", "xtb", "pyscf", "et"),
        required=True,
    )
    remote_monitor.add_argument(
        "--machine",
        "--host",
        dest="machine",
        default="",
        help="configured MATRIX machine name or canonical SSH alias; default: profile routing",
    )
    remote_monitor.add_argument(
        "--remote-root", default="", help="override the selected machine's configured QM root"
    )
    remote_monitor.add_argument("--dest", type=Path, default=Path("remote_qm_runs"))
    remote_monitor.add_argument(
        "--promote",
        choices=(
            "none",
            "auto",
            "molpro",
            "gaussian-log-hessian",
            "gaussian-rovib",
            "gaussian-electronic",
            "gaussian-fchk",
            "orca",
            "xtb-hessian",
            "pyscf-hessian",
        ),
        default="none",
    )
    remote_monitor.add_argument("--xyzin", type=Path)
    remote_monitor.add_argument("--poll-seconds", type=float, default=60.0)
    remote_monitor.add_argument(
        "--max-wait-seconds",
        type=float,
        default=0.0,
        help="Stop monitoring after this many seconds; zero waits indefinitely",
    )
    remote_monitor.add_argument("--extra-arg", action="append", default=[])
    remote_monitor.add_argument("--ssh", default="ssh")
    remote_monitor.add_argument("--scp", default="scp")
    add_calculation_authorization_arguments(remote_monitor)
    remote_status = qm_sub.add_parser("remote-status", help="List remote MATRIX QM jobs")
    remote_status.add_argument(
        "--machine",
        "--host",
        dest="machine",
        default="",
        help="configured MATRIX machine name or canonical SSH alias; default: profile routing",
    )
    remote_status.add_argument(
        "--remote-root", default="", help="override the selected machine's configured QM root"
    )
    remote_status.add_argument("--ssh", default="ssh")
    remote_fetch = qm_sub.add_parser(
        "remote-fetch",
        help="Fetch a remote MATRIX QM job output and optionally promote it",
    )
    remote_fetch.add_argument("job")
    remote_fetch.add_argument(
        "--machine",
        "--host",
        dest="machine",
        default="",
        help="configured MATRIX machine name or canonical SSH alias; default: profile routing",
    )
    remote_fetch.add_argument(
        "--remote-root", default="", help="override the selected machine's configured QM root"
    )
    remote_fetch.add_argument("--dest", type=Path, default=Path("remote_qm_runs"))
    remote_fetch.add_argument(
        "--promote",
        choices=(
            "none",
            "auto",
            "molpro",
            "gaussian-log-hessian",
            "gaussian-rovib",
            "gaussian-electronic",
            "gaussian-fchk",
            "orca",
            "xtb-hessian",
            "pyscf-hessian",
        ),
        default="none",
    )
    remote_fetch.add_argument("--xyzin", type=Path)
    remote_fetch.add_argument("--ssh", default="ssh")
    remote_fetch.add_argument("--scp", default="scp")
