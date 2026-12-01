"""Core command dispatch for the installed MATRIX suite."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ..command_helpers import (
    UNHANDLED,
)

def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    if args.command == "init":
        from matrix_core.workspace import ensure_workspace

        ensure_workspace(args.workdir)
        print(f"Created MATRIX workspace: {args.workdir}")
        return 0
    if args.command == "provenance":
        from matrix_core.provenance import ProvenanceLedger, provenance_path

        project = args.project.expanduser().resolve()
        ledger_path = provenance_path(project)
        if not ledger_path.is_file():
            parser.error(f"provenance ledger not found: {ledger_path}")
        verification = ProvenanceLedger(project).verify()
        payload = {
            "valid": verification.valid,
            "event_count": verification.event_count,
            "last_hash": verification.last_hash,
            "errors": list(verification.errors),
            "ledger": str(ledger_path),
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        elif verification.valid:
            print(
                f"Valid Keymaker provenance: {verification.event_count} events; "
                f"last hash {verification.last_hash}"
            )
        else:
            print("Invalid Keymaker provenance:")
            for error in verification.errors:
                print(f"- {error}")
        return 0 if verification.valid else 2
    if args.command == "oracle":
        from matrix_oracle.cli import matrix_main as oracle_matrix_main

        return oracle_matrix_main(args.oracle_args)
    if args.command == "apoc":
        from matrix_apoc.cli import matrix_main as apoc_matrix_main

        return apoc_matrix_main(args.apoc_args)
    if args.command == "gui":
        from matrix_gui.app import run as run_matrix_gui

        gui_argv: list[str] = []
        if args.tool:
            gui_argv.append(args.tool)
        if args.xyzin is not None:
            gui_argv.append(str(args.xyzin))
        if args.workdir is not None:
            gui_argv.extend(("--workdir", str(args.workdir)))
        if args.keymaker:
            gui_argv.append("--keymaker")
        if args.smoke_test:
            gui_argv.append("--smoke-test")
        return run_matrix_gui(gui_argv)
    if args.command == "validate":
        from matrix_chem import write_validation_section

        result = write_validation_section(args.xyzin, require_fragments=args.require_fragments)
        print(f"Validated MATRIX molecule: {args.xyzin} ({result.status})")
        return 0
    if args.command == "topology" and args.topology_command == "report":
        from matrix_chem import topology_report_lines, write_topology_report

        if args.output is None:
            print("\n".join(topology_report_lines(args.xyzin)))
            return 0
        output = write_topology_report(args.xyzin, args.output)
        print(f"Wrote MATRIX topology report: {output}")
        return 0
    if args.command == "topology" and args.topology_command == "snapshot":
        from matrix_chem import write_topology_snapshot

        output = write_topology_snapshot(args.output, args.xyzin)
        print(f"Wrote MATRIX topology snapshot: {output}")
        return 0
    if args.command == "contracts":
        from matrix_core import (
            PLANNED_FRAMEWORK_EXPANSION,
            PLANNED_FRAMEWORK_NAME,
            tool_contract,
            tool_contract_lines,
            tool_contract_markdown_table,
            tool_contract_readinesses,
            tool_contracts,
            tool_contracts_json,
            tool_readiness_json,
            tool_readiness_lines,
            tool_readiness_markdown_table,
        )

        if args.framework:
            if args.format == "json":
                print(
                    json.dumps(
                        {
                            "planned_name": PLANNED_FRAMEWORK_NAME,
                            "expanded_name": PLANNED_FRAMEWORK_EXPANSION,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )
            elif args.format == "markdown":
                print("| Planned name | Expanded name |")
                print("| --- | --- |")
                print(f"| {PLANNED_FRAMEWORK_NAME} | {PLANNED_FRAMEWORK_EXPANSION} |")
            else:
                print(f"framework: {PLANNED_FRAMEWORK_NAME}")
                print(f"  expanded_name: {PLANNED_FRAMEWORK_EXPANSION}")
            return 0

        rows = (
            (tool_contract(args.tool),)
            if args.tool
            else tool_contracts(include_gui=not args.no_gui)
        )
        if args.check_xyzin is not None:
            readinesses = tool_contract_readinesses(args.check_xyzin, rows)
            if args.format == "json":
                print(tool_readiness_json(readinesses))
            elif args.format == "markdown":
                print(tool_readiness_markdown_table(readinesses))
            else:
                print("\n".join(tool_readiness_lines(readinesses)))
            return 0 if all(readiness.ready for readiness in readinesses) else 2
        if args.format == "json":
            print(tool_contracts_json(rows))
        elif args.format == "markdown":
            print(tool_contract_markdown_table(rows))
        else:
            print("\n".join(tool_contract_lines(rows)))
        return 0
    if args.command in {"help", "manuals"}:
        from matrix_core import online_help_json, online_help_lines, online_help_markdown

        if args.format == "json":
            print(
                online_help_json(
                    args.tool,
                    xyzin=args.xyzin,
                    include_gui=not args.no_gui,
                )
            )
        elif args.format == "markdown":
            print(
                online_help_markdown(
                    args.tool,
                    xyzin=args.xyzin,
                    include_gui=not args.no_gui,
                )
            )
        else:
            print(
                "\n".join(
                    online_help_lines(
                        args.tool,
                        xyzin=args.xyzin,
                        include_gui=not args.no_gui,
                    )
                )
            )
        return 0
    if args.command == "properties" and args.properties_command == "summary":
        from matrix_qm import (
            filtered_property_records,
            properties_summary_lines,
            property_record_to_dict,
            read_properties_section,
        )

        section = read_properties_section(args.xyzin)
        if args.format == "json":
            records = filtered_property_records(section, name=args.name, atom=args.atom)
            print(
                json.dumps(
                    {
                        "xyzin": str(args.xyzin),
                        "schema": section.schema,
                        "count": len(records),
                        "records": [property_record_to_dict(record) for record in records],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(
                "\n".join(
                    properties_summary_lines(
                        section,
                        name=args.name,
                        atom=args.atom,
                    )
                )
            )
        return 0
    if args.command == "properties" and args.properties_command == "compare":
        from matrix_qm import (
            compare_property_records,
            filtered_property_records,
            property_comparison_lines,
            property_comparison_to_dict,
            read_properties_section,
        )

        reference_section = read_properties_section(args.reference)
        reference_records = filtered_property_records(
            reference_section,
            name=args.name,
            atom=args.atom,
        )
        if args.index < 0 or args.index >= len(reference_records):
            print(
                f"No reference property at index {args.index} after filtering {args.reference}",
                file=sys.stderr,
            )
            return 2
        reference = reference_records[args.index]
        comparisons = []
        for candidate_path in args.candidates:
            candidate_section = read_properties_section(candidate_path)
            candidate_records = filtered_property_records(
                candidate_section,
                name=args.name,
                atom=args.atom,
            )
            if args.index < 0 or args.index >= len(candidate_records):
                print(
                    f"No candidate property at index {args.index} after filtering {candidate_path}",
                    file=sys.stderr,
                )
                return 2
            comparisons.append(
                compare_property_records(
                    reference,
                    candidate_records[args.index],
                    reference_label=str(args.reference),
                    candidate_label=str(candidate_path),
                    atol=args.atol,
                    rtol=args.rtol,
                )
            )
        comparison_tuple = tuple(comparisons)
        if args.format == "json":
            print(
                json.dumps(
                    {
                        "reference": str(args.reference),
                        "count": len(comparison_tuple),
                        "comparisons": [
                            property_comparison_to_dict(comparison)
                            for comparison in comparison_tuple
                        ],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print("\n".join(property_comparison_lines(comparison_tuple)))
        return 0 if all(comparison.compatible for comparison in comparison_tuple) else 1
    if args.command == "qm" and args.qm_command == "remote-submit":
        from matrix_core import configured_remote_machine
        from matrix_engines import prepare_remote_qm_launch_plan, remote_qm_submit

        from ..calculation_authorization import (
            authorize_cli_calculation,
            calculation_resources_from_args,
        )

        machine = configured_remote_machine(args.machine, engine=args.engine)
        remote_root = args.remote_root or machine.qm_root
        resources = calculation_resources_from_args(args)
        launch_plan = prepare_remote_qm_launch_plan(
            args.input,
            engine=args.engine,
            host=machine.host,
            remote_root=remote_root,
            extra_args=tuple(args.extra_arg),
            resources=resources,
        )
        authorization = authorize_cli_calculation(launch_plan, args)
        if authorization is None:
            return 2
        result = remote_qm_submit(
            args.input,
            engine=args.engine,
            host=machine.host,
            remote_root=remote_root,
            extra_args=tuple(args.extra_arg),
            ssh_executable=args.ssh,
            scp_executable=args.scp,
            resources=resources,
            launch_authorization=authorization,
        )
        print(f"host: {result.host}")
        print(f"engine: {result.engine}")
        print(f"job: {result.job}")
        print(f"remote_input: {result.remote_input}")
        print(f"workdir: {result.workdir}")
        print(f"log: {result.log}")
        if result.native_output:
            print(f"native_output: {result.native_output}")
        return 0
    if args.command == "qm" and args.qm_command == "remote-status":
        from matrix_core import configured_remote_machine
        from matrix_engines import remote_qm_status

        machine = configured_remote_machine(args.machine)
        print(
            remote_qm_status(
                host=machine.host,
                remote_root=args.remote_root or machine.qm_root,
                ssh_executable=args.ssh,
            ),
            end="",
        )
        return 0
    if args.command == "qm" and args.qm_command == "remote-run-monitor":
        from matrix_core import configured_remote_machine
        from matrix_engines import (
            RemoteQMError,
            prepare_remote_qm_launch_plan,
            remote_qm_fetch,
            remote_qm_job_status,
            remote_qm_output_completed_normally,
            remote_qm_submit,
        )

        if args.poll_seconds <= 0:
            raise ValueError("--poll-seconds must be positive")
        machine = configured_remote_machine(args.machine, engine=args.engine)
        remote_root = args.remote_root or machine.qm_root
        from ..calculation_authorization import (
            authorize_cli_calculation,
            calculation_resources_from_args,
        )

        resources = calculation_resources_from_args(args)
        launch_plan = prepare_remote_qm_launch_plan(
            args.input,
            engine=args.engine,
            host=machine.host,
            remote_root=remote_root,
            extra_args=tuple(args.extra_arg),
            resources=resources,
        )
        authorization = authorize_cli_calculation(launch_plan, args)
        if authorization is None:
            return 2
        result = remote_qm_submit(
            args.input,
            engine=args.engine,
            host=machine.host,
            remote_root=remote_root,
            extra_args=tuple(args.extra_arg),
            ssh_executable=args.ssh,
            scp_executable=args.scp,
            resources=resources,
            launch_authorization=authorization,
        )
        print(f"submitted: {result.job}", flush=True)
        print(f"host: {result.host}", flush=True)
        print(f"engine: {result.engine}", flush=True)
        print(f"remote_output: {result.native_output}", flush=True)
        started = time.monotonic()
        last_state = ""
        while True:
            if args.max_wait_seconds > 0 and time.monotonic() - started > args.max_wait_seconds:
                raise RemoteQMError(
                    f"monitor timeout for {result.job}; the remote background job was not cancelled"
                )
            try:
                status = remote_qm_job_status(
                    result.job,
                    host=machine.host,
                    remote_root=remote_root,
                    ssh_executable=args.ssh,
                )
            except RemoteQMError as exc:
                print(f"status unavailable; will retry: {exc}", flush=True)
                time.sleep(args.poll_seconds)
                continue
            if status.state != last_state:
                print(f"status: {status.state} pid={status.pid}", flush=True)
                last_state = status.state
            if status.state == "FINISHED":
                break
            time.sleep(args.poll_seconds)
        fetched = remote_qm_fetch(
            result.job,
            host=machine.host,
            destination=args.dest,
            remote_root=remote_root,
            promote=args.promote,
            xyzin=args.xyzin,
            ssh_executable=args.ssh,
            scp_executable=args.scp,
        )
        print(f"fetched: {fetched.output_path}", flush=True)
        if not remote_qm_output_completed_normally(fetched.output_path, result.engine):
            print(
                f"error: {result.engine} ended without its normal-termination marker; "
                f"inspect {fetched.output_path}",
                flush=True,
            )
            return 2
        print(f"completed normally: {result.job}", flush=True)
        return 0
    if args.command == "qm" and args.qm_command == "remote-fetch":
        from matrix_core import configured_remote_machine
        from matrix_engines import remote_fetch_cli_hint, remote_qm_fetch

        machine = configured_remote_machine(args.machine)
        result = remote_qm_fetch(
            args.job,
            host=machine.host,
            destination=args.dest,
            remote_root=args.remote_root or machine.qm_root,
            promote=args.promote,
            xyzin=args.xyzin,
            ssh_executable=args.ssh,
            scp_executable=args.scp,
        )
        print(f"host: {result.host}")
        print(f"job: {result.job}")
        print(f"engine: {result.engine}")
        print(f"destination: {result.destination}")
        print(f"native_output: {result.output_path}")
        print(f"metadata: {result.metadata_path}")
        print(f"manifest: {result.manifest_path}")
        for role, path in sorted(result.artifacts.items()):
            print(f"artifact_{role}: {path}")
        if result.promotion is not None:
            print(f"promotion_mode: {result.promotion.mode}")
            print(f"promotion_status: {result.promotion.status}")
            print(f"promotion_message: {result.promotion.message}")
        print(f"message: {remote_fetch_cli_hint(result)}")
        return 0
    return UNHANDLED
