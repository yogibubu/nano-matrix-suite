"""Spectroscopy command dispatch for the installed MATRIX suite."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from matrix_core.exchange_contracts import write_exchange_json

from ..command_helpers import (
    UNHANDLED,
    _vpt2_vci_source,
)


def dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser, root: Path):
    if args.command == "bane":
        from matrix_kinetics.bane import run

        return run(args.branch, args.request, args.output)
    is_lock = args.command in {"rovib", "lock"}
    if is_lock and args.rovib_command == 'vibronic':
        from matrix_trinity import run_esalc_vibronic_workflow
        result=run_esalc_vibronic_workflow(json.loads(args.configuration.read_text()))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        write_exchange_json(args.out, result)
        print(f"LOCK/TRINITY ESALC vibronic result: {args.out}")
        return 0 if result['status']=='internal_checks_passed' else 2
    if is_lock and args.rovib_command == 'profile-fit':
        from matrix_rovib import read_lam_rotation_surface, fit_native_spectral_profile
        result=fit_native_spectral_profile(read_lam_rotation_surface(args.surface),json.loads(args.configuration.read_text()))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        write_exchange_json(args.out, result)
        print(f"LOCK profile: {'converged' if result['success'] else 'not converged'}; {len(result['channels'])} channels")
        return 0 if result['success'] else 2
    if is_lock and args.rovib_command == 'assign':
        from matrix_rovib import read_lam_rotation_surface, run_assignment_workflow
        result = run_assignment_workflow(read_lam_rotation_surface(args.surface),
            json.loads(args.configuration.read_text()),checkpoint_path=args.checkpoint,
            resume_checkpoint=args.resume,stage_limit=args.stage_limit)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_exchange_json(args.out, result)
        print(f"LOCK assignment: {result['assignments']['accepted_count']} accepted hypotheses; {result['status']}")
        return 0 if result['refinement'] is None or result['refinement']['completed'] or result['status']=='checkpointed' else 2
    if is_lock and args.rovib_command == "qc-campaign":
        from matrix_rovib import advance_qc_campaign, build_physical_lam_producer
        source=args.configuration.resolve()
        config=json.loads(source.read_text())
        if config.pop("schema",None)!="matrix.lock.qc_campaign_request.v1":
            raise ValueError("unsupported QC campaign request")
        for request,key in ((config["fit_request"],"producer"),(config["qc_request"],"producer_specification")):
            request[key]=build_physical_lam_producer(request[key],base_directory=source.parent).to_specification()
        result=advance_qc_campaign(args.directory,config)
        print(f"LOCK QC campaign: {result['status']} ({len(result['rounds'])} batches)")
        return 0 if result["status"] in {"target_reached","budget_exhausted","no_informative_candidates","awaiting_QC"} else 2
    if is_lock and args.rovib_command == "qc-cycle":
        from matrix_rovib import prepare_qc_cycle, collect_qc_cycle, refine_qc_pes_cycle, apply_qc_prior
        if args.qc_cycle_command == "prepare":
            source = args.request.resolve()
            request = json.loads(source.read_text())
            if request.pop("schema", None) != "matrix.lock.qc_cycle_request.v1":
                raise ValueError("unsupported QC cycle request")
            from matrix_rovib import build_physical_lam_producer
            request["producer_specification"] = build_physical_lam_producer(
                request["producer_specification"], base_directory=source.parent).to_specification()
            path = prepare_qc_cycle(args.directory, **request)
            print(f"Prepared LOCK GDV cycle: {path}")
            return 0
        if args.qc_cycle_command == "collect":
            result = collect_qc_cycle(args.cycle)
            print(f"LOCK QC cycle: {result['status']} ({len(result.get('missing', []))} missing)")
            return 0 if result["status"] == "collected" else 2
        if bool(args.fit_request) != bool(args.request_out):
            parser.error("--fit-request and --request-out must be supplied together")
        result = refine_qc_pes_cycle(args.cycle, output=args.out)
        if args.fit_request:
            request = apply_qc_prior(json.loads(args.fit_request.read_text()), result)
            args.request_out.parent.mkdir(parents=True, exist_ok=True)
            args.request_out.write_text(json.dumps(request, indent=2, allow_nan=False) + "\n")
        print(f"Refined LOCK QC PES: chi-square {result['qc_chi_square_before']:.6g} -> {result['qc_chi_square_after']:.6g}")
        return 0
    if is_lock and args.rovib_command == "project":
        from matrix_rovib import (
            create_staged_project,
            promote_staged_project,
            promotion_assessment,
            read_staged_project,
            record_stage_result,
            write_staged_project,
        )

        def read_object(path: Path):
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError(f"JSON object required: {path}")
            return value

        command = args.lock_project_command
        if command == "create":
            project = create_staged_project(
                name=args.name,
                molecular_identity=read_object(args.identity),
                artifact_chain_sha256=args.artifact_chain_sha256,
            )
            target = args.out
        elif command == "record":
            project = record_stage_result(
                read_staged_project(args.project),
                stage=args.stage,
                artifacts=read_object(args.artifacts),
                evidence=read_object(args.evidence),
                state_registry=read_object(args.state_registry),
                parameter_registry=read_object(args.parameter_registry),
                assignment_registry=(
                    None if args.assignment_registry is None
                    else read_object(args.assignment_registry)
                ),
            )
            target = args.out or args.project
        elif command == "promote":
            project = promote_staged_project(
                read_staged_project(args.project), target_stage=args.to
            )
            target = args.out or args.project
        elif command == "status":
            project = read_staged_project(args.project)
            next_stage = {"explore": "refine", "refine": "validate", "validate": None}[
                project["current_stage"]
            ]
            status = {
                "schema": "matrix.lock.staged_project_status.v1",
                "project": str(args.project),
                "current_stage": project["current_stage"],
                "assessment": (
                    None if next_stage is None
                    else promotion_assessment(project, target_stage=next_stage)
                ),
            }
            rendered = json.dumps(status, indent=2) + "\n"
            if args.out is None:
                print(rendered, end="")
            else:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(rendered, encoding="utf-8")
                print(f"Wrote LOCK project status: {args.out}")
            return 0
        else:
            return UNHANDLED
        write_staged_project(target, project)
        print(f"Wrote LOCK {project['current_stage']} project: {target}")
        return 0
    if is_lock and args.rovib_command == "tunneling":
        if args.tunneling_command in {"esalc-scan", "sonic-scan"}:
            from matrix_dvr import ESALCScanRequest, run_esalc_scan

            result_path = run_esalc_scan(
                ESALCScanRequest(
                    repo_root=root,
                    oracle_xyzin=args.oracle_xyzin,
                    coordinates=tuple(args.esalc_coordinate),
                    outdir=args.outdir,
                    backend=args.backend,
                    charge=args.charge,
                    multiplicity=args.multiplicity,
                    step=args.step,
                    points_each_side=args.points_each_side,
                    boundary=args.boundary,
                    torsional_symmetry_order=args.torsional_symmetry_order,
                    nuclear_spin_weights=tuple(args.nuclear_spin_weights),
                    workers=args.workers,
                    execution_backend=args.execution_backend,
                    multimode=args.multimode,
                    resume=not args.no_resume,
                    adaptive=args.adaptive,
                    interpolation_factor=args.interpolation_factor,
                    vibin=args.vibin,
                    remote_host=args.remote_host,
                    multimode_surface=args.multimode_surface,
                )
            )
            print(f"ESALC tunneling scan result: {result_path}")
            if args.solve_lock:
                from matrix_rovib import LOCKWorkflowRequest, run_lock_workflow

                scan_result = json.loads(result_path.read_text(encoding="utf-8"))
                surface_path = scan_result.get("lock_surface")
                if not isinstance(surface_path, str):
                    raise RuntimeError(
                        f"ESALC scan did not produce a usable LOCK surface: {surface_path!r}"
                    )
                workflow = run_lock_workflow(
                    LOCKWorkflowRequest(
                        surface=Path(surface_path),
                        outdir=args.outdir / "lock",
                        j_max=args.lock_j_max,
                        lam_states=args.lock_lam_states,
                        levels_per_j=args.lock_levels_per_j,
                        dipole_au=(
                            None
                            if args.lock_dipole is None
                            else tuple(float(value) for value in args.lock_dipole)
                        ),
                        temperature_K=args.lock_temperature_k,
                        maximum_lam_state=args.lock_maximum_lam_state,
                    )
                )
                print(
                    f"LOCK workflow result: {workflow.manifest} "
                    f"(transitions={workflow.transition_count})"
                )
            return 0
        if args.tunneling_command == "from-json":
            from matrix_dvr import run_tunneling_request, tunneling_request_from_json

            request = tunneling_request_from_json(args.request, repo_root=root)
            result_path = run_tunneling_request(request, timeout=args.timeout)
            print(f"Meyer-Caminati tunneling result: {result_path}")
            return 0
        if args.tunneling_command != "run":
            return UNHANDLED
        from matrix_dvr import TunnelingRequest, run_tunneling_request

        if args.workers < 1:
            raise ValueError("--workers must be at least 1")
        request = TunnelingRequest(
            repo_root=root,
            input_path=args.log,
            outdir=args.outdir,
            figdir=args.figdir or (args.outdir / "figures"),
            prefix=args.prefix,
            boundary=args.boundary,
            solver=args.solver,
            levels=args.levels,
            compute_rotconst=not args.no_rotconst,
            label_cremer_pople=not args.no_cremer_pople,
            check_only=args.check_only,
            workers=args.workers,
            oracle_xyzin=args.oracle_xyzin,
            esalc_coordinates=tuple(args.esalc_coordinate),
        )
        result_path = run_tunneling_request(request, timeout=args.timeout)
        print(f"Meyer-Caminati tunneling result: {result_path}")
        print(f"solver={args.solver} workers={args.workers} outdir={args.outdir}")
        return 0
    if is_lock and args.rovib_command == "summarize":
        from matrix_rovib import rovib_summary_lines, summarize_xyzin

        print("\n".join(rovib_summary_lines(summarize_xyzin(args.xyzin))))
        return 0
    if is_lock and args.rovib_command == "operator-manifest":
        from matrix_rovib import (
            compile_operator_manifest,
            operator_manifest_audit,
            operator_manifest_from_xyzin,
            read_rotational_section,
            rotational_primitive_registry,
        )

        if args.reference_j < 0:
            raise ValueError("--reference-j must be nonnegative")
        rotational = read_rotational_section(args.xyzin)
        manifest = operator_manifest_from_xyzin(args.xyzin)
        primitives = rotational_primitive_registry(
            args.reference_j,
            rotational.representation or "Ir",
            rotational.watson_reduction or "S",
        )
        compiled = compile_operator_manifest(manifest, primitives)
        audit = operator_manifest_audit(manifest, primitives, compiled=compiled)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        args.audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote LOCK operator manifest: {args.out} "
            f"({len(manifest['terms'])} terms, profile={manifest['profile']})"
        )
        print(f"Wrote LOCK operator audit: {args.audit}")
        return 0
    if is_lock and args.rovib_command == "morpheus-handoff":
        from matrix_rovib import build_morpheus_handoff, write_morpheus_handoff

        request = json.loads(args.request.read_text(encoding="utf-8"))
        result = build_morpheus_handoff(request, base_directory=args.request.parent)
        write_morpheus_handoff(args.out, result)
        print(
            f"Wrote LOCK-to-MORPHEUS observations: {args.out} "
            f"({len(result['isotopologues'])} isotopologues)"
        )
        return 0
    if is_lock and args.rovib_command == "rotational":
        from matrix_rovib import analyze_rotational_state

        result = analyze_rotational_state(
            args.xyzin,
            report=not args.no_report or args.out is not None,
            report_path=args.out,
            include_vibrational_analysis=not args.no_vibrational_analysis,
            coriolis_threshold_cm1=args.coriolis_threshold_cm1,
        )
        print(
            "Computed rotational state: "
            f"A/B/C(e)={result.equilibrium_MHz[0]:.8g}/"
            f"{result.equilibrium_MHz[1]:.8g}/{result.equilibrium_MHz[2]:.8g} MHz, "
            f"rotor={result.rotational.rotor_type}, sigma={result.rotational.symmetry_number}"
        )
        if result.report is not None:
            print(f"Wrote rotational report: {result.report}")
        for warning in result.warnings:
            print(f"WARNING: {warning}", file=sys.stderr)
        return 0
    if is_lock and args.rovib_command == "vibin":
        from matrix_rovib import vibin_from_xyzin_fchk

        result = vibin_from_xyzin_fchk(
            args.xyzin,
            args.fchk,
            workdir=args.workdir,
            project_TR=not args.no_project_tr,
            update_vibrational_section=not args.no_update_vibrational,
        )
        print(
            "Built rovib vibin: "
            f"{result.vibin} (nvib={result.data.nvib}, "
            f"imag_like={result.n_imag_like})"
        )
        return 0
    if is_lock and args.rovib_command == "coriolis":
        from matrix_rovib import (
            append_coriolis_to_vibin,
            compute_coriolis_from_xyzin,
            coriolis_report_lines,
        )

        result = compute_coriolis_from_xyzin(
            args.xyzin,
            vibin=args.vibin,
            Geff_thr_cm1=args.threshold_cm1,
            only_upper=not args.all_pairs,
        )
        text = "\n".join(coriolis_report_lines(result))
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
            print(f"Wrote Coriolis report: {args.out}")
        else:
            print(text)
        if args.append_vibin:
            vibin_path = args.vibin or (args.xyzin.parent / "vibin")
            append_coriolis_to_vibin(vibin_path, result)
            print(f"Appended Coriolis block: {vibin_path}")
        return 0
    if is_lock and args.rovib_command == "qcent":
        from matrix_rovib import append_qcent_to_vibin, compute_qcent_from_xyzin, qcent_report_lines

        result = compute_qcent_from_xyzin(args.xyzin, vibin=args.vibin)
        text = "\n".join(qcent_report_lines(result))
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
            print(f"Wrote QCENT report: {args.out}")
        else:
            print(text)
        if args.append_vibin:
            vibin_path = args.vibin or (args.xyzin.parent / "vibin")
            append_qcent_to_vibin(vibin_path, result)
            print(f"Appended QCENT block: {vibin_path}")
        return 0
    if is_lock and args.rovib_command == "one-mode":
        from matrix_gaussian import probe_gaussian_one_mode, write_gaussian_one_mode_json

        result = probe_gaussian_one_mode(
            args.log,
            args.fchk,
            mode=args.mode,
            qmax=args.qmax,
            nq=args.nq,
            axis=args.axis,
            quartic_cm1=args.quartic_cm1,
            basis_size=args.basis_size,
        )
        if args.out is not None:
            write_gaussian_one_mode_json(args.out, result)
            print(f"Wrote Gaussian one-mode diagnostic: {args.out}")
        else:
            print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        return 0
    if is_lock and args.rovib_command == "import-external":
        from matrix_rovib import promote_external_rovib_payload

        result = promote_external_rovib_payload(args.payload, args.xyzin)
        print(
            f"Imported external rovib payload ({result.source}): {args.xyzin}; "
            f"quartic={len(result.quartic_distortion_MHz)}, "
            f"sextic={len(result.sextic_distortion_MHz)}, alpha={len(result.alpha_rows_MHz)}"
        )
        return 0
    if is_lock and args.rovib_command in {"rotor-input", "wmsrot-input"}:
        from matrix_rovib import (
            LOCKRotorInputOptions,
            lock_rotor_input_text_from_xyzin,
            write_lock_rotor_input,
        )

        options = LOCKRotorInputOptions(
            j_min=args.j_min,
            j_max=args.j_max,
            auto_estimate_j_range=args.auto_estimate_j_range,
            reduction=args.reduction,
        )
        if args.out is not None:
            out = write_lock_rotor_input(args.xyzin, args.out, options=options)
            print(f"Wrote LOCK compatibility input: {out}")
        else:
            print(lock_rotor_input_text_from_xyzin(args.xyzin, options=options), end="")
        return 0
    if is_lock and args.rovib_command in {"rotor-spectrum", "wmsrot-run"}:
        from matrix_rovib import (
            LOCKRotorSimulationOptions,
            write_lock_rotor_spectrum_outputs,
        )

        options = LOCKRotorSimulationOptions(
            j_min=args.j_min,
            j_max=args.j_max,
            intensity_cut=args.intensity_cut,
            reduction=args.reduction,
            a_type=not args.no_a_type,
            b_type=not args.no_b_type,
            c_type=not args.no_c_type,
        )
        result = write_lock_rotor_spectrum_outputs(
            args.xyzin,
            args.out,
            plot_path=args.plot,
            table_path=args.table,
            fwhm_MHz=args.fwhm_mhz,
            options=options,
            write_section=not args.no_write_section,
        )
        print(
            f"Wrote LOCK spectrum line list: {result.csv_path} "
            f"(transitions={len(result.transitions)})"
        )
        if result.plot_path is not None:
            print(f"Wrote rotational spectrum plot: {result.plot_path}")
        if result.table_path is not None:
            print(f"Wrote rotational spectrum table: {result.table_path}")
        if not args.no_write_section:
            print(f"Updated #ROTATIONAL_SPECTRUM: {args.xyzin}")
        return 0
    if is_lock and args.rovib_command == "fit-lam":
        from matrix_rovib import (
            fit_lam_assigned_spectrum,
            read_lam_rotation_surface,
            write_lam_rotation_surface,
        )

        request = json.loads(args.request.read_text(encoding="utf-8"))
        result = fit_lam_assigned_spectrum(read_lam_rotation_surface(args.surface), request)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result.to_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        write_lam_rotation_surface(args.fitted_surface, result.surface)
        print(
            f"Wrote LOCK LAM fit: {args.out} "
            f"(status={result.payload['status']}, "
            f"rms={result.payload['metrics']['rms_residual_MHz']:.6g} MHz)"
        )
        return 0 if result.payload["success"] else 2
    if is_lock and args.rovib_command == "fit-global":
        from matrix_rovib import (
            SpinHyperfineModel,
            external_field_transitions,
            fit_global_assigned_spectra,
            native_rotor_parameters_from_section,
            read_rotational_section,
            read_spin_hyperfine_model,
            read_spin_hyperfine_section,
        )

        request_path = args.request.resolve()
        request = json.loads(request_path.read_text(encoding="utf-8"))
        if request.get("schema") == "matrix.lock.structure_pes_fit.v1":
            from matrix_rovib import fit_structure_pes_spectra
            from matrix_rovib import build_physical_lam_producer
            request["producer"] = build_physical_lam_producer(
                request["producer"], base_directory=request_path.parent).to_specification()
            result = fit_structure_pes_spectra(request)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"Wrote LOCK structural/PES fit: {args.out}")
            return 0 if result["success"] else 2
        if request.get("schema") == "matrix.lock.global_lam_spectral_fit.v1":
            from matrix_rovib import fit_global_lam_spectra, read_lam_rotation_surface
            surfaces = {}
            for item in request.get("systems", ()):
                name = str(item["name"])
                if name in surfaces:
                    raise ValueError(f"duplicate global LAM system: {name}")
                surface_path = Path(item["surface"])
                if not surface_path.is_absolute():
                    surface_path = request_path.parent / surface_path
                surfaces[name] = read_lam_rotation_surface(surface_path)
            result = fit_global_lam_spectra(surfaces, request)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"Wrote LOCK global LAM fit: {args.out} (status={result['status']})")
            return 0 if result["success"] else 2
        raw_systems = request.pop("systems", None)
        if not isinstance(raw_systems, list) or not raw_systems:
            raise ValueError("a global fit request requires a nonempty systems array")
        systems = {}
        for item in raw_systems:
            if not isinstance(item, dict) or "name" not in item or "xyzin" not in item:
                raise ValueError("each global fit system requires name and xyzin")
            name = str(item["name"])
            if name in systems:
                raise ValueError(f"duplicate global fit system: {name}")
            xyzin = Path(item["xyzin"])
            if not xyzin.is_absolute():
                xyzin = request_path.parent / xyzin
            section = read_rotational_section(xyzin)
            parameters = native_rotor_parameters_from_section(
                section, representation=str(item.get("representation", "Ir"))
            )
            if item.get("model") is not None:
                model_path = Path(item["model"])
                if not model_path.is_absolute():
                    model_path = request_path.parent / model_path
                model = read_spin_hyperfine_model(model_path)
            else:
                try:
                    model = read_spin_hyperfine_section(xyzin)
                except ValueError as exc:
                    if not str(exc).startswith("missing #SPIN_HYPERFINE section"):
                        raise
                    model = SpinHyperfineModel()
            systems[name] = (parameters, model)
        result = fit_global_assigned_spectra(systems, request)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        metrics = result["metrics"]
        print(
            f"Wrote LOCK global fit: {args.out} (status={result['status']}, "
            f"systems={metrics['system_count']}, rms={metrics['rms_residual_MHz']:.6g} MHz)"
        )
        return 0 if result["success"] else 2
    if is_lock and args.rovib_command == "fit-effective":
        from matrix_rovib import (
            fit_effective_hamiltonian,
            read_effective_fit_request,
            read_effective_model,
            write_effective_fit_result,
        )

        result = fit_effective_hamiltonian(
            read_effective_model(args.model), read_effective_fit_request(args.request)
        )
        write_effective_fit_result(args.out, result)
        if args.fitted_model is not None:
            args.fitted_model.parent.mkdir(parents=True, exist_ok=True)
            args.fitted_model.write_text(
                json.dumps(result["fitted_model"], indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        metrics = result["metrics"]
        print(
            f"Wrote LOCK effective-Hamiltonian fit: {args.out} "
            f"(kind={result['model_kind']}, lines={metrics['observation_count']}, "
            f"rms={metrics['rms_residual_MHz']:.6g} MHz)"
        )
        return 0 if result["success"] else 2
    if is_lock and args.rovib_command == "fit":
        from dataclasses import replace
        import re
        import shutil

        from matrix_rovib import (
            SpinHyperfineModel,
            build_simple_fit_request,
            fit_assigned_spectrum,
            native_rotor_parameters_from_section,
            read_assigned_spectrum,
            read_rotational_section,
            read_spin_hyperfine_model,
            read_spin_hyperfine_section,
            write_rotational_section,
            write_spectral_fit_catalog_csv,
            write_spectral_fit_diagnostics_plot,
            write_spectral_fit_result,
            write_spin_hyperfine_section,
        )

        section = read_rotational_section(args.xyzin)
        parameters = native_rotor_parameters_from_section(
            section, representation=args.representation
        )
        if args.model is not None:
            model = read_spin_hyperfine_model(args.model)
        else:
            try:
                model = read_spin_hyperfine_section(args.xyzin)
            except ValueError as exc:
                if not str(exc).startswith("missing #SPIN_HYPERFINE section"):
                    raise
                model = SpinHyperfineModel()
        observations = read_assigned_spectrum(args.lines, format=args.format)
        vary = [name for token in args.vary for name in re.split(r"[,;\s]+", token.strip()) if name]
        request = build_simple_fit_request(
            observations,
            vary,
            parameters,
            model,
            loss=args.loss,
            outlier_threshold=args.outlier_threshold,
        )
        if args.request_out is not None:
            args.request_out.parent.mkdir(parents=True, exist_ok=True)
            args.request_out.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
        result = fit_assigned_spectrum(parameters, model, request)
        output = write_spectral_fit_result(args.out, result)
        if args.catalog is not None:
            write_spectral_fit_catalog_csv(args.catalog, result)
        if args.plot is not None:
            write_spectral_fit_diagnostics_plot(args.plot, result)
        if args.fitted_xyzin is not None:
            target = args.fitted_xyzin.resolve()
            if target != args.xyzin.resolve():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(args.xyzin, target)
            write_rotational_section(
                target,
                replace(
                    section,
                    A_MHz=result.parameters.A_MHz,
                    B_MHz=result.parameters.B_MHz,
                    C_MHz=result.parameters.C_MHz,
                    quartic_distortion_MHz=result.parameters.quartic_MHz,
                    sextic_distortion_MHz=result.parameters.sextic_MHz,
                    constant_source="LOCK spectral fit",
                ),
            )
            write_spin_hyperfine_section(target, result.model)
        metrics = result.payload["metrics"]
        print(
            f"Wrote LOCK fit: {output} (status={result.payload['status']}, "
            f"lines={metrics['observation_count']}, rms={metrics['rms_residual_MHz']:.6g} MHz, "
            f"outliers={metrics['outlier_count']})"
        )
        return 0 if result.payload["success"] else 2
    if is_lock and args.rovib_command == "fit-spectrum":
        from dataclasses import replace
        import shutil

        from matrix_rovib import (
            SpinHyperfineModel,
            fit_assigned_spectrum,
            native_rotor_parameters_from_section,
            read_rotational_section,
            read_spectral_fit_request,
            read_spin_hyperfine_model,
            read_spin_hyperfine_section,
            write_spectral_fit_result,
            write_spectral_fit_catalog_csv,
            write_spectral_fit_diagnostics_plot,
            write_spin_hyperfine_model,
            write_spin_hyperfine_section,
            write_rotational_section,
        )

        rotational_section = read_rotational_section(args.xyzin)
        parameters = native_rotor_parameters_from_section(
            rotational_section, representation=args.representation
        )
        if args.model is not None:
            model = read_spin_hyperfine_model(args.model)
        else:
            try:
                model = read_spin_hyperfine_section(args.xyzin)
            except ValueError as exc:
                if not str(exc).startswith("missing #SPIN_HYPERFINE section"):
                    raise
                model = SpinHyperfineModel()
        result = fit_assigned_spectrum(parameters, model, read_spectral_fit_request(args.request))
        output = write_spectral_fit_result(args.out, result)
        if args.catalog is not None:
            write_spectral_fit_catalog_csv(args.catalog, result)
        if args.plot is not None:
            write_spectral_fit_diagnostics_plot(args.plot, result)
        if args.fitted_model is not None:
            write_spin_hyperfine_model(args.fitted_model, result.model)
        if args.fitted_xyzin is not None:
            fitted_xyzin = args.fitted_xyzin.resolve()
            if fitted_xyzin != args.xyzin.resolve():
                fitted_xyzin.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(args.xyzin, fitted_xyzin)
            write_rotational_section(
                fitted_xyzin,
                replace(
                    rotational_section,
                    A_MHz=result.parameters.A_MHz,
                    B_MHz=result.parameters.B_MHz,
                    C_MHz=result.parameters.C_MHz,
                    quartic_distortion_MHz=result.parameters.quartic_MHz,
                    sextic_distortion_MHz=result.parameters.sextic_MHz,
                    constant_source="LOCK spectral fit",
                ),
            )
            write_spin_hyperfine_section(fitted_xyzin, result.model)
        metrics = result.payload["metrics"]
        rank = result.payload["identifiability"]["data"]["rank"]
        print(
            f"Wrote LOCK spectral fit: {output} "
            f"(status={result.payload['status']}, lines={metrics['observation_count']}, "
            f"parameters={metrics['free_parameter_count']}, data-rank={rank}, "
            f"rms={metrics['rms_residual_MHz']:.6g} MHz)"
        )
        return 0 if result.payload["success"] else 2
    if is_lock and args.rovib_command == "spin-hyperfine":
        from matrix_rovib import (
            native_rotor_parameters_from_section,
            read_rotational_section,
            read_spin_hyperfine_model,
            read_spin_hyperfine_section,
            read_lam_rotation_surface,
            solve_lam_rotation,
            solve_spin_hyperfine_lam_rotation,
            solve_spin_hyperfine_rotor,
            spin_hyperfine_lam_transitions,
            spin_hyperfine_transitions,
            write_spin_hyperfine_result,
        )

        if args.n_min < 0 or args.n_max < args.n_min:
            raise ValueError("LOCK requires 0 <= --n-min <= --n-max")
        parameters = native_rotor_parameters_from_section(
            read_rotational_section(args.xyzin),
            representation=args.representation,
        )
        model = (
            read_spin_hyperfine_section(args.xyzin)
            if args.model is None
            else read_spin_hyperfine_model(args.model)
        )
        assembly_backend = None if args.assembly_backend == "auto" else args.assembly_backend
        diagonalizer_backend = (
            None if args.diagonalizer_backend == "auto" else args.diagonalizer_backend
        )
        if args.lam_surface is None:
            if args.dipole_au is not None:
                raise ValueError("--dipole-au requires --lam-surface")
            result = solve_spin_hyperfine_rotor(
                parameters,
                model,
                n_values=range(args.n_min, args.n_max + 1),
                f_max=args.f_max,
                levels_per_f=args.levels_per_f,
                assembly_backend=assembly_backend,
                diagonalizer_backend=diagonalizer_backend,
                workers=args.workers,
            )
            transitions = (
                spin_hyperfine_transitions(
                    result,
                    args.dipole_debye,
                    temperature_K=args.temperature_k,
                    intensity_cut=args.intensity_cut,
                )
                if args.dipole_debye is not None
                else ()
            )
        else:
            if args.dipole_debye is not None:
                raise ValueError("use --dipole-au with --lam-surface")
            surface = read_lam_rotation_surface(args.lam_surface)
            lam_result = solve_lam_rotation(
                surface,
                j_values=range(args.n_min, args.n_max + 1),
                lam_state_count=args.lam_states,
                representation=args.representation,
                centrifugal_distortion=parameters,
                level_count=args.lam_levels_per_n,
                assembly_backend=assembly_backend,
                diagonalizer_backend=diagonalizer_backend,
                workers=args.workers,
            )
            result = solve_spin_hyperfine_lam_rotation(
                surface,
                lam_result,
                model,
                f_max=args.f_max,
                levels_per_f=args.levels_per_f,
                assembly_backend=assembly_backend,
                diagonalizer_backend=diagonalizer_backend,
                workers=args.workers,
            )
            transitions = (
                spin_hyperfine_lam_transitions(
                    surface,
                    lam_result,
                    result,
                    dipole_au=args.dipole_au,
                    temperature_K=args.temperature_k,
                    intensity_cut=args.intensity_cut,
                )
                if surface.dipole_au is not None or args.dipole_au is not None
                else ()
            )
        output = write_spin_hyperfine_result(
            args.out,
            result,
            model_path=args.model,
            rotational_path=args.xyzin,
            lam_surface_path=args.lam_surface,
            transitions=transitions,
        )
        assembly = sorted({block.assembly_backend for block in result.blocks})
        diagonalizers = sorted({block.diagonalizer_backend for block in result.blocks})
        print(
            f"Wrote LOCK spin/hyperfine levels: {output} "
            f"(N={args.n_min}..{args.n_max}, blocks={len(result.blocks)}, "
            f"lines={len(transitions)}, assembly={','.join(assembly)}, "
            f"diagonalizer={','.join(diagonalizers)})"
        )
        return 0
    if is_lock and args.rovib_command == "predict":
        from matrix_rovib import (
            predictive_catalog_from_fit,
            read_spectral_fit_result,
            write_predictive_catalog,
            write_predictive_catalog_csv,
        )

        result = predictive_catalog_from_fit(
            read_spectral_fit_result(args.fit_result),
            dipole_debye=args.dipole_debye,
            maximum_N=args.n_max,
            temperature_K=args.temperature_k,
            completeness_maximum_N=args.completeness_n_max,
            intensity_cut=args.intensity_cut,
            assembly_backend=None if args.assembly_backend == "auto" else args.assembly_backend,
            diagonalizer_backend=(
                None if args.diagonalizer_backend == "auto" else args.diagonalizer_backend
            ),
            workers=args.workers,
        )
        output = write_predictive_catalog(args.out, result)
        if args.csv is not None:
            write_predictive_catalog_csv(args.csv, result)
        completeness = result.payload["partition_function"]["completeness_fraction"]
        print(
            f"Wrote LOCK predictive catalog: {output} "
            f"(lines={result.payload['line_count']}, Q completeness={completeness:.6f})"
        )
        return 0
    if is_lock and args.rovib_command == "contracted-rovib":
        from matrix_rovib import (
            contracted_rovib_transitions,
            read_contracted_rovib_model,
            solve_contracted_rovib,
            write_contracted_rovib_lines,
            write_contracted_rovib_result,
        )

        if args.j_min < 0 or args.j_max < args.j_min:
            raise ValueError("LOCK requires 0 <= --j-min <= --j-max")
        result = solve_contracted_rovib(
            read_contracted_rovib_model(args.model),
            j_values=range(args.j_min, args.j_max + 1),
            levels_per_j=args.levels_per_j,
        )
        output = write_contracted_rovib_result(args.out, result)
        rows = []
        if args.lines is not None:
            rows = contracted_rovib_transitions(
                result,
                temperature_K=args.temperature_k,
                intensity_cut=args.intensity_cut,
            )
            write_contracted_rovib_lines(args.lines, rows)
        print(
            f"Wrote LOCK contracted rovibrational levels: {output} "
            f"(J={args.j_min}..{args.j_max}, states={len(result.model.states)}, lines={len(rows)})"
        )
        return 0
    if is_lock and args.rovib_command == "fields":
        from matrix_rovib import (
            SpinHyperfineModel,
            external_field_model_from_spin_result,
            external_field_transitions,
            noncollinear_field_transitions,
            native_rotor_parameters_from_section,
            read_rotational_section,
            read_spin_hyperfine_model,
            read_spin_hyperfine_section,
            solve_external_fields,
            solve_noncollinear_external_fields,
            solve_spin_hyperfine_rotor,
            write_external_field_model,
            write_external_field_result,
            write_noncollinear_field_result,
            write_external_field_transitions,
        )

        if args.n_min < 0 or args.n_max < args.n_min:
            raise ValueError("LOCK requires 0 <= --n-min <= --n-max")
        parameters = native_rotor_parameters_from_section(read_rotational_section(args.xyzin))
        if args.model is not None:
            spin_model = read_spin_hyperfine_model(args.model)
        else:
            try:
                spin_model = read_spin_hyperfine_section(args.xyzin)
            except ValueError as exc:
                if not str(exc).startswith("missing #SPIN_HYPERFINE section"):
                    raise
                spin_model = SpinHyperfineModel()
        field_free = solve_spin_hyperfine_rotor(
            parameters, spin_model, n_values=range(args.n_min, args.n_max + 1)
        )
        field_model = external_field_model_from_spin_result(
            field_free, args.dipole_debye, electron_g=args.electron_g
        )
        if args.field_model_out is not None:
            write_external_field_model(args.field_model_out, field_model)
        vector_fields = (
            args.electric_field_vector_v_cm is not None or args.magnetic_field_vector_t is not None
        )
        if vector_fields:
            electric_vector = args.electric_field_vector_v_cm or (
                0.0,
                0.0,
                args.electric_field_v_cm,
            )
            magnetic_vector = args.magnetic_field_vector_t or (0.0, 0.0, args.magnetic_field_t)
            result = solve_noncollinear_external_fields(
                field_model,
                electric_field_V_cm=electric_vector,
                magnetic_field_T=magnetic_vector,
            )
            output = write_noncollinear_field_result(args.out, result)
        else:
            result = solve_external_fields(
                field_model,
                electric_field_V_cm=args.electric_field_v_cm,
                magnetic_field_T=args.magnetic_field_t,
            )
            output = write_external_field_result(args.out, result)
        lines = []
        if args.lines is not None:
            lines = (
                noncollinear_field_transitions(
                    result,
                    polarization_lab=args.polarization,
                    temperature_K=args.temperature_k,
                )
                if vector_fields
                else external_field_transitions(result, temperature_K=args.temperature_k)
            )
            write_external_field_transitions(args.lines, lines)
        if vector_fields:
            print(
                f"Wrote LOCK non-collinear external-field levels: {output} "
                f"(dimension={len(result.basis)}, lines={len(lines)})"
            )
        else:
            print(
                f"Wrote LOCK external-field levels: {output} "
                f"(M_F blocks={len(result.blocks)}, E={args.electric_field_v_cm:g} V/cm, "
                f"B={args.magnetic_field_t:g} T, lines={len(lines)})"
            )
        return 0
    if is_lock and args.rovib_command == "rovibronic":
        from matrix_rovib import (
            read_rovibronic_model,
            rovibronic_transitions,
            solve_rovibronic,
            write_rovibronic_result,
        )

        two_j_min, two_j_max = round(2 * args.j_min), round(2 * args.j_max)
        if (
            args.j_min < 0
            or args.j_max < args.j_min
            or not math.isclose(2 * args.j_min, two_j_min, abs_tol=1.0e-10)
            or not math.isclose(2 * args.j_max, two_j_max, abs_tol=1.0e-10)
        ):
            raise ValueError(
                "rovibronic J limits must be nonnegative integer or half-integer values"
            )
        result = solve_rovibronic(
            read_rovibronic_model(args.model),
            two_j_values=range(two_j_min, two_j_max + 1),
            levels_per_block=args.levels_per_block,
        )
        output = write_rovibronic_result(args.out, result)
        lines = []
        if args.lines is not None:
            lines = rovibronic_transitions(result, temperature_K=args.temperature_k)
            args.lines.parent.mkdir(parents=True, exist_ok=True)
            with args.lines.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(lines[0]) if lines else ())
                if lines:
                    writer.writeheader()
                    writer.writerows(lines)
        print(
            f"Wrote LOCK rovibronic levels: {output} "
            f"(J={args.j_min:g}..{args.j_max:g}, blocks={len(result.blocks)}, lines={len(lines)})"
        )
        return 0
    if is_lock and args.rovib_command == "variational-rovibronic":
        from matrix_rovib import (
            read_variational_rovibronic_model,
            solve_variational_rovibronic,
            variational_rovibronic_transitions,
            write_variational_rovibronic_result,
        )

        model = read_variational_rovibronic_model(args.model)
        two_j_min, two_j_max = round(2 * args.j_min), round(2 * args.j_max)
        if (
            args.j_min < 0
            or args.j_max < args.j_min
            or not math.isclose(2 * args.j_min, two_j_min, abs_tol=1.0e-10)
            or not math.isclose(2 * args.j_max, two_j_max, abs_tol=1.0e-10)
            or (two_j_min & 1) != (model.two_S & 1)
            or (two_j_max & 1) != (model.two_S & 1)
        ):
            raise ValueError(
                "variational rovibronic J limits must be valid integer/half-integer values "
                "with the electron-spin parity"
            )
        result = solve_variational_rovibronic(
            model,
            two_j_values=range(two_j_min, two_j_max + 1, 2),
            levels_per_block=args.levels_per_block,
            diagonalizer_backend=(
                None if args.diagonalizer_backend == "auto" else args.diagonalizer_backend
            ),
            assembly_backend=args.assembly_backend,
            matrix_free_threshold=args.matrix_free_threshold,
        )
        output = write_variational_rovibronic_result(args.out, result, model_path=args.model)
        lines = []
        if args.lines is not None:
            lines = variational_rovibronic_transitions(
                result,
                temperature_K=args.temperature_k,
                intensity_cut=args.intensity_cut,
            )
            args.lines.parent.mkdir(parents=True, exist_ok=True)
            with args.lines.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(lines[0]) if lines else ())
                if lines:
                    writer.writeheader()
                    writer.writerows(lines)
        maximum_residual = max(
            (float(block.residual_norms_MHz.max(initial=0.0)) for block in result.blocks),
            default=0.0,
        )
        print(
            f"Wrote LOCK variational rovibronic levels: {output} "
            f"(J={args.j_min:g}..{args.j_max:g}, blocks={len(result.blocks)}, "
            f"max residual={maximum_residual:.3g} MHz, lines={len(lines)})"
        )
        return 0
    if is_lock and args.rovib_command == "fit-calpgm":
        from matrix_rovib import run_calpgm_blind_fit, write_calpgm_fit_result

        result = run_calpgm_blind_fit(
            args.parameter_file,
            args.line_file,
            executable=args.spfit,
            validation_above_MHz=args.validation_above_mhz,
            timeout=args.timeout,
        )
        output = write_calpgm_fit_result(args.out, result)
        print(
            f"Wrote LOCK CALPGM qualification: {output} "
            f"(training RMS={result['training']['rms_residual_MHz']:.6g} MHz, "
            f"validation RMS={result['validation']['rms_residual_MHz']:.6g} MHz)"
        )
        return 0
    if is_lock and args.rovib_command == "inspect-calpgm":
        from matrix_rovib import inspect_calpgm_project

        expected = {}
        if args.parameter_sha256:
            expected["parameters"] = args.parameter_sha256
        if args.line_sha256:
            expected["lines"] = args.line_sha256
        result = inspect_calpgm_project(
            args.parameter_file, args.line_file, expected_sha256=expected,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        inventory = result["model"]["operator_inventory"]
        line_summary = result.get("lines", {})
        print(
            f"Wrote LOCK CALPGM project manifest: {args.out} "
            f"(operators={inventory['parameter_count']}, "
            f"transitions={line_summary.get('transition_count', 0)})"
        )
        return 0
    if is_lock and args.rovib_command == "map-calpgm":
        from matrix_rovib import read_calpgm_aggregate_map

        result = read_calpgm_aggregate_map(args.fit_file)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(
            f"Wrote LOCK CALPGM aggregate map: {args.out} "
            f"(states={result['unique_state_count']}, rows={len(result['entries'])})"
        )
        return 0
    if is_lock and args.rovib_command == "native-calpgm":
        import numpy as np

        from matrix_rovib import (
            EigensolverWorkspace,
            calpgm_transition_catalog,
            calpgm_spin_twice_from_model,
            read_calpgm_aggregate_map,
            read_calpgm_parameters,
            read_eigensolver_workspace,
            solve_calpgm_native,
            write_calpgm_native_result,
            write_calpgm_native_catalog,
            write_eigensolver_workspace,
        )

        workspace = (
            read_eigensolver_workspace(args.checkpoint)
            if args.checkpoint is not None and args.checkpoint.is_file()
            else EigensolverWorkspace()
        )
        model = read_calpgm_parameters(args.parameter_file)
        spinful = bool(calpgm_spin_twice_from_model(model))
        if spinful:
            if args.fit_file is None:
                raise ValueError("spinful native CALPGM solving requires --fit-file")
            if args.f_max is None or args.f_min < 0 or args.f_max < args.f_min:
                raise ValueError("native CALPGM F limits are invalid")
            aggregate_map = read_calpgm_aggregate_map(args.fit_file)
            block_arguments = {
                "F_values": range(args.f_min, args.f_max + 1),
                "aggregate_map": aggregate_map,
            }
            block_label = f"F={args.f_min}..{args.f_max}"
        else:
            if args.j_max is None or args.j_min < 0 or args.j_max < args.j_min:
                raise ValueError("native CALPGM J limits are invalid")
            block_arguments = {"J_values": range(args.j_min, args.j_max + 1)}
            block_label = f"J={args.j_min}..{args.j_max}"
        result = solve_calpgm_native(
            model,
            **block_arguments,
            levels_per_block=args.levels_per_block,
            workers=args.workers,
            matrix_free_threshold=args.matrix_free_threshold,
            factorized_backend=args.factorized_backend,
            workspace=workspace,
            n_max=args.n_max,
        )
        output = write_calpgm_native_result(args.out, result)
        if args.checkpoint is not None:
            write_eigensolver_workspace(args.checkpoint, workspace)
        line_count = 0
        if args.lines is not None:
            if args.dipole_debye is None:
                raise ValueError("--lines requires --dipole-debye")
            lines = calpgm_transition_catalog(
                result,
                dipole_debye=args.dipole_debye,
                temperature_K=args.temperature_k,
                intensity_cut=args.intensity_cut,
            )
            write_calpgm_native_catalog(
                args.lines,
                lines,
                dipole_debye=args.dipole_debye,
                temperature_K=args.temperature_k,
            )
            line_count = len(lines)
        maximum_residual = max(
            (
                float(np.max(block.residual_norms_MHz, initial=0.0))
                for block in result.blocks
            ),
            default=0.0,
        )
        print(
            f"Wrote native LOCK CALPGM blocks: {output} "
            f"({block_label}, blocks={len(result.blocks)}, "
            f"lines={line_count}, max residual={maximum_residual:.3g} MHz)"
        )
        return 0
    if is_lock and args.rovib_command == "fit-calpgm-native":
        from matrix_rovib import (
            calpgm_spin_twice_from_model,
            fit_calpgm_native,
            read_calpgm_aggregate_map,
            read_calpgm_parameters,
        )

        request = json.loads(args.request.read_text(encoding="utf-8"))
        model = read_calpgm_parameters(args.parameter_file)
        aggregate_map = None
        if calpgm_spin_twice_from_model(model):
            if args.fit_file is None:
                raise ValueError("spinful native CALPGM fitting requires --fit-file")
            aggregate_map = read_calpgm_aggregate_map(args.fit_file)
        result = fit_calpgm_native(
            model,
            request,
            checkpoint=args.checkpoint,
            aggregate_map=aggregate_map,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote native LOCK CALPGM fit: {args.out} "
            f"(status={result['status']}, normalized RMS={result['normalized_rms']:.6g})"
        )
        return 0
    if is_lock and args.rovib_command == "qm-seed":
        from matrix_rovib import (
            build_qm_seeded_lam_request,
            read_qm_seed,
            write_qm_seeded_request,
        )

        observations_payload = json.loads(args.observations.read_text(encoding="utf-8"))
        observations = (
            observations_payload.get("observations", ())
            if isinstance(observations_payload, dict)
            else observations_payload
        )
        if not isinstance(observations, list):
            raise ValueError("QM-seeded observations must be an array or an observations object")
        result = build_qm_seeded_lam_request(
            read_qm_seed(args.seed),
            observations,
            lam_states=args.lam_states,
            validation_fraction=args.validation_fraction,
            workers=args.workers,
        )
        output = write_qm_seeded_request(args.out, result)
        validation_count = sum(row["role"] == "validation" for row in result["observations"])
        print(
            f"Wrote LOCK QM-seeded refinement: {output} "
            f"(variables={len(result['variables'])}, validation lines={validation_count})"
        )
        return 0
    if is_lock and args.rovib_command == "coupled":
        from matrix_rovib import (
            SpinHyperfineModel,
            native_rotor_parameters_from_section,
            read_lam_rotation_surface,
            read_rotational_section,
            read_spin_hyperfine_model,
            read_spin_hyperfine_section,
            solve_unified_lock,
            write_unified_lock_result,
            write_external_field_transitions,
        )

        if args.n_min < 0 or args.n_max < args.n_min:
            raise ValueError("LOCK requires 0 <= --n-min <= --n-max")
        rotor = native_rotor_parameters_from_section(read_rotational_section(args.xyzin))
        if args.model is not None:
            spin_model = read_spin_hyperfine_model(args.model)
        else:
            try:
                spin_model = read_spin_hyperfine_section(args.xyzin)
            except ValueError as exc:
                if not str(exc).startswith("missing #SPIN_HYPERFINE section"):
                    raise
                spin_model = SpinHyperfineModel()
        result = solve_unified_lock(
            read_lam_rotation_surface(args.surface),
            rotor,
            spin_model,
            n_values=range(args.n_min, args.n_max + 1),
            lam_state_count=args.lam_states,
            levels_per_n=args.levels_per_n,
            levels_per_f=args.levels_per_f,
            dipole_au=args.dipole_au,
            electric_field_V_cm=args.electric_field_v_cm,
            magnetic_field_T=args.magnetic_field_t,
            electron_g=args.electron_g,
            spin_matrix_free=args.spin_matrix_free,
            workers=args.workers,
        )
        output = write_unified_lock_result(args.out, result)
        lines = []
        if args.lines is not None:
            lines = external_field_transitions(
                result.external_fields, temperature_K=args.temperature_k
            )
            write_external_field_transitions(args.lines, lines)
        print(
            f"Wrote unified LOCK levels: {output} "
            f"(LAM={result.contraction['lam_state_count']}, "
            f"field-free={result.contraction['field_free_state_count']}, "
            f"M_F blocks={result.contraction['m_f_block_count']}, lines={len(lines)})"
        )
        return 0
    if is_lock and args.rovib_command == "lam-rotation":
        from matrix_rovib import (
            lam_rotation_transitions,
            native_rotor_parameters_from_section,
            read_lam_rotation_surface,
            read_rotational_section,
            solve_lam_rotation,
            write_lam_rotation_result,
        )

        if args.j_min < 0 or args.j_max < args.j_min:
            raise ValueError("LOCK requires 0 <= --j-min <= --j-max")
        surface = read_lam_rotation_surface(args.surface)
        distortion = None
        if args.rotational_xyzin is not None:
            distortion = native_rotor_parameters_from_section(
                read_rotational_section(args.rotational_xyzin),
                representation=args.representation,
            )
        result = solve_lam_rotation(
            surface,
            j_values=range(args.j_min, args.j_max + 1),
            lam_state_count=args.lam_states,
            representation=args.representation,
            include_geometric_potential=not args.no_geometric_potential,
            primitive_basis=args.primitive_basis,
            fourier_cutoffs=(None if args.fourier_cutoffs is None else
                tuple(None if value == -1 else value for value in args.fourier_cutoffs)),
            k_contraction_states=args.k_contraction_states,
            cut_product_count=args.cut_product_count,
            reuse_conjugate_sectors=args.reuse_conjugate_sectors,
            centrifugal_distortion=distortion,
            level_count=args.levels_per_j,
            assembly_backend=None if args.assembly_backend == "auto" else args.assembly_backend,
            diagonalizer_backend=(
                None if args.diagonalizer_backend == "auto" else args.diagonalizer_backend
            ),
            workers=args.workers,
        )
        output = write_lam_rotation_result(args.out, result, surface_path=args.surface)
        print(
            f"Wrote LOCK coupled levels: {output} "
            f"(J={args.j_min}..{args.j_max}, LAM states={args.lam_states}, "
            f"assembly={','.join(result.assembly_backends)}, "
            f"diagonalizer={','.join(result.diagonalizer_backends)})"
        )
        if args.lines is not None:
            rows = lam_rotation_transitions(
                surface,
                result,
                dipole_au=args.dipole,
                maximum_lam_parent=args.maximum_lam_state,
                temperature_K=args.temperature_k,
            )
            args.lines.parent.mkdir(parents=True, exist_ok=True)
            with args.lines.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
                if rows:
                    writer.writeheader()
                    writer.writerows(rows)
            print(f"Wrote LOCK transition line list: {args.lines} (transitions={len(rows)})")
        return 0
    if is_lock and args.rovib_command == "workflow":
        from matrix_rovib import LOCKWorkflowRequest, run_lock_workflow

        workflow = run_lock_workflow(
            LOCKWorkflowRequest(
                surface=args.surface,
                outdir=args.outdir,
                j_min=args.j_min,
                j_max=args.j_max,
                lam_states=args.lam_states,
                levels_per_j=args.levels_per_j,
                representation=args.representation,
                primitive_basis=args.primitive_basis,
                fourier_cutoffs=(None if args.fourier_cutoffs is None else
                    tuple(None if value == -1 else value for value in args.fourier_cutoffs)),
                k_contraction_states=args.k_contraction_states,
                cut_product_count=args.cut_product_count,
                reuse_conjugate_sectors=args.reuse_conjugate_sectors,
                dipole_au=(
                    None if args.dipole is None else tuple(float(value) for value in args.dipole)
                ),
                temperature_K=args.temperature_k,
                maximum_lam_state=args.maximum_lam_state,
                rotational_xyzin=args.rotational_xyzin,
                assembly_backend=args.assembly_backend,
                diagonalizer_backend=args.diagonalizer_backend,
                workers=args.workers,
            )
        )
        print(
            f"LOCK workflow result: {workflow.manifest} "
            f"(transitions={workflow.transition_count}, "
            f"assembly={','.join(workflow.assembly_backends)}, "
            f"diagonalizer={','.join(workflow.diagonalizer_backends)})"
        )
        return 0
    if is_lock and args.rovib_command == "vib-spectrum":
        from matrix_rovib import VibrationalSpectrumOptions, write_vibrational_spectrum_outputs

        if args.source == "hybrid" and args.level2_xyzin is None:
            print("rovib vib-spectrum --source hybrid requires --level2-xyzin", file=sys.stderr)
            return 2
        options = VibrationalSpectrumOptions(
            fwhm_cm1=args.fwhm_cm1,
            step_cm1=args.step_cm1,
            lineshape=args.lineshape,
            normalize=not args.no_normalize,
        )
        spectrum = write_vibrational_spectrum_outputs(
            args.xyzin,
            csv_path=args.csv,
            plot_path=args.plot,
            peaks_path=args.peaks,
            level2_xyzin=args.level2_xyzin,
            mode_match_csv_path=args.mode_match_csv,
            observable=args.observable,
            source=args.source,
            min_mode_overlap=args.min_mode_overlap,
            options=options,
        )
        outputs = [f"CSV: {args.csv}"]
        if args.plot is not None:
            outputs.append(f"plot: {args.plot}")
        if args.peaks is not None:
            outputs.append(f"peaks: {args.peaks}")
        if args.mode_match_csv is not None:
            outputs.append(f"mode matches: {args.mode_match_csv}")
        print(
            f"Wrote {spectrum.source} {spectrum.observable} spectrum "
            f"({len(spectrum.peaks)} peaks, {len(spectrum.x_cm1)} points): " + ", ".join(outputs)
        )
        return 0
    if is_lock and args.rovib_command == "vib-compare":
        from matrix_rovib import (
            VibrationalSpectrumOptions,
            write_vibrational_spectrum_comparison_outputs,
        )

        if "hybrid" in {args.first_source, args.second_source} and args.second_xyzin is None:
            print(
                "rovib vib-compare with source=hybrid requires a second xyzin file", file=sys.stderr
            )
            return 2
        options = VibrationalSpectrumOptions(
            fwhm_cm1=args.fwhm_cm1,
            step_cm1=args.step_cm1,
            lineshape=args.lineshape,
            normalize=not args.no_normalize,
        )
        comparison = write_vibrational_spectrum_comparison_outputs(
            args.xyzin,
            csv_path=args.csv,
            plot_path=args.plot,
            second_xyzin=args.second_xyzin,
            observable=args.observable,
            first_source=args.first_source,
            second_source=args.second_source,
            options=options,
            mirror_second=False if args.no_mirror_second else None,
            min_mode_overlap=args.min_mode_overlap,
            mode_match_csv_path=args.mode_match_csv,
        )
        outputs = [f"CSV: {args.csv}"]
        if args.plot is not None:
            outputs.append(f"plot: {args.plot}")
        if args.mode_match_csv is not None:
            outputs.append(f"mode matches: {args.mode_match_csv}")
        mirror = "mirrored" if comparison.mirror_second else "not mirrored"
        second_file = args.second_xyzin if args.second_xyzin is not None else args.xyzin
        print(
            f"Wrote {args.observable} comparison "
            f"({args.xyzin} {args.first_source} vs {second_file} {args.second_source}, "
            f"second {mirror}): " + ", ".join(outputs)
        )
        return 0
    if is_lock and args.rovib_command == "nist-ir":
        from matrix_rovib import fetch_nist_ir_gas_phase_csv

        result = fetch_nist_ir_gas_phase_csv(
            args.identifier,
            args.out,
            index=args.index,
            timeout=args.timeout,
        )
        if result.status != "downloaded":
            print(result.message, file=sys.stderr)
            return 3
        print(f"{result.message}: {result.csv_path}")
        return 0
    if is_lock and args.rovib_command == "dos":
        from matrix_rovib import direct_vibrational_dos_from_xyzin

        out = args.out or (args.xyzin.parent / "dos_vib.dat")
        result = direct_vibrational_dos_from_xyzin(
            args.xyzin,
            vmax=args.vmax,
            emax_cm1=args.emax,
            emin_cm1=args.emin,
            bin_cm1=args.bin_cm1,
            ncap=args.ncap,
            t_k=args.temperature,
            out=out,
            q_out=args.q_out,
            number_out=args.number_out,
            cache_path=(
                None if args.no_cache else (args.cache or args.xyzin.parent / "dos_cache.json")
            ),
        )
        print(
            f"Wrote vibrational DOS: {result.path} (bins={len(result.bins_logg)}, "
            f"Q_vib={result.Q_vib:.8g}, TS={int(result.is_transition_state)}, "
            f"cache_hit={int(result.cache_hit)})"
        )
        if result.q_path is not None:
            print(f"Wrote vibrational Q(T): {result.q_path}")
        if result.number_path is not None:
            print(f"Wrote cumulative vibrational states: {result.number_path}")
        return 0
    if is_lock and args.rovib_command == "dos-rovib":
        from matrix_rovib import rovib_pipeline

        result = rovib_pipeline(
            args.xyzin,
            vib_dos=args.vib_dos,
            out=args.out,
            rot_out=args.rot_out,
            q_out=args.q_out,
            number_out=args.number_out,
            emax_rot=args.emax_rot,
            jmax=args.jmax,
        )
        print(f"Wrote rovibrational DOS: {result.dos_rovib}")
        if result.q_path is not None:
            print(f"Wrote rovib Q(T): {result.q_path} (Q={result.Q_rovib:.8g})")
        if result.number_path is not None:
            print(f"Wrote cumulative rovibrational states: {result.number_path}")
        return 0
    if args.command == "thermo":
        from matrix_thermo import run_thermo_on_xyzin

        result = run_thermo_on_xyzin(
            args.xyzin,
            report=not args.no_report or args.out is not None,
            report_path=args.out,
            write_section=not args.no_write_section,
            cutoff_cm1=args.cutoff_cm1,
            keep_low_positive=args.keep_low_positive,
        )
        total = result.total
        q_text = "" if total is None or total.Q_dimless is None else f", Q={total.Q_dimless:.8g}"
        print(f"Ran MATRIX Thermo: {args.xyzin}{q_text}")
        if args.out is not None:
            print(f"Wrote thermo report: {args.out}")
        elif not args.no_report:
            print(f"Wrote thermo report: {args.xyzin.parent / 'thermo.report'}")
        if not args.no_write_section:
            print(f"Updated #THERMO: {args.xyzin}")
        return 0
    if args.command == "kinetics" and args.kinetics_command == "master-equation":
        from matrix_kinetics.master_equation import run_file

        if args.xyzin.suffix.lower() != ".xyzin" or (args.out is not None and args.out.suffix.lower() != ".xyzin"):
            raise ValueError("master-equation input and output use the shared .xyzin format")
        target = args.out or args.xyzin
        result = run_file(args.xyzin, target)
        print(f"Master equation: {len(result['rows'])} conditions; updated #MASTER_EQUATION: {target}")
        return 0
    if args.command == "kinetics" and args.kinetics_command == "single":
        from matrix_kinetics import run_single_reaction

        stem = args.reaction_id.strip() or "R1"
        outdir = args.reactant_xyzin.parent
        result = run_single_reaction(
            args.reactant_xyzin,
            args.transition_state_xyzin,
            reactant_dos=args.reactant_dos,
            transition_state_dos=args.ts_dos,
            barrier_cm1=args.barrier_cm1,
            barrier_reference=args.barrier_reference,
            temperature_K=args.temperature,
            network_id=args.network_id,
            reaction_id=stem,
            reactant_id=args.reactant_id,
            transition_state_id=args.ts_id,
            product_id=args.product_id,
            path_degeneracy=args.path_degeneracy,
            tunneling_model=args.tunneling,
            imaginary_frequency_cm1=args.imaginary_frequency_cm1,
            rrkm_csv=args.rrkm_out or (outdir / f"{stem}.rrkm.csv"),
            manifest=args.manifest or (outdir / f"{args.network_id}.kinetics.json"),
            report=args.report or (outdir / f"{stem}.kinetics.report"),
            write_section=not args.no_write_section,
        )
        print(
            f"TST/RRKM {result.reaction.reaction_id}: "
            f"T={result.temperature_K:.6g} K, k_TST={result.k_tst_s1:.12e} s^-1, "
            f"RRKM points={len(result.rrkm)}"
        )
        print(f"Wrote RRKM table: {result.rrkm_csv}")
        print(f"Wrote kinetics network: {result.manifest_path}")
        print(f"Wrote kinetics report: {result.report_path}")
        if not args.no_write_section:
            print(f"Updated #KINETICS: {args.reactant_xyzin}")
        return 0
    if args.command == "kinetics" and args.kinetics_command in {
        "collision",
        "gorin",
        "nonadiabatic",
    }:
        from dataclasses import asdict
        from matrix_kinetics import (
            gorin_capture_rate,
            hard_sphere_collision_rate,
            nonadiabatic_tst_rate,
        )

        if args.kinetics_command == "collision":
            result = hard_sphere_collision_rate(
                args.mass_a_amu,
                args.mass_b_amu,
                args.radius_a_angstrom,
                args.radius_b_angstrom,
                args.temperature,
                convention=args.convention,
            )
        elif args.kinetics_command == "gorin":
            result = gorin_capture_rate(args.mass_a_amu, args.mass_b_amu, args.c6, args.temperature)
        else:
            result = nonadiabatic_tst_rate(
                args.reduced_mass_amu,
                args.spin_orbit_cm1,
                args.gradient_difference_ha_angstrom,
                args.crossing_energy_cm1,
                args.q_mecp,
                args.q_reactants,
                args.temperature,
            )
        print(json.dumps(asdict(result), indent=2, sort_keys=True))
        return 0
    if args.command == "gf":
        from matrix_gf import (
            format_gf_scaling_preview,
            gf_scaling_preview_from_xyzin,
            run_gf_report_from_fchk,
            run_xyzin_gf_report_from_engine_hessian,
            run_xyzin_gf_report_from_hessian_input,
            run_xyzin_gf_report_from_fchk,
            run_xyzin_gf_report_from_xyzin,
            write_csv_tables,
            write_gf_ped_section_from_report,
        )

        if args.scale_preview:
            if args.xyzin is None:
                raise ValueError("gf --scale-preview needs --xyzin with a frozen #GIC section")
            preview = gf_scaling_preview_from_xyzin(
                args.xyzin,
                scale_path=args.scale_file,
                scale_records=tuple(args.scale),
                scale_class_records=tuple(args.scale_class),
            )
            print(format_gf_scaling_preview(preview))
            return 0

        if args.xyzin is None:
            if args.fchk is None or args.hessian_file is not None:
                raise ValueError("gf needs --fchk alone, or --xyzin with a Hessian source")
            report = run_gf_report_from_fchk(args.fchk)
            prefix = "gf"
            source_kind = "fchk"
            source_path = args.fchk
        elif args.hessian_file is not None:
            if args.fchk is not None:
                raise ValueError("use either --fchk or --hessian-file for gf, not both")
            if not args.hessian_engine:
                raise ValueError("gf --hessian-file needs --hessian-engine")
            if args.write_hessian_section:
                from matrix_qm import (
                    cartesian_hessian_section_from_hessian_input,
                    hessian_input_from_engine,
                    write_cartesian_hessian_section_atomic,
                )

                hessian_input = hessian_input_from_engine(
                    args.hessian_engine,
                    args.hessian_file,
                    grd=args.hessian_cfour_grd,
                    output=(
                        args.hessian_xtb_output
                        if args.hessian_engine == "xtb"
                        else args.hessian_cfour_output
                    ),
                    geometry=args.hessian_xtb_geometry,
                    spectrum=args.hessian_xtb_spectrum,
                    input_path=args.hessian_pyscf_input,
                )
                report = run_xyzin_gf_report_from_hessian_input(
                    hessian_input,
                    args.hessian_file,
                    args.xyzin,
                    hessian_source=f"{args.hessian_engine}-hessian {args.hessian_file}",
                    scale_path=args.scale_file,
                    scale_records=tuple(args.scale),
                    scale_class_records=tuple(args.scale_class),
                    local=args.local,
                    force_threshold=args.force_threshold,
                    block_by_irrep=args.symmetry_blocks,
                    subtract_electrostatic=args.subtract_electrostatic,
                    subtract_uff_vdw=args.subtract_uff_vdw,
                    nonbonded_14_scale=args.nonbonded_14_scale,
                    large_amplitude_frequency_cutoff_cm=(args.large_amplitude_frequency_cutoff_cm),
                    large_amplitude_frequency_model=args.large_amplitude_frequency_model,
                    cv_correction=args.cv_correction,
                    cv_correction_sigma_scale=args.cv_correction_sigma_scale,
                    cv_correction_threshold=args.cv_correction_threshold,
                )
                write_cartesian_hessian_section_atomic(
                    args.xyzin,
                    cartesian_hessian_section_from_hessian_input(
                        hessian_input,
                        source=f"{args.hessian_engine}-hessian {args.hessian_file}",
                    ),
                )
            else:
                report = run_xyzin_gf_report_from_engine_hessian(
                    args.hessian_engine,
                    args.hessian_file,
                    args.xyzin,
                    cfour_grd=args.hessian_cfour_grd,
                    cfour_output=args.hessian_cfour_output,
                    xtb_geometry=args.hessian_xtb_geometry,
                    xtb_spectrum=args.hessian_xtb_spectrum,
                    xtb_output=args.hessian_xtb_output,
                    pyscf_input=args.hessian_pyscf_input,
                    scale_path=args.scale_file,
                    scale_records=tuple(args.scale),
                    scale_class_records=tuple(args.scale_class),
                    local=args.local,
                    force_threshold=args.force_threshold,
                    block_by_irrep=args.symmetry_blocks,
                    subtract_electrostatic=args.subtract_electrostatic,
                    subtract_uff_vdw=args.subtract_uff_vdw,
                    nonbonded_14_scale=args.nonbonded_14_scale,
                    large_amplitude_frequency_cutoff_cm=(args.large_amplitude_frequency_cutoff_cm),
                    large_amplitude_frequency_model=args.large_amplitude_frequency_model,
                    cv_correction=args.cv_correction,
                    cv_correction_sigma_scale=args.cv_correction_sigma_scale,
                    cv_correction_threshold=args.cv_correction_threshold,
                )
            prefix = "gic_gf"
            source_kind = str(args.hessian_engine)
            source_path = args.hessian_file
        elif args.fchk is None:
            report = run_xyzin_gf_report_from_xyzin(
                args.xyzin,
                scale_path=args.scale_file,
                scale_records=tuple(args.scale),
                scale_class_records=tuple(args.scale_class),
                local=args.local,
                force_threshold=args.force_threshold,
                block_by_irrep=args.symmetry_blocks,
                subtract_electrostatic=args.subtract_electrostatic,
                subtract_uff_vdw=args.subtract_uff_vdw,
                nonbonded_14_scale=args.nonbonded_14_scale,
                large_amplitude_frequency_cutoff_cm=args.large_amplitude_frequency_cutoff_cm,
                large_amplitude_frequency_model=args.large_amplitude_frequency_model,
                cv_correction=args.cv_correction,
                cv_correction_sigma_scale=args.cv_correction_sigma_scale,
                cv_correction_threshold=args.cv_correction_threshold,
            )
            prefix = "gic_gf"
            source_kind = "xyzin"
            source_path = args.xyzin
        else:
            report = run_xyzin_gf_report_from_fchk(
                args.fchk,
                args.xyzin,
                scale_path=args.scale_file,
                scale_records=tuple(args.scale),
                scale_class_records=tuple(args.scale_class),
                local=args.local,
                force_threshold=args.force_threshold,
                block_by_irrep=args.symmetry_blocks,
                subtract_electrostatic=args.subtract_electrostatic,
                subtract_uff_vdw=args.subtract_uff_vdw,
                nonbonded_14_scale=args.nonbonded_14_scale,
                large_amplitude_frequency_cutoff_cm=args.large_amplitude_frequency_cutoff_cm,
                large_amplitude_frequency_model=args.large_amplitude_frequency_model,
                cv_correction=args.cv_correction,
                cv_correction_sigma_scale=args.cv_correction_sigma_scale,
                cv_correction_threshold=args.cv_correction_threshold,
            )
            prefix = "gic_gf"
            source_kind = "fchk"
            source_path = args.fchk
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report.text + "\n", encoding="utf-8")
            print(f"Wrote TRINITY harmonic report: {args.out}")
        else:
            print(report.text)
        if args.csv_dir is not None:
            written = write_csv_tables(report, args.csv_dir, prefix=prefix)
            print(f"Wrote TRINITY harmonic CSV tables: {len(written)} files in {args.csv_dir}")
        if args.xyzin is not None and not args.no_write_section:
            write_gf_ped_section_from_report(
                args.xyzin,
                report,
                source_kind=source_kind,
                source_path=source_path,
                report_path=args.out,
                csv_dir=args.csv_dir,
            )
            print(f"Updated #GF_PED: {args.xyzin}")
        return 0
    if args.command == "vpt2-vci":
        from matrix_vpt2_vci import (
            NormalModeQFFFitConfig,
            VCIOptions,
            collect_vpt2_vci_outputs_from_xyzin,
            refresh_vpt2_vci_section,
            load_force_field,
            run_vpt2_vci_report,
            vpt2_vci_output_summary_lines,
            vpt2_vci_section_from_run,
            write_csv_tables,
            write_vpt2_vci_manifest,
            write_vpt2_vci_section,
            fit_normal_mode_qff_from_zaff,
            write_indexed_qff,
            write_normal_mode_qff_result,
            solve_hdcpt2,
        )

        if args.collect is not None:
            snapshot = (
                collect_vpt2_vci_outputs_from_xyzin(args.collect)
                if args.no_write
                else refresh_vpt2_vci_section(args.collect)
            )
            print("\n".join(vpt2_vci_output_summary_lines(snapshot)))
            if not args.no_write:
                print(f"Updated #VPT2_VCI: {args.collect}")
            return 0

        zaff_fit = None
        if args.zaff_force_field is not None:
            if args.zaff_xyzin is None:
                raise ValueError("--zaff-force-field requires --zaff-xyzin")
            zaff_fit = fit_normal_mode_qff_from_zaff(
                args.zaff_xyzin,
                args.zaff_force_field,
                config=NormalModeQFFFitConfig(
                    amplitude=args.zaff_fit_amplitude,
                    training_pairs=args.zaff_fit_pairs,
                    holdout_pairs=args.zaff_holdout_pairs,
                    seed=args.zaff_fit_seed,
                    workers=args.zaff_fit_workers,
                ),
            )
            qff = zaff_fit.force_field
            qff_output = args.zaff_qff_out
            fit_json = args.zaff_fit_json
            if args.run_dir is not None:
                qff_output = qff_output or (args.run_dir / "zaff_normal_mode.qff")
                fit_json = fit_json or (args.run_dir / "zaff_normal_mode_fit.json")
            if qff_output is not None:
                print(f"QFF: {write_indexed_qff(zaff_fit, qff_output)}")
            if fit_json is not None:
                print(f"fit: {write_normal_mode_qff_result(zaff_fit, fit_json)}")
            print(json.dumps(zaff_fit.diagnostics.to_dict(), indent=2, sort_keys=True))
            if args.zaff_fit_only:
                return 0
        else:
            if args.zaff_fit_only:
                raise ValueError("--zaff-fit-only requires --zaff-force-field")
            qff = load_force_field(
                fchk_path=args.fchk, qff_path=args.qff_file, xyzin_path=args.xyzin
            )
        if args.pt2_model == "hdcpt2":
            result = solve_hdcpt2(
                qff, harmonic_modes=tuple(mode - 1 for mode in args.harmonic_mode)
            )
            lines = ["HDCPT2 on canonical MATRIX QFF", "Mode  Harmonic(cm-1)  Fundamental(cm-1)"]
            lines.extend(
                f"{i + 1:4d} {harmonic:15.6f} {fundamental:19.6f}"
                for i, (harmonic, fundamental) in enumerate(
                    zip(result.harmonic_frequencies_cm, result.fundamentals_cm)
                )
            )
            report_text = "\n".join(lines) + "\n"
            report_path = args.out or (
                args.run_dir / "hdcpt2.report" if args.run_dir is not None else None
            )
            if report_path is None:
                print(report_text, end="")
            else:
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(report_text, encoding="utf-8")
                print(f"HDCPT2 report: {report_path}")
            csv_dir = args.csv_dir or args.run_dir
            if csv_dir is not None:
                csv_dir.mkdir(parents=True, exist_ok=True)
                with (csv_dir / "hdcpt2_fundamentals.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as stream:
                    writer = csv.writer(stream)
                    writer.writerow(
                        ("mode", "harmonic_cm-1", "fundamental_cm-1", "overtone_residual_cm-1")
                    )
                    writer.writerows(
                        (
                            i + 1,
                            result.harmonic_frequencies_cm[i],
                            result.fundamentals_cm[i],
                            result.overtone_residuals_cm[i],
                        )
                        for i in range(len(result.fundamentals_cm))
                    )
                with (csv_dir / "hdcpt2_x_matrix.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as stream:
                    writer = csv.writer(stream)
                    writer.writerow(
                        ("mode", *(str(i + 1) for i in range(len(result.fundamentals_cm))))
                    )
                    writer.writerows((i + 1, *row) for i, row in enumerate(result.x_matrix_cm))
                print(f"HDCPT2 CSV tables: {csv_dir}")
            return 0
        report = run_vpt2_vci_report(
            qff,
            max_quanta=args.max_quanta,
            roots=args.roots,
            options=VCIOptions(),
            vci_method=args.vci_method,
        )
        report_path = args.out
        csv_dir = args.csv_dir
        run_dir = args.run_dir
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            report_path = report_path or (run_dir / "vpt2_vci.report")
            csv_dir = csv_dir or run_dir
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(report.text + "\n", encoding="utf-8")
            print(f"Wrote VPT2/VCI report: {report_path}")
        else:
            print(report.text)
        written_csv: dict[str, Path] = {}
        if csv_dir is not None:
            written_csv = write_csv_tables(report, csv_dir)
            print(f"Wrote VPT2/VCI CSV tables: {len(written_csv)} files in {csv_dir}")
        outputs = {}
        if report_path is not None:
            outputs["report"] = report_path
        outputs.update(
            {
                key.removesuffix(".csv").replace("mode_contributions", "mode_contributions"): path
                for key, path in written_csv.items()
            }
        )
        manifest_path = None
        source_kind, source_path = _vpt2_vci_source(args)
        if run_dir is not None:
            manifest_path = write_vpt2_vci_manifest(
                run_dir=run_dir,
                inputs={source_kind: source_path} if source_path is not None else {},
                outputs=outputs,
                max_quanta=args.max_quanta,
                roots=args.roots,
                vci_method=args.vci_method,
                source_kind=source_kind,
                status="complete" if "comparison" in outputs and "report" in outputs else "partial",
            )
            outputs["manifest"] = manifest_path
            print(f"manifest: {manifest_path}")
        if args.xyzin is not None and args.xyzin.exists() and outputs:
            status = "complete" if "comparison" in outputs and "report" in outputs else "partial"
            write_vpt2_vci_section(
                args.xyzin,
                vpt2_vci_section_from_run(
                    source_kind=source_kind,
                    source_path=source_path,
                    run_dir=run_dir,
                    report_path=report_path,
                    csv_dir=csv_dir,
                    manifest_path=manifest_path,
                    max_quanta=args.max_quanta,
                    roots=args.roots,
                    vci_method=args.vci_method,
                    outputs=outputs,
                    status=status,
                ),
            )
            print(f"Updated #VPT2_VCI: {args.xyzin}")
        return 0
    if args.command == "hybrid-vibrations":
        import numpy as np

        from matrix_chem import read_geometry
        from matrix_chem import read_xyzin_geometry
        from matrix_gaussian import (
            read_gaussian_fchk,
            read_gaussian_fchk_geometry,
            read_gaussian_fundamentals,
            write_gaussian_select_anharmonic_input,
        )
        from matrix_vpt2_vci import (
            PathModeSelectionSettings,
            VariationalBand,
            assemble_hybrid_spectrum,
            centered_path_tangent,
            select_path_mode_block,
        )

        fchk = read_gaussian_fchk(args.fchk)
        reference = read_gaussian_fchk_geometry(args.fchk)
        harmonic = np.asarray(fchk.harmonic_frequencies_cm, dtype=float)
        dimension = 3 * reference.natoms
        if harmonic.size < 1 or fchk.normal_modes.size != harmonic.size * dimension:
            raise ValueError(
                "the FCHK must contain a complete harmonic frequency and normal-mode block"
            )
        modes = np.asarray(fchk.normal_modes, dtype=float).reshape((len(harmonic), dimension))
        tangents: list[np.ndarray] = []
        path_pairs: list[dict[str, str]] = []
        for lower_path, upper_path in args.path_pair:
            lower = (
                read_xyzin_geometry(lower_path)
                if lower_path.suffix.casefold() == ".xyzin"
                else read_geometry(lower_path)
            )
            upper = (
                read_xyzin_geometry(upper_path)
                if upper_path.suffix.casefold() == ".xyzin"
                else read_geometry(upper_path)
            )
            if lower.atoms != reference.atoms or upper.atoms != reference.atoms:
                raise ValueError(
                    "every path geometry must preserve the FCHK atom count, identity and order"
                )
            tangents.append(
                centered_path_tangent(
                    lower.coordinates_angstrom,
                    upper.coordinates_angstrom,
                    reference.coordinates_angstrom,
                    fchk.masses_amu,
                )
            )
            path_pairs.append({"lower": str(lower_path), "upper": str(upper_path)})
        selection = select_path_mode_block(
            modes,
            np.asarray(tangents, dtype=float),
            fchk.masses_amu,
            settings=PathModeSelectionSettings(
                minimum_principal_overlap=args.minimum_principal_overlap,
                minimum_projection_gap=args.minimum_projection_gap,
                maximum_active_projection=args.maximum_active_projection,
                minimum_tangent_singular_value=args.minimum_tangent_singular_value,
                maximum_mode_orthogonality_error=args.maximum_mode_orthogonality_error,
            ),
        )

        generated_input = None
        if args.gaussian_input is not None:
            if not args.checkpoint or not args.route:
                raise ValueError("--gaussian-input requires both --checkpoint and --route")
            generated_input = write_gaussian_select_anharmonic_input(
                args.gaussian_input,
                checkpoint=args.checkpoint,
                route=args.route,
                active_mode_indices=selection.active_mode_indices,
                mode_count=len(harmonic),
                processors=args.processors,
                memory=args.memory,
            )

        perturbative: dict[int, float] = {}
        fundamental_rows = ()
        if args.anharmonic_log is not None:
            fundamental_rows = read_gaussian_fundamentals(args.anharmonic_log, harmonic)
            path_modes = set(selection.path_mode_indices)
            active_modes = set(selection.active_mode_indices)
            wrongly_active = [
                row.internal_mode_index
                for row in fundamental_rows
                if row.internal_mode_index in path_modes and row.status == "active"
            ]
            wrongly_inactive = [
                row.internal_mode_index
                for row in fundamental_rows
                if row.internal_mode_index in active_modes and row.status != "active"
            ]
            if wrongly_active or wrongly_inactive:
                raise ValueError(
                    "Gaussian selective-anharmonic status is inconsistent with the accepted "
                    f"partition (path active={wrongly_active}, ordinary inactive={wrongly_inactive})"
                )
            perturbative = {
                row.internal_mode_index: row.fundamental_cm
                for row in fundamental_rows
                if row.internal_mode_index in active_modes
            }

        variational_bands: list[VariationalBand] = []
        if args.dvr_levels is not None:
            with args.dvr_levels.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            if not rows or "state" not in rows[0]:
                raise ValueError("DVR/VCI level CSV must contain a state column")
            energy_key = next(
                (
                    key
                    for key in ("energy_above_ground_cm-1", "energy_cm-1", "energy_cm")
                    if key in rows[0]
                ),
                None,
            )
            if energy_key is None:
                raise ValueError(
                    "DVR/VCI level CSV must contain energy_above_ground_cm-1, "
                    "energy_cm-1 or energy_cm"
                )
            levels = {int(row["state"]): float(row[energy_key]) for row in rows}
            transition_specs = args.variational_transition or ["0:1:path fundamental"]
            for specification in transition_specs:
                fields = specification.split(":", 2)
                if len(fields) < 2:
                    raise ValueError("--variational-transition must have LOWER:UPPER[:LABEL] form")
                lower_state, upper_state = int(fields[0]), int(fields[1])
                if lower_state not in levels or upper_state not in levels:
                    raise ValueError(
                        f"DVR/VCI levels do not contain transition {lower_state}:{upper_state}"
                    )
                label = fields[2].strip() if len(fields) == 3 else f"{lower_state}->{upper_state}"
                variational_bands.append(
                    VariationalBand(
                        label=label,
                        transition_cm=levels[upper_state] - levels[lower_state],
                        lower_state=lower_state,
                        upper_state=upper_state,
                    )
                )

        spectrum = None
        if fundamental_rows and variational_bands:
            spectrum = assemble_hybrid_spectrum(
                harmonic, perturbative, selection, variational_bands
            )
        payload: dict[str, object] = {
            "schema": "matrix.trinity.hybrid-vibrations.v1",
            "status": "complete" if spectrum is not None else "partitioned",
            "inputs": {
                "fchk": str(args.fchk),
                "path_pairs": path_pairs,
                "anharmonic_log": str(args.anharmonic_log) if args.anharmonic_log else None,
                "dvr_levels": str(args.dvr_levels) if args.dvr_levels else None,
            },
            "selection": {
                "path_mode_indices": list(selection.path_mode_indices),
                "active_mode_indices": list(selection.active_mode_indices),
                "projection_scores": selection.projection_scores.tolist(),
                "principal_overlaps": selection.principal_overlaps.tolist(),
                "projection_gap": selection.projection_gap,
                "maximum_active_projection": selection.maximum_active_projection,
                "mode_orthogonality_error": selection.mode_orthogonality_error,
                "tangent_rank": selection.tangent_rank,
                "criteria": {
                    "minimum_principal_overlap": selection.settings.minimum_principal_overlap,
                    "minimum_projection_gap": selection.settings.minimum_projection_gap,
                    "maximum_active_projection": selection.settings.maximum_active_projection,
                    "minimum_tangent_singular_value": selection.settings.minimum_tangent_singular_value,
                    "maximum_mode_orthogonality_error": selection.settings.maximum_mode_orthogonality_error,
                },
            },
            "generated_gaussian_input": str(generated_input) if generated_input else None,
            "ordinary_bands": (
                [
                    {
                        "mode_index": band.mode_index,
                        "harmonic_cm-1": band.harmonic_cm,
                        "fundamental_cm-1": band.fundamental_cm,
                        "treatment": band.treatment,
                        "path_projection": band.path_projection,
                    }
                    for band in spectrum.ordinary_modes
                ]
                if spectrum is not None
                else []
            ),
            "variational_bands": [
                {
                    "label": band.label,
                    "lower_state": band.lower_state,
                    "upper_state": band.upper_state,
                    "transition_cm-1": band.transition_cm,
                }
                for band in variational_bands
            ],
        }
        rendered = json.dumps(payload, indent=2, sort_keys=True)
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(rendered + "\n", encoding="utf-8")
        if args.csv is not None and spectrum is not None:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(
                    ("band", "mode_index", "lower_state", "upper_state", "value_cm-1", "treatment")
                )
                for band in spectrum.ordinary_modes:
                    writer.writerow(
                        (
                            f"mode {band.mode_index}",
                            band.mode_index,
                            "",
                            "",
                            band.fundamental_cm,
                            band.treatment,
                        )
                    )
                for band in spectrum.variational_bands:
                    writer.writerow(
                        (
                            band.label,
                            "",
                            band.lower_state,
                            band.upper_state,
                            band.transition_cm,
                            "variational",
                        )
                    )
        print(rendered)
        return 0
    if args.command == "dvr" and args.dvr_command == "prepare":
        import shlex

        from matrix_dvr import (
            DVRRequest,
            build_fortran_bridge_args,
            build_fortran_shell_command,
            build_path_analysis_args,
            dvr_section_from_request,
            is_fortran_solver,
            resolve_dvr_executable,
            write_dvr_manifest,
            write_dvr_section,
        )

        request = DVRRequest(
            repo_root=root,
            log_path=args.log,
            outdir=args.outdir,
            figdir=args.figdir or (args.outdir / "figures"),
            prefix=args.prefix,
            boundary=args.boundary,
            solver=args.solver,
            compute_rotconst=not args.no_rotconst,
            label_cremer_pople=not args.no_cremer_pople,
            check_only=args.check_only,
            workers=args.workers,
        )
        python_args = build_path_analysis_args(request)
        command = f"{shlex.quote(request.python_executable)} {shlex.join(python_args)}"
        manifest_args = python_args
        if is_fortran_solver(request.solver):
            bridge_args = build_fortran_bridge_args(request, resolve_dvr_executable(root))
            command = build_fortran_shell_command(request, python_args, bridge_args)
            manifest_args = [command]
        manifest = write_dvr_manifest(request, manifest_args)
        if args.xyzin is not None:
            write_dvr_section(
                args.xyzin,
                dvr_section_from_request(request, manifest_path=manifest),
            )
            print(f"Updated #DVR: {args.xyzin}")
        print(f"manifest: {manifest}")
        print(f"command: {command}")
        return 0
    if args.command == "dvr" and args.dvr_command == "run":
        from matrix_dvr import (
            DVRRequest,
            dvr_output_summary_lines,
            dvr_request_from_section,
            dvr_section_from_request,
            read_dvr_section,
            refresh_dvr_section,
            run_dvr_request,
            write_dvr_section,
        )

        if args.log is None:
            if args.xyzin is None:
                raise ValueError("dvr run needs LOG --outdir, or --xyzin containing #DVR")
            request = dvr_request_from_section(read_dvr_section(args.xyzin), repo_root=root)
        else:
            if args.outdir is None:
                raise ValueError("dvr run with LOG needs --outdir")
            request = DVRRequest(
                repo_root=root,
                log_path=args.log,
                outdir=args.outdir,
                figdir=args.figdir or (args.outdir / "figures"),
                prefix=args.prefix,
                boundary=args.boundary,
                solver=args.solver,
                compute_rotconst=not args.no_rotconst,
                label_cremer_pople=not args.no_cremer_pople,
                check_only=args.check_only,
                workers=args.workers,
            )

        result = run_dvr_request(request, timeout=args.timeout)
        print(f"manifest: {result.manifest_path}")
        print(f"status: {result.status}")
        if args.xyzin is not None:
            write_dvr_section(
                args.xyzin,
                dvr_section_from_request(
                    request,
                    manifest_path=result.manifest_path,
                    status=result.status,
                ),
            )
            snapshot = refresh_dvr_section(args.xyzin)
            print("\n".join(dvr_output_summary_lines(snapshot)))
            print(f"Updated #DVR: {args.xyzin}")
        return 0
    if args.command == "dvr" and args.dvr_command == "collect":
        from matrix_dvr import (
            collect_dvr_outputs_from_xyzin,
            dvr_output_summary_lines,
            refresh_dvr_section,
        )

        snapshot = (
            collect_dvr_outputs_from_xyzin(args.xyzin)
            if args.no_write
            else refresh_dvr_section(args.xyzin)
        )
        print("\n".join(dvr_output_summary_lines(snapshot)))
        if not args.no_write:
            print(f"Updated #DVR: {args.xyzin}")
        return 0
    return UNHANDLED
