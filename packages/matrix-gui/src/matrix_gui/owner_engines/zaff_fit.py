"""ARCHITECT executor for the Keymaker ZAFF fitting operation."""

from __future__ import annotations

from pathlib import Path

from matrix_architect import DiagonalHarmonicFitRequest, fit_diagonal_harmonic_zaff
from matrix_architect import StretchCoupledHarmonicFitRequest, fit_stretch_coupled_harmonic_zaff
from matrix_architect import GeminalCoupledHarmonicFitRequest, fit_geminal_coupled_harmonic_zaff
from matrix_architect.gfn2_residual import Gfn2ResidualFitRequest, fit_gfn2_residual_zaff
from matrix_architect.morse_cubic_refit import MorseCubicRefitRequest, refit_gfn2_zaff_morse_cubics
from matrix_architect import SparseCouplingFitRequest, fit_sparse_zaff_couplings
from matrix_architect import (
    B3lypMp2HessianCorpusRequest,
    XtbHessianCorpusRequest,
    XtbHessianScaleRequest,
    fit_b3lyp_mp2_hessian_corpus,
    fit_xtb_hessian_corpus,
    fit_xtb_hessian_scales,
)
from matrix_core import ACTIVE_GFN2_ZAFF_FIT_PROTOCOL_ID, load_keymaker_protocol_library


def _approved_protocol(identifier: str):
    manifest = load_keymaker_protocol_library().resolve(identifier)
    if manifest.status != "approved":
        raise RuntimeError(f"KEYMAKER protocol is not approved: {identifier}")
    return manifest


def execute_diagonal_harmonic_fit(
    *, hessian: Path, primitive_manifest: Path, cm5: Path, zaff_seed: Path,
    output: Path, engine: str = "gdv",
    stationarity_geometry: Path | None = None,
    pareto_weights: Path | None = None,
) -> dict:
    protocol = _approved_protocol("zaff-diagonal-harmonic-fit.v1")
    return fit_diagonal_harmonic_zaff(DiagonalHarmonicFitRequest(
        hessian_path=hessian, primitive_manifest_path=primitive_manifest,
        cm5_path=cm5, zaff_seed_path=zaff_seed, output_path=output,
        protocol_manifest=protocol.to_dict(), protocol_sha256=protocol.sha256, engine=engine,
        stationarity_geometry_path=stationarity_geometry,
        pareto_weights_path=pareto_weights,
    ))


def execute_stretch_coupled_harmonic_fit(
    *, hessian: Path, primitive_manifest: Path, cm5: Path, zaff_seed: Path,
    output: Path, engine: str = "gdv",
) -> dict:
    protocol = _approved_protocol("zaff-stretch-coupled-harmonic-fit.v1")
    return fit_stretch_coupled_harmonic_zaff(StretchCoupledHarmonicFitRequest(
        hessian_path=hessian, primitive_manifest_path=primitive_manifest,
        cm5_path=cm5, zaff_seed_path=zaff_seed, output_path=output,
        protocol_manifest=protocol.to_dict(), protocol_sha256=protocol.sha256,
        engine=engine,
    ))


def execute_geminal_coupled_harmonic_fit(
    *, hessian: Path, primitive_manifest: Path, cm5: Path, zaff_seed: Path,
    output: Path, engine: str = "gdv",
) -> dict:
    protocol = _approved_protocol("zaff-geminal-coupled-harmonic-fit.v1")
    return fit_geminal_coupled_harmonic_zaff(GeminalCoupledHarmonicFitRequest(
        hessian_path=hessian, primitive_manifest_path=primitive_manifest,
        cm5_path=cm5, zaff_seed_path=zaff_seed, output_path=output,
        protocol_manifest=protocol.to_dict(), protocol_sha256=protocol.sha256,
        engine=engine,
    ))


def execute_gfn2_residual_fit(
    *, geometry: Path, hessian: Path, output: Path, engine: str = "gaussian",
    charge: int = 0, multiplicity: int = 1,
    soft_mode_target_frequency_cm1: float | None = None,
) -> dict:
    protocol = _approved_protocol(ACTIVE_GFN2_ZAFF_FIT_PROTOCOL_ID)
    return fit_gfn2_residual_zaff(Gfn2ResidualFitRequest(
        geometry_path=geometry, qm_hessian_path=hessian, output_path=output,
        protocol_manifest=protocol.to_dict(), protocol_sha256=protocol.sha256,
        qm_engine=engine, charge=charge, multiplicity=multiplicity,
        soft_mode_target_frequency_cm1=soft_mode_target_frequency_cm1,
    ))


def execute_gfn2_morse_cubic_refit(
    *, base_field: Path, computed_cubic_job: Path, b3lyp_anharmonic_log: Path,
    output_field: Path, output_report: Path,
) -> dict:
    protocol = _approved_protocol("zaff-gfn2-morse-cubic-refit.v1")
    return refit_gfn2_zaff_morse_cubics(MorseCubicRefitRequest(
        base_field_path=base_field,
        computed_cubic_job_path=computed_cubic_job,
        reference_anharmonic_log_path=b3lyp_anharmonic_log,
        output_field_path=output_field,
        output_report_path=output_report,
        protocol_manifest=protocol.to_dict(), protocol_sha256=protocol.sha256,
    ))


def execute_sparse_coupling_fit(
    *, hessian: Path, primitive_manifest: Path, cm5: Path, zaff_seed: Path,
    diagonal_fit: Path, output: Path, engine: str = "gdv",
) -> dict:
    import json

    from matrix_architect.geminal_coupled_harmonic import geminal_xh_pairs
    from matrix_qm import hessian_input_from_engine

    reference = hessian_input_from_engine(engine, hessian)
    coordinates = json.loads(primitive_manifest.read_text())["coordinates"]
    if geminal_xh_pairs(coordinates, tuple(int(n) for n in reference.atomic_numbers)):
        raise ValueError(
            "the archived sparse fit omits mandatory geminal X-H couplings; "
            "use the current geminal-coupled ARCHITECT fit"
        )
    protocol = _approved_protocol("zaff-sparse-coupling-fit.v1")
    return fit_sparse_zaff_couplings(SparseCouplingFitRequest(
        hessian_path=hessian, primitive_manifest_path=primitive_manifest,
        cm5_path=cm5, zaff_seed_path=zaff_seed,
        diagonal_fit_path=diagonal_fit, protocol_manifest=protocol.to_dict(),
        protocol_sha256=protocol.sha256,
        output_path=output, engine=engine,
    ))


def execute_xtb_hessian_scaling(
    *, reference_hessian: Path, xtb_hessian: Path,
    primitive_manifest: Path, oracle_topology: Path,
    xtb_observables: Path, output: Path,
    engine: str = "gdv",
) -> dict:
    protocol = _approved_protocol("xtb-primitive-hessian-scaling.v2")
    if engine == "gdv" and reference_hessian.suffix.lower() == ".json":
        engine = "lcb26"
    return fit_xtb_hessian_scales(XtbHessianScaleRequest(
        reference_hessian_path=reference_hessian,
        xtb_hessian_path=xtb_hessian,
        primitive_manifest_path=primitive_manifest,
        oracle_topology_path=oracle_topology,
        xtb_observables_path=xtb_observables,
        output_path=output,
        protocol_manifest=protocol.to_dict(),
        protocol_sha256=protocol.sha256,
        reference_engine=engine,
    ))


def execute_xtb_hessian_corpus(
    *, campaign: Path, artifacts: Path, output: Path,
) -> dict:
    protocol = _approved_protocol("xtb-primitive-hessian-scaling.v4")
    return fit_xtb_hessian_corpus(XtbHessianCorpusRequest(
        campaign_path=campaign, artifact_root=artifacts, output_path=output,
        protocol_manifest=protocol.to_dict(), protocol_sha256=protocol.sha256,
    ))


def execute_b3lyp_mp2_hessian_corpus(
    *, mp2_campaign: Path, b3lyp_campaign: Path, artifacts: Path, output: Path,
) -> dict:
    protocol = _approved_protocol("b3lyp-mp2-primitive-hessian-scaling.v1")
    return fit_b3lyp_mp2_hessian_corpus(B3lypMp2HessianCorpusRequest(
        mp2_campaign_path=mp2_campaign,
        b3lyp_campaign_path=b3lyp_campaign,
        artifact_root=artifacts,
        output_path=output,
        protocol_manifest=protocol.to_dict(),
        protocol_sha256=protocol.sha256,
    ))
