"""KeyMaker menu over the immutable LINK composite-protocol library."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KeymakerCompositeSelection:
    method_key: str
    implementation_key: str
    selector: str
    program: str
    model: str
    basis: str
    protocol_id: str
    protocol_sha256: str
    gradient_mode: str
    numerical_gradient_step_bohr: float
    numerical_gradient_stencil: str
    core_valence_exponential: bool


def resolve_keymaker_composite_selection(
    method: str,
    implementation: str = "",
) -> KeymakerCompositeSelection | None:
    """Resolve the small user menu into one frozen library protocol."""

    method_key = str(method).strip().casefold().replace("_", "-")
    method_key = {
        "fpa-q5/t+cv": "fpaq5tcv",
        "fpa-q5-t-cv": "fpaq5tcv",
        "fpa-q5-t-cv-molpro": "fpaq5tcv",
        "fpa-haq5/hat+cv": "fpahaq5hatcv",
        "fpa-haq5-hat-cv": "fpahaq5hatcv",
        "fpa-haq5-hat-cv-molpro": "fpahaq5hatcv",
        "jun-chs": "l2-mp2",
        "jun-cheap": "l2-mp2",
        "juncheap": "l2-mp2",
        "junchs": "l2-mp2",
        "l2mp2": "l2-mp2",
        "l2f12": "l2-f12",
        "l2fpalite": "l2fpa-lite-molpro",
        "l2fpa-lite": "l2fpa-lite-molpro",
        "l2fpa": "l2fpa-molpro",
        "cheaplite": "cheap-lite-molpro",
        "cheap-lite": "cheap-lite-molpro",
        "pl2mp2": "pl2-mp2",
        "pl2f12": "pl2-f12",
        "pcs2": "l2-f12",
        "ppcs2": "pl2-f12",
        "l2-molpro": "l2",
        "pl2-orca": "pl2",
        "fast-molpro": "fl2",
        "fast": "fl2",
        "none": "",
        "standard": "",
    }.get(method_key, method_key)
    if not method_key:
        return None
    implementation_key = str(implementation).strip().casefold().replace("_", "-")
    if method_key in {"junchs-gdv", "l2-mp2-g16"}:
        selector, program, implementation_key = "l2-mp2-g16", "g16", "g16-c02"
        method_key = "l2-mp2"
    elif method_key == "junchs-cfour":
        selector, program, implementation_key = "junchs-cfour", "cfour", "analytic-cfour"
        method_key = "l2-mp2"
    elif method_key == "junchs-molpro":
        selector, program, implementation_key = "junchs-molpro", "molpro", "analytic-molpro"
        method_key = "l2-mp2"
    elif method_key in {"pcs2-orca", "pcs2-molpro"}:
        selector = method_key
        program = "orca" if method_key.endswith("orca") else "molpro"
        implementation_key = "canonical-orca" if program == "orca" else "canonical-molpro"
        method_key = "l2-f12"
    elif method_key in {
        "ppcs2-orca",
        "ppcs2-molpro",
        "pl2-f12-orca",
        "pl2-f12-molpro",
    }:
        selector = method_key
        program = "orca" if method_key.endswith("orca") else "molpro"
        implementation_key = "dlpno-orca" if program == "orca" else "pno-molpro"
        method_key = "pl2-f12"
    elif method_key == "l2-mp2":
        if implementation_key in {"", "g16", "gaussian", "g16-c02", "l2-mp2-g16"}:
            selector, program, implementation_key = "l2-mp2-g16", "g16", "g16-c02"
        elif implementation_key in {"cfour", "analytic-cfour", "junchs-cfour"}:
            selector, program, implementation_key = "junchs-cfour", "cfour", "analytic-cfour"
        elif implementation_key in {"molpro", "analytic-molpro", "junchs-molpro"}:
            selector, program, implementation_key = "junchs-molpro", "molpro", "analytic-molpro"
        else:
            raise ValueError("L2-MP2 requires G16.C02, CFOUR, or MOLPRO")
    elif method_key == "l2":
        if implementation_key not in {"", "molpro", "analytic-molpro"}:
            raise ValueError("L2/def2-TZVPP requires MOLPRO")
        selector, program, implementation_key = "l2-molpro", "molpro", "analytic-molpro"
    elif method_key == "pl2":
        if implementation_key not in {"", "orca", "dlpno", "dlpno-orca"}:
            raise ValueError("PL2/def2-TZVPP requires DLPNO/ORCA")
        selector, program, implementation_key = "pl2-orca", "orca", "dlpno-orca"
    elif method_key == "fl2":
        if implementation_key not in {"", "molpro", "density-based-molpro"}:
            raise ValueError("FL2 requires the MOLPRO density-based correction")
        selector, program, implementation_key = (
            "fast-molpro",
            "molpro",
            "density-based-molpro",
        )
    elif method_key in {
        "pl2-lite-f12-molpro",
        "pl2-lite-mp2-molpro",
        "pl2-lite-db-molpro",
        "l2-lite-db-molpro",
        "l2-lite-f12-molpro",
        "l2fpa-lite-molpro",
        "l2fpa-molpro",
        "cheap-lite-molpro",
    }:
        selector, program, implementation_key = method_key, "molpro", "molpro"
    elif method_key == "l2-f12":
        if implementation_key in {"", "orca", "canonical-orca", "pcs2-orca"}:
            selector, program, implementation_key = "pcs2-orca", "orca", "canonical-orca"
        elif implementation_key in {"molpro", "canonical-molpro", "pcs2-molpro"}:
            selector, program, implementation_key = "pcs2-molpro", "molpro", "canonical-molpro"
        else:
            raise ValueError("L2-F12 requires ORCA or MOLPRO")
    elif method_key == "pl2-mp2":
        if implementation_key not in {"", "orca", "dlpno", "dlpno-orca"}:
            raise ValueError("PL2-MP2 currently requires DLPNO/ORCA")
        selector, program, implementation_key = "pl2-mp2-orca", "orca", "dlpno-orca"
    elif method_key == "pl2-f12":
        if implementation_key in {"", "orca", "dlpno", "dlpno-orca", "ppcs2-orca"}:
            selector, program, implementation_key = "pl2-f12-orca", "orca", "dlpno-orca"
        elif implementation_key in {"molpro", "pno", "pno-molpro", "ppcs2-molpro"}:
            selector, program, implementation_key = "pl2-f12-molpro", "molpro", "pno-molpro"
        else:
            raise ValueError("PL2-F12 requires DLPNO/ORCA or PNO/MOLPRO")
    elif method_key in {"fpaq5tcv", "fpahaq5hatcv"}:
        if implementation_key not in {"", "molpro", "analytic-molpro"}:
            raise ValueError("The frozen FPA-Q5/T+CV protocols require MOLPRO")
        selector = (
            "fpa-q5-t-cv-molpro"
            if method_key == "fpaq5tcv"
            else "fpa-haq5-hat-cv-molpro"
        )
        program, implementation_key = "molpro", "analytic-molpro"
    else:
        raise ValueError(f"unsupported KeyMaker composite method: {method!r}")

    from matrix_link import composite_protocol_gradient_contract, load_composite_protocol

    protocol = load_composite_protocol(selector)
    gradient = composite_protocol_gradient_contract(protocol)
    return KeymakerCompositeSelection(
        method_key=method_key,
        implementation_key=implementation_key,
        selector=protocol.selector,
        program=program,
        model={
            "fl2": "FL2",
            "l2-mp2": "L2-MP2",
            "l2-f12": "L2-F12",
            "pl2-mp2": "PL2-MP2",
            "pl2-f12": "PL2-F12",
            "pl2-lite-f12-molpro": "PL2_lite-F12",
            "pl2-lite-mp2-molpro": "PL2_lite-MP2(TZ/QZ)",
            "pl2-lite-db-molpro": "PL2_lite-DB",
            "l2-lite-db-molpro": "L2_lite-DB",
            "l2-lite-f12-molpro": "L2_lite-F12",
            "l2fpa-lite-molpro": "FPA_lite",
            "l2fpa-molpro": "L2FPA",
            "cheap-lite-molpro": "cheap_lite",
        }.get(method_key, protocol.model),
        basis=str(protocol.payload["orbital_basis"]["name"]),
        protocol_id=protocol.protocol_id,
        protocol_sha256=protocol.sha256,
        gradient_mode=gradient.mode,
        numerical_gradient_step_bohr=gradient.numerical_step_bohr,
        numerical_gradient_stencil=gradient.numerical_stencil,
        core_valence_exponential=(
            protocol.payload["core_valence"].get("type")
            == "oracle_cv_exponential_field"
        ),
    )


__all__ = ["KeymakerCompositeSelection", "resolve_keymaker_composite_selection"]
