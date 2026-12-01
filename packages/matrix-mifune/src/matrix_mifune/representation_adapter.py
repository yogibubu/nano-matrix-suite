"""MIFUNE sampling adapter for shared SONIC representation requests."""

from matrix_smith import RepresentationRequest


def validate_sampling_representation(request: RepresentationRequest) -> RepresentationRequest:
    """Require a continuous PES or rigid-pose representation for sampling."""

    if not isinstance(request, RepresentationRequest):
        raise TypeError("MIFUNE requires a matrix_smith.RepresentationRequest")
    if request.purpose not in {"GLOBAL_PES", "RIGID_EXPLORATION"}:
        raise ValueError("MIFUNE sampling requires GLOBAL_PES or RIGID_EXPLORATION")
    return request
