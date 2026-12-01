import pytest


def test_link_fallback_is_explicit_and_records_reason():
    from matrix_link import resolve_link_representation
    from matrix_smith import RepresentationRequest

    request = RepresentationRequest(mode="QUATERNION_POSE", purpose="RIGID_EXPLORATION")
    with pytest.raises(ValueError, match="enable scalar fallback"):
        resolve_link_representation(request, supported_modes={"SCALAR"})
    resolved = resolve_link_representation(
        request, supported_modes={"SCALAR"}, allow_scalar_fallback=True
    )
    assert resolved.fallback_used
    assert resolved.request.mode == "SCALAR"
    assert resolved.fallback_reason
