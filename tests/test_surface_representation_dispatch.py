from __future__ import annotations

import pytest


def test_surface_dispatch_preserves_provider_contract_and_payload():
    from matrix_smith import SurfaceRepresentationRequest, evaluate_surface_request
    from matrix_smith import RepresentationRequest

    request = SurfaceRepresentationRequest(
        provider="EVB",
        representation=RepresentationRequest(
            mode="PERIODIC_EMBEDDING", purpose="GLOBAL_PES", continuous=True
        ),
    )
    seen = {}

    def evaluator(values, received):
        seen["request"] = received
        return values + 1

    assert evaluate_surface_request(request, evaluator, 2) == 3
    assert seen["request"] is request


def test_surface_dispatch_rejects_non_callable_evaluator():
    from matrix_smith import SurfaceRepresentationRequest, RepresentationRequest
    from matrix_smith import evaluate_surface_request

    request = SurfaceRepresentationRequest(
        provider="ZAFF",
        representation=RepresentationRequest(mode="SCALAR", purpose="LOCAL_OPTIMIZATION"),
    )
    with pytest.raises(TypeError, match="callable"):
        evaluate_surface_request(request, None, 0)
