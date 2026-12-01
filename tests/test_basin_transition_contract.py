import pytest


def test_evb_transition_requires_explicit_basin_contract():
    from matrix_smith import (
        BasinTransitionContract,
        RepresentationRequest,
        SurfaceRepresentationRequest,
        validate_basin_transition,
    )

    representation = RepresentationRequest(
        mode="PERIODIC_EMBEDDING", purpose="GLOBAL_PES", continuous=True
    )
    request = SurfaceRepresentationRequest(provider="EVB", representation=representation)
    with pytest.raises(ValueError, match="explicit basin transition"):
        validate_basin_transition(request)
    transition = BasinTransitionContract(("A", "B"), width=0.25)
    request = SurfaceRepresentationRequest(
        provider="EVB", representation=representation, transition=transition
    )
    assert validate_basin_transition(request) is transition
