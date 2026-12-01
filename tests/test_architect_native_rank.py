import numpy as np
from matrix_chem.primitive_coordinates import Primitive
from matrix_architect.native_rank import independent_native_cubic_catalog


def test_redundant_water_cubic_span():
    xyz = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.25, 0.93, 0.0]])
    p = (
        Primitive("bond", (0, 1)),
        Primitive("bond", (0, 2)),
        Primitive("angle", (1, 0, 2)),
        Primitive("bond", (0, 1)),
    )
    factors, info = independent_native_cubic_catalog(p, xyz)
    assert info["primitive_rank"] == 3
    assert info["cubic_response_rank"] == 10
    assert len(factors) == 10
    assert info["candidate_count"] > len(factors)
    assert any(len(term) == 3 for term in factors)
    assert independent_native_cubic_catalog(p, xyz)[0] == factors
