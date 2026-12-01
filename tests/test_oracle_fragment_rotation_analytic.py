from dataclasses import replace

import numpy as np
import pytest

from matrix_chem.primitive_coordinates import Primitive, eval_primitive, grad_primitive, sparse_grad_primitive_entries
from matrix_oracle.sonic_contract_builder import _candidate_from_primitive
from matrix_smith.oracle_contract_consumer import _primitive_from_candidate


@pytest.mark.parametrize("mode", range(3))
@pytest.mark.parametrize("displacement", [0., .1, -.3])
def test_frozen_rotation_gradient_and_handoff(mode, displacement):
    reference = np.array([[0., 0, 0], [1.2, 0, 0], [0, .8, .2],
                          [3, 0, 0], [4.1, .2, 0], [3, .7, .3]])
    primitive = Primitive("frag_rot", (3, 4, 5), mode, (0, 1, 2),
                          (4, 5), (1, 2), tuple(map(tuple, reference)))
    xyz = reference.copy()
    xyz[4, 2] += displacement
    gradient = grad_primitive(primitive, xyz)
    numerical = np.zeros_like(xyz)
    for atom in range(6):
        for axis in range(3):
            plus, minus = xyz.copy(), xyz.copy()
            plus[atom, axis] += 1.e-6
            minus[atom, axis] -= 1.e-6
            numerical[atom, axis] = (eval_primitive(primitive, plus) - eval_primitive(primitive, minus)) / 2.e-6
    np.testing.assert_allclose(gradient, numerical, atol=2.e-8, rtol=2.e-7)
    np.testing.assert_allclose(gradient.sum(axis=0), 0., atol=1.e-12)
    sparse = dict(sparse_grad_primitive_entries(primitive, xyz))
    np.testing.assert_allclose([sparse.get(i, 0.) for i in range(18)], gradient.ravel())
    candidate = _candidate_from_primitive(primitive, xyz, candidate_id="P1", function="FROT",
        family="FRAG_ORIENTATION", units="RADIAN", owner_id="FRAGMENT_PAIR:F2|F1",
        domain_id="FRAGMENT_POSE", provenance="test", refs=("F2", "F1"))
    smith = _primitive_from_candidate(candidate)
    assert smith.frame_atoms == (5, 6)
    assert smith.ref_frame_atoms == (2, 3)
    with pytest.raises(ValueError, match="frozen anchors"):
        grad_primitive(replace(primitive, frame_atoms=()), xyz)
