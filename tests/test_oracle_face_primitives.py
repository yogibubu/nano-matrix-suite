import numpy as np
import pytest
from matrix_chem.primitive_coordinates import Primitive, eval_primitive, grad_primitive, sparse_grad_primitive_entries
from matrix_chem.coordinate_library import coordinate_capabilities

@pytest.mark.parametrize("kind,atoms,ref,frame", [
    ("signed_face_flap", (4,5,6), (0,1,2,3), ()),
    ("center_face_distance", (4,5), (0,1,2,3), ()),
    ("face_direction_angle", (4,), (0,1,2,3), ()),
    ("face_hinge", (0,1,2), (1,0,3), (0,1)),
    ("contact_center_angle", (4,), (0,1,2), (3,)),
])
def test_analytic_face_operator(kind, atoms, ref, frame):
    xyz = np.random.default_rng(3).normal(size=(8,3))
    p = Primitive(kind, atoms, ref=ref, frame_atoms=frame)
    assert p.function in {c.operator for c in coordinate_capabilities()}
    g = grad_primitive(p, xyz)
    from matrix_chem.face_primitives import compiled_face_value_gradient, face_value_gradient
    value, entries = compiled_face_value_gradient(p, xyz)
    assert value == pytest.approx(eval_primitive(p, xyz), abs=1.e-12)
    native = np.zeros(xyz.size)
    for i,v in entries:
        native[i] = v
    np.testing.assert_allclose(native, g.ravel(), atol=1.e-12)
    reference_value, reference_entries = face_value_gradient(p, xyz)
    reference_row = np.zeros(xyz.size)
    for column, derivative in reference_entries:
        reference_row[column] = derivative
    assert value == pytest.approx(reference_value, abs=1.e-12)
    np.testing.assert_allclose(native, reference_row, atol=1.e-12)
    from matrix_smith.models import GICPrimitive
    from matrix_smith.evaluation import compiled_gic_primitive_csr
    from matrix_smith.numerics import _primitive_value, _analytic_b_row
    smith = GICPrimitive(identifier="P1", name="P1", family=p.function, function=p.function,
        atoms=tuple(a+1 for a in atoms), ref_atoms=tuple(a+1 for a in ref),
        frame_atoms=tuple(a+1 for a in frame))
    values, data, columns, pointers = compiled_gic_primitive_csr((smith,), xyz)
    assert values[0] == pytest.approx(value, abs=1.e-12)
    np.testing.assert_allclose(_analytic_b_row(smith, xyz), g.ravel(), atol=1.e-12)
    assert _primitive_value(smith, xyz) == pytest.approx(value)
    np.testing.assert_allclose(data, native[columns], atol=1.e-12)
    numerical = np.zeros_like(xyz)
    for i in range(len(xyz)):
        for j in range(3):
            a, b = xyz.copy(), xyz.copy()
            a[i,j] += 1.e-6
            b[i,j] -= 1.e-6
            numerical[i,j] = (eval_primitive(p,a)-eval_primitive(p,b))/2.e-6
    np.testing.assert_allclose(g, numerical, atol=1.e-8)
    np.testing.assert_allclose(g.sum(axis=0), 0., atol=1.e-12)
    np.testing.assert_allclose(np.cross(xyz,g).sum(axis=0), 0., atol=1.e-12)
    assert all(index < 21 for index, _ in sparse_grad_primitive_entries(p,xyz))

def test_flap_sign_and_singular_plane():
    xyz = np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,2]])
    assert eval_primitive(Primitive('signed_face_flap',(3,),ref=(0,1,2)),xyz) == 2.
    assert eval_primitive(Primitive('signed_face_flap',(3,),ref=(2,1,0)),xyz) == -2.
    xyz[2] = [2,0,0]
    with pytest.raises(FloatingPointError):
        eval_primitive(Primitive('signed_face_flap',(3,),ref=(0,1,2)),xyz)


def test_topology_selects_faces_and_contact_orientation():
    from types import SimpleNamespace as NS
    from matrix_oracle.special_primitives import topology_special_primitives
    centers = NS(centers=[NS(identifier="C1",kind="RING_CENTER",atoms=(1,2,3,4))],
                 interactions=[NS(atom=7,center_id="C1")])
    contact = NS(kind="HALOGEN_BOND",endpoint_a=NS(kind="ATOM",identifier="5"),
                 endpoint_b=NS(kind="ATOM",identifier="6"))
    result = list(topology_special_primitives(((1,2,3,4),(2,1,5,6)),
                  ((1,5),(2,6)), centers, (contact,)))
    assert {p.kind for p in result} == {
        'signed_face_flap','face_hinge','center_face_distance',
        'face_direction_angle','contact_center_angle'}
