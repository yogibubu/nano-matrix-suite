
import numpy as np
import pytest

from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_chem.primitive_coordinates import eval_primitive
from matrix_link.internal_constraints import constrained_sonic_model, read_internal_constraints
from matrix_link.optimizer import coordinate_model_from_xyzin
from matrix_smith import write_gicforge_build_sections


def test_freeze_contract_uses_one_based_atoms_and_rejects_reversed_duplicates(tmp_path):
    path = tmp_path / "ESALC.CONSTRAINTS"
    path.write_text("# one constraint per line\nfreeze angle 1 3 4\n", encoding="utf-8")
    assert read_internal_constraints(path, 4)[0].atoms == (0, 2, 3)
    path.write_text("freeze distance 1 2\nfreeze distance 2 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2.*duplicate"):
        read_internal_constraints(path, 4)


@pytest.mark.parametrize("specification", [
    "freeze distance 3 4\nfreeze angle 1 3 4\nfreeze dihedral 1 3 4 2\n",
    "coordinates version 1\nlet r = distance(3,4)\nlet a = angle(1,3,4)\n"
    "let t = dihedral(1,3,4,2)\nfreeze r\nfreeze a\nfreeze t\nend\n",
    "coordinates version 1\nlet r = distance(3,4)\nlet a = angle(1,3,4)\n"
    "let t = dihedral(1,3,4,2)\nfix r = 1.6 angstrom\nfreeze a\nfreeze t\nend\n",
])
def test_constrained_sonic_uses_the_augmented_wilson_map(tmp_path, specification):
    source = tmp_path / "peroxide.xyz"
    source.write_text(
        "4\nperoxide\nH 0.71779039 -0.99943217 -0.47168458\n"
        "H -0.71779039 0.99943217 -0.47168458\n"
        "O -0.06230847 -0.72532865 0.02971547\nO 0.06230847 0.72532865 0.02971547\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "peroxide.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=False, out_of_plane_model="soop")
    base = coordinate_model_from_xyzin(xyzin, kind="sonic")
    constraints = tmp_path / "ESALC.CONSTRAINTS"
    constraints.write_text(specification, encoding="utf-8")
    model = constrained_sonic_model(xyzin, base, constraints)
    runtime = model.simple_chart_runtime
    assert len(base.labels) - len(model.labels) == 3
    target = np.full(len(model.labels), 0.015)
    xyz, _ = runtime.realize(target, runtime.reference)
    np.testing.assert_allclose(runtime.actual_q(xyz), target, atol=1e-9, rtol=0)
    if runtime.expressive:
        from matrix_smith.gic_input import evaluate_expressions

        actual = evaluate_expressions(tuple(item.expression for item in runtime.constraints), xyz)[0]
        np.testing.assert_allclose(actual, runtime.targets, atol=1e-9, rtol=0)
    else:
        for primitive, expected in zip(runtime.constraints, runtime.targets, strict=True):
            assert eval_primitive(primitive, xyz) == pytest.approx(expected, abs=1e-9)

    direction = np.arange(1, len(model.labels) + 1, dtype=float)
    step = 1.e-5
    plus, _ = runtime.realize(target + step * direction, xyz)
    minus, _ = runtime.realize(target - step * direction, xyz)
    lift, _ = runtime.maps(xyz)
    np.testing.assert_allclose((plus - minus).ravel() / (2 * step),
                               lift @ direction, atol=1.e-6, rtol=1.e-6)


def test_mrcc_left_handed_standard_axes_preserve_cartesian_gradient():
    from types import SimpleNamespace
    from matrix_link.scan import ScanPoint, _point_result_from_parsed

    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
    frame = np.diag([1., 1., -1.])
    gradient = np.arange(12, dtype=float).reshape(-1, 3) * .001
    point = ScanPoint(0, 0., xyz)
    result = _point_result_from_parsed(
        point, SimpleNamespace(energy_hartree=-1., gradient_hartree_per_bohr=gradient @ frame),
        "MRCC", xyz @ frame, mrcc_standard_frame=True,
    )
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, gradient, atol=1e-14)
    assert result.frame_alignment_rms_angstrom < 1.e-14
