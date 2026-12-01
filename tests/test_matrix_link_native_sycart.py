import numpy as np
import pytest


def test_compiled_sonic_microiteration_controller_matches_reference(monkeypatch):
    import matrix_link.internal_coordinates as internal

    if internal._optimizer_native is None or not hasattr(
        internal._optimizer_native, "sonic_sparse_backtransform"
    ):
        pytest.skip("native LINK optimizer was not built")

    class ScalarOperator:
        shape = (3, 1)

        def __init__(self, x):
            self.derivative = 1.0 + 0.4 * float(x)

        def matvec(self, residual, *, damping=0.0):
            denominator = self.derivative + float(damping)
            return np.asarray([float(np.asarray(residual)[0]) / denominator, 0.0, 0.0])

        def b_matvec(self, displacement):
            return np.asarray([self.derivative * float(np.asarray(displacement)[0])])

    def values(point):
        x = float(np.asarray(point)[0, 0])
        return np.asarray([x + 0.2 * x * x])

    def values_and_operator(point):
        x = float(np.asarray(point)[0, 0])
        return values(point), ScalarOperator(x)

    start = np.asarray([[0.1, 0.0, 0.0]])
    target = np.asarray([0.8])
    initial = ScalarOperator(start[0, 0])
    native = internal.nonlinear_sparse_internal_coordinate_step(
        start,
        target,
        lambda point: (_ for _ in ()).throw(AssertionError("unused")),
        evaluate_values=values,
        evaluate_operator=values_and_operator,
        initial_operator=initial,
        initial_values=values(start),
        tolerance=1.0e-12,
        max_cartesian_step_angstrom=0.25,
    )
    monkeypatch.setattr(internal, "_optimizer_native", None)
    reference = internal.nonlinear_sparse_internal_coordinate_step(
        start,
        target,
        lambda point: (_ for _ in ()).throw(AssertionError("unused")),
        evaluate_values=values,
        evaluate_operator=values_and_operator,
        initial_operator=initial,
        initial_values=values(start),
        tolerance=1.0e-12,
        max_cartesian_step_angstrom=0.25,
    )

    assert native.converged and reference.converged
    assert native.iterations == reference.iterations
    np.testing.assert_allclose(native.coordinates_angstrom, reference.coordinates_angstrom)
    np.testing.assert_allclose(native.values, reference.values)
    np.testing.assert_allclose(native.residual, reference.residual)


def test_native_sycart_public_surface_is_matrix_gfn2_only():
    import matrix_link.native_sycart as native

    assert hasattr(native, "optimize_native_sycart_matrix_gfn2")
    assert hasattr(native, "optimize_native_sycart_matrix_gfn2_batch")
    assert not hasattr(native, "optimize_native_sycart_tblite")
    assert not hasattr(native, "optimize_native_sycart_tblite_batch")


def test_native_sycart_batch_separates_runtime_startup(monkeypatch):
    import matrix_link.native_sycart as native

    calls = []

    def fake_optimize(path, **settings):
        calls.append((path, settings))
        return {
            "preconditioner_preparation_seconds": 0.02,
            "wall_seconds": 0.03,
        }

    monkeypatch.setattr(native, "optimize_native_sycart_matrix_gfn2", fake_optimize)
    result = native.optimize_native_sycart_matrix_gfn2_batch(
        ("first.xyzin", "second.xyzin"), processors=1
    )
    assert [item[0] for item in calls] == ["first.xyzin", "second.xyzin"]
    assert result["runtime_initialization_seconds"] >= 0.0
    assert [item["resident_total_seconds"] for item in result["records"]] == pytest.approx(
        [0.05, 0.05]
    )


@pytest.mark.parametrize("dense_limit,expected", [(16, "full_bfgs"), (2, "lbfgs")])
def test_compiled_sycart_optimizer_converges_quadratic(dense_limit, expected):
    from matrix_link.native_sycart import native_sycart_available, optimize_native_sycart

    if not native_sycart_available():
        pytest.skip("native LINK optimizer was not built")
    coordinates = np.asarray([[0.5, -0.25, 0.1], [0.2, 0.3, -0.4]])

    def objective(value):
        cartesian_bohr = np.asarray(value).reshape(-1) * 1.8897261254578281
        return 0.5 * float(cartesian_bohr @ cartesian_bohr), cartesian_bohr.reshape((-1, 3))

    result = optimize_native_sycart(
        objective,
        coordinates,
        np.eye(6),
        dense_limit=dense_limit,
        max_steps=30,
    )
    assert result["model"] == expected
    assert result["converged"] is True
    assert result["attempted_iterations"] >= result["iterations"]
    assert result["calculator_seconds"] >= 0.0
    assert result["energy"] < 1.0e-12
    assert result["gradient_inf"] < 1.0e-10
    assert np.asarray(result["gradient"]).shape == coordinates.shape
    assert np.asarray(result["last_displacement"]).shape == coordinates.shape


def test_compiled_sycart_optimizer_accepts_model_inverse():
    from matrix_link.native_sycart import native_sycart_available, optimize_native_sycart

    if not native_sycart_available():
        pytest.skip("native LINK optimizer was not built")
    coordinates = np.asarray([[0.4, -0.2, 0.1]])
    curvature = np.asarray([2.0, 4.0, 8.0])

    def objective(value):
        cartesian_bohr = np.asarray(value).reshape(-1) * 1.8897261254578281
        gradient = curvature * cartesian_bohr
        return 0.5 * float(cartesian_bohr @ gradient), gradient.reshape((-1, 3))

    result = optimize_native_sycart(
        objective,
        coordinates,
        np.eye(3),
        initial_inverse=1.0 / curvature,
        max_steps=4,
        trust_radius=0.5,
    )
    assert result["converged"] is True
    assert result["iterations"] == 1
    assert result["energy"] < 1.0e-20


def test_compiled_sycart_optimizer_applies_sparse_davidson_preconditioner():
    from matrix_link.native_sycart import (
        apply_native_sycart_preconditioner,
        native_sycart_available,
        optimize_native_sycart,
    )

    if not native_sycart_available():
        pytest.skip("native LINK optimizer was not built")
    coordinates = np.asarray([[0.4, -0.2, 0.1]])
    curvature = np.asarray([2.0, 4.0, 8.0])
    bohr_per_angstrom = 1.8897261254578281
    # The sparse Davidson model belongs to LINK's canonical Cartesian chart,
    # whose coordinates are angstrom.  The synthetic objective below is
    # expressed in bohr, so its chart curvature carries the square conversion.
    chart_curvature = curvature * bohr_per_angstrom**2
    payload = {
        "indptr": np.asarray([0, 1, 2, 3], dtype=np.intp),
        "indices": np.asarray([0, 1, 2], dtype=np.intp),
        "data": np.ones(3),
        "curvatures": chart_curvature,
        "external_rows": np.empty((0, 3)),
        "rotations": np.eye(3)[None, :, :],
        "permutations": np.asarray([[0]], dtype=np.intp),
        "eigenvalues": chart_curvature,
        "eigenvectors": np.eye(3),
        "baseline_inverse": 0.25,
        "shift": 0.0,
        "tolerance": 1.0e-12,
        "maximum_iterations": 8,
    }
    probe = np.asarray([0.25, -0.5, 0.75])
    assert np.allclose(
        apply_native_sycart_preconditioner(payload, probe),
        probe / chart_curvature,
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    def objective(value):
        cartesian_bohr = np.asarray(value).reshape(-1) * 1.8897261254578281
        gradient = curvature * cartesian_bohr
        return 0.5 * float(cartesian_bohr @ gradient), gradient.reshape((-1, 3))

    result = optimize_native_sycart(
        objective,
        coordinates,
        np.eye(3),
        preconditioner=payload,
        max_steps=4,
        trust_radius=0.5,
    )
    assert result["converged"] is True
    assert result["iterations"] == 1
    assert result["energy"] < 1.0e-20
