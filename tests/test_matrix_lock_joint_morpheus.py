from pathlib import Path
import numpy as np
import pytest
from matrix_rovib.morpheus_handoff import build_lam_morpheus_handoff
from matrix_morpheus.io import observations_from_mapping
from matrix_morpheus.contracts import SemiexperimentalFitRequest
from matrix_morpheus.measurement_model import _measurement_weighting


def handoff():
    c = np.diag([4.0, 9.0, 16.0, 25.0, 36.0, 49.0])
    c[0, 3] = c[3, 0] = 3.0
    records = [dict(system=n, constants_MHz=[1000.0, 700.0, 500.0]) for n in ("h", "d")]
    fit = dict(
        success=True, rotational_observables=dict(records=records, covariance_MHz2=c.tolist())
    )
    request = dict(
        isotopologues=[
            dict(system=n, label=n, vibrational_correction=dict(source="synthetic QC"))
            for n in ("h", "d")
        ]
    )
    return build_lam_morpheus_handoff(fit, request), c


def test_joint_morpheus_whitening_preserves_cross_isotope_covariance():
    payload, c = handoff()
    observations = observations_from_mapping(payload)
    request = SemiexperimentalFitRequest(
        Path("unused.xyzin"), observations, observable="rotational_constants"
    )
    weights, w = _measurement_weighting(
        request, "rotational_constants", ("A", "B", "C"), tuple(range(6)), np.array([])
    )
    np.testing.assert_allclose(w.T @ w, np.linalg.inv(c), atol=1.0e-12)
    assert abs((w.T @ w)[0, 3]) > 0
    # A held-out isotope is marginalized, never conditioned on its observation.
    subset = SemiexperimentalFitRequest(
        Path("unused.xyzin"), observations[1:], observable="rotational_constants"
    )
    _, ws = _measurement_weighting(subset, "rotational_constants", ("A", "C"), (0, 1), np.array([]))
    np.testing.assert_allclose(ws.T @ ws, np.linalg.inv(c[np.ix_([3, 5], [3, 5])]), atol=1.0e-12)


def test_joint_morpheus_moment_transform_and_exclusions():
    payload, c = handoff()
    observations = observations_from_mapping(payload)
    request = SemiexperimentalFitRequest(Path("unused.xyzin"), observations)
    _, w = _measurement_weighting(
        request, "moments", ("Ia", "Ib", "Ic"), (0, 2, 3, 5), np.array([4.0])
    )
    from matrix_morpheus.measurement_model import ROTCONST_TO_MOMENT

    derivative = -ROTCONST_TO_MOMENT / np.array([1000.0, 700.0, 500.0] * 2) ** 2
    moment_cov = derivative[:, None] * c * derivative[None, :]
    indices = [0, 2, 3, 5]
    np.testing.assert_allclose(
        w[:4, :4].T @ w[:4, :4], np.linalg.inv(moment_cov[np.ix_(indices, indices)]), rtol=1.0e-12
    )
    assert w[-1, -1] == 2.0


def test_native_joint_fit_exports_physical_constants_and_shared_covariance():
    from dataclasses import replace
    import runpy
    from matrix_rovib import fit_global_lam_spectra, solve_lam_rotation

    surface, _ = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py"))
    )["_fit_problem"]()
    surface = replace(surface, R_MHz=np.broadcast_to(np.diag([10.0, 7.0, 5.0]), (9, 3, 3)))
    truth = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=3)
    local = dict(
        schema="matrix.lock.lam_spectral_fit.v1",
        lam_states=3,
        variables=[dict(path=f"R.offset.{a}.{a}", initial=0.2, scale=1.0) for a in range(3)],
        observations=[
            dict(
                frequency_MHz=float(
                    truth.blocks[1].energies_MHz[k] - truth.blocks[0].energies_MHz[0]
                ),
                uncertainty_MHz=0.01,
                lower=dict(J=0, reference_index=0),
                upper=dict(J=1, reference_index=k),
            )
            for k in range(3)
        ],
        options=dict(jacobian_scheme="analytic"),
    )
    request = dict(
        schema="matrix.lock.global_lam_spectral_fit.v1",
        datasets=[dict(system=n, request=local) for n in ("h", "d")],
        variables=[
            dict(
                name=f"{n}{a}",
                initial=0.2,
                scale=1.0,
                targets=[dict(system=n, path=f"R.offset.{a}.{a}")],
            )
            for n in ("h", "d")
            for a in range(3)
        ],
        rotational_observables=[dict(system=n) for n in ("h", "d")],
    )
    c = np.eye(6) * 0.0001
    c[0, 3] = c[3, 0] = 0.00004
    request["covariance_MHz2"] = c.tolist()
    fit = fit_global_lam_spectra(dict(h=surface, d=surface), request)
    assert fit["success"]
    projection = fit["rotational_observables"]
    for r in projection["records"]:
        np.testing.assert_allclose(r["constants_MHz"], [10.0, 7.0, 5.0], atol=1.0e-8)
    assert np.max(abs(np.array(projection["covariance_MHz2"])[:3, 3:])) > 1.0e-8
    payload = build_lam_morpheus_handoff(
        fit,
        dict(
            isotopologues=[
                dict(system=n, vibrational_correction=dict(source="synthetic QM"))
                for n in ("h", "d")
            ]
        ),
    )
    observations = observations_from_mapping(payload)
    assert observations[0].joint_covariance_labels == ("h", "d")


def test_exact_shared_constraints_are_not_silently_dropped_by_joint_handoff():
    payload, c = handoff()
    block = c[:3, :3]
    singular = np.block([[block, block], [block, block]])
    fit = dict(
        success=True,
        rotational_observables=dict(
            records=[dict(system=n, constants_MHz=[1000.0, 700.0, 500.0]) for n in ("h", "d")],
            covariance_MHz2=singular.tolist(),
        ),
    )
    request = dict(
        isotopologues=[dict(system=n, vibrational_correction=dict(source="QC")) for n in ("h", "d")]
    )
    with pytest.raises(ValueError, match="singular"):
        build_lam_morpheus_handoff(fit, request)
    request["correction_covariance_MHz2"] = (np.eye(6) * 0.01).tolist()
    result = build_lam_morpheus_handoff(fit, request)
    assert result["joint_covariance_MHz2"][0][3] == singular[0, 3]
