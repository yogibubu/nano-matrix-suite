"""Replay the conservative ClCO–Ar check from the frozen path and QM data."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid


REPORT = Path(__file__).resolve().parents[2] / "docs/reports/clco_argon_collision_20261109"
PAIRS = np.array([(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)])
MASS = np.array([34.9688527, 12.0, 15.99491462])
CM_PER_HARTREE = 219474.6313705
ATOMIC_TIME_PER_FS = 41.34137333518211
# Central difference at the archived outgoing J = 20.545636905075366 hbar,
# evaluated with the original CBS-Q active-K opening at J +/- 0.01 hbar.
THRESHOLD_SLOPE_CM_PER_HBAR = 2.2971741571639726


def distance_coordinates(xyz):
    left, right = PAIRS.T
    vectors = xyz[:, left] - xyz[:, right]
    distances = np.linalg.norm(vectors, axis=-1)
    unit = vectors / distances[..., None]
    jacobian = np.zeros((len(xyz), 6, 4, 3))
    jacobian[:, np.arange(6), left] = unit
    jacobian[:, np.arange(6), right] = -unit
    return distances, jacobian.reshape(len(xyz), 6, 12)


def radial_envelope(distances):
    radius = distances[:, 3:].mean(axis=1)
    power = (radius / 8.0) ** 6
    value = 1.0 / (1.0 + power)
    gradient = np.zeros_like(distances)
    gradient[:, 3:] = (-2 * power * value**2 / radius)[:, None]
    return value, gradient


class HermiteResidual:
    """Interpolate one scalar residual and evaluate its analytic gradient."""

    def __init__(self, distances, energies, gradients, width, internal_scale, kernel):
        self.kernel = kernel
        self.scale = width * np.array([internal_scale] * 3 + [1.0] * 3)
        self.centers = distances / self.scale
        envelope, derivative = radial_envelope(distances)
        values = energies / envelope
        slopes = (gradients - values[:, None] * derivative) / envelope[:, None]
        rhs = np.column_stack((values, slopes * self.scale)).ravel()
        self.coefficients = np.linalg.solve(self.design(self.centers), rhs)

    def design(self, points):
        delta = points[:, None] - self.centers
        squared = np.sum(delta**2, axis=-1)
        if self.kernel == "gaussian":
            value = first = second = np.exp(-0.5 * squared)
        else:
            radius = np.sqrt(5 * squared)
            decay = np.exp(-radius)
            value = (1 + radius + radius**2 / 3) * decay
            first = (5 / 3) * (1 + radius) * decay
            second = (25 / 3) * decay
        basis = np.concatenate((value[..., None], delta * first[..., None]), axis=-1)
        mixed = (
            np.eye(6) * first[..., None, None]
            - delta[..., :, None] * delta[..., None, :] * second[..., None, None]
        )
        gradient = np.concatenate((-delta[..., :, None] * first[..., None, None], mixed), axis=-1)
        return np.concatenate((basis[:, None], gradient.swapaxes(1, 2)), axis=1).reshape(
            len(points) * 7, -1
        )

    def evaluate(self, distances):
        envelope, derivative = radial_envelope(distances)
        value = (self.design(distances / self.scale) @ self.coefficients).reshape(-1, 7)
        return (
            envelope * value[:, 0],
            envelope[:, None] * value[:, 1:] / self.scale + derivative * value[:, 0, None],
        )


def path_integrals(xyz, velocity, energy, gradient, dt):
    center = np.average(xyz[:, :3], axis=1, weights=MASS)
    center_velocity = np.average(velocity[:, :3], axis=1, weights=MASS)
    relative_xyz = xyz[:, :3] - center[:, None]
    relative_velocity = velocity[:, :3] - center_velocity[:, None]
    force = -gradient.reshape(xyz.shape)
    internal_power = np.einsum("nai,nai->n", force[:, :3], relative_velocity)
    argon_power = np.einsum("ni,ni->n", force[:, 3], velocity[:, 3] - center_velocity)
    impulse = trapezoid(np.cross(relative_xyz, force[:, :3]).sum(axis=1), dx=dt, axis=0)
    final_j = np.cross(relative_xyz[-1], MASS[:, None] * relative_velocity[-1]).sum(axis=0)
    return {
        "work_direct_cm": float(trapezoid(internal_power, dx=dt) * CM_PER_HARTREE),
        "work_translation_cm": float(
            (energy[0] - energy[-1] - trapezoid(argon_power, dx=dt)) * CM_PER_HARTREE
        ),
        "delta_J_out_hbar": float(impulse @ (final_j / np.linalg.norm(final_j))),
    }


def replay(archive, path):
    xyz, velocity = path["xyz"], path["velocities"]
    dt = float(path["step_fs"]) * ATOMIC_TIME_PER_FS
    indices = np.array(archive["frame_indices"])
    frames = archive["frames"]
    np.testing.assert_allclose(xyz[indices], [f["coordinates_bohr"] for f in frames], atol=1e-10)
    distances, jacobian = distance_coordinates(xyz)
    reference_energy = np.array([f["qm_energy_hartree"] for f in frames])
    residual_energy = reference_energy - path["energy"][indices]
    model_gradient = path["gradients"][indices]
    model_gradient = np.concatenate((model_gradient, -model_gradient.sum(axis=1, keepdims=True)), axis=1)
    reference_gradient = np.array([f["qm_gradient_hartree_bohr"] for f in frames])
    residual_gradient = (reference_gradient - model_gradient).reshape(-1, 12)
    distance_gradient = np.array([
        np.linalg.lstsq(j.T, g, rcond=1e-10)[0]
        for j, g in zip(jacobian[indices], residual_gradient, strict=True)
    ])
    initial_gap = archive["trajectory"]["archived_gap_cm"]
    results = {}
    for name, reference in archive["variants"].items():
        settings = reference["width"], reference["internal_scale"], reference["kernel"]
        owner = HermiteResidual(distances[indices], residual_energy, distance_gradient, *settings)
        energy, gradient = owner.evaluate(distances)
        cartesian = np.einsum("nia,ni->na", jacobian, gradient)
        result = path_integrals(xyz, velocity, energy, cartesian, dt)
        shift = THRESHOLD_SLOPE_CM_PER_HBAR * result["delta_J_out_hbar"]
        result["corrected_gap_cm"] = initial_gap + result["work_direct_cm"] - shift
        result["corrected_gap_using_translation_cm"] = initial_gap + result["work_translation_cm"] - shift
        energy_errors, gradient_errors = [], []
        for omitted, index in enumerate(indices):
            training = np.arange(len(indices)) != omitted
            held_out = HermiteResidual(
                distances[indices[training]], residual_energy[training], distance_gradient[training], *settings
            )
            prediction, slopes = held_out.evaluate(distances[index:index + 1])
            energy_errors.append((prediction[0] - residual_energy[omitted]) * CM_PER_HARTREE)
            gradient_error = jacobian[index].T @ slopes[0] - residual_gradient[omitted]
            gradient_errors.append(np.linalg.norm(gradient_error) * CM_PER_HARTREE)
        result["cv_energy_errors_cm"] = energy_errors
        result["cv_gradient_norm_errors_cm_bohr"] = gradient_errors
        for key, value in result.items():
            np.testing.assert_allclose(value, reference[key], rtol=1e-8, atol=1e-7, err_msg=f"{name}: {key}")
        # Energies and Cartesian gradient components enter in cm^-1 and
        # cm^-1/bohr. The gradient RMS is converted using a length of 1 bohr.
        result["cv_score_cm"] = float(np.sqrt(np.mean(np.array(energy_errors)**2 + np.array(gradient_errors)**2 / 12)))
        results[name] = result
    return results


def main():
    archive = json.loads((REPORT / "bane_cbs_q_marginal_conservative.json").read_text())
    digest = hashlib.sha256((REPORT / "fit.json").read_bytes()).hexdigest()
    if digest != archive["field_sha256"]:
        raise ValueError("The archived ClCO–Ar field hash differs")
    with np.load(REPORT / "bane_cbs_q_marginal_path.npz") as path:
        results = replay(archive, path)
    rates = json.loads((REPORT / "bane_cbs_q_rates.json").read_text())["rates"]
    print(f"CBS-Q k0(200 K)/k0(250 K) = {rates['200']['CBS_Q']['k0_cm6_s'] / rates['250']['CBS_Q']['k0_cm6_s']:.4f}")
    for key in rates["200"]["experimental"]:
        print(f"{key}: {rates['200']['experimental'][key] / rates['250']['experimental'][key]:.4f}")
    print(f"Verified {len(results)} archived conservative interpolants")
    print("Top three (interpolant, CV score, direct gap, translational gap), in cm^-1:")
    for name in sorted(results, key=lambda n: results[n]["cv_score_cm"])[:3]:
        r = results[name]
        print(name, *(f"{r[key]:.3f}" for key in (
            "cv_score_cm", "corrected_gap_cm", "corrected_gap_using_translation_cm"
        )))


if __name__ == "__main__":
    main()
