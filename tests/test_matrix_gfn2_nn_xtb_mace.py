"""Symmetry checks for the native fixed-geometry NN-xTB encoder stage."""

import numpy as np

from matrix_gfn2.nn_xtb_mace import (
    first_mace_layer, mace_layer_states, real_spherical_harmonics,
)


def _graph(xyz, atomic_numbers=(8, 1, 1)):
    source = np.array([0, 1, 0, 2, 1, 2])
    target = np.array([1, 0, 2, 0, 2, 1])
    direction = xyz[target] - xyz[source]
    distances = np.linalg.norm(direction, axis=1)
    direction /= distances[:, None]
    return {
        "atomic_numbers": np.array(atomic_numbers),
        "source": source,
        "target": target,
        "radial_features": np.exp(-distances[:, None]),
        "spherical_harmonics": real_spherical_harmonics(direction, 2),
    }


def test_mace_layers_preserve_rotation_translation_and_atom_permutation():
    rng = np.random.default_rng(1234)
    channels = 3
    tensors = {"embed": rng.normal(size=(8, channels))}
    for layer in range(3):
        prefix = f"t{layer}"
        for l1 in range(3):
            for l2 in range(3):
                for out in range(abs(l1 - l2), min(l1 + l2, 2) + 1):
                    tensors[f"{prefix}.radial.{l1}{l2}{out}"] = rng.normal(size=(1, channels))
        for l in range(3):
            tensors[f"{prefix}.msg_gain.nu1.{l}"] = rng.normal(size=(1, channels))
            tensors[f"{prefix}.update.U{l}"] = rng.normal(size=(channels, channels))
            tensors[f"{prefix}.vgain{l}"] = rng.normal(size=(8, channels))
        for la in range(3):
            for lb in range(la, 3):
                for l12 in range(lb - la, min(la + lb, 2) + 1):
                    tensors[f"{prefix}.msg_gain.nu2.{la}{lb}{l12}"] = rng.normal(size=(1, channels))
                    for lc in range(3):
                        for out in range(abs(l12 - lc), min(l12 + lc, 2) + 1):
                            tensors[f"{prefix}.msg_gain.nu3.{la}{lb}{l12}.{lc}{out}"] = rng.normal(size=(1, channels))
    xyz = np.array([[0.0, 0.0, 0.0], [1.4, 0.1, 0.2], [-0.3, 1.2, 0.5]])
    axis = np.array([0.3, 0.5, 0.8])
    axis /= np.linalg.norm(axis)
    angle = 0.7
    skew = np.array([[0, -axis[2], axis[1]],
                     [axis[2], 0, -axis[0]],
                     [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew
    a = mace_layer_states(_graph(xyz), tensors, layers=3, l_max=2, nu_max=3)
    b = mace_layer_states(_graph(xyz @ rotation.T + [3., -2., 1.]),
                          tensors, layers=3, l_max=2, nu_max=3)
    for state, rotated in zip(a, b):
        for l in range(3):
            block = slice(l * l, (l + 1) * (l + 1))
            np.testing.assert_allclose(
                np.linalg.norm(state[:, block], axis=1),
                np.linalg.norm(rotated[:, block], axis=1), atol=1e-10, rtol=1e-10,
            )
    np.testing.assert_allclose(
        first_mace_layer(_graph(xyz), tensors, l_max=2, nu_max=3), a[0]
    )
    permutation = [0, 2, 1]
    permuted = mace_layer_states(
        _graph(xyz[permutation], np.array([8, 1, 1])[permutation]),
        tensors, layers=3, l_max=2, nu_max=3,
    )
    np.testing.assert_allclose(permuted[-1][:, 0], a[-1][permutation, 0],
                               atol=1e-10, rtol=1e-10)
