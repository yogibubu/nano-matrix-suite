"""Differential checks against the frozen pre-extraction saccharin algorithm."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from matrix_gfn2 import (
    ElectronicClusteringPolicy,
    adaptive_projected_clustering,
    assign_projected_controls,
    initial_projected_geometric_partition,
)


def legacy():
    path = Path(__file__).parent / "fixtures/beyond_pmm/saccharin_clustering_reference.py"
    spec = importlib.util.spec_from_file_location("frozen_saccharin_clustering", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_results_equal(before, after, active):
    np.testing.assert_array_equal(before[0], after[0])
    for a, b in zip(before[1], after[1], strict=True):
        np.testing.assert_array_equal(a["members"], b["members"])
        for key in ("representative", "maximum", "rms", "depth", "qualified"):
            assert a[key] == b[key]
    np.testing.assert_array_equal(before[2][active], after[2][active])
    np.testing.assert_array_equal(before[3][active], after[3][active])
    assert before[4:] == after[4:]


@pytest.mark.parametrize("depth,threshold", [(0, 1.e-7), (2, 1.e-7), (12, 1.e-7), (12, 10.)])
def test_clustering_and_controls_match_frozen_algorithm(depth, threshold):
    rng = np.random.default_rng(61455)
    features = rng.normal(size=(48, 4))
    descriptors = rng.normal(size=(48, 3))
    reference = rng.normal(size=(48, 6))
    frames = np.zeros((48, 1, 3))
    frozen = legacy()
    expected_labels, expected_medoids = frozen._initial_geometric_labels(features)
    labels, medoids = initial_projected_geometric_partition(features)
    np.testing.assert_array_equal(expected_labels, labels)
    np.testing.assert_array_equal(expected_medoids, medoids)
    controls = np.arange(0, 48, 4)
    active = np.setdiff1d(np.arange(48), controls)

    def projector(members, representative):
        # Rebuilt response depends on the chosen representative.
        values = reference[members] * (0.6 + 0.001 * representative)
        return values, np.full(len(members), .9), 2., .5

    frozen._project_cluster = lambda members, representative, *_: projector(members, representative)
    policy = ElectronicClusteringPolicy(
        minimum_cluster_size=1, maximum_split_depth=depth,
        maximum_residual_hartree=threshold, maximum_rms_residual_hartree=threshold,
    )
    before = frozen._adaptive_projected_clustering(
        labels, active, features, descriptors, reference, frames, (), np.zeros(0), policy,
    )
    after = adaptive_projected_clustering(
        labels, active, features, descriptors, reference, project_cluster=projector, policy=policy,
    )
    assert_results_equal(before, after, active)
    old_control = frozen._assign_and_project_controls(
        controls, before[0], before[1], labels, descriptors, frames, (), np.zeros(0),
    )
    new_control = assign_projected_controls(
        controls, after[0], after[1], labels, descriptors,
        project_cluster=projector, root_count=6,
    )
    for a, b in zip(old_control, new_control, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(before[0], after[0])
    assert np.all(after[0] >= 0)


def test_degenerate_descriptors_preserve_stable_balanced_split():
    frozen = legacy()
    members = np.asarray([5, 1, 9, 3, 8, 2])
    descriptors = np.zeros((10, 2))
    from matrix_gfn2.beyond_pmm import _balanced_electronic_bisection

    expected = frozen._balanced_electronic_bisection(members, descriptors, 2)
    actual = _balanced_electronic_bisection(members, descriptors, 2)
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(a, b)


def test_driver_delegates_to_owner_without_electronic_calculations(monkeypatch):
    from tools.campaigns import saccharin_beyond_pmm_certification as driver

    sentinel = object()
    calls = []

    def owner(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(driver, "adaptive_projected_clustering", owner)
    assert driver._adaptive_projected_clustering(
        None, None, None, None, None, None, None, None, "policy",
    ) is sentinel
    assert calls[0][1]["policy"] == "policy"
    assert callable(calls[0][1]["project_cluster"])
