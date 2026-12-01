"""Exact-enumeration regression of the GVPT2 effective-energy REWL connection."""
from dataclasses import replace
from itertools import product
import json

import numpy as np
import pytest
from numba import njit

from matrix_sentinel._effective_quantum_wl_cpu import model_energy, uniform_composition
from matrix_sentinel.effective_quantum_rewl import _domains, _energy_enclosure
from matrix_trinity.gvpt2_rate_model import EffectiveQuantumRateModel, _channel


def make_model(categories=(("scalar", "reference"),)):
    channels = tuple(sorted({_channel(np.array(shift), np.array([0, 0]), sa, sb)
                             for sa, _ in categories for sb, _ in categories
                             for shift in ([1, 0], [0, 1])}))
    latent = np.array([.12, -.08, .04, -.03]+[-.35, .2]*(len(categories)-1))
    return EffectiveQuantumRateModel("regression-common-frame", np.array([4., 4.]),
        ((0, 1),), categories, latent,
        np.array([17., 400., 620., -12., 8., 20.]),
        np.tile(np.array([1., .08, -.03]), (len(channels), 1)),
        np.full(len(channels), 1e-7), channels, 1, np.array([4, 4]), 4,
        {"purpose": "finite-domain numerical regression; not a molecular fit"}, {})


def enumerate_domain(model, definitions=None):
    packed = _domains(model, definitions, 100000, False)
    labels, lower, upper, caps, matrices, moduli, residues, sizes, offsets, counts = packed
    rows, cats = [], []
    for c in range(len(labels)):
        for state in product(*(range(int(a), int(b)+1) for a, b in zip(lower[c], upper[c]))):
            n = np.array(state, np.int64)
            if sum(state) > caps[c]:
                continue
            if any(int(matrices[c, k] @ n) % moduli[c, k] != residues[c, k] for k in range(sizes[c])):
                continue
            rows.append(n)
            cats.append(c)
    rows, cats = np.array(rows), np.array(cats)
    sectors, branches = tuple(labels[c][0] for c in cats), tuple(labels[c][1] for c in cats)
    energies = model.energies(rows, sectors=sectors, branches=branches)
    return packed, rows, cats, sectors, branches, energies


def controls(**updates):
    config = dict(inverse_temperatures=np.array([.001, .004, .008]), energy_bins=12,
        ladders=4, adaptation_steps=120000, measurement_steps=80000, burn_in_steps=4096,
        block_steps=1024, target_log_modification_factor=.002,
        partition_relative_standard_error=.025, seed=71319)
    config.update(updates)
    return config


def assert_thermodynamics(result, energies, beta, record_property, name):
    weights = np.exp(-energies[:, None]*beta)
    exact = np.array([weights.sum(axis=0), (weights*energies[:, None]).sum(axis=0),
                      (weights*energies[:, None]**2).sum(axis=0)])
    actual = np.array([result.partition_sums, result.first_energy_sums, result.second_energy_sums])
    relative = abs(actual/exact-1)
    assert result.diagnostics["adaptation_converged"], result.diagnostics
    assert result.diagnostics["measurement_complete"], result.diagnostics
    assert result.diagnostics["sampling_converged"], result.diagnostics
    assert result.diagnostics["frozen_bias_unchanged"]
    assert result.diagnostics["total_domain_states"] == len(energies)
    assert result.density_of_states.sum() == pytest.approx(len(energies), rel=5e-13)
    assert np.max(relative) < .035
    record_property(name, json.dumps(dict(states=len(energies), maximum_relative_error=float(relative.max()),
        partition_relative_errors=relative[0].tolist(), first_moment_relative_errors=relative[1].tolist(),
        second_moment_relative_errors=relative[2].tolist(),
        partition_relative_standard_errors=(result.partition_standard_error/result.partition_sums).tolist(),
        final_modification_factor=float(max(result.diagnostics["final_log_modification_factors"])),
        exchange_attempts=result.diagnostics["exchange_attempts"].tolist(),
        exchange_accepts=result.diagnostics["exchange_accepts"].tolist())))


def test_compiled_energy_counts_and_enclosure_match_full_model(record_property):
    model = make_model((("A", "lower"), ("E", "upper")))
    definitions = {cat: {"congruences": [{"coefficients": [1, 0], "modulus": 2, "residue": c}]}
                   for c, cat in enumerate(model.categories)}
    packed, rows, cats, _, _, energies = enumerate_domain(model, definitions)
    _, lower, upper, caps, _, _, _, _, offsets, counts = packed
    native = np.array([model_energy(n, c, model.scales, np.array(model.mode_pairs),
                       model.latent_parameters, offsets, model.energy_coefficients_cm) for n, c in zip(rows, cats)])
    np.testing.assert_allclose(native, energies, rtol=2e-14, atol=2e-12)
    assert counts == [int(np.sum(cats == c)) for c in range(len(counts))]
    low, high = _energy_enclosure(model, lower, upper, offsets)
    assert low < min(energies) and high > max(energies)
    assert caps.tolist() == [4, 4]
    record_property("compiled_energy", json.dumps(dict(states=len(rows), counts=counts,
        maximum_error_cm=float(max(abs(native-energies))), enclosure_cm=[low, high],
        observed_energy_range_cm=[float(min(energies)), float(max(energies))])))


@njit(cache=True)
def composition_samples(seed):
    np.random.seed(seed)
    samples = np.empty((20000, 2), np.int64)
    for i in range(len(samples)):
        samples[i] = uniform_composition(2, 3)
    return samples


def test_global_composition_proposal_covers_uniform_simplex():
    # Distributional sanity check: no category/domain rejection enters this rule.
    samples = composition_samples(71319)
    assert np.all(samples >= 0) and np.all(samples.sum(axis=1) <= 3)
    _, counts = np.unique(samples, axis=0, return_counts=True)
    assert len(counts) == 10
    assert max(abs(counts/2000.-1)) < .12


def test_single_category_full_energy_and_roundtrip(tmp_path, record_property):
    model = make_model()
    path = tmp_path/"effective-model.json"
    model.save(path)
    loaded = EffectiveQuantumRateModel.load(path)
    _, _, _, _, _, energies = enumerate_domain(loaded)
    config = controls()
    result = loaded.sample_wang_landau(**config)
    assert_thermodynamics(result, energies, config["inverse_temperatures"], record_property, "single_category")
    assert not result.diagnostics["physical_domain_qualified"]


def test_interleaved_parity_windows_rates_and_checkpoint(record_property):
    model = make_model((("A", "lower"), ("E", "upper")))
    definitions = {cat: {"congruences": [{"coefficients": [1, 0], "modulus": 2, "residue": c}]}
                   for c, cat in enumerate(model.categories)}
    packed, rows, cats, sectors, branches, energies = enumerate_domain(model, definitions)
    calls = []

    def emission(occupations, *, sectors, branches):
        calls.append(len(occupations))
        final = occupations.copy()
        allowed = occupations[:, 0] > 0
        final[allowed, 0] -= 1
        final_sectors = tuple("E" if s == "A" else "A" for s in sectors)
        final_branches = tuple("upper" if b == "lower" else "lower" for b in branches)
        rates = model.rates(occupations, final, allowed=allowed,
            initial_sectors=sectors, final_sectors=final_sectors,
            initial_branches=branches, final_branches=final_branches)
        return np.column_stack((rates, occupations[:, 0] % 2))

    config = controls(window_bins=8, category_domains=definitions, observables={"emission": emission},
                      measurement_steps=40960)
    first = model.sample_wang_landau(**config)
    assert first.diagnostics["measurement_complete"], first.diagnostics
    assert calls and len(calls) == 40
    prior_calls = len(calls)
    config["measurement_steps"] = 81920
    result = model.sample_wang_landau(**config, resume=first.checkpoint)
    assert len(calls)-prior_calls == 40
    assert result.diagnostics["previous_measurement_steps"] == 40960
    assert result.diagnostics["measurement_steps_per_replica"] == 81920
    np.testing.assert_array_equal(first.checkpoint["biases"], result.checkpoint["biases"])
    assert_thermodynamics(result, energies, config["inverse_temperatures"], record_property, "interleaved_parity")
    assert np.all(result.diagnostics["exchange_accepts"] > 0)
    # The callback rates, state label transport, and frozen within-bin averages
    # are compared with the independent exact resolved-state table.
    exact_values = emission(rows, sectors=sectors, branches=branches)
    cell = np.minimum(len(result.density_of_states)-1,
                      np.searchsorted(result.energy_bin_edges_cm, energies, side="right")-1)
    exact_hist = np.bincount(cell, minlength=len(result.density_of_states))
    active = np.flatnonzero(exact_hist)
    standardized_errors = []
    for i in active:
        within_bin = exact_values[cell == i]
        expected = within_bin.mean(axis=0)
        actual = result.microcanonical_properties["emission"]["mean"][i]
        sample_count = result.microcanonical_properties["emission"]["sample_count"][i]
        assert sample_count > 0
        standard_error = np.sqrt(within_bin.var(axis=0)/sample_count)
        # Snapshots have a separate (much smaller) effective budget than the
        # per-proposal thermodynamic moments. Compare to sampling uncertainty.
        assert np.all(abs(actual-expected) <= 6*standard_error+1e-12)
        standardized_errors.extend(np.divide(abs(actual-expected), standard_error,
            out=np.zeros_like(expected), where=standard_error > 0))
    record_property("rate_observable", json.dumps(dict(
        maximum_standardized_error=float(max(standardized_errors)),
        comparison="exact within-bin mean; six-sigma snapshot allowance")))
    # At a block boundary, staged and uninterrupted frozen measurements agree
    # bit for bit, including labels and observable accumulators.
    uninterrupted = model.sample_wang_landau(**config)
    for key in ("states", "categories", "energies", "production_hist", "moments", "property_counts"):
        np.testing.assert_array_equal(result.checkpoint[key], uninterrupted.checkpoint[key])
    np.testing.assert_array_equal(result.checkpoint["property_sums"]["emission"],
                                  uninterrupted.checkpoint["property_sums"]["emission"])
    changed = replace(model, energy_coefficients_cm=model.energy_coefficients_cm+np.array([1., 0, 0, 0, 0, 0]))
    with pytest.raises(ValueError, match="signature"):
        changed.sample_wang_landau(**config, resume=result.checkpoint)
    assert packed[-1] == [9, 6]
    record_property("checkpoint", json.dumps(dict(bitwise_block_boundary_resume=True,
        frozen_bias_preserved=True, changed_energy_rejected=True,
        rates_observable_checked=True, exact_category_counts=packed[-1])))


def test_domains_and_memory_controls_reject_unsafe_inference():
    model = make_model((("A", "lower"), ("E", "upper")))
    with pytest.raises(ValueError, match="explicit category_domains"):
        model.sample_wang_landau(**controls(adaptation_steps=0, measurement_steps=0))
    with pytest.raises(ValueError, match="calibration envelope"):
        model.sample_wang_landau(**controls(category_domains={model.categories[0]: {"max_total_quanta": 5}}))
    with pytest.raises(MemoryError, match="maximum_dp_states"):
        model.sample_wang_landau(**controls(category_domains={model.categories[0]: {}}, maximum_dp_states=1))


def test_nonmonotone_energy_with_negative_origin(record_property):
    model = EffectiveQuantumRateModel("nonmonotone-regression", np.array([4.]), (),
        (("scalar", "reference"),), np.array([.2]), np.array([-20., 400., -300.]),
        np.empty((0, 2)), np.empty(0), (), 1, np.array([4]), 4, {}, {})
    _, _, _, _, _, energies = enumerate_domain(model)
    assert energies[0] < 0 and energies[-1] < energies[-2]
    config = controls(energy_bins=8)
    result = model.sample_wang_landau(**config)
    assert_thermodynamics(result, energies, config["inverse_temperatures"], record_property, "nonmonotone")
