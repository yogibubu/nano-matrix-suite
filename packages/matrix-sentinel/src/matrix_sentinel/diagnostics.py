"""Sampling-efficiency diagnostics shared by MATRIX Monte Carlo workflows."""

from __future__ import annotations

import numpy as np


def integrated_autocorrelation_time(
    values: np.ndarray,
    *,
    maximum_lag: int | None = None,
) -> float:
    """Estimate the integrated autocorrelation time by the initial-positive sequence."""

    samples = np.asarray(values, dtype=float).reshape(-1)
    if len(samples) < 4 or np.any(~np.isfinite(samples)):
        raise ValueError("autocorrelation analysis needs at least four finite samples")
    centered = samples - np.mean(samples)
    variance = float(centered @ centered)
    if variance <= 0.0:
        return 1.0
    size = 1 << (2 * len(samples) - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=size)
    correlation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=size)[: len(samples)]
    correlation /= correlation[0]
    limit = len(samples) - 1 if maximum_lag is None else min(int(maximum_lag), len(samples) - 1)
    if limit < 1:
        return 1.0
    tau = 1.0
    for left in range(1, limit + 1, 2):
        pair = correlation[left : min(left + 2, limit + 1)]
        pair_sum = float(np.sum(pair))
        if pair_sum <= 0.0:
            break
        tau += 2.0 * pair_sum
    return max(1.0, float(tau))


def effective_sample_size(
    values: np.ndarray,
    *,
    maximum_lag: int | None = None,
) -> float:
    """Return the scalar effective sample count."""

    samples = np.asarray(values, dtype=float).reshape(-1)
    return min(
        float(len(samples)),
        float(len(samples)) / integrated_autocorrelation_time(samples, maximum_lag=maximum_lag),
    )


__all__ = ["effective_sample_size", "integrated_autocorrelation_time"]
