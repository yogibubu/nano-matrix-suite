"""Connectivity-event detection for AutoMeKin-style trajectory analysis.

The detector deliberately works on Mayer (or equivalent) bond-order matrices;
it does not infer chemistry from a single geometric distance.  A trajectory
driver can call :meth:`BondOrderEventDetector.observe` after each electronic
structure evaluation and use the returned event as a TS-search seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from matrix_chem.topology.pykko_radii import covalent_radius

_ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17}


@dataclass(frozen=True)
class BondOrderEvent:
    """One deduplicated connectivity change."""

    step: int
    broken: tuple[tuple[int, int], ...]
    formed: tuple[tuple[int, int], ...]
    signature: str


def _pairs(matrix: np.ndarray, threshold: float) -> frozenset[tuple[int, int]]:
    indices = np.argwhere(np.triu(matrix >= threshold, 1))
    return frozenset((int(left), int(right)) for left, right in indices)


class BondOrderEventDetector:
    """Detect persistent bond-order connectivity changes in a trajectory.

    ``formed_threshold`` and ``broken_threshold`` may be different to provide
    hysteresis.  ``persistence`` prevents one noisy electronic-structure point
    from becoming a reaction event.  The initial matrix establishes the
    reference connectivity and does not itself emit an event.
    """

    def __init__(
        self,
        atoms: Sequence[str],
        *,
        formed_threshold: float = 0.30,
        broken_threshold: float = 0.20,
        persistence: int = 2,
        dedup_window: int = 25,
    ) -> None:
        self.atoms = tuple(str(atom) for atom in atoms)
        self.formed_threshold = float(formed_threshold)
        self.broken_threshold = float(broken_threshold)
        self.persistence = int(persistence)
        self.dedup_window = int(dedup_window)
        if not self.atoms or not (0.0 <= self.broken_threshold <= self.formed_threshold):
            raise ValueError("invalid bond-order thresholds")
        if self.persistence < 1 or self.dedup_window < 0:
            raise ValueError("persistence and dedup_window must be non-negative")
        self._connectivity: frozenset[tuple[int, int]] | None = None
        self._candidate: tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]], int] | None = None
        self._events: list[BondOrderEvent] = []

    @property
    def events(self) -> tuple[BondOrderEvent, ...]:
        return tuple(self._events)

    def observe(self, step: int, bond_orders: np.ndarray) -> BondOrderEvent | None:
        values = np.asarray(bond_orders, dtype=float)
        n = len(self.atoms)
        if values.shape != (n, n) or np.any(~np.isfinite(values)):
            raise ValueError("bond-order matrix must be finite and square")
        # Hysteresis: classify existing bonds with the lower threshold and
        # newly proposed bonds with the higher threshold.
        if self._connectivity is None:
            self._connectivity = _pairs(values, self.formed_threshold)
            return None
        current = set(self._connectivity)
        high = _pairs(values, self.formed_threshold)
        low = _pairs(values, self.broken_threshold)
        broken = frozenset(current - low)
        formed = frozenset(high - current)
        candidate = (broken, formed)
        if not broken and not formed:
            self._candidate = None
            return None
        if self._candidate is None or self._candidate[:2] != candidate:
            self._candidate = (broken, formed, 1)
            if self.persistence > 1:
                return None
        count = self._candidate[2] + 1
        self._candidate = (broken, formed, count)
        if count < self.persistence:
            return None
        signature = "broken:" + ",".join(f"{a}-{b}" for a, b in sorted(broken))
        signature += ";formed:" + ",".join(f"{a}-{b}" for a, b in sorted(formed))
        if any(event.signature == signature and int(step) - event.step <= self.dedup_window for event in self._events):
            self._connectivity = frozenset((current - broken) | formed)
            self._candidate = None
            return None
        event = BondOrderEvent(int(step), tuple(sorted(broken)), tuple(sorted(formed)), signature)
        self._events.append(event)
        self._connectivity = frozenset((current - broken) | formed)
        self._candidate = None
        return event

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": "matrix.mifune.bond_order_event_state.v1",
            "atoms": list(self.atoms),
            "formed_threshold": self.formed_threshold,
            "broken_threshold": self.broken_threshold,
            "persistence": self.persistence,
            "dedup_window": self.dedup_window,
            "events": [event.__dict__ for event in self._events],
            "connectivity": (
                None if self._connectivity is None
                else [list(pair) for pair in sorted(self._connectivity)]
            ),
            "candidate": (
                None if self._candidate is None
                else {
                    "broken": [list(pair) for pair in sorted(self._candidate[0])],
                    "formed": [list(pair) for pair in sorted(self._candidate[1])],
                    "count": self._candidate[2],
                }
            ),
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, object]) -> BondOrderEventDetector:
        """Restore hysteresis, pending persistence and deduplication state."""

        if payload.get("schema") != "matrix.mifune.bond_order_event_state.v1":
            raise ValueError("unsupported MIFUNE bond-order event state")
        detector = cls(
            payload["atoms"],
            formed_threshold=float(payload["formed_threshold"]),
            broken_threshold=float(payload["broken_threshold"]),
            persistence=int(payload["persistence"]),
            dedup_window=int(payload["dedup_window"]),
        )

        def pairs(raw: object) -> frozenset[tuple[int, int]]:
            if not isinstance(raw, (list, tuple)):
                raise ValueError("invalid MIFUNE event pair state")
            result = frozenset((int(pair[0]), int(pair[1])) for pair in raw)
            if any(a < 0 or a >= b or b >= len(detector.atoms) for a, b in result):
                raise ValueError("invalid MIFUNE event atom indices")
            return result

        connectivity = payload.get("connectivity")
        detector._connectivity = None if connectivity is None else pairs(connectivity)
        candidate = payload.get("candidate")
        if candidate is not None:
            if not isinstance(candidate, dict) or detector._connectivity is None:
                raise ValueError("invalid pending MIFUNE event")
            count = int(candidate["count"])
            if count < 1 or count >= detector.persistence:
                raise ValueError("invalid pending MIFUNE event count")
            detector._candidate = (pairs(candidate["broken"]), pairs(candidate["formed"]), count)
        raw_events = payload.get("events", [])
        if not isinstance(raw_events, list):
            raise ValueError("invalid MIFUNE event history")
        detector._events = [
            BondOrderEvent(
                int(item["step"]),
                tuple(sorted(pairs(item["broken"]))),
                tuple(sorted(pairs(item["formed"]))),
                str(item["signature"]),
            )
            for item in raw_events
        ]
        return detector


@dataclass(frozen=True)
class BOTSReactionEvent:
    """Reactive bond-order peak detected from a trajectory time series."""

    frame: int
    pair: tuple[int, int]
    direction: str
    score: float
    bond_order: float


def detect_bbfs_events(
    coordinates_bohr: np.ndarray,
    atoms: Sequence[str],
    *,
    sample_interval_fs: float,
    window_fs: float = 20.0,
    bond_scale: float = 1.25,
) -> tuple[BondOrderEvent, ...]:
    """Detect persistent connectivity changes using AutoMeKin BBFS rules.

    Distances are normalized by Pyykko covalent-radius sums. A candidate must
    remain changed for the requested time window; transient collisions are
    therefore rejected before TS guesses are created.
    """

    frames = np.asarray(coordinates_bohr, dtype=float)
    labels = tuple(str(atom) for atom in atoms)
    if frames.ndim != 3 or frames.shape[2] != 3 or frames.shape[1] != len(labels):
        raise ValueError("coordinates_bohr must have shape (frames, atoms, 3)")
    if sample_interval_fs <= 0.0 or window_fs <= 0.0:
        raise ValueError("BBFS time intervals must be positive")
    radii = np.asarray([covalent_radius(_ATOMIC_NUMBERS.get(atom, 6)) for atom in labels], dtype=float)
    scale = radii[:, None] + radii[None, :]
    distances = np.linalg.norm(frames[:, :, None, :] - frames[:, None, :, :], axis=-1) * 0.529177210903
    initial = distances[0] <= float(bond_scale) * scale
    np.fill_diagonal(initial, False)
    initial_pairs = {(i, j) for i in range(len(labels)) for j in range(i + 1, len(labels)) if initial[i, j]}
    persistence = max(1, int(round(float(window_fs) / float(sample_interval_fs))))
    candidates: list[BondOrderEvent] = []
    previous = initial_pairs
    run_signature: tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]]] | None = None
    run_start = 0
    for frame_index, distance in enumerate(distances):
        connected = {(i, j) for i in range(len(labels)) for j in range(i + 1, len(labels)) if distance[i, j] <= 1.10 * scale[i, j]}
        broken = frozenset(previous - connected)
        formed = frozenset(connected - previous)
        signature = (broken, formed)
        if not broken and not formed:
            run_signature = None
            continue
        if signature != run_signature:
            run_signature = signature
            run_start = frame_index
        if frame_index - run_start + 1 < persistence:
            continue
        text = "broken:" + ",".join(f"{i}-{j}" for i, j in sorted(broken)) + ";formed:" + ",".join(f"{i}-{j}" for i, j in sorted(formed))
        if not any(event.signature == text for event in candidates):
            candidates.append(BondOrderEvent(frame_index, tuple(sorted(broken)), tuple(sorted(formed)), text))
        previous = connected
        run_signature = None
    return tuple(candidates)


def _lowpass(values: np.ndarray, sample_interval_fs: float, cutoff_cm1: float) -> np.ndarray:
    """FFT low-pass filter matching the BOTS cutoff convention."""

    count = values.shape[0]
    if count < 4 or cutoff_cm1 <= 0.0:
        return values.copy()
    frequencies_hz = np.fft.rfftfreq(count, d=sample_interval_fs * 1.0e-15)
    wavenumbers = frequencies_hz / 2.99792458e10
    spectrum = np.fft.rfft(values, axis=0)
    spectrum[wavenumbers > float(cutoff_cm1)] = 0.0
    return np.fft.irfft(spectrum, n=count, axis=0)


def detect_bots_events(
    bond_order_series: np.ndarray,
    *,
    sample_interval_fs: float,
    cutoff_cm1: float = 200.0,
    sigma_threshold: float = 2.5,
    min_separation_frames: int = 5,
) -> tuple[BOTSReactionEvent, ...]:
    """Detect BOTS-style reactive peaks from ``frames x atoms x atoms`` data.

    The implementation follows AutoMeKin's public contract: low-pass filter
    the bond-order signal, score peaks in its frame-to-frame change, and keep
    only local maxima above ``sigma_threshold`` standard deviations.
    """

    series = np.asarray(bond_order_series, dtype=float)
    if series.ndim != 3 or series.shape[1] != series.shape[2] or series.shape[0] < 3:
        raise ValueError("bond_order_series must have shape (frames, atoms, atoms)")
    if not np.all(np.isfinite(series)) or sample_interval_fs <= 0.0 or sigma_threshold <= 0.0:
        raise ValueError("BOTS inputs must be finite and positive")
    smoothed = _lowpass(series, float(sample_interval_fs), float(cutoff_cm1))
    derivative = np.diff(smoothed, axis=0)
    candidates: list[BOTSReactionEvent] = []
    for left in range(series.shape[1]):
        for right in range(left + 1, series.shape[2]):
            signal = derivative[:, left, right]
            scale = float(np.std(signal))
            if scale <= 1.0e-12:
                continue
            score = np.abs(signal) / scale
            threshold = float(sigma_threshold)
            for index in range(1, len(score) - 1):
                if score[index] < threshold or score[index] < score[index - 1] or score[index] < score[index + 1]:
                    continue
                candidates.append(BOTSReactionEvent(index + 1, (left, right), "formed" if signal[index] > 0 else "broken", float(score[index]), float(smoothed[index + 1, left, right])))
    selected: list[BOTSReactionEvent] = []
    for event in sorted(candidates, key=lambda item: item.score, reverse=True):
        if any(event.pair == previous.pair and abs(event.frame - previous.frame) < int(min_separation_frames) for previous in selected):
            continue
        selected.append(event)
    return tuple(sorted(selected, key=lambda item: item.frame))


__all__ = ["BOTSReactionEvent", "BondOrderEvent", "BondOrderEventDetector", "detect_bbfs_events", "detect_bots_events"]
