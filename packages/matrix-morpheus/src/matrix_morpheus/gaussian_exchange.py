"""Consume calculated L9999 corrections separately from measured constants."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .contracts import IsotopologueObservation, VibrationalCorrection
from .performance import mass_vector_for_observation

GAUSSIAN_DELTAVIB_SCHEMA = "matrix.morpheus.gaussian_deltavib.v1"


def observations_with_gaussian_deltavib(
    observations: tuple[IsotopologueObservation, ...],
    corrections: Path | str,
    *,
    atoms: Sequence[str],
) -> tuple[IsotopologueObservation, ...]:
    """Attach calculated corrections without changing measured data or weights.

    ``corrections`` can be the JSON deck or its enclosing Gaussian output.
    Labels and isotope masses must agree with the separate observations.
    """
    path = Path(corrections)
    text = path.read_text(encoding="utf-8")
    if "BEGIN MORPHEUS JSON" in text:
        blocks = text.split("BEGIN MORPHEUS JSON")[1:]
        if len(blocks) != 1 or "END MORPHEUS JSON" not in blocks[0]:
            raise ValueError("select exactly one complete L9999 MORPHEUS export")
        text = blocks[0].split("END MORPHEUS JSON", 1)[0]
    payload = json.loads(text)
    if payload.get("schema") != GAUSSIAN_DELTAVIB_SCHEMA:
        raise ValueError("unsupported Gaussian DeltaVib schema")
    if (payload.get("units"), payload.get("axes"), payload.get("definition"),
            payload.get("correction_convention")) != ("MHz", "abc", "B0-Be", "subtract"):
        raise ValueError("DeltaVib requires MHz, principal abc axes and B0-Be")
    rows = payload.get("isotopologues", ())
    by_label = {row["label"]: row for row in rows}
    labels = [obs.label for obs in observations]
    if len(set(labels)) != len(labels) or len(by_label) != len(rows):
        raise ValueError("duplicate isotope label")
    if set(by_label) != set(labels):
        raise ValueError("calculated and experimental isotope labels must match exactly")
    updated = []
    for observation in observations:
        row = by_label[observation.label]
        mass = np.asarray(row["masses_u"], dtype=float)
        expected = mass_vector_for_observation(tuple(atoms), observation)
        if (mass.shape != expected.shape or not np.isfinite(mass).all()
                or np.any(mass <= 0) or not np.allclose(mass, expected, rtol=0, atol=5e-7)):
            raise ValueError(f"isotope masses/atom order disagree for {observation.label}")
        delta = tuple(float(row[f"delta_{axis}_MHz"]) for axis in "ABC")
        if not np.isfinite(delta).all():
            raise ValueError(f"nonfinite DeltaVib for {observation.label}")
        updated.append(replace(observation, correction=VibrationalCorrection(
            *delta, source=f"GDV-J32+ L9999 resonance-free isotope DeltaVib: {path.name}",
            convention="subtract")))
    return tuple(updated)
