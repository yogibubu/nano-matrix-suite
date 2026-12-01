"""Finite predeclared energy-grid convergence using supplied qualified inputs.

No molecular data are acquired, interpolated or silently extended. Every
candidate belongs to the same declared physical source model. Refinement and
upper-energy coverage are separate finite sequences supplied by the caller.
"""

from dataclasses import dataclass
import numpy as np
from .workflow import run_request


@dataclass(frozen=True)
class GridConvergence:
    qualified: bool
    comparison_relative_errors: tuple
    maximum_absolute_errors: tuple
    result: dict
    evaluated_candidates: int
    physical_model_sha256: str
    observable: str


def _values(result, path):
    selected = []
    for row in result["rows"]:
        value = row
        for name in path.split("."):
            value = value[name]
        if isinstance(value, dict):
            raise ValueError("convergence observable must identify one scalar channel")
        selected.append(float(value))
    values = np.asarray(selected)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("convergence requires finite nonnegative scalar rates/fluxes")
    return values


def qualify_energy_grids(
    requests,
    *,
    observable,
    relative_tolerance=0.01,
    absolute_tolerance=0.0,
    required_successive_comparisons=2,
    maximum_candidates=6,
):
    """Evaluate a bounded, predeclared list until successive grid changes pass.

    An absolute tolerance may explicitly exclude scientifically negligible
    rates. It is never imposed by this function. A declared common source
    digest is required; it identifies the molecular model, not the different
    finite grids derived from it. The final result is unchanged by qualification.
    """
    requests = tuple(requests)
    if (
        not 2 <= len(requests) <= maximum_candidates
        or not np.isfinite(relative_tolerance)
        or relative_tolerance <= 0
        or not np.isfinite(absolute_tolerance)
        or absolute_tolerance < 0
        or isinstance(required_successive_comparisons, bool)
        or not isinstance(required_successive_comparisons, int)
        or not 1 <= required_successive_comparisons < len(requests)
    ):
        raise ValueError(
            "finite candidate budget, positive relative tolerance and feasible comparison count required"
        )
    identities = {r.get("provenance", {}).get("physical_model_sha256") for r in requests}
    if len(identities) != 1 or None in identities:
        raise ValueError("all grids must declare the same physical source model digest")
    identity = next(iter(identities))
    if (
        not isinstance(identity, str)
        or len(identity) != 64
        or any(c not in "0123456789abcdef" for c in identity)
    ):
        raise ValueError("physical source identity must be a SHA256 digest")
    first = requests[0]
    wells = [
        (w["well"], tuple(w["included_sectors"]), w.get("kind", "grains")) for w in first["wells"]
    ]
    for request in requests:
        if (
            request["temperatures_K"] != first["temperatures_K"]
            or request["pressures_Pa"] != first["pressures_Pa"]
            or request["energy_reference"] != first["energy_reference"]
            or [
                (w["well"], tuple(w["included_sectors"]), w.get("kind", "grains"))
                for w in request["wells"]
            ]
            != wells
        ):
            raise ValueError(
                "convergence candidates must retain conditions, wells, sectors and absolute energy origin"
            )
    relative = []
    absolute = []
    successes = 0
    previous = None
    qualified = False
    for count, request in enumerate(requests, 1):
        result = run_request(request)
        values = _values(result, observable)
        if previous is not None:
            if values.shape != previous.shape:
                raise ValueError("grid requests produced different condition counts")
            difference = abs(values - previous)
            scale = np.maximum(abs(values), abs(previous))
            ratio = np.divide(difference, scale, out=np.zeros_like(scale), where=scale > 0)
            passed = np.all(difference <= absolute_tolerance + relative_tolerance * scale)
            relative.append(float(max(ratio, default=0)))
            absolute.append(float(max(difference, default=0)))
            successes = successes + 1 if passed else 0
            if successes >= required_successive_comparisons:
                qualified = True
                break
        previous = values
    return GridConvergence(
        qualified, tuple(relative), tuple(absolute), result, count, identity, observable
    )
