"""Per-condition restart using the shared CORE scientific-state cache contract."""

from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import scipy


def cached_condition(request, temperature, pressure, calculate):
    """Reuse completed exact conditions; changed inputs/code invalidate entries.

    Scheduling and the checkpoint location do not enter scientific identity.
    T,p grids are replaced by the current condition so added grid points retain
    prior work. Numerical solver controls and every physical input do enter.
    Writes use CORE atomic IO; an interrupted computation leaves no valid row.
    """
    settings = request.get("execution", {})
    directory = settings.get("checkpoint_directory")
    if directory is None:
        return calculate()
    from matrix_core.content_cache import (
        canonical_sha256,
        scientific_state_key,
        scientific_cache_envelope,
        unwrap_scientific_cache,
    )
    from matrix_core.atomic_io import atomic_json_write
    import matrix_core.content_cache as owner

    payload = {
        k: v for k, v in request.items() if k not in ("execution", "temperatures_K", "pressures_Pa")
    }
    if "capture" in payload:
        capture = dict(payload["capture"])
        index = list(request["temperatures_K"]).index(temperature)
        capture["reactant_log_partition_per_cm3"] = capture["reactant_log_partition_per_cm3"][index]
        payload["capture"] = capture
    payload.update(temperature_K=float(temperature), pressure_Pa=float(pressure))
    sources = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    from .. import rates as rate_owner

    sources["kinetics_rates"] = hashlib.sha256(Path(rate_owner.__file__).read_bytes()).hexdigest()
    sources["core_cache"] = hashlib.sha256(Path(owner.__file__).read_bytes()).hexdigest()
    sources["runtime"] = canonical_sha256(
        dict(numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version())
    )
    key = scientific_state_key(
        "chemical_master_equation.condition",
        inputs=dict(request=canonical_sha256(payload)),
        contracts=sources,
    )
    target = Path(directory) / f"{key}.json"
    if settings.get("resume", True) and target.exists():
        record = json.loads(target.read_text())
        result = unwrap_scientific_cache(record, expected_state_sha256=key)
        if result is not None:
            return result
    result = calculate()
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(target, scientific_cache_envelope(result, state_sha256=key), allow_nan=False)
    return result
