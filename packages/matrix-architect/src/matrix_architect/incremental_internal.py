"""KeyMaker owner for incremental ZAFF fits in individual internal coordinates."""
import json
from pathlib import Path

import numpy as np

from matrix_core.protocol_library import load_keymaker_protocol_library
from matrix_zaff.incremental import CutSamples, InternalCoordinate, fit_incremental_potential

PROTOCOL_ID = "zaff-incremental-internal.v1"
REQUEST_SCHEMA = "matrix.architect.incremental_internal_request.v1"


def run_incremental_internal_protocol(request):
    """Fit archived cuts and qualify independent controls before publishing."""
    request_path = Path(request) if isinstance(request, (str, Path)) else None
    if request_path is not None:
        payload = json.loads(request_path.read_text())
        output = Path(payload["output_path"])
        if not output.is_absolute():
            output = request_path.parent/output
    else:
        payload = dict(request)
        output = Path(payload["output_path"]) if payload.get("output_path") else None
    allowed = {"schema","coordinates","energy_reference","cuts","controls","permutation_generators",
               "source_sha256","maximum_total_degree","maximum_parameters","maximum_samples",
               "condition_limit","energy_tolerance_hartree","gradient_tolerance_hartree_per_unit",
               "output_path","source_description"}
    if payload.get("schema") != REQUEST_SCHEMA or set(payload)-allowed:
        raise ValueError("An individual-internal incremental fit request is required")
    source = payload.get("source_sha256","")
    if len(source)!=64 or any(c not in "0123456789abcdef" for c in source):
        raise ValueError("Bind the fixed acquisition source by its SHA-256")
    protocol = load_keymaker_protocol_library().resolve_action(
        "prediction_assignment","architect.incremental_internal_zaff")
    if (protocol.protocol_id != PROTOCOL_ID or protocol.status != "approved"
            or (protocol.owner_api,protocol.action) !=
            ("matrix_architect.incremental_internal","run_incremental_internal_protocol")):
        raise ValueError("The installed KeyMaker owner protocol does not match this fit")
    coordinates = tuple(InternalCoordinate(**{**c,"interval":tuple(c["interval"]),
                         "switch":tuple(c["switch"]) if c.get("switch") is not None else None})
                        for c in payload["coordinates"])
    samples = [CutSamples(tuple(c["coordinates"]),c["values"],c["energies"]) for c in payload["cuts"]]
    controls = payload["controls"]
    tolerance = float(payload["energy_tolerance_hartree"])
    gradient_tolerance = float(payload.get("gradient_tolerance_hartree_per_unit",tolerance))
    if not controls or not np.isfinite(tolerance) or tolerance<=0 or not np.isfinite(gradient_tolerance) or gradient_tolerance<=0:
        raise ValueError("Independent fit controls and positive accuracy targets are mandatory")
    n = len(coordinates)
    reference = np.array([c.reference for c in coordinates])
    fit_points = set()
    for sample in samples:
        q,e = sample.arrays(coordinates)
        for row in q:
            point = reference.copy()
            point[list(sample.coordinates)] = row
            fit_points.add(tuple(point))
    fit_array=np.array(list(fit_points))
    spans=np.array([c.interval[1]-c.interval[0] for c in coordinates])
    for control in controls:
        q=np.asarray(control["values"],dtype=float)
        if q.shape!=(n,) or not np.all(np.isfinite(q)):
            raise ValueError("Invalid independent control coordinates")
        if np.any(np.max(abs((fit_array-q)/spans),axis=1)<1e-10):
            raise ValueError("A validation point duplicates a fit point")
    model, stages = fit_incremental_potential(
        coordinates,payload["energy_reference"],samples,
        coordinate_permutations=payload.get("permutation_generators",()),
        maximum_total_degree=payload["maximum_total_degree"],
        maximum_parameters=payload["maximum_parameters"],maximum_samples=payload["maximum_samples"],
        condition_limit=payload.get("condition_limit",1e10),
        provenance=dict(source_sha256=source,source_description=payload.get("source_description",""),
                        protocol_id=protocol.protocol_id,protocol_sha256=protocol.sha256))
    energy_errors, gradient_errors = [], []
    supports = set()
    for control in controls:
        q = np.asarray(control["values"],dtype=float)
        if q.shape != (n,) or not np.isfinite(control["energy"]):
            raise ValueError("Invalid validation coordinates or energy")
        supports.add(tuple(np.flatnonzero(abs(q-reference)>1e-11)))
        energy_errors.append(model.energy(q)-float(control["energy"]))
        if "gradient" in control:
            gradient = np.asarray(control["gradient"],dtype=float)
            if gradient.shape != (n,) or not np.all(np.isfinite(gradient)):
                raise ValueError("Invalid independent control gradient")
            gradient_errors.extend(model.gradient(q)-gradient)
    if not {sample.coordinates for sample in samples}.issubset(supports):
        raise ValueError("Every fitted cut requires an independent validation point")
    maximum_error = float(np.max(abs(np.asarray(energy_errors))))
    maximum_gradient_error = float(np.max(abs(np.asarray(gradient_errors)))) if gradient_errors else None
    if maximum_error>tolerance or (maximum_gradient_error is not None and maximum_gradient_error>gradient_tolerance):
        raise ValueError(f"Incremental ZAFF control error exceeds its target: E={maximum_error:.6g}, gradient={maximum_gradient_error}")
    result = dict(schema="matrix.architect.incremental_internal_fit.v1",status="qualified",
                  protocol_id=protocol.protocol_id,protocol_sha256=protocol.sha256,
                  potential=model.to_dict(),stages=list(stages),
                  validation=dict(points=len(controls),maximum_energy_error_hartree=maximum_error,
                                  rms_energy_error_hartree=float(np.sqrt(np.mean(np.asarray(energy_errors)**2))),
                                  maximum_gradient_error_hartree_per_unit=maximum_gradient_error))
    if output is not None:
        output.parent.mkdir(parents=True,exist_ok=True)
        raw = (json.dumps(result,indent=2,allow_nan=False)+"\n").encode()
        temporary = output.with_suffix(output.suffix+".tmp")
        temporary.write_bytes(raw)
        temporary.replace(output)
    return result
