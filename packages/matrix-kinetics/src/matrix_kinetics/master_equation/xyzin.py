"""Master-equation requests and results in the shared enriched XYZ container.

CORE owns section parsing and atomic publication. Geometry and all sections
owned by other tools are preserved. The structured request remains the same
scientific contract used by the Python API; no second numerical path exists.
"""

from pathlib import Path
import json

from matrix_core import (
    read_sectioned_lines,
    section_content,
    parse_key_value_section,
    key_value_section_lines,
)
from matrix_core.sectioned_xyz import replace_section_in_lines
from matrix_core.atomic_io import atomic_write_text, atomic_json_write

SECTION = "MASTER_EQUATION"
SCHEMA = "oracle.xyz.master_equation.v1"
REQUEST_SCHEMAS = {
    "matrix.kinetics.master_equation.request.v1",
    "matrix.kinetics.master_equation.network_request.v1",
}


def _encoded(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def request_digest(request):
    from matrix_core.content_cache import canonical_sha256

    return canonical_sha256(request)


def _values(path):
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(target)
    lines = read_sectioned_lines(target)
    if sum(line.strip().upper() == "#" + SECTION for line in lines) != 1:
        raise ValueError("exactly one MASTER_EQUATION section is required")
    values = parse_key_value_section(section_content(lines, SECTION))
    if values.get("SCHEMA") != SCHEMA:
        raise ValueError("unsupported MASTER_EQUATION section schema")
    return values


def read_request(path):
    values = _values(path)
    try:
        request = json.loads(values["REQUEST"])
    except (KeyError, json.JSONDecodeError) as exc:
        raise ValueError("a complete structured MASTER_EQUATION request is required") from exc
    if not isinstance(request, dict) or request.get("schema") not in REQUEST_SCHEMAS:
        raise ValueError("unsupported master-equation request schema")
    if values.get("REQUEST_SHA256") != request_digest(request):
        raise ValueError("MASTER_EQUATION request identity does not match its content")
    return request


def write_request(path, request):
    """Attach a request to an existing XYZIN and invalidate its previous result."""
    if not isinstance(request, dict) or request.get("schema") not in REQUEST_SCHEMAS:
        raise ValueError("supported master-equation request required")
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError("attach the request to an existing molecular XYZIN")
    # Use the resident geometry reader to reject incomplete XYZ containers.
    from matrix_chem import read_enriched_xyz

    read_enriched_xyz(target)
    lines = key_value_section_lines(
        SCHEMA, {"REQUEST_SHA256": request_digest(request), "REQUEST": _encoded(request)}
    )
    original = read_sectioned_lines(target)
    if sum(line.strip().upper() == "#" + SECTION for line in original) > 1:
        raise ValueError("duplicate MASTER_EQUATION sections are ambiguous")
    atomic_write_text(target, "\n".join(replace_section_in_lines(original, SECTION, lines)) + "\n")


def write_result(input_path, output_path, result):
    """Publish a completed result with its exact request identity atomically."""
    request = read_request(input_path)
    if result.get("energy_reference") != request.get("energy_reference"):
        raise ValueError("result and XYZIN request must share the energy reference")
    identified = dict(result, request_sha256=request_digest(request))
    lines = key_value_section_lines(
        SCHEMA,
        {
            "REQUEST_SHA256": request_digest(request),
            "REQUEST": _encoded(request),
            "RESULT": _encoded(identified),
        },
    )
    content = replace_section_in_lines(read_sectioned_lines(Path(input_path)), SECTION, lines)
    atomic_write_text(output_path, "\n".join(content) + "\n")
    return identified


def read_result(path):
    request = read_request(path)
    try:
        result = json.loads(_values(path)["RESULT"])
    except (KeyError, json.JSONDecodeError) as exc:
        raise ValueError("no completed master-equation result in this XYZIN") from exc
    if result.get("request_sha256") != request_digest(request):
        raise ValueError("result does not belong to the current XYZIN request")
    return result


def load_request(path):
    target = Path(path)
    return (
        read_request(target)
        if target.suffix.lower() == ".xyzin"
        else json.loads(target.read_text())
    )


def publish_result(input_path, output_path, result):
    if Path(output_path).suffix.lower() == ".xyzin":
        if Path(input_path).suffix.lower() != ".xyzin":
            raise ValueError("XYZIN output requires an existing input geometry container")
        return write_result(input_path, output_path, result)
    atomic_json_write(output_path, result, allow_nan=False)
    return result
