"""Read full Cartesian damped TDA response exported by the eT connection.

Electronic transformations and the CPP solve stay in eT. This module reads
their results; it neither runs an electronic job nor reconstructs missing
tensor components from oscillator strengths.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ETComplexResponse:
    frequency_hartree: float
    damping_hartree: float
    tensor_au: np.ndarray
    source_sha256: str


def read_et_complex_response(path):
    """Require successful termination, explicit units and nine unique entries."""
    source = Path(path).read_bytes()
    text = source.decode("utf-8", errors="replace")
    if "eT terminated successfully!" not in text:
        raise ValueError("eT response output did not terminate successfully")
    fingerprint = sha256(source).hexdigest()
    records = []
    current = None

    def finish():
        if current is None:
            return
        if (
            set(current["entries"]) != {(i, j) for i in range(3) for j in range(3)}
            or current.get("units") != "BOHR3"
            or "damping" not in current
        ):
            raise ValueError("Incomplete eT Cartesian response or missing units/damping")
        tensor = np.array([[current["entries"][i, j] for j in range(3)] for i in range(3)])
        frequency, damping = current["frequency"], current["damping"]
        if (
            not np.isfinite(tensor).all()
            or not np.isfinite([frequency, damping]).all()
            or frequency < 0
            or damping <= 0
        ):
            raise ValueError("Invalid eT frequency, damping or complex response")
        if not np.allclose(tensor, tensor.T, rtol=1e-7, atol=1e-8):
            raise ValueError("eT electric-dipole response violates Cartesian reciprocity")
        tensor.setflags(write=False)
        records.append(ETComplexResponse(frequency, damping, tensor, fingerprint))

    for line in text.splitlines():
        words = line.split()
        if not words:
            continue
        key = words[0]
        if key == "MATRIX_ET_FREQUENCY":
            finish()
            current = {"frequency": float(words[1].replace("D", "E")), "entries": {}}
        elif key in {"MATRIX_ET_DAMPING", "MATRIX_ET_ALPHA_UNITS", "MATRIX_ET_ALPHA"}:
            if current is None:
                raise ValueError("eT Cartesian response precedes its frequency")
            if key == "MATRIX_ET_DAMPING":
                current["damping"] = float(words[1].replace("D", "E"))
            elif key == "MATRIX_ET_ALPHA_UNITS":
                current["units"] = words[1]
            else:
                if len(words) != 5:
                    raise ValueError("Malformed eT complex tensor entry")
                index = int(words[1]) - 1, int(words[2]) - 1
                if index in current["entries"] or any(i not in range(3) for i in index):
                    raise ValueError("Duplicate or invalid eT Cartesian tensor index")
                current["entries"][index] = complex(
                    *(float(v.replace("D", "E")) for v in words[3:])
                )
    finish()
    if not records:
        raise ValueError("No complete eT complex TDA response was found")
    return tuple(records)
