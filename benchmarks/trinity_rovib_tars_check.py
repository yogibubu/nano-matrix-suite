"""Independent Eq. 50 contraction check against the supplied TARS code.

Set PYTHONPATH to include ``tars_complete`` and the nano-MATRIX source roots.
This diagnostic does not enter the TRINITY runtime dependency graph.
"""

import json

import numpy as np

from tars.numerics import wfromcm
from tars.properties import curvilinear_dbvib_from_g_derivatives

from matrix_trinity.sonic_rovibrational import rovibrational_constants_from_modal_derivatives


def run() -> dict:
    random = np.random.default_rng(20261010)
    frequencies = np.array((970.0, 1430.0))
    cubic = random.normal(size=(2, 2, 2)) * 10
    cubic = sum(cubic.transpose(p) for p in (
        (0, 1, 2), (1, 0, 2), (2, 1, 0),
        (0, 2, 1), (1, 2, 0), (2, 0, 1),
    )) / 6
    vibrational_first = random.normal(size=(2, 2, 2)) * 2
    vibrational_first = (vibrational_first
                         + vibrational_first.swapaxes(0, 1)) / 2
    zero = np.diag((*frequencies, 15.0, 12.0, 8.0))
    first = random.normal(size=(5, 5, 2)) * 2
    first = (first + first.swapaxes(0, 1)) / 2
    second = random.normal(size=(5, 5, 2)) * 2
    second = (second + second.swapaxes(0, 1)) / 2
    trinity = rovibrational_constants_from_modal_derivatives(
        frequencies, cubic, vibrational_first, zero, first, second,
    )
    tars = curvilinear_dbvib_from_g_derivatives(
        wfromcm(frequencies), cubic, vibrational_first, first, second,
        trinity.equilibrium_b_cm * 29979.2458,
    )
    residual = float(np.max(abs(trinity.delta_b_mhz - tars["dbvib_mhz"])))
    if residual > 1e-8:
        raise AssertionError(f"TARS and TRINITY DeltaVib differ by {residual} MHz")
    return {"frequencies_cm": frequencies.tolist(),
            "trinity_delta_b_mhz": trinity.delta_b_mhz.tolist(),
            "tars_delta_b_mhz": tars["dbvib_mhz"].tolist(),
            "max_difference_mhz": residual}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
