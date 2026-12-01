"""MIFUNE evaluator backed by the resident GDV/PM7 LINK adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from matrix_link import QMScanBackend, ScanPoint, run_qm_scan_points

from .capabilities import EvaluatorCapabilities
from .cartesian import AnalyticEvaluation

BOHR_TO_ANGSTROM = 0.529177210903


class GDVPM7Evaluator:
    """Analytic Cartesian PM7 energy/gradient evaluator for vacuum MIFUNE MD.

    The electronic calculation is delegated to the same GDV adapter used by
    LINK.  MIFUNE supplies Cartesian coordinates in bohr; GDV receives
    angstrom coordinates and returns gradients in hartree/bohr.
    """

    def __init__(self, settings: Mapping[str, object]):
        source = settings.get("xyzin")
        if not source:
            raise ValueError("PM7 evaluator requires evaluator.xyzin")
        self.xyzin = Path(str(source)).expanduser().resolve()
        if not self.xyzin.is_file():
            raise FileNotFoundError(self.xyzin)
        self.run_dir = Path(str(settings.get("run_dir", ".mifune-pm7"))).expanduser().resolve()
        self.charge = int(settings.get("charge", 0))
        self.multiplicity = int(settings.get("multiplicity", 1))
        self.executable = settings.get("executable")
        self.timeout = settings.get("timeout")
        self.processors = max(1, int(settings.get("processors", 1)))
        self._point_index = 0

    @property
    def mifune_capabilities(self) -> EvaluatorCapabilities:
        return EvaluatorCapabilities(
            analytic_gradient=True,
            persistent_long_range=False,
            dynamic_pair_list=False,
            thread_safe=False,
            backend="gdv/PM7",
        )

    def energy_gradient(self, coordinates_bohr: np.ndarray) -> AnalyticEvaluation:
        coordinates_bohr = np.asarray(coordinates_bohr, dtype=float)
        if coordinates_bohr.ndim != 2 or coordinates_bohr.shape[1] != 3:
            raise ValueError("PM7 coordinates must have shape (natoms, 3)")
        self._point_index += 1
        point = ScanPoint(
            index=self._point_index,
            displacement=0.0,
            coordinates_angstrom=coordinates_bohr * BOHR_TO_ANGSTROM,
        )
        backend = QMScanBackend(
            name="gdv",
            method="PM7",
            charge=self.charge,
            multiplicity=self.multiplicity,
            executable=None if self.executable is None else str(self.executable),
            timeout=None if self.timeout is None else float(self.timeout),
            processors=self.processors,
            gradient_mode="analytic",
        )
        result = run_qm_scan_points(
            self.xyzin,
            (point,),
            backend,
            run_dir=self.run_dir,
        )[0]
        if result.energy_hartree is None or result.gradient_hartree_per_bohr is None:
            raise RuntimeError(result.message or "GDV/PM7 returned no analytic gradient")
        return AnalyticEvaluation(
            energy_hartree=float(result.energy_hartree),
            gradient_hartree_per_bohr=np.asarray(
                result.gradient_hartree_per_bohr, dtype=float
            ).reshape(coordinates_bohr.shape),
        )


def gdv_pm7_factory(settings: Mapping[str, object]) -> GDVPM7Evaluator:
    """Factory entry point for ``matrix dynamics run``."""

    return GDVPM7Evaluator(settings)


__all__ = ["GDVPM7Evaluator", "gdv_pm7_factory"]
