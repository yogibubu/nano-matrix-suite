"""Persistent in-process GFN-FF reference calculator.

This adapter is the parity oracle for the native ARCHITECT/LINK
implementation.  It calls the compiled ``libxtb`` API through the official
Python binding and never launches the ``xtb`` executable.  The force-field
topology is therefore constructed once and retained for all LINK points.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from .gfnff_curvature import GFNFFTopologyCurvatures


ANGSTROM_TO_BOHR = 1.8897261254578281
_GFNFF_INITIALIZATION_LOCK = Lock()


def gfnff_library_available() -> bool:
    """Return whether the optional in-process libxtb binding is importable."""

    try:
        from xtb.interface import Calculator, Param  # noqa: F401
        from xtb.libxtb import VERBOSITY_MUTED  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(frozen=True)
class GfnffEvaluation:
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    charges: np.ndarray | None = None


class GfnffSession:
    """One persistent compiled GFN-FF calculator and topology.

    This is deliberately a validation backend, never a production fallback.
    It supplies xTB-6.x parity without process or file I/O.
    """

    MAX_PROCESSORS = 8

    def __init__(
        self,
        atoms: tuple[str, ...],
        coordinates_angstrom: np.ndarray,
        *,
        charge: int = 0,
        multiplicity: int = 1,
        processors: int = 1,
        accuracy: float = 1.0,
        topology_directory: Path | str | None = None,
    ) -> None:
        from threadpoolctl import threadpool_limits
        from xtb.interface import Calculator, Param
        from xtb.libxtb import VERBOSITY_MUTED

        self.atoms = tuple(str(value) for value in atoms)
        self.charge = int(charge)
        self.uhf = max(0, int(multiplicity) - 1)
        self.processors = int(processors)
        if not 1 <= self.processors <= self.MAX_PROCESSORS:
            raise ValueError(
                f"GFN-FF processors must be between 1 and {self.MAX_PROCESSORS}"
            )
        self.accuracy = float(accuracy)
        if not np.isfinite(self.accuracy) or self.accuracy <= 0.0:
            raise ValueError("GFN-FF accuracy must be finite and positive")
        coordinates = np.asarray(coordinates_angstrom, dtype=float)
        if coordinates.shape != (len(self.atoms), 3) or np.any(~np.isfinite(coordinates)):
            raise ValueError("GFN-FF coordinates must have shape natoms x 3")

        # Keep the limiter alive for the whole session: libxtb uses OpenMP and
        # linked BLAS libraries, both of which otherwise inherit every core on
        # a compute node.
        self._threadpool_limiter = threadpool_limits(limits=self.processors)
        numbers = _symbols_to_numbers(self.atoms)
        self._topology_temporary_directory = (
            TemporaryDirectory(prefix="matrix-gfnff-topology-")
            if topology_directory is None
            else None
        )
        topology_root = (
            Path(self._topology_temporary_directory.name)
            if self._topology_temporary_directory is not None
            else Path(topology_directory).expanduser().resolve()
        )
        topology_root.mkdir(parents=True, exist_ok=True)
        topology_path = topology_root / "gfnff_topo"
        # GFN-FF 6.5 reads/writes its topology restart relative to the process
        # directory during calculator construction.  Isolate that short
        # operation so independent LINK calculations cannot consume one
        # another's topology.  No process is launched and later evaluations
        # remain fully resident.
        with _GFNFF_INITIALIZATION_LOCK:
            previous_directory = Path.cwd()
            try:
                os.chdir(topology_root)
                # A repeated calculation in the same run directory must not
                # allow libxtb to consume a topology from an older geometry.
                topology_path.unlink(missing_ok=True)
                self._calculator = Calculator(
                    Param.GFNFF,
                    numbers,
                    coordinates * ANGSTROM_TO_BOHR,
                    charge=self.charge,
                    uhf=self.uhf,
                )
            finally:
                os.chdir(previous_directory)
        # Some test doubles and older libxtb builds do not emit the restart.
        # Calculator use remains possible in that case, while the explicit
        # GFN-FF Hessian route fails closed when it asks for these data.
        self.topology_curvatures = (
            GFNFFTopologyCurvatures.from_file(topology_path)
            if topology_path.is_file()
            else None
        )
        if (
            self.topology_curvatures is not None
            and self.topology_curvatures.natoms != len(self.atoms)
        ):
            raise ValueError("GFN-FF topology atom count disagrees with the calculator")
        self._calculator.set_verbosity(VERBOSITY_MUTED)
        self._calculator.set_accuracy(self.accuracy)
        self._result = None
        self._charges_pending = True

    def evaluate(self, coordinates_angstrom: np.ndarray) -> GfnffEvaluation:
        coordinates = np.asarray(coordinates_angstrom, dtype=float)
        if coordinates.shape != (len(self.atoms), 3) or np.any(~np.isfinite(coordinates)):
            raise ValueError("GFN-FF coordinates must have shape natoms x 3")
        self._calculator.update(positions=coordinates * ANGSTROM_TO_BOHR)
        self._result = self._calculator.singlepoint(self._result)
        charges = None
        if self._charges_pending:
            try:
                charges = np.asarray(self._result.get_charges(), dtype=float).reshape(-1)
            except Exception:  # noqa: BLE001 - optional reference metadata
                pass
            self._charges_pending = False
        return GfnffEvaluation(
            energy_hartree=float(self._result.get_energy()),
            gradient_hartree_per_bohr=np.asarray(
                self._result.get_gradient(), dtype=float
            ).reshape(-1),
            charges=charges,
        )


def _symbols_to_numbers(atoms: tuple[str, ...]) -> np.ndarray:
    from matrix_chem.topology.elements import atomic_number

    numbers = np.asarray([int(atomic_number(symbol) or 0) for symbol in atoms], dtype=int)
    if np.any(numbers <= 0):
        raise ValueError("GFN-FF received an unknown atomic symbol")
    return numbers


__all__ = ["GfnffEvaluation", "GfnffSession", "gfnff_library_available"]
