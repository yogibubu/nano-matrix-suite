"""Electronic state counts and rotational symmetry for capture fluxes."""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.constants import Boltzmann, c, h
from scipy.special import logsumexp

_CM_J = h*c*100


@dataclass(frozen=True)
class CaptureNormalization:
    """Levels are (excitation in cm^-1, statistical weight) pairs.

    Energies share the corresponding ground-state zero. Entrance levels here
    share the same mechanical PES and dividing surface. Symmetry numbers
    divide labelled configuration integrals. Multiplicity already represented
    by explicit contacts belongs in neither the state weights nor a divisor.
    """
    fragment_a_levels: tuple = ((0., 1.),)
    fragment_b_levels: tuple = ((0., 1.),)
    entrance_levels: tuple = ((0., 1.),)
    fragment_symmetry_numbers: tuple[int, int] = (1, 1)
    surface_symmetry_number: int = 1

    def __post_init__(self):
        for name in ('fragment_a_levels', 'fragment_b_levels', 'entrance_levels'):
            levels = np.asarray(getattr(self, name), float)
            if (levels.ndim != 2 or levels.shape[1] != 2 or not len(levels)
                    or not np.isfinite(levels).all() or np.any(levels[:, 0] < 0)
                    or np.any(levels[:, 1] <= 0)):
                raise ValueError('levels require nonnegative energies and positive statistical weights')
            object.__setattr__(self, name, tuple(map(tuple, levels)))
        numbers = tuple(self.fragment_symmetry_numbers)
        if len(numbers) != 2 or any(type(n) is not int or n < 1
                for n in (*numbers, self.surface_symmetry_number)):
            raise ValueError('rotational symmetry numbers must be positive integers')
        object.__setattr__(self, 'fragment_symmetry_numbers', numbers)

    def _log_partition(self, levels, temperatures):
        temperature = np.asarray(temperatures, float)
        if not np.isfinite(temperature).all() or np.any(temperature <= 0):
            raise ValueError('positive finite temperatures required')
        energy, weight = np.asarray(levels).T
        return logsumexp(np.log(weight) - energy*_CM_J/(Boltzmann*temperature[..., None]), axis=-1)

    def _reactant_log_factor(self, temperatures):
        return (self._log_partition(self.fragment_a_levels, temperatures)
                + self._log_partition(self.fragment_b_levels, temperatures)
                - np.log(np.prod(self.fragment_symmetry_numbers, dtype=float)))

    def reactant_factor(self, temperatures):
        return np.exp(self._reactant_log_factor(temperatures))

    def canonical_factor(self, temperatures):
        return np.exp(self._log_partition(self.entrance_levels, temperatures)
                      - np.log(self.surface_symmetry_number) - self._reactant_log_factor(temperatures))

    def energy_grid(self, energy):
        energy = np.asarray(energy, float)
        if energy.ndim != 1 or len(energy) < 2 or not np.isfinite(energy).all() or np.any(np.diff(energy) <= 0):
            raise ValueError('ordered energy grid required')
        offsets, weights = np.asarray(self.entrance_levels).T
        shifted, inverse = np.unique((energy[None, :] - offsets[:, None]).ravel(), return_inverse=True)
        return shifted, inverse.reshape(len(offsets), len(energy)), weights/self.surface_symmetry_number

    def to_dict(self):
        return asdict(self)
