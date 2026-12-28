"""Optional energy-separated calibration of optical transition residues.

Weights depend on each fixed pole energy, not the probing frequency. The
same corrected transition moments then determine absorption and the causal
polarizability. Defaults are the identity; no fitted parameters are supplied.
"""
from dataclasses import dataclass
import numpy as np
from .sf_tda import HARTREE_TO_EV
from .response_embedding import TDAPoleResponse


@dataclass(frozen=True)
class EnergySeparatedDipoleScaling:
    low_energy_factor: float = 1.
    high_energy_factor: float = 1.
    crossover_ev: float | None = None
    width_ev: float = .5

    def __post_init__(self):
        values=(self.low_energy_factor,self.high_energy_factor,self.width_ev)
        if not all(np.isfinite(v) and v>0 for v in values):
            raise ValueError('positive finite factors and width are required')
        if self.crossover_ev is None:
            if self.low_energy_factor!=self.high_energy_factor:
                raise ValueError('an explicit crossover is required for unequal energy factors')
        elif not np.isfinite(self.crossover_ev) or self.crossover_ev<=0:
            raise ValueError('a positive finite crossover is required')

    def weight_derivatives(self,energies_hartree):
        """Return weights and their first two derivatives per hartree."""
        energies=np.asarray(energies_hartree,dtype=float)
        if not np.all(np.isfinite(energies)) or np.any(energies<0):
            raise ValueError('pole energies must be finite and nonnegative')
        if self.crossover_ev is None:
            return np.full_like(energies,self.low_energy_factor),np.zeros_like(energies),np.zeros_like(energies)
        t=np.tanh((energies*HARTREE_TO_EV-self.crossover_ev)/self.width_ev)
        difference=self.high_energy_factor-self.low_energy_factor
        weight=self.low_energy_factor+.5*difference*(1+t)
        first=.5*difference*(1-t*t)*HARTREE_TO_EV/self.width_ev
        second=-difference*t*(1-t*t)*(HARTREE_TO_EV/self.width_ev)**2
        return weight,first,second

    def weights(self,energies_hartree):
        return self.weight_derivatives(energies_hartree)[0]

    def apply(self,poles: TDAPoleResponse) -> TDAPoleResponse:
        """Scale amplitudes by sqrt(weight), preserving every pole energy."""
        weights=self.weights(poles.energies_hartree)
        return TDAPoleResponse(poles.energies_hartree,
            np.sqrt(weights)[:,None]*poles.transition_dipoles_au)
