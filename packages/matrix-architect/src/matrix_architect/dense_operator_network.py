"""Value-only evaluation of supplied dense operator networks.

Descriptors, units, state symmetries and physical support belong to the surface
provider. This module neither trains a field nor modifies its extrapolation.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import expit


@dataclass(frozen=True)
class DenseOperatorNetwork:
    """Fixed feed-forward layers, with arbitrary finite output dimension."""
    weights: tuple
    biases: tuple
    activations: tuple
    source_sha256: str

    def __post_init__(self):
        if not self.weights or len(self.weights) != len(self.biases) or len(self.weights) != len(self.activations):
            raise ValueError("Matching nonempty layer definitions required")
        previous = None
        frozen_weights, frozen_biases = [], []
        for weight, bias, activation in zip(self.weights, self.biases, self.activations):
            weight, bias = np.array(weight, float, copy=True), np.array(bias, float, copy=True)
            if (weight.ndim != 2 or not all(weight.shape) or bias.shape != (weight.shape[0],)
                    or (previous is not None and weight.shape[1] != previous)
                    or not np.all(np.isfinite(weight)) or not np.all(np.isfinite(bias))
                    or activation not in ("tanh", "softsign2", "linear", "sigmoid")):
                raise ValueError("Finite compatible layers and explicit activations required")
            weight.flags.writeable = False
            bias.flags.writeable = False
            frozen_weights.append(weight); frozen_biases.append(bias)
            previous = len(bias)
        object.__setattr__(self, "weights", tuple(frozen_weights))
        object.__setattr__(self, "biases", tuple(frozen_biases))
        object.__setattr__(self, "activations", tuple(self.activations))

    def __call__(self, descriptors):
        values = np.asarray(descriptors, float)
        if values.ndim < 1 or values.shape[-1] != self.weights[0].shape[1] or not np.all(np.isfinite(values)):
            raise ValueError("Finite descriptors with the declared final axis required")
        for weight, bias, activation in zip(self.weights, self.biases, self.activations):
            values = values @ weight.T + bias
            if activation == "tanh": values = np.tanh(values)
            elif activation == "softsign2": values = values / np.hypot(1., values)
            elif activation == "sigmoid": values = expit(values)
        if not np.all(np.isfinite(values)):
            raise ArithmeticError("Network returned nonfinite operator values")
        return values

    @classmethod
    def from_fortran_padded(cls, path, widths, activations, *, padding):
        """Read W(padding,padding,layers), B(padding,layers) in Fortran order.

        All unused padding is preserved in the source fingerprint. No header,
        architecture, normalization or unit is inferred from the numerical file.
        """
        widths = tuple(widths)
        if (len(widths) < 2 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in widths)
                or isinstance(padding, bool) or not isinstance(padding, (int, np.integer)) or padding < max(widths)
                or len(activations) != len(widths)-1):
            raise ValueError("Positive explicit architecture and sufficient padding required")
        raw = Path(path).read_bytes()
        tokens = raw.decode("ascii").replace("D", "E").replace("d", "e").split()
        values = np.array([float(token) for token in tokens])
        layers = len(widths)-1; nw = padding*padding*layers
        if len(values) != nw+padding*layers or not np.all(np.isfinite(values)):
            raise ValueError("The parameter count differs from the declared padded architecture")
        weights = values[:nw].reshape((padding,padding,layers), order="F")
        biases = values[nw:].reshape((padding,layers), order="F")
        return cls(tuple(weights[:widths[i+1],:widths[i],i] for i in range(layers)),
                   tuple(biases[:widths[i+1],i] for i in range(layers)), tuple(activations),
                   hashlib.sha256(raw).hexdigest())
