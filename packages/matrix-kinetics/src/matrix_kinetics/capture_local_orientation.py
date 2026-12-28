"""Conservative orientation partitions using the native Hermite owners.

This adapter separates the coordinates of the partition from those of the
local potentials. In a Gram chart the partition omits the radial component;
each local potential still retains all energy and directional-force data.
"""
from dataclasses import dataclass
import numpy as np
from .capture_pes import LocalHermiteSurface, EnvelopedHermiteResidual


def gram_orientation_points(points, directions, input_scale, projection_stop, radial_extent):
    """Remove the Gram chart's soft radial attenuation from its projections.

    RMS interfragment distance squared is R_cm squared plus radial_extent.
    Only the direction/fragment projections carry the R_cm/R_rms factor;
    mutual fragment-vector products already depend on orientation alone.
    """
    x = np.asarray(points, float); dx = np.asarray(directions, float)
    angular = x/input_scale; da = dx/input_scale
    radius_factor_squared = 1-radial_extent*np.sqrt(x[:, 0])
    if np.any(radius_factor_squared <= 0):
        raise ValueError('distinct fragment centers required for orientation partition')
    factor = np.sqrt(radius_factor_squared)
    sl = slice(1, projection_stop)
    da[:, :, sl] = (da[:, :, sl]/factor[:, None, None]
        + angular[:, None, sl]*radial_extent/(4*np.sqrt(x[:, 0])*factor**3)[:, None, None]*dx[:, :, :1])
    angular[:, sl] /= factor[:, None]
    angular[:, 0] = 0.; da[:, :, 0] = 0.
    return angular, da


@dataclass
class OrientationHermiteResidual:
    surface: LocalHermiteSurface
    input_scale: np.ndarray
    symmetry_permutations: tuple
    envelope_normalization: float
    envelope_scale_angstrom: float = 3.
    envelope_power: int = 4
    envelope_feature_power: int = -4
    projection_stop: int = 1
    radial_extent: float = 0.

    def __post_init__(self):
        self.input_scale = np.asarray(self.input_scale, float)
        self.symmetry_permutations = tuple(tuple(p) for p in self.symmetry_permutations)
        d = len(self.input_scale)
        if (d < 2 or not np.isfinite(self.input_scale).all()
                or np.any(self.input_scale <= 0) or not self.surface.patches
                or not self.symmetry_permutations
                or not 1 <= self.projection_stop <= d
                or not np.isfinite(self.radial_extent) or self.radial_extent < 0
                or len(self.surface.patches) != len(self.surface.centers)
                or self.surface.centers.shape[1] != d
                or np.any(self.surface.centers[:, 0] != 0)):
            raise ValueError('finite local potentials and radial-free partition centers required')
        for p in self.symmetry_permutations:
            if p[0] != 0 or not np.array_equal(self.input_scale, self.input_scale[list(p)]):
                raise ValueError('partition and coordinate units must preserve radial and molecular symmetry')
        self._envelope = EnvelopedHermiteResidual(
            np.ones((1, d)), np.empty((1, 0, d)), np.zeros(1), np.ones(d), 0.,
            self.envelope_normalization, envelope_scale_angstrom=self.envelope_scale_angstrom,
            envelope_power=self.envelope_power, reflection=(1.,)*d,
            envelope_indices=(0,), envelope_feature_power=self.envelope_feature_power,
            symmetry_permutations=self.symmetry_permutations)

    def predict(self, points, directions=None):
        x = np.asarray(points, float)
        d = x.shape[1]
        dx = (np.broadcast_to(np.eye(d), (len(x), d, d))
              if directions is None else np.asarray(directions, float))
        op = self._envelope.envelope_operator(x, dx)
        value = np.zeros(len(x)); derivative = np.zeros(dx.shape[:2])
        for p in self.symmetry_permutations:
            q = x[:, p]/self.input_scale
            dq = dx[:, :, p]/self.input_scale
            angular, dangular = gram_orientation_points(
                x[:, p], dx[:, :, p], self.input_scale, self.projection_stop, self.radial_extent)
            weights, dw = self.surface.partition(angular, dangular)
            e = np.zeros(len(x)); g = np.zeros(dx.shape[:2])
            for j, patch in enumerate(self.surface.patches):
                active = weights[:, j] > 0
                if not np.any(active):
                    continue
                pe, pg = patch.predict(q[active], dq[active])
                e[active] += weights[active, j]*pe
                g[active] += weights[active, j, None]*pg + dw[active, j]*pe[:, None]
            value += op[:, 0, 0]*e
            derivative += op[:, 1:, 0]*e[:, None] + op[:, 0, 0, None]*g
        n = len(self.symmetry_permutations)
        return value/n, derivative/n

    def energy_values(self, points):
        x = np.asarray(points, float)
        return self.predict(x, np.empty((len(x), 0, x.shape[1])))[0]

    def to_dict(self):
        return dict(schema='matrix.bane.orientation_hermite_residual.v1',
                    surface=self.surface.to_dict(), input_scale=self.input_scale.tolist(),
                    symmetry_permutations=[list(p) for p in self.symmetry_permutations],
                    envelope_normalization=self.envelope_normalization,
                    envelope_scale_angstrom=self.envelope_scale_angstrom,
                    envelope_power=self.envelope_power,
                    envelope_feature_power=self.envelope_feature_power,
                    projection_stop=self.projection_stop, radial_extent=self.radial_extent)

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') != 'matrix.bane.orientation_hermite_residual.v1':
            raise ValueError('unsupported local orientation residual')
        return cls(LocalHermiteSurface.from_dict(record['surface']),
                   np.asarray(record['input_scale']),
                   tuple(tuple(p) for p in record['symmetry_permutations']),
                   record['envelope_normalization'], record['envelope_scale_angstrom'],
                   record['envelope_power'], record['envelope_feature_power'],
                   record['projection_stop'], record['radial_extent'])
