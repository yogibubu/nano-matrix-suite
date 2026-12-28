"""Smooth, contact-resolved radial corrections to a conservative capture PES."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .capture_local_radial import LocalAnalyticRadialInteraction, SignedLocalRadialCorrection
from .capture_pes import BOHR_ANGSTROM


@dataclass
class ContactWindowInteraction:
    base: LocalAnalyticRadialInteraction | SignedLocalRadialCorrection
    com_weights: np.ndarray
    pairs: np.ndarray
    membership: np.ndarray
    centers: np.ndarray
    widths: np.ndarray
    signs: np.ndarray
    amplitudes: np.ndarray
    contact_width: float

    def __post_init__(self):
        self.pairs = np.asarray(self.pairs, int)
        for key in ('com_weights', 'membership', 'centers', 'widths', 'signs', 'amplitudes'):
            setattr(self, key, np.asarray(getattr(self, key), float))
        n = len(self.design_base.electrostatic.atoms)
        count = len(self.centers)
        if (self.com_weights.shape != (n,) or self.pairs.ndim != 2 or self.pairs.shape[1] != 2
                or np.any((self.pairs < 0) | (self.pairs >= n))
                or self.membership.shape != (len(self.pairs), count)
                or any(x.shape != (count,) for x in (self.widths, self.signs, self.amplitudes))
                or not all(np.isfinite(x).all() for x in (self.com_weights, self.membership,
                          self.centers, self.widths, self.signs, self.amplitudes))
                or np.any(self.centers <= self.widths) or np.any(self.widths <= 0)
                or np.any(self.amplitudes < 0) or not np.all(np.isin(self.signs, [-1., 1.]))
                or not np.isfinite(self.contact_width) or self.contact_width <= 0):
            raise ValueError('Invalid capture contact windows')

    @property
    def design_base(self):
        return self.base.basis if isinstance(self.base, SignedLocalRadialCorrection) else self.base

    def mean_values(self, geometries):
        if isinstance(self.base, SignedLocalRadialCorrection):
            return self.base.common_values(geometries)
        return self.base.electrostatic(geometries)

    def mean_jets(self, geometries, frames):
        if isinstance(self.base, SignedLocalRadialCorrection):
            return self.base.common_jets(geometries, frames)
        e, g, _, _ = self.base.electrostatic.evaluate_arrays(geometries)
        return np.column_stack((e, np.einsum('nka,na->nk', frames, g.reshape(len(e), -1))))

    def correction_jets(self, geometries, *, gradient=False):
        x = np.asarray(geometries, float)
        com = np.einsum('a,nac->nc', self.com_weights, x)
        radius = np.linalg.norm(com, axis=1)
        left, right = self.pairs.T
        displacements = x[:, left] - x[:, right]
        distances = np.linalg.norm(displacements, axis=2)
        weights = softmax(-distances/self.contact_width, axis=1)
        contact = weights @ self.membership
        z = (radius[:, None]-self.centers)/self.widths
        rest = np.maximum(1-z*z, 0.)
        window = self.signs*rest**3
        values = contact*window
        if not gradient:
            return values, None
        radial = np.divide(com, radius[:, None], out=np.zeros_like(com), where=radius[:, None]>0)
        radial = radial[:, None, :]*self.com_weights[None, :, None]
        slope = -6*self.signs*z*rest**2/self.widths
        jets = radial[:, :, :, None]*(contact*slope)[:, None, None, :]
        directional = np.divide(displacements, distances[:, :, None], out=np.zeros_like(displacements),
                                where=distances[:, :, None]>0)
        dw = -weights[:, :, None]*(self.membership-contact[:, None, :])/self.contact_width
        for k, (a, b) in enumerate(self.pairs):
            term = directional[:, k, :, None]*(dw[:, k]*window)[:, None, :]
            jets[:, a] += term
            jets[:, b] -= term
        return values, jets*BOHR_ANGSTROM

    def __call__(self, geometries):
        return self.base(geometries)+self.correction_jets(geometries)[0] @ self.amplitudes

    def cartesian_energy_gradient(self, xyz):
        energy, gradient = self.base.cartesian_energy_gradient(xyz)
        terms, jets = self.correction_jets(np.asarray(xyz)[None], gradient=True)
        return float(energy+terms[0]@self.amplitudes), gradient+jets[0]@self.amplitudes

    def predict_jets(self, xyz, frames):
        terms, jets = self.correction_jets(xyz, gradient=True)
        gradients = (jets@self.amplitudes).reshape(len(xyz), -1)
        return self.base.predict_jets(xyz, frames)+np.column_stack(
            (terms@self.amplitudes, np.einsum('nka,na->nk', frames, gradients)))

    def to_dict(self):
        return dict(schema='matrix.bane.contact_window.v1', base=self.base.to_dict(),
                    contact_width=self.contact_width, **{key: getattr(self, key).tolist()
                    for key in ('com_weights', 'pairs', 'membership', 'centers', 'widths',
                                'signs', 'amplitudes')})

    @classmethod
    def from_dict(cls, record):
        base = record['base']
        if base['schema'] == 'matrix.bane.signed_local_radial_correction.v1':
            owner = SignedLocalRadialCorrection
        elif base['schema'] == 'matrix.bane.local_analytic_radial.v1':
            owner = LocalAnalyticRadialInteraction
        else:
            raise ValueError('Unsupported capture window base model')
        return cls(base=owner.from_dict(base),
                   **{key: value for key, value in record.items() if key not in ('base', 'schema')})
