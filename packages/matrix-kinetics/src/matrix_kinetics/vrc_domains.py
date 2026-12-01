"""Disjoint configuration-space domains and chemical grouping of VRC contacts.

Geometry and ownership reuse the VRC surface owner. A channel is a union of
contact cells, never a second multiplicity factor or a product assignment.
"""
from dataclasses import dataclass
import numpy as np
from .vrc_tst import contact_domain_owners


@dataclass(frozen=True)
class ContactDomainPartition:
    contact_ids: tuple[str, ...]
    channel_ids: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'contact_ids', tuple(self.contact_ids))
        object.__setattr__(self, 'channel_ids', tuple(self.channel_ids))
        if (not self.contact_ids or len(self.contact_ids) != len(self.channel_ids)
                or len(set(self.contact_ids)) != len(self.contact_ids)
                or any(not isinstance(s, str) or not s.strip()
                       for s in (*self.contact_ids, *self.channel_ids))):
            raise ValueError('unique contact identifiers and one nonempty channel per contact required')

    @property
    def channels(self):
        return tuple(sorted(set(self.channel_ids)))

    def owners(self, facets, centers, rotations):
        """Exactly one cell in the entire relative configuration space.

        The score is distance/radius. On facet a, score_a=1; ownership is
        exactly the exterior union mask. Stable contact IDs settle ties even
        when the input contact sequence is reordered.
        """
        if len(facets) != len(self.contact_ids):
            raise ValueError('partition and dividing-surface contacts differ')
        order = sorted(range(len(facets)), key=lambda i: self.contact_ids[i])
        owner = contact_domain_owners(tuple(facets[i] for i in order), centers, rotations)
        return np.array(order, dtype=int)[owner]

    def channel_owners(self, facets, centers, rotations):
        owner = self.owners(facets, centers, rotations)
        return np.array(self.channel_ids)[owner]

    def minimum_scores(self, scores):
        """Use identical stable ownership for analytically reduced limits."""
        from .vrc_tst import _minimum_domain_index
        scores = np.asarray(scores, float)
        if scores.ndim != 2 or scores.shape[1] != len(self.contact_ids):
            raise ValueError('one score column per contact required')
        order = sorted(range(len(self.contact_ids)), key=lambda i: self.contact_ids[i])
        return np.array(order, dtype=int)[_minimum_domain_index(scores[:, order])]

    def separated_owners(self, limiting_scores, facets):
        """Homothetic separated limit: smaller-scale spheres become internal.

        Among maximal equal scales, the existing first-order geometric scores
        retain their exposed patches. This is not an additive-radius limit.
        """
        scores = np.array(limiting_scores, dtype=float, copy=True)
        if (scores.ndim != 2 or scores.shape[1] != len(facets) or len(facets) != len(self.contact_ids)
                or not np.all(np.isfinite(scores))):
            raise ValueError('matching separated scores and contact facets required')
        radii = np.array([f.radius_angstrom for f in facets])
        active = radii >= radii.max()-32*np.finfo(float).eps*radii.max()
        high = np.max(scores[:, active], axis=1)
        scores[:, ~active] = (high+np.maximum(1., abs(high)))[:, None]
        return self.minimum_scores(scores)

    def aggregate(self, contact_values, *, axis=0):
        """Sum full replicate/state tensors before estimating uncertainties."""
        values = np.asarray(contact_values, float)
        if (values.ndim == 0 or not -values.ndim <= axis < values.ndim
                or values.shape[axis] != len(self.contact_ids)
                or not np.all(np.isfinite(values)) or np.any(values < 0)):
            raise ValueError('finite nonnegative contact values on the declared axis required')
        return {channel: np.take(values, [i for i, c in enumerate(self.channel_ids)
            if c == channel], axis=axis).sum(axis=axis) for channel in self.channels}

    def to_dict(self):
        return dict(schema='matrix.vrc.contact_domain_partition.v1',
            contacts=[dict(contact_id=c, channel_id=h) for c, h in zip(self.contact_ids, self.channel_ids)],
            score='contact distance divided by current facet radius',
            tie_rule='lexicographic stable contact identifier within floating-point roundoff',
            channel_rule='disjoint union of complete contact cells; no extra multiplicity',
            variational_rule='minimize summed flux on a complete global surface before channel reduction',
            potential_switches='separate from hard flux ownership')
