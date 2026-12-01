"""Smooth local residual fields on externally supplied attachment domains.

Domain geometry and disjoint flux ownership remain with ORACLE/SMITH. The
positive weights below blend PES residuals, never flux counts. Gaussian kernel
fields are fitted jointly to energies and directional derivatives. No electronic
points are acquired, and no fit is automatically physically qualified.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax


def contact_weight_jets(scores, derivatives, *, width):
    """Normalized exp(-score/width) and exact directional first derivatives.

    Scores and derivatives must come from the SAME normalized contacts as the
    disjoint domain owner. Width has the units of those scores. Scores have
    shape (points, domains), derivatives (points, directions, domains).
    """
    s, ds = np.asarray(scores, float), np.asarray(derivatives, float)
    if (s.ndim != 2 or not s.shape[1] or ds.ndim != 3
            or ds.shape[0] != len(s) or ds.shape[2] != s.shape[1]
            or not np.all(np.isfinite(s)) or not np.all(np.isfinite(ds))
            or not np.isfinite(width) or width <= 0):
        raise ValueError('finite contact score jets and positive width required')
    w = softmax(-s/width, axis=1)
    dw = w[:, None, :]*(np.sum(w[:, None, :]*ds, axis=2)[:, :, None]-ds)/width
    return w, dw



@dataclass(frozen=True)
class ResidualJets:
    descriptors: np.ndarray
    derivatives: np.ndarray
    amplitudes: np.ndarray
    amplitude_derivatives: np.ndarray
    reference_descriptors: np.ndarray | None = None
    reference_derivatives: np.ndarray | None = None

    def __post_init__(self):
        z, j, a, da = [np.array(v, float, copy=True) for v in
                       (self.descriptors, self.derivatives, self.amplitudes,
                        self.amplitude_derivatives)]
        if (z.ndim != 2 or not z.shape[1] or j.ndim != 3
                or j.shape[0] != len(z) or j.shape[2] != z.shape[1]
                or a.ndim != 2 or a.shape[0] != len(z) or not a.shape[1]
                or da.shape != (len(z), j.shape[1], a.shape[1])
                or any(not np.all(np.isfinite(v)) for v in (z, j, a, da))):
            raise ValueError('finite matching descriptor and amplitude jets required')
        for name, value in zip(('descriptors', 'derivatives', 'amplitudes',
                                'amplitude_derivatives'), (z, j, a, da)):
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        if (self.reference_descriptors is None) != (self.reference_derivatives is None):
            raise ValueError('reference values and derivatives must be supplied together')
        if self.reference_descriptors is not None:
            for name, shape in (('reference_descriptors', z.shape),
                                ('reference_derivatives', j.shape)):
                value = np.array(getattr(self, name), float, copy=True)
                if value.shape != shape or not np.all(np.isfinite(value)):
                    raise ValueError('finite matching reference descriptor jets required')
                value.flags.writeable = False
                object.__setattr__(self, name, value)

    def subset(self, indices):
        return ResidualJets(*[None if v is None else v[indices] for v in (
            self.descriptors, self.derivatives, self.amplitudes,
            self.amplitude_derivatives, self.reference_descriptors,
            self.reference_derivatives)])

    def domain(self, index):
        """One supplied attachment field, retaining its switch derivatives."""
        return ResidualJets(self.descriptors, self.derivatives,
            self.amplitudes[:, index:index+1], self.amplitude_derivatives[:, :, index:index+1],
            self.reference_descriptors, self.reference_derivatives)


def residual_covariance(left, right, *, length, permutations=None):
    """Exact covariance of [value, directional derivatives] for a local PES sum.

    Each local field has amplitude a_d = envelope * partition_weight_d.
    Optional reference subtraction is applied BEFORE differentiation. Supplied
    descriptor permutations must form a closed group and preserve the metric.
    The diagonal kernel metric must commute with the supplied symmetry group.
    """
    p = left.descriptors.shape[1]
    metric = np.asarray(length, float)
    if metric.ndim == 2:
        if metric.shape != (left.amplitudes.shape[1], p) or right.amplitudes.shape[1] != len(metric):
            raise ValueError('one descriptor metric for every independent attachment field required')
        return sum(residual_covariance(left.domain(i),right.domain(i),length=row,
            permutations=permutations)for i,row in enumerate(metric))
    length = np.broadcast_to(np.asarray(length, float), (p,)).copy()
    perms = np.asarray([np.arange(p)] if permutations is None else permutations)
    if (not np.all(np.isfinite(length)) or np.any(length <= 0) or perms.ndim != 2
            or not len(perms) or perms.dtype.kind not in 'iu'
            or any(sorted(v) != list(range(p)) for v in perms)
            or right.descriptors.shape[1] != p
            or left.amplitudes.shape[1] != right.amplitudes.shape[1]):
        raise ValueError('positive kernel length and matching local fields required')
    group = set(map(tuple, perms))
    if (len(group) != len(perms) or tuple(range(p)) not in group
            or any(tuple(a[b]) not in group for a in perms for b in perms)):
        raise ValueError('descriptor permutations must be a closed group')
    if any(not np.allclose(length[row], length, rtol=1.e-12, atol=0.) for row in perms):
        raise ValueError('kernel metric must respect descriptor symmetry')
    nl, kl, _ = left.derivatives.shape
    nr, kr, _ = right.derivatives.shape
    result = np.zeros((nl, kl+1, nr, kr+1))
    # Covariance of the local amplitude sum; the switch derivative terms are
    # included in all four energy/derivative blocks.
    aa = left.amplitudes @ right.amplitudes.T
    al = np.einsum('nid,md->nim', left.amplitude_derivatives, right.amplitudes)
    ar = np.einsum('nd,mjd->nmj', left.amplitudes, right.amplitude_derivatives)
    ab = np.einsum('nid,mjd->nimj', left.amplitude_derivatives,
                   right.amplitude_derivatives)
    def pieces(jet):
        ans = [(1., jet.descriptors, jet.derivatives)]
        if jet.reference_descriptors is not None:
            ans.append((-1., jet.reference_descriptors, jet.reference_derivatives))
        return ans
    for sl, zl, jl in pieces(left):
        for sr, zr, jr in pieces(right):
            for perm in perms:
                delta = (zl[:, None, :]-zr[:, perm][None, :, :])/length**2
                kernel = np.exp(-.5*np.sum(delta**2*length**2, axis=2))*sl*sr/len(perms)
                dl = -np.einsum('nmp,nip->nim', delta, jl)
                dr = np.einsum('nmp,mjp->nmj', delta, jr[:, :, perm])
                cross = np.einsum('nip,mjp->nimj', jl/length**2, jr[:, :, perm])
                cross += dl[:, :, :, None]*dr[:, None, :, :]
                result[:, 0, :, 0] += kernel*aa
                result[:, 1:, :, 0] += kernel[:, None, :]*(al+dl*aa[:, None, :])
                result[:, 0, :, 1:] += kernel[:, :, None]*(ar+dr*aa[:, :, None])
                result[:, 1:, :, 1:] += kernel[:, None, :, None]*(
                    ab+al[:, :, :, None]*dr[:, None, :, :]
                    +dl[:, :, :, None]*ar[:, None, :, :]+cross*aa[:, None, :, None])
    return result.reshape(nl*(kl+1), nr*(kr+1))


class PartitionedResidualFit:
    """Regularized jointly fitted local fields; independent controls stay outside.

    ``noise`` is a positive diagonal regularization in the units of the supplied
    energy/derivative observations. The kernel scale is one Hartree squared;
    callers select length and noise using retained configurations only.
    """
    def __init__(self, jets, observations, *, length, noise, permutations=None):
        y = np.asarray(observations, float)
        if y.shape != (len(jets.descriptors), jets.derivatives.shape[1]+1) or not np.all(np.isfinite(y)):
            raise ValueError('finite matching residual E/G observations required')
        noise = np.broadcast_to(np.asarray(noise, float), y.shape).copy()
        if not np.all(np.isfinite(noise)) or np.any(noise <= 0):
            raise ValueError('strictly positive finite observation regularization required')
        self.jets, self.length = jets, np.asarray(length, float).copy()
        self.permutations = permutations
        kernel = residual_covariance(jets, jets, length=length, permutations=permutations)
        kernel = (kernel+kernel.T)/2
        kernel.flat[::len(kernel)+1] += noise.ravel()**2
        self.factor = cho_factor(kernel, lower=True)
        self.coefficients = cho_solve(self.factor, y.ravel())
        self.observations, self.noise = y.copy(), noise
        self.physical_field_qualified = False
        self._local_views = []
        if self.length.ndim == 2:
            for i, metric in enumerate(self.length):
                view = object.__new__(PartitionedResidualFit)
                view.jets, view.length = self.jets.domain(i), metric
                view.coefficients, view.permutations = self.coefficients, self.permutations
                view._local_views = []
                self._local_views.append(view)

    def predict(self, jets):
        matrix = residual_covariance(jets, self.jets, length=self.length,
                                     permutations=self.permutations)
        return (matrix@self.coefficients).reshape(len(jets.descriptors), -1)

    def energy_values(self, descriptors, amplitudes):
        """Energy-only contraction, retaining the fitted derivative observations.

        No query-coordinate derivatives or query Hessians are constructed.
        This is the value block of ``predict``, for flux quadrature. Reference
        subtraction at query points is deliberately not implicit.
        """
        z, a = np.asarray(descriptors, float), np.asarray(amplitudes, float)
        if (z.ndim != 2 or z.shape[1] != self.jets.descriptors.shape[1]
                or a.shape != (len(z), self.jets.amplitudes.shape[1])
                or not np.all(np.isfinite(z)) or not np.all(np.isfinite(a))):
            raise ValueError('finite matching query descriptors and amplitudes required')
        if self._local_views:
            return sum(view.energy_values(z,a[:,i:i+1]) for i,view in enumerate(self._local_views))
        length = np.broadcast_to(self.length, (z.shape[1],))
        c = self.coefficients.reshape(len(self.jets.descriptors), self.jets.derivatives.shape[1]+1)
        constant = self.jets.amplitudes*c[:, :1]
        constant += np.einsum('ni,nid->nd', c[:, 1:], self.jets.amplitude_derivatives)
        pieces = [(1., self.jets.descriptors, self.jets.derivatives)]
        if self.jets.reference_descriptors is not None:
            pieces.append((-1., self.jets.reference_descriptors, self.jets.reference_derivatives))
        permutations = [np.arange(z.shape[1])] if self.permutations is None else self.permutations
        result = np.zeros(len(z))
        for sign, train_z, train_dz in pieces:
            for perm in permutations:
                delta = (z[:, None]-train_z[:, perm][None])/length**2
                kernel = np.exp(-.5*np.sum(delta**2*length**2, axis=2))
                gamma = np.einsum('ni,nip->np', c[:, 1:], train_dz[:, :, perm])
                derivative = np.einsum('nmp,mp->nm', delta, gamma)
                result += sign*np.sum(kernel*(a@constant.T
                    +(a@self.jets.amplitudes.T)*derivative), axis=1)/len(permutations)
        return result

    def leave_configuration_out(self):
        """Block leave-one-configuration-out predictions, E and G removed together."""
        inv = cho_solve(self.factor, np.eye(len(self.coefficients)))
        block = self.observations.shape[1]
        residual = np.empty_like(self.observations)
        for i in range(len(residual)):
            s = slice(i*block, (i+1)*block)
            residual[i] = np.linalg.solve(inv[s, s], self.coefficients[s])
        return self.observations-residual

    def descriptor_slice_bound(self, fixed_indices, fixed_values, *, amplitude_l1_bound):
        """Global energy bound with selected descriptors fixed, others arbitrary.

        The query amplitudes have bounded L1 norm. The bound includes the
        training derivative observations, amplitude derivatives, optional
        reference subtraction and symmetry averaging. It uses the exact
        Gaussian derivative supremum 1/(sqrt(e)*length). No sampling of the
        free descriptors is needed. Query reference subtraction is not included.
        """
        if self._local_views:
            # Each nonnegative local amplitude is bounded by the same total
            # amplitude bound. Summing the component suprema is conservative.
            return sum(view.descriptor_slice_bound(fixed_indices,fixed_values,
                amplitude_l1_bound=amplitude_l1_bound)for view in self._local_views)
        indices = np.asarray(fixed_indices)
        values = np.asarray(fixed_values, float)
        p = self.jets.descriptors.shape[1]
        if (indices.ndim != 1 or indices.dtype.kind not in 'iu'
                or len(set(indices)) != len(indices) or np.any(indices < 0)
                or np.any(indices >= p) or values.shape != indices.shape
                or not np.all(np.isfinite(values))
                or not np.isfinite(amplitude_l1_bound) or amplitude_l1_bound < 0):
            raise ValueError('unique fixed descriptor indices, values and finite amplitude bound required')
        length = np.broadcast_to(self.length, (p,))
        free = np.setdiff1d(np.arange(p), indices)
        coefficients = self.coefficients.reshape(len(self.jets.descriptors), self.jets.derivatives.shape[1]+1)
        constant = self.jets.amplitudes*coefficients[:, :1]
        constant += np.einsum('ni,nid->nd', coefficients[:, 1:], self.jets.amplitude_derivatives)
        constant = np.max(abs(constant), axis=1)
        amplitude = np.max(abs(self.jets.amplitudes), axis=1)
        pieces = [(self.jets.descriptors, self.jets.derivatives)]
        if self.jets.reference_descriptors is not None:
            pieces.append((self.jets.reference_descriptors, self.jets.reference_derivatives))
        permutations = [np.arange(p)] if self.permutations is None else self.permutations
        bound = 0.
        for z, dz in pieces:
            for perm in permutations:
                z, dz = np.asarray(z), np.asarray(dz)
                delta = (values-z[:, perm][:, indices])/length[indices]**2
                kernel = np.exp(-.5*np.sum(delta**2*length[indices]**2, axis=1))
                gamma = np.einsum('ni,nip->np', coefficients[:, 1:], dz[:, :, perm])
                derivative = abs(np.sum(delta*gamma[:, indices], axis=1))
                derivative += np.sum(abs(gamma[:, free])/(np.sqrt(np.e)*length[free]), axis=1)
                bound += np.sum(kernel*(constant+amplitude*derivative))/len(permutations)
        return float(amplitude_l1_bound*bound)

    def to_dict(self):
        return dict(schema='matrix.architect.partitioned_residual.v1',
                    length=self.length.tolist(), noise=self.noise.tolist(),
                    observations=self.observations.tolist(),
                    permutations=None if self.permutations is None else np.asarray(self.permutations).tolist(),
                    jets={name:None if getattr(self.jets, name) is None else getattr(self.jets, name).tolist()
                          for name in self.jets.__dataclass_fields__},
                    physical_field_qualified=False)

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') != 'matrix.architect.partitioned_residual.v1':
            raise ValueError('unsupported partitioned residual schema')
        return cls(ResidualJets(**record['jets']), record['observations'],
                   length=record['length'], noise=record['noise'],
                   permutations=record['permutations'])


def partitioned_observation_design(design, weights, weight_derivatives):
    """Product-rule E/G design for independently parametrized local fields.

    Input design is (configurations, 1+directions, local basis columns), weights
    are (configurations, domains). Columns are returned in domain-major order.
    This supports native ZAFF basis functions without introducing new chemistry.
    """
    a, w, dw = (np.asarray(v, float) for v in (design, weights, weight_derivatives))
    if (a.ndim != 3 or a.shape[1] < 1 or w.ndim != 2 or w.shape[0] != len(a)
            or dw.shape != (len(a), a.shape[1]-1, w.shape[1])
            or any(not np.all(np.isfinite(v)) for v in (a, w, dw))
            or np.any(w < 0) or not np.allclose(w.sum(1), 1., atol=1.e-12, rtol=0)
            or not np.allclose(dw.sum(2), 0., atol=1.e-10, rtol=0)):
        raise ValueError('finite native basis and normalized PES partition jets required')
    result = a[:, :, None, :]*w[:, None, :, None]
    result[:, 1:] += a[:, :1, None, :]*dw[:, :, :, None]
    return result.reshape(len(a), a.shape[1], -1)
