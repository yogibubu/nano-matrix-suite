"""Classical flux on a locally relaxed fragment manifold."""

from fcntl import flock, LOCK_EX
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.constants import atomic_mass, physical_constants
from scipy.linalg import null_space
from scipy.optimize import minimize

_BOHR_ANGSTROM = physical_constants['Bohr radius'][0] * 1.e10


def fragment_internal_basis(fragment):
    """Mass-orthonormal internal tangents in the stored body frame."""
    from matrix_smith.eckart_chart import eckart_rigid_constraint_rows

    masses = np.sqrt(np.repeat(fragment.masses_amu, 3))
    rows = eckart_rigid_constraint_rows(fragment.coordinates_angstrom, fragment.masses_amu)
    axes = _angular_axes(fragment)
    if len(axes) == 2:
        # Preserve the linear rotor: allow longitudinal stretches only.
        axial = np.kron(np.eye(len(fragment.masses_amu)), np.cross(*axes)[:, None])
        basis = axial @ null_space((rows / masses) @ axial)
    else:
        basis = null_space(rows / masses)
    return (basis / masses[:, None]).reshape(len(fragment.masses_amu), 3, -1)


def _angular_axes(fragment):
    inertia = fragment.inverse_inertia
    values, axes = np.linalg.eigh(inertia)
    return axes[:, values > values[-1] * 1.e-12].T


def _rigid_tangent(xa, xb, ma, mb, axes_a, axes_b):
    """Derivatives for relative translation and the two fragment rotations."""
    tangent = np.zeros((len(xa) + len(xb), 3, 3 + len(axes_a) + len(axes_b)))
    tangent[:len(xa), :, :3] = -mb / (ma + mb) * np.eye(3)
    tangent[len(xa):, :, :3] = ma / (ma + mb) * np.eye(3)
    tangent[:len(xa), :, 3:3+len(axes_a)] = np.cross(axes_a, xa[:, None, :]).transpose(0, 2, 1)
    tangent[len(xa):, :, 3+len(axes_a):] = np.cross(axes_b, xb[:, None, :]).transpose(0, 2, 1)
    return tangent


class RelaxedFragments:
    """Relax the supplied internal subspaces at fixed relative pose.

    Subspaces are Cartesian realizations in each fragment's Eckart frame,
    held fixed in that frame. The stationary response includes the derivative
    of these rotating basis vectors against the Cartesian gradient. Energy
    and analytic derivative providers use the same separated energy origin.
    """

    def __init__(self, a, b, energy_gradient, cartesian_jet, *, potential_id,
                 basis_a, basis_b, mode='induced', gradient_tolerance=1.e-7):
        if (mode not in ('energy-only', 'induced') or not potential_id
                or not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0):
            raise ValueError('valid relaxation mode, potential identity and gradient tolerance required')
        self.a, self.b = a, b
        self.bases = tuple(np.array(value, float, copy=True) for value in (basis_a, basis_b))
        self.axes = tuple(_angular_axes(fragment) for fragment in (a, b))
        for basis, fragment, axes in zip(self.bases, (a, b), self.axes, strict=True):
            from matrix_smith.eckart_chart import eckart_rigid_constraint_rows

            n = len(fragment.masses_amu)
            if basis.ndim != 3 or basis.shape[:2] != (n, 3) or not np.isfinite(basis).all():
                raise ValueError('one finite body-frame tangent column per active internal coordinate required')
            matrix = basis.reshape(3*n, -1)
            if matrix.shape[1] and (np.linalg.matrix_rank(matrix) != matrix.shape[1]
                    or np.max(abs(eckart_rigid_constraint_rows(fragment.coordinates_angstrom,
                        fragment.masses_amu) @ matrix)) > 1.e-8):
                raise ValueError('independent Eckart internal tangent required')
            if len(axes) == 2 and np.any(abs(np.cross(np.cross(*axes), basis.transpose(0, 2, 1))) > 1.e-8):
                raise ValueError('linear-fragment relaxation must retain the linear rotor')
        if not any(basis.shape[-1] for basis in self.bases):
            raise ValueError('relaxation requires at least one active internal coordinate')
        self.energy_gradient, self.cartesian_jet = energy_gradient, cartesian_jet
        self.mode = mode
        self.tolerance = float(gradient_tolerance)
        self.identity = sha256(repr((potential_id, mode, self.tolerance,
            [basis.tolist() for basis in self.bases])).encode()).hexdigest()
        pose_identity = sha256(Path(__file__).read_bytes())
        pose_identity.update(repr((potential_id, self.tolerance)).encode())
        for fragment, basis in zip((a, b), self.bases, strict=True):
            pose_identity.update(fragment.coordinates_angstrom.tobytes())
            pose_identity.update(fragment.masses_amu.tobytes())
            pose_identity.update(repr(basis.shape).encode())
            pose_identity.update(basis.tobytes())
        self.pose_identity = pose_identity.hexdigest()
        self.masses = np.r_[a.masses_amu, b.masses_amu]
        self.ma, self.mb = a.masses_amu.sum(), b.masses_amu.sum()

    def _pose(self, center, rotation):
        """One relaxation and Hessian supply both kinetic descriptions."""
        n_a = len(self.a.masses_amu)
        a = self.a.coordinates_angstrom
        b = self.b.coordinates_angstrom @ rotation.T
        axes_a, axes_b = self.axes[0], self.axes[1] @ rotation.T
        ba, bb = self.bases
        count_a, count_b = ba.shape[-1], bb.shape[-1]
        basis = np.zeros((len(self.masses), 3, count_a + count_b))
        basis[:n_a, :, :count_a] = ba
        basis[n_a:, :, count_a:] = np.einsum('ij,njk->nik', rotation, bb)
        flat = basis.reshape(3 * len(self.masses), -1)
        rigid = np.concatenate((a, b + center))

        def xyz(s):
            return rigid + np.einsum('nis,s->ni', basis, s)

        def objective(s):
            value, gradient = self.energy_gradient(xyz(s))
            return value, flat.T @ np.asarray(gradient).ravel() / _BOHR_ANGSTROM

        start = np.zeros(flat.shape[1])
        result = minimize(objective, start, jac=True, method='BFGS',
                          options={'gtol': self.tolerance, 'maxiter': 120})
        if not np.isfinite(result.fun) or np.max(abs(result.jac)) > self.tolerance:
            raise ValueError('fragment relaxation did not reach a stationary internal geometry')
        energy, gradient, hessian = self.cartesian_jet(xyz(result.x))
        gradient = np.asarray(gradient).reshape(rigid.shape) / _BOHR_ANGSTROM
        hessian = np.asarray(hessian) / _BOHR_ANGSTROM**2
        if (not np.isfinite(energy) or not np.all(np.isfinite(gradient))
                or hessian.shape != (flat.shape[0], flat.shape[0])
                or not np.all(np.isfinite(hessian))
                or np.max(abs(flat.T @ gradient.ravel())) > self.tolerance):
            raise ValueError('inconsistent derivatives at the relaxed fragment geometry')
        hessian = (hessian + hessian.T) / 2
        curvature = flat.T @ hessian @ flat
        try:
            np.linalg.cholesky(curvature)
        except np.linalg.LinAlgError as exc:
            raise ValueError('relaxed fragment pose has an unstable internal Hessian') from exc

        frozen_tangent = _rigid_tangent(a, b, self.ma, self.mb, axes_a, axes_b)
        weights = self.masses[:, None, None]

        def metric(tangent):
            return np.einsum('nik,nil->kl', tangent, weights * tangent)

        frozen_metric = metric(frozen_tangent)
        relaxed = xyz(result.x)
        tangent = _rigid_tangent(relaxed[:n_a], relaxed[n_a:] - center,
                                self.ma, self.mb, axes_a, axes_b)
        coupling = flat.T @ hessian @ tangent.reshape(flat.shape[0], -1)
        for i, axis in enumerate(axes_a, 3):
            coupling[:, i] += np.einsum('ni,nij->j', gradient[:n_a],
                np.cross(axis, basis[:n_a].transpose(0, 2, 1)).transpose(0, 2, 1))
        for i, axis in enumerate(axes_b, 3 + len(axes_a)):
            coupling[:, i] += np.einsum('ni,nij->j', gradient[n_a:],
                np.cross(axis, basis[n_a:].transpose(0, 2, 1)).transpose(0, 2, 1))
        tangent -= np.einsum('nis,sk->nik', basis, np.linalg.solve(curvature, coupling))
        metrics = np.stack((frozen_metric, metric(tangent)))
        # Global angular velocities have relative translational velocity omega x R.
        generator = np.vstack((np.cross(np.eye(3), center).T, axes_a, axes_b))
        locked = (generator.T @ metrics @ generator) * atomic_mass * 1.e-20
        return float(energy), metrics, locked

    def _pose_batch(self, centers, rotations, directory):
        def evaluate():
            return tuple(np.asarray(values) for values in zip(
                *(self._pose(center, rotation) for center, rotation in zip(centers, rotations, strict=True)),
                strict=True))

        if directory is None:
            return evaluate(), len(centers)
        digest = sha256(self.pose_identity.encode())
        digest.update(centers.tobytes())
        digest.update(rotations.tobytes())
        key = digest.hexdigest()
        path = directory / key[:2] / (key + '.npz')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix('.lock').open('a') as lock:
            flock(lock, LOCK_EX)
            if path.exists():
                with np.load(path, allow_pickle=False) as data:
                    return tuple(data[name] for name in ('energy', 'metrics', 'inertia')), 0
            result = evaluate()
            with NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary = Path(output.name)
            try:
                with temporary.open('wb') as output:
                    np.savez_compressed(output, energy=result[0], metrics=result[1], inertia=result[2])
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        return result, len(centers)

    def samples(self, centers, rotations, translation_normal, torque_a, torque_b, *, cache_directory=None):
        """Use a pose batch with any dividing-surface normal or kinetic measure."""
        (energy, metrics, locked), evaluations = self._pose_batch(centers, rotations, cache_directory)
        axes_a, axes_b = self.axes
        normal = np.concatenate((translation_normal, torque_a @ axes_a.T,
            np.einsum('ni,nij,kj->nk', torque_b, rotations, axes_b)), axis=1)
        mode = int(self.mode == 'induced')
        signs, determinants = np.linalg.slogdet(metrics)
        if np.any(signs[:, (0, mode)] <= 0):
            raise ValueError('singular induced kinetic metric')
        covariant = metrics[:, mode]
        velocity = np.linalg.solve(covariant, normal[..., None])[..., 0]
        factor = (np.sum(normal * velocity, axis=1) / atomic_mass
                  * np.exp(determinants[:, mode] - determinants[:, 0]))
        return energy, factor, locked[:, mode], evaluations

    def sample(self, center, rotation, translation_normal, torque_a, torque_b):
        """Return energy, normal factor including measure, and locked inertia."""
        inputs = tuple(np.asarray(value)[None] for value in (
            center, rotation, translation_normal, torque_a, torque_b))
        energy, factor, locked, _ = self.samples(*inputs)
        return float(energy[0]), factor[0], locked[0]
