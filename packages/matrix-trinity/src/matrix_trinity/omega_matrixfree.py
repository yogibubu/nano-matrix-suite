"""Matrix-free homogeneous atomistic optical response."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator
from scipy.spatial import cKDTree
from scipy.special import erf, expit


class AtomisticInteraction:
    """Apply the Gaussian Coulomb blocks in bounded row tiles."""

    def __init__(self, xyz, parameters, gaussian_pairs):
        self.xyz = xyz
        self.n = n = len(xyz)
        self.gaussian_pairs = gaussian_pairs
        _, _, _, area, nearest, steepness, scale, self.hardness, rq, rmu = parameters
        self.radius = rq, rmu
        self.widths = np.sqrt(2)*rq, np.hypot(rq, rmu), np.sqrt(2)*rmu
        tree = cKDTree(xyz)
        # Discard only charge-transfer weights below exp(-42).
        pairs = tree.query_pairs(scale*nearest*(1+42/steepness), output_type="ndarray")
        first, second = pairs.T
        distance = np.linalg.norm(xyz[first]-xyz[second], axis=1)
        if np.any(distance < 1e-8):
            raise ValueError("Metal sites must be distinct")
        strength = area * expit(-steepness*(distance/(scale*nearest)-1)) / distance
        row, col = np.r_[first, second], np.r_[second, first]
        weights = np.tile(strength, 2)
        degree = np.bincount(row, weights=weights, minlength=n)
        index = np.arange(n)
        self.laplacian = coo_matrix((np.r_[-weights, degree],
                                     (np.r_[row, index], np.r_[col, index])),
                                    shape=(n, n)).tocsr()
        diagonal = strength * (self.hardness - erf(distance/self.widths[0])/distance)
        self.charge_diagonal = np.bincount(row, weights=np.tile(diagonal, 2), minlength=n)

    def products(self, vector):
        from .omega_fqfmu import _sers_native

        if _sers_native is not None and hasattr(_sers_native, "apply_multipoles"):
            amplitude = np.ascontiguousarray(vector, dtype=np.complex128)
            product = _sers_native.apply_multipoles(
                self.xyz, amplitude.view(np.float64).reshape(-1, 2), *self.radius, self.hardness,
            ).view(np.complex128).ravel()
            return self.laplacian @ product[:self.n], product[self.n:]
        charge = vector[:self.n]
        dipole = vector[self.n:].reshape(self.n, 3)
        apply = self.gaussian_pairs
        result_q = np.empty_like(charge)
        result_d = np.empty_like(dipole)
        for start in range(0, self.n, 48):
            stop = min(start+48, self.n)
            local = self.xyz[start:stop]
            row, col = np.arange(stop-start), np.arange(start, stop)
            potential, _, _ = apply(local, self.xyz, self.widths[0], 1)
            potential[row, col] = self.hardness
            qq = potential @ charge
            _, gradient, _ = apply(local, self.xyz, self.widths[1], 2)
            result_q[start:stop] = qq - np.einsum("ija,ja->i", gradient, dipole)
            dq = np.einsum("ija,j->ia", gradient, charge)
            _, _, hessian = apply(local, self.xyz, self.widths[2], 4)
            hessian[row, col] = 0
            result_d[start:stop] = dq - np.einsum("ijab,jb->ia", hessian, dipole)
        return self.laplacian @ result_q, result_d.ravel()

    def operator(self, shift, alpha, core_coupling=None, core_block=None,
                 core_factors=None):
        n = self.n
        size = 4*n
        diagonal = np.r_[self.charge_diagonal + shift, np.ones(3*n)]
        if core_coupling is not None:
            diagonal = np.r_[diagonal, core_block.diagonal()]
            upper_core = np.vstack((self.laplacian @ core_coupling[:, :n].T,
                                    core_coupling[:, n:].T))

        def multiply(vector):
            upper, lower = self.products(vector[:size])
            result = np.r_[upper + shift*vector[:n], alpha*lower + vector[n:size]]
            if core_coupling is None:
                return result
            coupled = upper_core @ vector[size:]
            coupled[n:] *= alpha
            bottom = core_factors*(core_coupling @ vector[:size]) + core_block @ vector[size:]
            return np.r_[result+coupled, bottom]

        return LinearOperator((len(diagonal), len(diagonal)), matvec=multiply, dtype=complex), diagonal
