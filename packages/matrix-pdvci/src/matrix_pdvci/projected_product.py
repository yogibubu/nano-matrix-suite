"""Selected modal products over an existing matrix-free product Hamiltonian.

The parent owns the potential and kinetic energy. This adapter only lifts and
projects orthonormal modal products; it never changes or refits an operator.
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, aslinearoperator


class ProjectedModalProduct(LinearOperator):
    def __init__(self, operator, modals, occupations):
        self.parent = aslinearoperator(operator)
        self.modals = tuple(np.asarray(u) for u in modals)
        rows = np.asarray(occupations)
        if (not self.modals or any(u.ndim != 2 or not np.all(np.isfinite(u))
                or not np.allclose(u.conj().T @ u, np.eye(u.shape[1]), atol=1e-11, rtol=1e-11)
                for u in self.modals)):
            raise ValueError('finite orthonormal one-dimensional modal columns required')
        self.primitive_shape = tuple(u.shape[0] for u in self.modals)
        self.modal_shape = tuple(u.shape[1] for u in self.modals)
        if (self.parent.shape != (np.prod(self.primitive_shape),)*2
                or rows.ndim != 2 or rows.shape[1] != len(self.modals)
                or rows.dtype.kind not in 'iu' or not len(rows) or np.any(rows < 0)
                or np.any(rows >= self.modal_shape) or len(np.unique(rows, axis=0)) != len(rows)):
            raise ValueError('unique bounded modal products matching parent dimensions required')
        self.occupations = rows.copy()
        self.indices = tuple(self.occupations.T)
        super().__init__(dtype=np.result_type(self.parent.dtype, *[u.dtype for u in self.modals]),
                         shape=(len(rows), len(rows)))

    @staticmethod
    def _axis(array, axis, matrix):
        moved = np.moveaxis(array, axis, 0)
        result = matrix @ moved.reshape(moved.shape[0], -1)
        return np.moveaxis(result.reshape((matrix.shape[0],) + moved.shape[1:]), 0, axis)

    def lift(self, vectors):
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape[0] != self.shape[0]:
            raise ValueError('selected coefficient columns required')
        tensor = np.zeros(self.modal_shape + (vectors.shape[1],), dtype=np.result_type(self.dtype, vectors))
        tensor[self.indices] = vectors
        for axis, modal in enumerate(self.modals):
            tensor = self._axis(tensor, axis, modal)
        return tensor.reshape(self.parent.shape[0], vectors.shape[1])

    def project(self, vectors):
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape[0] != self.parent.shape[0]:
            raise ValueError('primitive coefficient columns required')
        tensor = vectors.reshape(self.primitive_shape + (vectors.shape[1],))
        for axis, modal in enumerate(self.modals):
            tensor = self._axis(tensor, axis, modal.conj().T)
        return tensor[self.indices]

    def _matvec(self, vector):
        lifted = self.lift(np.asarray(vector).reshape(-1, 1))
        return self.project((self.parent @ lifted[:, 0])[:, None])[:, 0]
